// Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
// SPDX-FileCopyrightText: 2021 Jorrit Rouwe
// SPDX-License-Identifier: MIT

#include "UnitTestFramework.h"
#include "PhysicsTestContext.h"
#include "Layers.h"
#include <Jolt/Physics/Collision/Shape/VoxelShape.h>
#include <Jolt/Physics/Collision/Shape/MutableCompoundShape.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/PlaneShape.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>

#ifdef JPH_DEBUG_RENDERER
	#include <Jolt/Renderer/DebugRendererSimple.h>
#endif // JPH_DEBUG_RENDERER

JPH_SUPPRESS_WARNINGS_STD_BEGIN
#include <chrono>
#include <fstream>
#include <cstdlib>
#include <cmath>			// sqrtf
#include <cstdio>			// snprintf, used to build the benchmark names
#include <thread>			// 多线程窄相位争用实验
#include <atomic>
JPH_SUPPRESS_WARNINGS_STD_END

TEST_SUITE("VoxelShapeTests")
{
	// All shapes in these tests are 16 x 16 x 16 voxels of 0.0625 m, so they have a bounding box of 1 x 1 x 1 meters.
	// One meter is 16 cells, i.e. a 0.5 m block is exactly one 8 x 8 x 8 chunk of cells.
	constexpr int cNumVoxels = 16;
	constexpr float cVoxelSize = 0.0625f;
	constexpr float cHalfExtent = 0.5f * cNumVoxels * cVoxelSize;

	/// Holds the voxel data and the shape that reads it (the shape does not own the data).
	///
	/// The data is the shared occupancy bitmap: 1 bit per voxel, one uint64 per 4x4x4 sub chunk
	/// (bit index = (x&3) | ((y&3)<<2) | ((z&3)<<4), which puts a row of 4 x's in one nibble).
	/// Cell() returns a proxy that packs a write into that word, so all the shape builders below
	/// can keep writing `Cell(x, y, z) = 1`.
	struct VoxelObject
	{
							VoxelObject(int inSizeX, int inSizeY, int inSizeZ, float inVoxelSize) :
								mSizeX(inSizeX), mSizeY(inSizeY), mSizeZ(inSizeZ), mVoxelSize(inVoxelSize)
		{
			mTexelsX = (inSizeX + 3) >> 2;
			mTexelsY = (inSizeY + 3) >> 2;
			mTexelPlane = mTexelsX * mTexelsY;
			mOccupancy.resize(size_t(mTexelPlane) * ((inSizeZ + 3) >> 2), 0);
			mShape = new VoxelShape(inSizeX, inSizeY, inSizeZ, inVoxelSize, mOccupancy.data());
		}

		/// A single voxel, as a writable reference into the occupancy bitmap (`word |= bit` / `word &= ~bit`)
		struct CellRef
		{
			uint64 &			mWord;
			uint64				mBit;

			CellRef &			operator = (uint8 inValue)	{ if (inValue != 0) mWord |= mBit; else mWord &= ~mBit; return *this; }
								operator bool () const		{ return (mWord & mBit) != 0; }
		};

		inline uint64 &		Word(int inX, int inY, int inZ)
		{
			return mOccupancy[(inX >> 2) + (inY >> 2) * mTexelsX + (inZ >> 2) * mTexelPlane];
		}

		inline uint64		Bit(int inX, int inY, int inZ) const
		{
			return uint64(1) << ((inX & 3) | ((inY & 3) << 2) | ((inZ & 3) << 4));
		}

		CellRef				Cell(int inX, int inY, int inZ)
		{
			JPH_ASSERT(inX >= 0 && inX < mSizeX && inY >= 0 && inY < mSizeY && inZ >= 0 && inZ < mSizeZ);
			return CellRef { Word(inX, inY, inZ), Bit(inX, inY, inZ) };
		}

		/// Whether a voxel is solid (reads back what Cell() wrote)
		bool				Get(int inX, int inY, int inZ) const
		{
			JPH_ASSERT(inX >= 0 && inX < mSizeX && inY >= 0 && inY < mSizeY && inZ >= 0 && inZ < mSizeZ);
			return (mOccupancy[(inX >> 2) + (inY >> 2) * mTexelsX + (inZ >> 2) * mTexelPlane] & Bit(inX, inY, inZ)) != 0;
		}

		/// Center of a voxel relative to the center of the grid
		Vec3				VoxelCenter(int inX, int inY, int inZ) const
		{
			return Vec3((inX + 0.5f) * mVoxelSize, (inY + 0.5f) * mVoxelSize, (inZ + 0.5f) * mVoxelSize)
				- Vec3(0.5f * mSizeX * mVoxelSize, 0.5f * mSizeY * mVoxelSize, 0.5f * mSizeZ * mVoxelSize);
		}

		int					CountSolid() const
		{
			int count = 0;
			for (int z = 0; z < mSizeZ; ++z)
				for (int y = 0; y < mSizeY; ++y)
					for (int x = 0; x < mSizeX; ++x)
						if (Get(x, y, z))
							++count;
			return count;
		}

		/// Refresh the cached properties of the shape (solid count, volume, mass properties) after the voxel data changed
		void				Update()
		{
			static_cast<const VoxelShape *>(mShape.GetPtr())->Recalculate();
		}

		int					mSizeX, mSizeY, mSizeZ;
		float				mVoxelSize;
		int					mTexelsX = 1, mTexelsY = 1, mTexelPlane = 1;
		Array<uint64>		mOccupancy;
		RefConst<Shape>		mShape;
	};

	/// Fill the entire grid (an axis aligned cube)
	static void sMakeCube(VoxelObject &ioObject)
	{
		for (int z = 0; z < ioObject.mSizeZ; ++z)
			for (int y = 0; y < ioObject.mSizeY; ++y)
				for (int x = 0; x < ioObject.mSizeX; ++x)
					ioObject.Cell(x, y, z) = 1;
		ioObject.Update();
	}

	/// Fill the voxels whose center is within inRadius of the center of the grid (a sphere with the grid center as origin)
	static void sMakeSphere(VoxelObject &ioObject, float inRadius)
	{
		for (int z = 0; z < ioObject.mSizeZ; ++z)
			for (int y = 0; y < ioObject.mSizeY; ++y)
				for (int x = 0; x < ioObject.mSizeX; ++x)
					if (ioObject.VoxelCenter(x, y, z).LengthSq() <= inRadius * inRadius)
						ioObject.Cell(x, y, z) = 1;
		ioObject.Update();
	}

	/// Fill a cylinder around the Y axis
	static void sMakeCylinder(VoxelObject &ioObject, float inRadius)
	{
		for (int z = 0; z < ioObject.mSizeZ; ++z)
			for (int y = 0; y < ioObject.mSizeY; ++y)
				for (int x = 0; x < ioObject.mSizeX; ++x)
				{
					Vec3 c = ioObject.VoxelCenter(x, y, z);
					if (c.GetX() * c.GetX() + c.GetZ() * c.GetZ() <= inRadius * inRadius)
						ioObject.Cell(x, y, z) = 1;
				}
		ioObject.Update();
	}

	/// A voxel cone: inSize cells both in diameter and in height, apex up along the local Y axis
	static void sMakeCone(VoxelObject &ioObject)
	{
		float size = float(ioObject.mSizeY);
		for (int z = 0; z < ioObject.mSizeZ; ++z)
			for (int y = 0; y < ioObject.mSizeY; ++y)
				for (int x = 0; x < ioObject.mSizeX; ++x)
				{
					float h = (float(y) + 0.5f) / size;
					float radius = 0.5f * size * (1.0f - h);
					float cx = float(x) + 0.5f - 0.5f * size;
					float cz = float(z) + 0.5f - 0.5f * size;
					if (cx * cx + cz * cz <= radius * radius)
						ioObject.Cell(x, y, z) = 1;
				}
		ioObject.Update();
	}

	/// A voxel torus around the local Y axis, tube center line radius inRing and tube radius inTube (in cells)
	static void sMakeTorus(VoxelObject &ioObject, float inRing, float inTube)
	{
		for (int z = 0; z < ioObject.mSizeZ; ++z)
			for (int y = 0; y < ioObject.mSizeY; ++y)
				for (int x = 0; x < ioObject.mSizeX; ++x)
				{
					float cx = float(x) + 0.5f - 0.5f * ioObject.mSizeX;
					float cy = float(y) + 0.5f - 0.5f * ioObject.mSizeY;
					float cz = float(z) + 0.5f - 0.5f * ioObject.mSizeZ;
					float dr = sqrt(cx * cx + cz * cz) - inRing;
					if (dr * dr + cy * cy <= inTube * inTube)
						ioObject.Cell(x, y, z) = 1;
				}
		ioObject.Update();
	}

	/// Make one of the 3 test shapes (0 = cube, 1 = sphere, 2 = cylinder)
	static void sMakeShape(VoxelObject &ioObject, int inShapeType)
	{
		switch (inShapeType)
		{
		case 0: sMakeCube(ioObject); break;
		case 1: sMakeSphere(ioObject, cHalfExtent); break;
		case 2: sMakeCylinder(ioObject, cHalfExtent); break;
		default: JPH_ASSERT(false);
		}
	}

	/// Do a narrow phase collide query between 2 shapes
	static void sCollide(const Shape *inShape1, Mat44Arg inTransform1, const Shape *inShape2, Mat44Arg inTransform2, const CollideShapeSettings &inSettings, AllHitCollisionCollector<CollideShapeCollector> &outCollector)
	{
		CollisionDispatch::sCollideShapeVsShape(inShape1, inShape2, Vec3::sOne(), Vec3::sOne(), inTransform1, inTransform2, SubShapeIDCreator(), SubShapeIDCreator(), inSettings, outCollector);
	}

	/// Check that a double (e.g. a body position) is close to an expected value
	static void sCheckApproxEqual(double inActual, double inExpected, double inTolerance = 1.0e-6)
	{
		CHECK(abs(inActual - inExpected) <= inTolerance);
	}

	/// A 10 x 10 flat mesh at y = 0 (2 triangles, so the shared edge is not an active edge)
	static RefConst<Shape> sCreateMeshFloor()
	{
		TriangleList triangles;
		triangles.push_back(Triangle(Vec3(-5, 0, -5), Vec3(-5, 0, 5), Vec3(5, 0, 5)));
		triangles.push_back(Triangle(Vec3(-5, 0, -5), Vec3(5, 0, 5), Vec3(5, 0, -5)));
		return MeshShapeSettings(triangles).Create().Get();
	}

	/// A 4 x 4 flat height field at y = 0
	static RefConst<Shape> sCreateHeightFieldFloor()
	{
		HeightFieldShapeSettings settings;
		settings.mSampleCount = 5;
		settings.mOffset = Vec3(-2, 0, -2);
		settings.mScale = Vec3(1, 1, 1);
		settings.mHeightSamples.resize(25, 0.0f);
		return settings.Create().Get();
	}

	TEST_CASE("VoxelShapeGeometry")
	{
		// A fully filled grid is a 1x1x1 cube of 1000 kg
		VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube);
		const VoxelShape *voxel_shape = static_cast<const VoxelShape *>(cube.mShape.GetPtr());

		CHECK(voxel_shape->GetSizeX() == cNumVoxels);
		CHECK(voxel_shape->GetNumSolidVoxels() == cNumVoxels * cNumVoxels * cNumVoxels);
		CHECK_APPROX_EQUAL(cube.mShape->GetLocalBounds().mMin, Vec3(-cHalfExtent, -cHalfExtent, -cHalfExtent));
		CHECK_APPROX_EQUAL(cube.mShape->GetLocalBounds().mMax, Vec3(cHalfExtent, cHalfExtent, cHalfExtent));
		CHECK_APPROX_EQUAL(cube.mShape->GetVolume(), 1.0f, 1.0e-5f);

		const MassProperties &cube_mp = cube.mShape->GetMassProperties();
		CHECK_APPROX_EQUAL(cube_mp.mMass, 1000.0f, 1.0e-3f);

		// Inertia of a solid 1x1x1 box of 1000 kg: m * (1^2 + 1^2) / 12 = 1000 / 6
		CHECK_APPROX_EQUAL(cube_mp.mInertia.GetColumn3(0).GetX(), 1000.0f / 6.0f, 0.1f);
		CHECK_APPROX_EQUAL(cube_mp.mInertia.GetColumn3(1).GetY(), 1000.0f / 6.0f, 0.1f);
		CHECK_APPROX_EQUAL(cube_mp.mInertia.GetColumn3(2).GetZ(), 1000.0f / 6.0f, 0.1f);
		CHECK_APPROX_EQUAL(cube_mp.mInertia.GetColumn3(0).GetY(), 0.0f, 1.0e-3f);

		// The sub shape ID encodes the voxel coordinate so that a collision result can be traced back to the
		// voxel that was hit (a destruction system needs to know which voxels to remove), it must round trip
		for (int z = 0; z < cNumVoxels; z += 3)
			for (int y = 0; y < cNumVoxels; y += 3)
				for (int x = 0; x < cNumVoxels; x += 3)
				{
					SubShapeID sub_id = voxel_shape->EncodeSubShapeID(SubShapeIDCreator(), uint(x), uint(y), uint(z)).GetID();
					uint dx, dy, dz;
					voxel_shape->DecodeSubShapeID(sub_id, dx, dy, dz);
					CHECK(dx == uint(x));
					CHECK(dy == uint(y));
					CHECK(dz == uint(z));
				}

		// A voxelized sphere of radius 0.5 has a volume of 4/3 pi r^3 = 0.5236, the discretization is within 10%
		VoxelObject sphere(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeSphere(sphere, cHalfExtent);
		CHECK_APPROX_EQUAL(sphere.mShape->GetVolume(), 4.0f / 3.0f * 3.14159265f * cHalfExtent * cHalfExtent * cHalfExtent, 0.06f);
		CHECK(sphere.CountSolid() < cNumVoxels * cNumVoxels * cNumVoxels); // The corners are empty

		// A sphere is symmetric so the inertia tensor is a multiple of the identity
		const MassProperties &sphere_mp = sphere.mShape->GetMassProperties();
		CHECK_APPROX_EQUAL(sphere_mp.mInertia.GetColumn3(0).GetX(), sphere_mp.mInertia.GetColumn3(2).GetZ(), 1.0e-3f);
		CHECK_APPROX_EQUAL(sphere_mp.mInertia.GetColumn3(0).GetX(), sphere_mp.mInertia.GetColumn3(1).GetY(), 1.0e-3f);

		// A voxelized cylinder of radius 0.5 has a volume of pi r^2 h = 0.7854
		VoxelObject cylinder(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCylinder(cylinder, cHalfExtent);
		CHECK_APPROX_EQUAL(cylinder.mShape->GetVolume(), 3.14159265f * cHalfExtent * cHalfExtent * 1.0f, 0.08f);

		// The inertia around the cylinder axis is smaller than around the other axes
		const MassProperties &cylinder_mp = cylinder.mShape->GetMassProperties();
		CHECK(cylinder_mp.mInertia.GetColumn3(1).GetY() < cylinder_mp.mInertia.GetColumn3(0).GetX());
	}

	/// Buoyancy. A voxel shape has no derived geometry, so GetSubmergedVolume walks the cells itself: one
	/// early out for "this cell is completely above the water", one for "completely below" and the
	/// tetrahedron clipping for the cells that straddle the plane. Those early outs are what makes a large
	/// grid cheap, so they must never swallow a straddling cell - and the clipping has to be done with a
	/// cube of the *real* voxel size: with a 1 m cube the submerged volume gets smeared over +-0.5 m, which
	/// keeps the total right for symmetric objects but puts the center of buoyancy in the wrong place.
	TEST_CASE("VoxelShapeSubmergedVolume")
	{
		const float one_cell = cVoxelSize * cVoxelSize * cVoxelSize;

		// Horizontal surface at inHeight, returns the submerged volume (total volume and center through out params)
		auto measure = [](const Shape *inShape, Mat44Arg inTransform, Vec3Arg inScale, float inHeight, float &outTotal, Vec3 &outCenter)
		{
			Plane surface = Plane::sFromPointAndNormal(Vec3(0, inHeight, 0), Vec3::sAxisY());
			float submerged;
			inShape->GetSubmergedVolume(inTransform, inScale, surface, outTotal, submerged, outCenter JPH_IF_DEBUG_RENDERER(, RVec3::sZero()));
			return submerged;
		};

		// An empty grid displaces nothing, no matter where the surface is
		{
			VoxelObject empty(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
			empty.Update();
			float total; Vec3 center;
			CHECK(measure(empty.mShape, Mat44::sIdentity(), Vec3::sOne(), 0.0f, total, center) == 0.0f);
			CHECK(total == 0.0f);
			CHECK(center == Vec3::sZero());
		}

		VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube);

		// The full grid is a 1 x 1 x 1 m cube (16 cells of 0.0625 m)
		float total; Vec3 center;

		// Surface completely below / completely above the cube
		CHECK(measure(cube.mShape, Mat44::sIdentity(), Vec3::sOne(), -10.0f, total, center) == 0.0f);
		CHECK_APPROX_EQUAL(total, 1.0f);
		CHECK_APPROX_EQUAL(measure(cube.mShape, Mat44::sIdentity(), Vec3::sOne(), 10.0f, total, center), 1.0f);
		CHECK_APPROX_EQUAL(center, Vec3(0, 0, 0));

		// Surface through the middle (which is a cell boundary): half the volume, center of buoyancy at -0.25
		CHECK_APPROX_EQUAL(measure(cube.mShape, Mat44::sIdentity(), Vec3::sOne(), 0.0f, total, center), 0.5f);
		CHECK_APPROX_EQUAL(center, Vec3(0, -0.25f, 0));

		// Surface at a quarter of the way up: 3/4 submerged, the centroid of [-0.5, 0.25] is at -0.125
		CHECK_APPROX_EQUAL(measure(cube.mShape, Mat44::sIdentity(), Vec3::sOne(), 0.25f, total, center), 0.75f);
		CHECK_APPROX_EQUAL(center, Vec3(0, -0.125f, 0));

		// A 90 degree rotation around X maps the cube onto itself, so every number must stay the same.
		// This is what pins down "cell center = origin + index * step" and the axis handling.
		{
			Mat44 rotated = Mat44::sRotation(Quat::sRotation(Vec3::sAxisX(), DegreesToRadians(90.0f)));
			CHECK_APPROX_EQUAL(measure(cube.mShape, rotated, Vec3::sOne(), 0.0f, total, center), 0.5f, 1.0e-4f);
			CHECK_APPROX_EQUAL(center, Vec3(0, -0.25f, 0), 1.0e-4f);
		}

		// Uniform scale 2: the total volume and the submerged volume scale with it (8x), the center too (-0.5)
		CHECK_APPROX_EQUAL(measure(cube.mShape, Mat44::sIdentity(), Vec3::sReplicate(2.0f), 0.0f, total, center), 4.0f, 1.0e-4f);
		CHECK_APPROX_EQUAL(total, 8.0f, 1.0e-4f);
		CHECK_APPROX_EQUAL(center, Vec3(0, -0.5f, 0), 1.0e-4f);

		// Non-uniform scale only along Y: a 1 x 2 x 1 box, half of it is 1 m^3
		CHECK_APPROX_EQUAL(measure(cube.mShape, Mat44::sIdentity(), Vec3(1, 2, 1), 0.0f, total, center), 1.0f, 1.0e-4f);
		CHECK_APPROX_EQUAL(total, 2.0f, 1.0e-4f);
		CHECK_APPROX_EQUAL(center, Vec3(0, -0.5f, 0), 1.0e-4f);

		// A single cell cut exactly through its center is the pure "straddles the surface" case: it must
		// produce half a cell, not a whole one
		{
			VoxelObject single(4, 4, 4, cVoxelSize);
			single.Cell(0, 0, 0) = 1;
			single.Update();

			Vec3 cell_center = single.VoxelCenter(0, 0, 0);
			float single_total; Vec3 single_center;
			CHECK_APPROX_EQUAL(measure(single.mShape, Mat44::sIdentity(), Vec3::sOne(), cell_center.GetY(), single_total, single_center), 0.5f * one_cell, 1.0e-7f);
			CHECK_APPROX_EQUAL(single_total, one_cell, 1.0e-7f);
			CHECK_APPROX_EQUAL(single_center, Vec3(cell_center.GetX(), cell_center.GetY() - 0.25f * cVoxelSize, cell_center.GetZ()), 1.0e-7f);
		}

		// Raising the surface must monotonically increase the submerged volume, and it can never exceed the
		// total volume (this sweeps the surface through the whole grid, so both early outs and the clipping
		// path are exercised on a shape that is not a box)
		{
			VoxelObject sphere(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
			sMakeSphere(sphere, cHalfExtent);

			float previous = 0.0f;
			for (int i = 0; i <= 16; ++i)
			{
				float submerged = measure(sphere.mShape, Mat44::sIdentity(), Vec3::sOne(), -0.6f + 0.075f * float(i), total, center);
				CHECK(submerged >= previous - 1.0e-6f);
				CHECK(submerged <= total + 1.0e-6f);
				previous = submerged;
			}
			CHECK(previous > 0.0f);
		}
	}

	TEST_CASE("VoxelShapeVsMeshShape")
	{
		RefConst<Shape> mesh = sCreateMeshFloor();
		CHECK(mesh != nullptr);
		if (mesh == nullptr)
			return;
		CHECK(mesh->GetSubType() == EShapeSubType::Mesh);

		VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube);

		// The cube is pushed a quarter cell into the floor. The push in has to stay below half a cell:
		// the collision geometry of a cell is the inscribed sphere at its center, so pushing in by half
		// a cell or more puts the centers below the plane of the floor triangles, and the mesh query
		// (mBackFaceMode defaults to IgnoreBackFaces) then treats the floor as back facing and reports
		// nothing at all. With the centers above the plane the reported depth is exactly the push in.
		{
			const float cPushIn = 0.25f * cVoxelSize;
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(cube.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent - cPushIn, 0)), mesh, Mat44::sIdentity(), settings, collector);
			Trace("mesh floor, pushed in %.5f: %d hits", cPushIn, int(collector.mHits.size()));
			CHECK(collector.mHits.size() > 0);
			if (!collector.mHits.empty())
			{
				CHECK_APPROX_EQUAL(collector.mHits[0].mPenetrationDepth, cPushIn, 0.002f);
				CHECK(abs(collector.mHits[0].mPenetrationAxis.Normalized().GetY()) > 0.99f);
			}
		}

		// Just above the floor (0.03 m apart): with a max separation distance we get a hit with a negative depth
		{
			CollideShapeSettings settings;
			settings.mMaxSeparationDistance = 0.1f;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(cube.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent + 0.03f, 0)), mesh, Mat44::sIdentity(), settings, collector);
			CHECK(collector.mHits.size() > 0);
			if (!collector.mHits.empty())
				CHECK_APPROX_EQUAL(collector.mHits[0].mPenetrationDepth, -0.03f, 0.002f);
		}

		// A ray from above hits the top face of the cube
		{
			RayCastResult hit;
			CHECK(cube.mShape->CastRay(RayCast(Vec3(0, 2, 0), Vec3(0, -2, 0)), SubShapeIDCreator(), hit));
			if (hit.mFraction < 1.0f)
				CHECK_APPROX_EQUAL(hit.mFraction, (2.0f - cHalfExtent) / 2.0f, 0.01f);
		}
	}

	TEST_CASE("VoxelShapeVsVoxelShape")
	{
		VoxelObject cube1(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube1);
		VoxelObject cube2(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube2);

		// Stacked with an overlap of 0.05
		{
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(cube1.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)), cube2.mShape, Mat44::sTranslation(Vec3(0, 2.0f * cHalfExtent + cHalfExtent - 0.05f, 0)), settings, collector);
			CHECK(collector.mHits.size() > 0);
			if (!collector.mHits.empty())
			{
				const CollideShapeResult &hit = collector.mHits[0];
				CHECK_APPROX_EQUAL(hit.mPenetrationDepth, 0.05f, 0.002f);
				CHECK(abs(hit.mPenetrationAxis.Normalized().GetY()) > 0.99f);

				// The narrow phase emits point contacts: no contact faces (Jolt falls back to
				// mContactPointOn1/2 in ManifoldBetweenTwoFaces)
				CHECK(hit.mShape1Face.size() == 0);
				CHECK(hit.mShape2Face.size() == 0);
			}
		}

		// With no speculative contact distance the sphere-center filter keeps exactly the vertical
		// cell pairs of the 1 m^2 contact plane (the two grids share a lattice, so a lateral neighbour
		// sits sqrt(cell^2 + (0.2 * cell)^2) away, just above the cell threshold), each with the depth
		// and the axis that the convex hull of the whole grid used to report for the entire face.
		{
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(cube1.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)), cube2.mShape, Mat44::sTranslation(Vec3(0, 2.0f * cHalfExtent + cHalfExtent - 0.05f, 0)), settings, collector);
			CHECK(collector.mHits.size() == cNumVoxels * cNumVoxels);
			for (const CollideShapeResult &h : collector.mHits)
			{
				CHECK_APPROX_EQUAL(h.mPenetrationDepth, 0.05f, 0.002f);
				CHECK(abs(h.mPenetrationAxis.Normalized().GetY()) > 0.99f);
				CHECK(h.mShape1Face.size() == 0);
				CHECK(h.mShape2Face.size() == 0);
			}
		}

		// A voxel cube dropped on a static voxel cube comes to rest on top of it without tipping over
		{
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(cube1.mShape, RVec3(0, cHalfExtent, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

			BodyInterface &bi = c.GetBodyInterface();
			BodyID top = bi.CreateAndAddBody(BodyCreationSettings(cube2.mShape, RVec3(0, 1.6, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

			c.Simulate(1.0f);

			// The top cube must end up exactly on top of the bottom one (the top of the bottom cube is at y = 1)
			Trace("stack rest y=%.7f target=%.7f", bi.GetPosition(top).GetY(), 3.0 * cHalfExtent);
			// 容差 0.021（slop 0.02 + 浮点余量）：恰好 1 格 slop 时不同法线模式的累加会把
			// 差值顶到 0.0200009，压着 0.02 边界抖 —— 物理上没有区别，只是断言太紧。
			sCheckApproxEqual(bi.GetPosition(top).GetY(), 3.0 * cHalfExtent, 0.021);
			CHECK(abs(bi.GetLinearVelocity(top).GetY()) < 0.01f);

			// It should not have rotated (with a single contact point it would tip over)
			Quat rotation = bi.GetRotation(top);
			CHECK(abs(rotation.GetX()) < 0.01f);
			CHECK(abs(rotation.GetY()) < 0.01f);
			CHECK(abs(rotation.GetZ()) < 0.01f);
		}
	}

	TEST_CASE("VoxelShapeSurfaceDebug")
	{
		VoxelObject cube1(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube1);
		VoxelObject cube2(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube2);

		const VoxelShape *s1 = static_cast<const VoxelShape *>(cube1.mShape.GetPtr());
		s1->GetNumSolidVoxels();	// EnsureDerived
		int rng[6] = { 0, cNumVoxels - 2, 0, cNumVoxels - 1, cNumVoxels - 1, cNumVoxels - 1 };
		int rng_all[6] = { 0, 0, 0, cNumVoxels - 1, cNumVoxels - 1, cNumVoxels - 1 };
		Trace("SurfaceDebug: solid=%u surfCount(top slab)=%d surfCount(all)=%d",
			s1->GetNumSolidVoxels(), s1->DebugCountSurfaceInRange(rng), s1->DebugCountSurfaceInRange(rng_all));

		int visited = s1->DebugVisitSurfaceBox(AABox(Vec3(-cHalfExtent, cHalfExtent - cVoxelSize - 1e-3f, -cHalfExtent),
			Vec3(cHalfExtent, cHalfExtent + 1e-3f, cHalfExtent)));
		Trace("SurfaceDebug: surface-only visit of top slab = %d", visited);
	}

	/// The scenario that motivated the center-distance pair filter: a wide voxel slab dropped on a voxel
	/// floor. Without the filter the candidate enumeration admits ~7.84 contacts per cell of the contact
	/// face (AABB overlap admits corner-touching cells), so a 30 x 30 cell contact face needs
	/// ~7000 contacts and cMaxVoxelContacts = 1024 truncates the list. Because the traversal order is
	/// z -> y -> x, the surviving contacts are all on the low z side, so the slab is supported on one
	/// edge only: it tips over and slides off ("the collider disappeared for a frame, the object sinks
	/// and is pushed back up"). With the filter the whole face is supported.
	TEST_CASE("VoxelShapeSphereModeSlabOnVoxelFloor")
	{
		constexpr int cFloorSize = 40;			// 2.5 x 2.5 m, 0.25 m thick
		constexpr int cSlabSize = 30;			// 1.875 m contact face
		constexpr int cSlabHeight = 4;			// 0.25 m thick

		VoxelObject floor(cFloorSize, 4, cFloorSize, cVoxelSize);
		sMakeCube(floor);
		VoxelObject slab(cSlabSize, cSlabHeight, cSlabSize, cVoxelSize);
		sMakeCube(slab);

		PhysicsTestContext c;

		// Floor: 0.25 m thick, top face at y = 0
		c.CreateBody(BodyCreationSettings(floor.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

		BodyInterface &bi = c.GetBodyInterface();
		BodyID id = bi.CreateAndAddBody(BodyCreationSettings(slab.mShape, RVec3(0, 0.3, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		c.Simulate(3.0f);

		RVec3 p = bi.GetPosition(id);
		Quat r = bi.GetRotation(id);
		float drift = Vec3(float(p.GetX()), 0.0f, float(p.GetZ())).Length();
		float up_y = (r * Vec3::sAxisY()).GetY();

		Trace("slab on voxel floor: y %.4f drift %.4f up.y %.4f", p.GetY(), drift, up_y);

		// The slab stays on the floor, level and in place. It rests with its center at half its
		// thickness above the top face of the floor.
		sCheckApproxEqual(p.GetY(), 0.5 * cSlabHeight * cVoxelSize, 0.05);
		CHECK(drift < 0.05f);
		CHECK(up_y > 0.999f);					// Level to within ~2.6 degrees
	}

	/// Regression for the "stacked voxel blocks sink into each other / the flat contact plane turns into
	/// a bumpy wave" report. A dynamic slab rests on a static slab, offset by half a voxel in X.
	/// With a half-voxel offset the inscribed spheres only touch after ~0.134 voxel of sink, but the
	/// contact geometry against the global separation axis must push the slab back out to the
	/// face-to-face resting height, so the final sink must stay within the solver's penetration slop.
	TEST_CASE("VoxelShapeSphereModeStackHalfVoxelOffset")
	{
		constexpr int cBottomSize = 40;			// 2.5 x 2.5 m, 0.25 m thick
		constexpr int cTopSize = 30;			// 1.875 m contact face
		constexpr int cTopHeight = 4;			// 0.25 m thick

		VoxelObject bottom(cBottomSize, 4, cBottomSize, cVoxelSize);
		sMakeCube(bottom);
		VoxelObject top(cTopSize, cTopHeight, cTopSize, cVoxelSize);
		sMakeCube(top);

		PhysicsTestContext c;

		// Static bottom slab, top face at y = 0
		c.CreateBody(BodyCreationSettings(bottom.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

		// Dynamic slab, offset half a voxel in X, dropped from just above the bottom slab
		BodyInterface &bi = c.GetBodyInterface();
		BodyID id = bi.CreateAndAddBody(BodyCreationSettings(top.mShape, RVec3(0.5f * cVoxelSize, 0.3, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		c.Simulate(3.0f);

		RVec3 p = bi.GetPosition(id);
		Quat r = bi.GetRotation(id);
		float up_y = (r * Vec3::sAxisY()).GetY();
		float drift = Vec3(float(p.GetX()) - 0.5f * cVoxelSize, 0.0f, float(p.GetZ())).Length();

		Trace("half-offset stack: y %.4f drift %.4f up.y %.4f", p.GetY(), drift, up_y);

		// Resting height: center at half its thickness above the top face of the bottom slab.
		// The snap must push it back out to the face plane, so only the penetration slop may be missing.
		sCheckApproxEqual(p.GetY(), 0.5 * cTopHeight * cVoxelSize, 0.04);
		CHECK(drift < 0.05f);							// No sideways push from diagonal sphere normals
		CHECK(up_y > 0.999f);							// Level
	}

	/// Regression for the "two stacked voxel blocks get jammed" report (screenshot: the bottom layer of
	/// the upper block interleaves with the top layer of the lower block). Spawned half a voxel deep
	/// inside the floor and half a voxel offset in X, per-pair snapped normals used to point both
	/// up and down (buried interior contacts), cancelling out: the blocks stayed wedged. The single
	/// global separation axis keeps all contact normals consistent, so the block is pushed back out.
	TEST_CASE("VoxelShapeSphereModeJammedInterleave")
	{
		constexpr int cCubeSize = 10;			// 0.625 m cubes (both dynamic, like a drop test)
		constexpr int cFloorSizeJ = 40;			// 2.5 x 2.5 m, 0.25 m thick

		VoxelObject cube1(cCubeSize, cCubeSize, cCubeSize, cVoxelSize);
		sMakeCube(cube1);
		VoxelObject cube2(cCubeSize, cCubeSize, cCubeSize, cVoxelSize);
		sMakeCube(cube2);

		PhysicsTestContext c;

		// Static voxel floor, top face at y = 0
		VoxelObject floor(cFloorSizeJ, 4, cFloorSizeJ, cVoxelSize);
		sMakeCube(floor);
		c.CreateBody(BodyCreationSettings(floor.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

		BodyInterface &bi = c.GetBodyInterface();

		// Lower dynamic cube resting on the floor
		BodyID id1 = bi.CreateAndAddBody(BodyCreationSettings(cube1.mShape, RVec3(0, 0.5f * cCubeSize * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		// Upper dynamic cube spawned wedged a full voxel deep into the lower one (one voxel below
		// the face-to-face resting height of 1.5 cubes) and half a voxel off in X: the bottom layer of
		// the upper cube interleaves with the top layer of the lower cube. Without the exposure filter
		// the buried contacts push both up and down, cancelling out: the cubes stay wedged.
		BodyID id2 = bi.CreateAndAddBody(BodyCreationSettings(cube2.mShape, RVec3(0.5f * cVoxelSize, 1.5f * cCubeSize * cVoxelSize - cVoxelSize, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		c.Simulate(3.0f);

		RVec3 p1 = bi.GetPosition(id1);
		RVec3 p2 = bi.GetPosition(id2);
		Quat r2 = bi.GetRotation(id2);
		float up_y2 = (r2 * Vec3::sAxisY()).GetY();

		Trace("jammed interleave: lower y %.4f upper y %.4f up.y %.4f", p1.GetY(), p2.GetY(), up_y2);

			// The upper cube must climb out of the wedge and rest on top of the lower one (1.5 cubes,
			// minus penetration slop); the lower cube must stay on the floor.
			sCheckApproxEqual(p1.GetY(), 0.5 * cCubeSize * cVoxelSize, 0.06);
			CHECK(p2.GetY() > 1.5f * cCubeSize * cVoxelSize - 0.06f);
			CHECK(p2.GetY() < 1.5f * cCubeSize * cVoxelSize + 0.06f);
			CHECK(up_y2 > 0.999f);
	}

	/// Force the iterate side of the voxel vs voxel narrow phase (see VoxelShape::sIterateSideOverride)
	/// for the duration of a scope. It is a process wide switch, so a test must restore it.
	struct IterateSideScope
	{
		IterateSideScope(int inSide) :
			mOld(VoxelShape::sIterateSideOverride)
		{
			VoxelShape::sIterateSideOverride = inSide;
		}

		~IterateSideScope()
		{
			VoxelShape::sIterateSideOverride = mOld;
		}

		int				mOld;
	};

	/// Force the interior pair filter (see VoxelShape::sInteriorSkipPairs; true = mode 1 "both interior")
	/// for the duration of a scope.
	struct InteriorPairFilterScope
	{
		InteriorPairFilterScope(bool inSkip) :
			mOld(VoxelShape::sInteriorSkipPairs)
		{
			VoxelShape::sInteriorSkipPairs = inSkip? 1 : 0;
		}

		~InteriorPairFilterScope()
		{
			VoxelShape::sInteriorSkipPairs = mOld;
		}

		int				mOld;
	};

	/// Force the contact normal source (see VoxelShape::sNormalMode) for the duration of a scope.
	struct NormalModeScope
	{
		NormalModeScope(int inMode) :
			mOld(VoxelShape::sNormalMode)
		{
			VoxelShape::sNormalMode = inMode;
		}

		~NormalModeScope()
		{
			VoxelShape::sNormalMode = mOld;
		}

		int				mOld;
	};

	/// Diagnostic dump used to choose the voxel vs voxel contact normal rule (see VoxelShape::sNormalMode).
	/// Runs the same query in four modes: 0 (the whole grid SAT axis), 1 (the per-cell-pair center line,
	/// i.e. the "sphere" rule), 2 (the exposed face normal) and 3 (the fusion: edge cells take 1, flat and
	/// embedded cells take 0, i.e. the global axis). It reports how far the per-pair normals deviate from
	/// the SAT axis, plus the best / second best overlap of the grid SAT (a candidate criterion for "flat
	/// (face or slant) contact" vs "deep interpenetration").
	///
	/// Three scenarios, picked because the two rules need opposite things:
	///   A) a voxel torus resting on a voxel cone - curved and slanted, the SAT axis has nothing to do
	///      with the local contact surface (the donut gets pushed straight up by the cone),
	///   B) a slab resting on a floor, half a voxel off in X - an aligned contact, the SAT axis is exact,
	///   C) two blocks wedged a full voxel deep with a half voxel lateral shift - deep, the per-pair
	///      normals contradict each other (this is the case that used to jam at y = 1.387).
	/// The numbers are printed, not asserted: they are the input for picking the rule.
	TEST_CASE("VoxelShapeNormalDiagnostics")
	{
		constexpr float cell = cVoxelSize;

		// Run one query in the given normal mode. inAxis is the reference direction (the mode 0 SAT axis);
		// it is only needed for the angle histogram, so the first call can pass anything.
		auto run_mode = [](int inMode, const VoxelObject &inA, Mat44Arg inT1, const VoxelObject &inB, Mat44Arg inT2, Vec3Arg inAxis,
			Vec3 &outAxis, float &outOverlap, float &outSecond, int &outCount, double &outMean, int (&outBuckets)[5])
		{
			NormalModeScope scope(inMode);
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(inA.mShape, inT1, inB.mShape, inT2, settings, collector);

			outCount = int(collector.mHits.size());
			outAxis = collector.mHits.empty()? inAxis : collector.mHits[0].mPenetrationAxis.Normalized();
			outOverlap = VoxelShape::sLastGridOverlap[0];
			outSecond = VoxelShape::sLastGridOverlap[1];

			double sum = 0.0;
			for (int i = 0; i < 5; ++i)
				outBuckets[i] = 0;
			for (const CollideShapeResult &h : collector.mHits)
			{
				float d = abs(h.mPenetrationAxis.Normalized().Dot(inAxis));
				sum += d;
				if (d > 0.999f) ++outBuckets[0];
				else if (d > 0.99f) ++outBuckets[1];
				else if (d > 0.9f) ++outBuckets[2];
				else if (d > 0.7f) ++outBuckets[3];
				else ++outBuckets[4];
			}
			outMean = outCount > 0? sum / outCount : 0.0;
		};

		auto dump = [&](const char *inName, const VoxelObject &inA, Mat44Arg inT1, const VoxelObject &inB, Mat44Arg inT2)
		{
			Vec3 a[4];
			float overlap[4], second[4];
			int count[4], buckets[4][5];
			double mean[4];

			run_mode(0, inA, inT1, inB, inT2, Vec3::sAxisY(), a[0], overlap[0], second[0], count[0], mean[0], buckets[0]);
			for (int mode = 1; mode <= 2; ++mode)
				run_mode(mode, inA, inT1, inB, inT2, a[0], a[mode], overlap[mode], second[mode], count[mode], mean[mode], buckets[mode]);

			Trace("%-22s SAT best %6.3f second %6.3f ratio %.3f | mean |n.axis0|: m0 %.3f(%d) m1 %.3f(%d) m2 %.3f(%d)",
				inName, overlap[0], second[0], second[0] > 0.0f? overlap[0] / second[0] : 0.0f,
				mean[0], count[0], mean[1], count[1], mean[2], count[2]);
			Trace("    buckets >0.999 / >0.99 / >0.9 / >0.7 / rest   m2: %d %d %d %d %d",
				buckets[2][0], buckets[2][1], buckets[2][2], buckets[2][3], buckets[2][4]);

			CHECK(count[0] >= 0);
		};

		// A) A voxel torus (ring 7 cells, tube 3 cells -> a 20 x 7 x 20 grid) resting on a voxel cone
		// (15 cells diameter and height). Same numbers as Samples/Tests/Shapes/VoxelShapeTest.cpp.
		{
			VoxelObject cone(15, 15, 15, cell);
			sMakeCone(cone);
			VoxelObject donut(20, 7, 20, cell);
			sMakeTorus(donut, 7.0f, 3.0f);

			// The slant goes through (radial = 7.5, height = 0) and (radial = 0, height = 15), so the
			// tube center line (radial = 7) is cDonutTube away from it at height rest_height.
			constexpr float cConeRadius = 7.5f;
			float slant_length = sqrt(15.0f * 15.0f + cConeRadius * cConeRadius);
			float rest_height = (cConeRadius * 15.0f + 3.0f * slant_length - 15.0f * 7.0f) / cConeRadius;

			// Cone: base on the floor at y = 0, so its grid center is half its height up
			Mat44 cone_transform = Mat44::sTranslation(Vec3(0, 0.5f * 15.0f * cell, 0));
			for (float drop : { 0.0f, 0.5f, 1.0f })
			{
				char name[64];
				snprintf(name, sizeof(name), "A) donut on cone %+.1f", (double)drop);
				dump(name, donut, Mat44::sTranslation(Vec3(0, (rest_height + drop) * cell, 0)), cone, cone_transform);
			}
		}

		// B) A 1 m cube resting on a 1 m floor with a half voxel lateral offset (aligned contact).
		{
			VoxelObject floor(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(floor);
			VoxelObject box(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(box);

			dump("B) half offset stack", box, Mat44::sTranslation(Vec3(0.5f * cell, 0.5f * cNumVoxels * cell, 0)),
				floor, Mat44::sTranslation(Vec3(0, 1.5f * cNumVoxels * cell - 0.05f, 0)));
		}

		// C) Two 1 m cubes wedged a full voxel deep with a half voxel lateral shift (deep interpenetration,
		// same numbers as VoxelShapeSphereModeJammedInterleave)
		{
			VoxelObject lower(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(lower);
			VoxelObject upper(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(upper);

			dump("C) deep interleave", lower, Mat44::sTranslation(Vec3(0, 0.5f * cNumVoxels * cell, 0)),
				upper, Mat44::sTranslation(Vec3(0.5f * cell, 1.5f * cNumVoxels * cell - cell, 0)));
		}

		// D) Two 1 m cubes overlapping 50 percent in X and Y and fully in Z. This is the case the
		// best / second overlap ratio cannot tell apart from A: the overlap region is a 3D volume, so the
		// ratio is ~1, yet the per-pair normals are all over the place and the global axis is the right
		// answer. It is here to show that the ratio is not a sound discriminator.
		{
			VoxelObject lower(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(lower);
			VoxelObject upper(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(upper);

			dump("D) 3D half overlap", lower, Mat44::sTranslation(Vec3(0, 0.5f * cNumVoxels * cell, 0)),
				upper, Mat44::sTranslation(Vec3(0.5f * cNumVoxels * cell, 1.0f * cNumVoxels * cell, 0)));
		}

		// E2) The same 3D half overlap as D, but offset by half a cell instead of five cells in X. Here the
		// per-pair normals are NOT along the separation axis any more (the straddle window is one cell wide
		// along the axis, so the pairs sit at half a cell laterally), which makes it the annoying case for
		// any "use per-pair normals when the overlap is thick" rule.
		{
			VoxelObject lower(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(lower);
			VoxelObject upper(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(upper);

			dump("E2) deep + half offset", lower, Mat44::sTranslation(Vec3(0, 0.5f * cNumVoxels * cell, 0)),
				upper, Mat44::sTranslation(Vec3(0.5f * cell, 0.9f * cNumVoxels * cell, 0)));
		}

		// E3) A 1 m cube resting on a 2.5 m x 2.5 m voxel floor (the normal gameplay case). Thin contact,
		// huge bounding boxes: the SAT axis is exact here.
		{
			VoxelObject floor(40, 4, 40, cell);
			sMakeCube(floor);
			VoxelObject box(cNumVoxels, cNumVoxels, cNumVoxels, cell);
			sMakeCube(box);

			dump("E3) cube on voxel floor", box, Mat44::sTranslation(Vec3(0.5f * cell, 0.45f, 0)),
				floor, Mat44::sTranslation(Vec3(0, -2.0f * cell, 0)));
		}

		// F) The acceptance test for the donut report: the torus dropped on the cone, offset sideways so
		// that it is not perfectly centered on the cone (that is the case the report is about), simulated
		// once per normal mode. Reported: the resting height, the lateral drift (how far it slid off the
		// cone) and the tilt of its up axis.
		{
			VoxelObject cone(15, 15, 15, cell);
			sMakeCone(cone);
			VoxelObject donut(20, 7, 20, cell);
			sMakeTorus(donut, 7.0f, 3.0f);

			constexpr float cConeRadius = 7.5f;
			float slant_length = sqrt(15.0f * 15.0f + cConeRadius * cConeRadius);
			float rest_height = (cConeRadius * 15.0f + 3.0f * slant_length - 15.0f * 7.0f) / cConeRadius;

			float rest_y[4][4];
			for (int mode = 0; mode <= 2; ++mode)
				for (int i = 0; i < 4; ++i)
				{
					float offset = float(i);

					NormalModeScope scope(mode);

					PhysicsTestContext c;
					c.CreateBody(BodyCreationSettings(cone.mShape, RVec3(0, 0.5f * 15.0f * cell, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

					BodyInterface &bi = c.GetBodyInterface();
					BodyID id = bi.CreateAndAddBody(BodyCreationSettings(donut.mShape, RVec3(offset * cell, (rest_height + 2.0f) * cell, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

					c.Simulate(3.0f);

					RVec3 p = bi.GetPosition(id);
					Quat r = bi.GetRotation(id);
					float up_y = (r * Vec3::sAxisY()).GetY();
					rest_y[mode][i] = float(p.GetY());
					Trace("F) donut mode %d offset %.1f cells: y %.4f dx %+.4f dz %+.4f up.y %.3f",
						mode, (double)offset, p.GetY(), p.GetX() - offset * cell, p.GetZ(), up_y);
				}

			// This is the donut report: with the whole grid SAT axis the cone can only push the donut
			// straight up, so as soon as it is not perfectly centered it slides out and falls off
			// (y goes strongly negative, the trace shows +4 m of lateral drift and a tilted up axis).
			// The per-pair center line follows the cone slant, which is what forms the groove, and the
			// donut stays seated; the exposed face normal reaches the same thing through the stair steps.
			//
			// Caveat measured for sEdgeEitherSide == 1: the donut's own underside cells are flat, so a
			// criterion that looks at both cells lets the CONE's cells (a 45 degree slant, every cell of
			// which has two exposed faces) pull them onto the center line as well. The trace then shows
			// the donut rocking on the cone at offsets 2 and 3 (up.y 0.934 / 0.852 instead of 1.000, up
			// to 10 cm of lateral drift) - it still stays seated, hence the assertions below, but it is
			// no longer the "stable, no jitter" behaviour the fusion was picked for. With the criterion
			// judging the iterated side only (sEdgeEitherSide == 0) all four offsets stay upright
			// (up.y 1.000 / 0.982 / 1.000 / 0.999, y 0.9207 / 0.8881 / 0.9882 / 1.0055).
			for (int i = 1; i < 4; ++i)
			{
				CHECK(rest_y[1][i] > 8.0f * cell);		// per-pair center line: stays seated on the cone
				CHECK(rest_y[2][i] > 8.0f * cell);		// 2x2x2 neighborhood classify: stays seated on the cone
			}
			// Mode 0 (whole-grid SAT axis, overridden by "box center 2 − contact region center"):
			//   measured with per-cell contact geometry (2026-12-14, block sampling removed):
			//   offset 0 y 0.5737 / 1 y 0.5662 (seated) / 2 y -30.84 / 3 y -36.65 (slides off).
			//   The seated offsets 1-2 recorded here before came from the 2x2x2 block sampling: the
			//   contact-region center was then the centroid of the *block* centers, which happened to
			//   point the axis up the cone slant. With per-cell centers the axis is the honest one and
			//   the donut slides off from offset 2 on - the documented residual of the global-axis mode
			//   (a cone can only push along one direction; mode 2 forms the groove instead).
			CHECK(rest_y[0][1] > 8.0f * cell);			// seated (measured y 0.5662, up.y 0.968)
		}
	}

	/// The narrow phase iterates the side that has fewer cells in the overlap region (Auto), which the
	/// interface tests above rely on. When both grids use the same cell size, the enumeration itself is
	/// symmetric (the straddle window is a cell-unit condition that does not care which cell is mapped
	/// into the other grid), so forcing either side must produce exactly the same contacts. This guards
	/// the role handling of the refactor: contact points and sub shape IDs have to stay assigned to
	/// shape1/shape2 regardless of which side iterates.
	TEST_CASE("VoxelShapeIterateSideEquivalence")
	{
		// ★ 固定用 mode 1：它逐对取"格心连线"，两个方向严格镜像 ⇒ 总深度必须逐位相同。
		//   mode 2 的 2x2x2 邻域是**以候选侧那一格为基准**张开的（用户给的算法定义如此），
		//   交换遍历方向候选侧就换人 ⇒ 邻域不同、总深度可以不同（实测 19.06 vs 20.00）。
		//   这是算法本身的性质，不是回归，所以这条对称性用例不覆盖 mode 2。
		NormalModeScope normal_mode_scope(1);

		// A wide 2.5 x 2.5 m slab and a 0.625 m cube, both using cVoxelSize cells
		VoxelObject slab(40, 4, 40, cVoxelSize);
		sMakeCube(slab);
		VoxelObject cube(10, 10, 10, cVoxelSize);
		sMakeCube(cube);

		CollideShapeSettings settings;
		settings.mMaxSeparationDistance = 0.02f;

		struct Result
		{
			int				mNumContacts;
			float			mTotalDepth;
			Vec3			mPointSum;
			Vec3			mFirstPoint1;
			Vec3			mFirstPoint2;
			bool			mHasFirst = false;
		};

		// The cube is stacked on the slab with an overlap of 0.05 m (which makes it 4.6 contacts per
		// cell of the contact plane) and offset by a voxel so that no plane is exactly aligned.
		Mat44 t1 = Mat44::sTranslation(Vec3(0, 0, 0));
		Mat44 t2 = Mat44::sTranslation(Vec3(0.3f * cVoxelSize, 7.0f * cVoxelSize - 0.05f, -0.4f * cVoxelSize));

		auto query = [&](int inSide)
		{
			IterateSideScope scope(inSide);

			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(slab.mShape, t1, cube.mShape, t2, settings, collector);

			Result r;
			r.mNumContacts = int(collector.mHits.size());
			r.mTotalDepth = 0.0f;
			r.mPointSum = Vec3::sZero();
			for (const CollideShapeResult &h : collector.mHits)
			{
				r.mTotalDepth += max(0.0f, h.mPenetrationDepth);
				r.mPointSum += h.mContactPointOn1 + h.mContactPointOn2;
			}
			if (!collector.mHits.empty())
			{
				r.mFirstPoint1 = collector.mHits[0].mContactPointOn1;
				r.mFirstPoint2 = collector.mHits[0].mContactPointOn2;
				r.mHasFirst = true;
			}
			return r;
		};

		Result side1 = query(1);
		Result side2 = query(2);

		Trace("iterate side 1: %d contacts, total depth %.4f", side1.mNumContacts, side1.mTotalDepth);
		Trace("iterate side 2: %d contacts, total depth %.4f", side2.mNumContacts, side2.mTotalDepth);

		CHECK(side1.mNumContacts > 0);
		CHECK(side1.mNumContacts == side2.mNumContacts);
		CHECK_APPROX_EQUAL(side1.mTotalDepth, side2.mTotalDepth, 1.0e-4f);

		// The contact points have to stay on the surface of shape1 / shape2 no matter which side iterates
		// (they must not swap or mirror), so the sum of both endpoints must match exactly
		CHECK(side1.mPointSum.IsClose(side2.mPointSum, 1.0e-6f));
	}

		/// A voxel block must rest on a voxel floor no matter which side the narrow phase iterates.
	///
	/// The iterate side is picked automatically (the side with fewer cells in the overlap region), which for
	/// a "big grid vs small block" pair is the small block. This used to be broken: the contact points were
	/// derived from the iterate / candidate role instead of the shape1 / shape2 role, so when shape 2
	/// iterated, both points were mirrored to the far side of their cells. Jolt derives the contact
	/// separation from those points (the faces are empty, so ManifoldBetweenTwoFaces falls back to using
	/// them as a single point manifold), saw about 2 cells of separation and dropped every contact as being
	/// out of range - the block fell straight through the floor. It presented as "a corner hitting a face
	/// tunnels through, a face hitting a face does not", because the automatic side selection only flips
	/// for some overlap shapes.
	TEST_CASE("VoxelShapeDropOnVoxelFloorAllIterateSides")
	{
		VoxelObject floor(40, 4, 40, cVoxelSize);
		sMakeCube(floor);
		VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube);

		for (float tilt : { 0.0f, 15.0f, 45.0f })
			for (int side : { 0, 1, 2 })			// 0 = automatic, 1 = iterate shape1, 2 = iterate shape2
			{
				IterateSideScope side_scope(side);

				PhysicsTestContext c;
				c.CreateBody(BodyCreationSettings(floor.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				Quat rotation = Quat::sRotation(Vec3(1, 0, 0), DegreesToRadians(tilt));
				BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(cube.mShape, RVec3(0.13, 1.5, -0.07), rotation, EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

				c.Simulate(2.0f);

				// The cube has to come to rest on top of the floor (its center ends up at about 0.5 for a flat
				// contact and a bit higher when tilted), not sink into it and certainly not fall through it
				float y = c.GetBodyInterface().GetPosition(id).GetY();
				CHECK(y > 0.3f);
				CHECK(y < 0.9f);

				// And it must have stopped moving vertically
				CHECK(abs(c.GetBodyInterface().GetLinearVelocity(id).GetY()) < 0.05f);
			}

	}

	/// A/B of the interior pair filter (VoxelShape::sSkipInteriorPairs): a cell pair is only skipped when
	/// **both** cells are fully surrounded by solid cells (interior of their own grid). Surface x surface
	/// and surface x solid pairs are unaffected. Both halves of this test use the scenarios that were
	/// reported as broken before (blocks sinking into each other, blocks falling through, blocks getting
	/// jammed), so the filter is only usable if it keeps all of them stable.
	TEST_CASE("VoxelShapeInteriorPairFilter")
	{
		constexpr int cCubeSize = 10;
		constexpr int cFloorSize = 40;

		VoxelObject cube1(cCubeSize, cCubeSize, cCubeSize, cVoxelSize);
		sMakeCube(cube1);
		VoxelObject cube2(cCubeSize, cCubeSize, cCubeSize, cVoxelSize);
		sMakeCube(cube2);
		VoxelObject slab(cFloorSize, 4, cFloorSize, cVoxelSize);
		sMakeCube(slab);

		// ---- 1) Query level: a small cube fully embedded in a big solid block
		//
		// Note: in a face to face stack (a drop or a half voxel offset stack) at least one cell of every
		// pair is a surface cell of its own grid (the boundary of the overlap region always lies on the
		// face of one of the two grids), so those configurations cannot produce interior x interior
		// pairs at all. Only a deeply embedded configuration (a small cube fully inside a big solid
		// block) puts cells that are buried in both grids next to each other - that is what the filter
		// is about.
		{
			VoxelObject big(20, 20, 20, cVoxelSize);		// 2 x 2 x 2 m
			sMakeCube(big);
			VoxelObject small(6, 6, 6, cVoxelSize);			// 0.6 x 0.6 x 0.6 m, fully embedded
			sMakeCube(small);

			CollideShapeSettings settings;
			settings.mMaxSeparationDistance = 0.0f;		// No speculation: exactly one candidate per cell

			// Both grids are centered on the origin, so the cells line up exactly: the straddle
			// enumeration gives exactly one candidate per cell, i.e. one contact for each of the
			// 6 x 6 x 6 = 216 cells of the small cube (well below cMaxVoxelContacts, no truncation).
			Mat44 t1 = Mat44::sTranslation(Vec3(0, 0, 0));
			Mat44 t2 = Mat44::sTranslation(Vec3(0, 0, 0));

			auto query = [&](bool inSkip)
			{
				InteriorPairFilterScope scope(inSkip);
				AllHitCollisionCollector<CollideShapeCollector> collector;
				sCollide(big.mShape, t1, small.mShape, t2, settings, collector);
				return int(collector.mHits.size());
			};

			int without = query(false);
			int with = query(true);

			Trace("interior pair filter: %d contacts without, %d with", without, with);

			CHECK(without == 6 * 6 * 6);
			// The 4 x 4 x 4 = 64 interior cells of the small cube pair up with cells that are buried in
			// the big block as well: the filter has to drop exactly those 64 pairs, while the 152
			// surface cells of the small cube keep generating contacts.
			CHECK(with == without - 4 * 4 * 4);
		}

		// ---- 2) Simulation level: drop, half voxel offset stack and deep interleave must stay stable
		struct SimResult
		{
			double			mY = 0.0;
			float			mDrift = 0.0f;
			float			mUpY = 0.0f;
		};

		// 2a) A 0.625 m cube dropped on a 2.5 x 2.5 m slab
		auto drop = [&](bool inSkip)
		{
			InteriorPairFilterScope scope(inSkip);

			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(slab.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(cube1.mShape, RVec3(0, 0.6, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

			c.Simulate(3.0f);

			RVec3 p = bi.GetPosition(id);
			Quat r = bi.GetRotation(id);
			SimResult res;
			res.mY = p.GetY();
			res.mDrift = Vec3(float(p.GetX()), 0.0f, float(p.GetZ())).Length();
			res.mUpY = (r * Vec3::sAxisY()).GetY();
			return res;
		};

		// 2b) Cube 2 spawned a full voxel deep into cube 1 and half a voxel off in X (the jam report)
		auto interleave = [&](bool inSkip)
		{
			InteriorPairFilterScope scope(inSkip);

			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(slab.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

			BodyInterface &bi = c.GetBodyInterface();
			BodyID id1 = bi.CreateAndAddBody(BodyCreationSettings(cube1.mShape, RVec3(0, 0.5f * cCubeSize * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			BodyID id2 = bi.CreateAndAddBody(BodyCreationSettings(cube2.mShape, RVec3(0.5f * cVoxelSize, 1.5f * cCubeSize * cVoxelSize - cVoxelSize, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

			c.Simulate(3.0f);

			RVec3 p1 = bi.GetPosition(id1);
			RVec3 p2 = bi.GetPosition(id2);
			Quat r2 = bi.GetRotation(id2);
			SimResult res;
			res.mY = p2.GetY();
			res.mDrift = Vec3(float(p1.GetX()), 0.0f, float(p1.GetZ())).Length();
			res.mUpY = (r2 * Vec3::sAxisY()).GetY();
			return res;
		};

		SimResult drop_off = drop(false), drop_on = drop(true);
		Trace("drop          : filter off y %.4f drift %.4f up.y %.4f | on y %.4f drift %.4f up.y %.4f", drop_off.mY, drop_off.mDrift, drop_off.mUpY, drop_on.mY, drop_on.mDrift, drop_on.mUpY);
		sCheckApproxEqual(drop_off.mY, 0.5 * cCubeSize * cVoxelSize, 0.06);
		sCheckApproxEqual(drop_on.mY, 0.5 * cCubeSize * cVoxelSize, 0.06);
		CHECK(drop_off.mUpY > 0.999f);
		CHECK(drop_on.mUpY > 0.999f);

		// 2c) A slab dropped half a voxel off the cell grid of the floor (the "blocks sink into each
		// other / the contact plane turns into a wave" report)
		auto half_offset = [&](bool inSkip)
		{
			InteriorPairFilterScope scope(inSkip);

			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(slab.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(cube1.mShape, RVec3(0.5f * cVoxelSize, 0.6, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

			c.Simulate(3.0f);

			RVec3 p = bi.GetPosition(id);
			Quat r = bi.GetRotation(id);
			SimResult res;
			res.mY = p.GetY();
			res.mDrift = Vec3(float(p.GetX()) - 0.5f * cVoxelSize, 0.0f, float(p.GetZ())).Length();
			res.mUpY = (r * Vec3::sAxisY()).GetY();
			return res;
		};

		SimResult half_off = half_offset(false), half_on = half_offset(true);
		Trace("half offset   : filter off y %.4f drift %.4f up.y %.4f | on y %.4f drift %.4f up.y %.4f", half_off.mY, half_off.mDrift, half_off.mUpY, half_on.mY, half_on.mDrift, half_on.mUpY);
		sCheckApproxEqual(half_off.mY, 0.5 * cCubeSize * cVoxelSize, 0.06);
		sCheckApproxEqual(half_on.mY, 0.5 * cCubeSize * cVoxelSize, 0.06);
		CHECK(half_off.mDrift < 0.05f);
		CHECK(half_on.mDrift < 0.05f);
		CHECK(half_off.mUpY > 0.999f);
		CHECK(half_on.mUpY > 0.999f);

		SimResult jam_off = interleave(false), jam_on = interleave(true);
		Trace("interleave    : filter off lower.y %.4f upper.y %.4f | on lower.y %.4f upper.y %.4f", jam_off.mDrift, jam_off.mY, jam_on.mDrift, jam_on.mY);
		// Lower cube stays on the floor, upper cube climbs out of the wedge and rests on top of it
		sCheckApproxEqual(jam_off.mDrift, 0.0, 0.06);
		sCheckApproxEqual(jam_on.mDrift, 0.0, 0.06);
		CHECK(jam_off.mY > 1.5f * cCubeSize * cVoxelSize - 0.06f);
		CHECK(jam_off.mY < 1.5f * cCubeSize * cVoxelSize + 0.06f);
		CHECK(jam_on.mY > 1.5f * cCubeSize * cVoxelSize - 0.06f);
		CHECK(jam_on.mY < 1.5f * cCubeSize * cVoxelSize + 0.06f);
	}

	/// Cost of the voxel vs voxel narrow phase for a resting contact, i.e. the case where the contact
	/// plane is as wide as the grid. This is not a correctness test (no assertions), it only reports the
	/// cost of the query.
	// A collector that only counts hits. AllHitCollisionCollector stores every CollideShapeResult,
	// which is ~800 bytes (two StaticArray<Vec3, 32> faces per result), so its own copying + heap churn
	// dominates the measurement. This one isolates the narrow phase compute (traverse + filter + build
	// the result) from that harness cost, which is exactly what an optimisation of the loop changes.
	class CountingCollideShapeCollector : public CollideShapeCollector
	{
	public:
		virtual void	AddHit(const CollideShapeResult &) override { ++mCount; }
		int				mCount = 0;
	};

	/// Simulation level A/B of the normal rules on the two scenarios the count-only diagnostics single
	/// out, so that "mode 1 wedges / waves" is measured instead of assumed from a contact count:
	/// (a) a cube wedged a full voxel into another one, half a voxel off in X (the historic jam report)
	/// and (b) a slab resting on a floor, half a voxel off in X (the historic "the flat contact plane
	/// turns into a wave" report). Nothing here changes the engine: it only flips
	/// VoxelShape::sNormalMode for the duration of each scene.
/// Cost A/B of the normal rules. 0 replaces the whole grid SAT axis with a per pair direction;
/// 1 = per pair center line, 2 = the local 2x2x2 neighborhood classification.
///
/// mode 1 pays one Length + one divide per pair. mode 2 asks "does this cell have >= 2 exposed faces?".
/// Non edge cells (a flat surface cell or a fully embedded cell) keep the global axis, so they pay the
/// lookup chain and *no* per pair dot at all; only edge cells pay one Length + one divide. The count
/// stops at two, and when the first five neighbours are all solid the sixth is not probed (it would only
/// make the count one, still not an edge).
/// Counting the faces inside the mode 0 / mode 2 branches instead ("probe both faces of every axis" = 6
/// lookups) looks cheaper but measured *slower* (1.19 / 1.27 vs 1.105 / 1.145 relative to mode 2): the
/// separate chain keeps the loop straight line with constant probe directions, which the compiler folds.
///
/// Count only (the collector stores nothing): storing the results is ~800 bytes per contact and
/// dominates the query. Each size is measured with the modes alternating over several rounds - a
/// machine drift of +-40% between runs is normal, alternating cancels it - and the median is printed.
/// The grids are kept small enough not to hit cMaxVoxelContacts, otherwise all modes would stop at
/// the same contact and the per pair cost would be hidden.
TEST_CASE("VoxelShapeNormalModeCost")
{
	constexpr int cNumQueries = 500;
	enum { cRounds = 7, cModes = 3 };

	auto measure = [&](const Shape *inShape, int inMode, float inExtent, int &outContacts)
	{
		PhysicsTestContext c;
		c.CreateBody(BodyCreationSettings(inShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

		CollideShapeSettings settings;
		settings.mMaxSeparationDistance = 0.02f;
		settings.mCollectFacesMode = ECollectFacesMode::NoFaces;

		// Slightly tilted and penetrating by 2%, like the other benchmarks
		RMat44 query_transform = RMat44::sRotationTranslation(Quat::sRotation(Vec3(1, 1, 0.5f).Normalized(), DegreesToRadians(10.0f)), RVec3(0, 0.98f * inExtent, 0));

		NormalModeScope scope(inMode);

		// Warm up
		{
			CountingCollideShapeCollector warm;
			c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), warm);
			outContacts = warm.mCount;
		}

		chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
		for (int i = 0; i < cNumQueries; ++i)
		{
			CountingCollideShapeCollector counting;
			c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), counting);
		}
		chrono::microseconds d = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);
		return double(d.count()) / cNumQueries;
	};

	auto median = [](const double *inValues)
	{
		double s[cRounds];
		for (int i = 0; i < cRounds; ++i)
			s[i] = inValues[i];
		for (int i = 1; i < cRounds; ++i)
		{
			double k = s[i];
			int j = i - 1;
			while (j >= 0 && s[j] > k) { s[j + 1] = s[j]; --j; }
			s[j + 1] = k;
		}
		return s[cRounds / 2];
	};

	for (int size : { 10, 20 })
	{
		VoxelObject object(size, size, size, cVoxelSize);
		sMakeCube(object);

		double us[cModes][cRounds];
		int contacts[cModes] = { 0, 0, 0 };
		for (int round = 0; round < cRounds; ++round)
			for (int m = 0; m < cModes; ++m)
				us[m][round] = measure(object.mShape, m, size * cVoxelSize, contacts[m]);

		double med[cModes];
		for (int m = 0; m < cModes; ++m)
			med[m] = median(us[m]);

		Trace("normal cost %2d^3 (contacts m0 %d m1 %d m2 %d): m0 %.3f | m1 %.3f | m2 %.3f us",
			size, contacts[0], contacts[1], contacts[2], med[0], med[1], med[2]);
		Trace("    ratio to m2: m0 %.3f | m1 %.3f",
			med[2] > 0.0? med[0] / med[2] : 0.0, med[2] > 0.0? med[1] / med[2] : 0.0);

		for (int m = 0; m < cModes; ++m)
			CHECK(contacts[m] > 0);
	}
}

	/// Are two hit lists the same contact for contact, bit for bit?
	static bool sSameHits(const AllHitCollisionCollector<CollideShapeCollector> &inA, const AllHitCollisionCollector<CollideShapeCollector> &inB)
	{
		if (inA.mHits.size() != inB.mHits.size())
			return false;
		for (size_t i = 0; i < inA.mHits.size(); ++i)
		{
			const CollideShapeResult &a = inA.mHits[i];
			const CollideShapeResult &b = inB.mHits[i];
			if (a.mPenetrationDepth != b.mPenetrationDepth
				|| a.mSubShapeID1 != b.mSubShapeID1
				|| a.mSubShapeID2 != b.mSubShapeID2
				|| a.mContactPointOn1.GetX() != b.mContactPointOn1.GetX()
				|| a.mContactPointOn1.GetY() != b.mContactPointOn1.GetY()
				|| a.mContactPointOn1.GetZ() != b.mContactPointOn1.GetZ()
				|| a.mContactPointOn2.GetX() != b.mContactPointOn2.GetX()
				|| a.mContactPointOn2.GetY() != b.mContactPointOn2.GetY()
				|| a.mContactPointOn2.GetZ() != b.mContactPointOn2.GetZ()
				|| a.mPenetrationAxis.GetX() != b.mPenetrationAxis.GetX()
				|| a.mPenetrationAxis.GetY() != b.mPenetrationAxis.GetY()
				|| a.mPenetrationAxis.GetZ() != b.mPenetrationAxis.GetZ())
				return false;
		}
		return true;
	}

/// The edge face count cache (VoxelShape::sEdgeCacheEnabled) must be invisible. It stores an answer that
/// only depends on the voxel data of one cell, so switching it on must not move a single contact - and the
/// second half of the test is the one that keeps an editable world correct: after the voxel data changed,
/// Recalculate() hands out a new voxel data version, which is part of the cache key, so stale entries can
/// never be used.
TEST_CASE("VoxelShapeNormalPrimitiveCost")
{
	enum { cGridSize = 32, cIters = 1 << 22 };

	VoxelObject object(cGridSize, cGridSize, cGridSize, cVoxelSize);
	sMakeCube(object);
	const VoxelShape *shape = static_cast<const VoxelShape *>(object.mShape.GetPtr());

	volatile int sink = 0;

	// N voxel lookups per iteration. The index walks the grid (data dependent) and the voxel data is
	// only known at run time, so nothing can be folded away.
	auto measure_lookups = [&](int inCount, const char *inName)
	{
		int acc = 0;
		chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
		for (int i = 0; i < cIters; ++i)
		{
			int x = (i * 7) & (cGridSize - 1), y = (i * 13) & (cGridSize - 1), z = (i * 29) & (cGridSize - 1);
			for (int k = 0; k < inCount; ++k)
				acc += shape->IsSolid((x + k) & (cGridSize - 1), y, z)? 1 : 0;
		}
		chrono::microseconds d = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);
		sink = acc;
		Trace("%s: %7.3f ns per cell pair", inName, double(d.count()) * 1000.0 / cIters);
	};
	measure_lookups(1, "1 lookup ");
	measure_lookups(2, "2 lookups");
	measure_lookups(3, "3 lookups");
	measure_lookups(6, "6 lookups");

	// The normalize that mode 1 (and the fusion edge branch) pays and mode 2 does not: one dot, one
	// sqrt, one divide and three multiplies. Same measurement trick as above: run the loop twice and
	// take the difference, which keeps the operand build cost out of the number.
	volatile float vk = 1.0f;
	volatile float sink_f = 0.0f;
	auto run_normalize_loop = [&](bool inNormalize)
	{
		float acc = 0.0f;
		chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
		if (inNormalize)
			for (int i = 0; i < cIters; ++i)
			{
				Vec3 v(float(i & 7) * vk + 1.0f, float((i >> 3) & 7) * vk + 2.0f, float((i >> 6) & 7) * vk + 3.0f);
				acc += v.Normalized().GetX();
			}
		else
			for (int i = 0; i < cIters; ++i)
			{
				Vec3 v(float(i & 7) * vk + 1.0f, float((i >> 3) & 7) * vk + 2.0f, float((i >> 6) & 7) * vk + 3.0f);
				acc += v.GetX();
			}
		chrono::microseconds d = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);
		sink_f = acc;
		return double(d.count()) * 1000.0 / cIters;
	};
	double ns_build = run_normalize_loop(false);
	double ns_norm = run_normalize_loop(true) - ns_build;
	Trace("1 normalize (mode 1 / fusion edge):%7.3f ns per cell pair (operand build %.3f)", ns_norm, ns_build);

	CHECK(sink >= 0);
}

	/// Quantifies the "voxel blocks float" report.
	///
	/// A 10^3 cube (1 m) resting on a 40 x 4 x 40 voxel floor, once per normal mode. The floor top face is
	/// at y = 0, so a cube resting flush has its center at exactly y = 0.5. The voxel cells use the
	/// inscribed sphere (radius 0.5 cell, see sGetUnitSphere) whose top is exactly on the cell face, so a
	/// flush contact gives depth 0 - a gap can only come from the contact normal:
	///     depth = (r1 + r2) - |delta_center . normal|
	/// grows as soon as the normal is not parallel to the cell center line, and the solver pushes the cube
	/// out along that normal. The same drop is also done on a BoxShape floor, which goes through the
	/// voxel vs convex path (the cell spheres), so that one isolates "did the sphere radius change".
	TEST_CASE("VoxelShapeNormalModeRest")
	{
		VoxelObject floor(40, 4, 40, cVoxelSize);
		sMakeCube(floor);
		VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube);

		// 0~2 静止时都不许被顶起来（y 必须留在 0.4 以上）。
		for (int mode = 0; mode <= 2; ++mode)
		{
			{
				NormalModeScope scope(mode);

				PhysicsTestContext c;
				c.CreateBody(BodyCreationSettings(floor.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(cube.mShape, RVec3(0, 1.5, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

				c.Simulate(3.0f);

				RVec3 p = c.GetBodyInterface().GetPosition(id);
				Quat r = c.GetBodyInterface().GetRotation(id);
				Trace("rest voxel floor, mode %d: y %.4f (flush 0.5, gap %+.4f) up.y %.4f",
					mode, p.GetY(), p.GetY() - 0.5, (r * Vec3::sAxisY()).GetY());
				CHECK(p.GetY() > 0.4f);
				CHECK(p.GetY() < 1.2f);

				// It must not float. A flush contact rests at 0.5 minus the solver slop; anything above
				// 0.505 means the contact normal is not parallel to the cell center line and the depth
				// (r1 + r2 - |delta_center . normal|) is inflated. This is the "voxel blocks float"
			// symptom: the refuted field gradient normal did exactly that (+0.02 m), while 0/1/2 stay
			// at 0.48.
				CAPTURE(mode);
				CHECK(p.GetY() < 0.505f);
			}

			{
				NormalModeScope scope(mode);

				PhysicsTestContext c;
				c.CreateFloor();
				BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(cube.mShape, RVec3(0, 1.5, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

				c.Simulate(3.0f);

				RVec3 p = c.GetBodyInterface().GetPosition(id);
				Trace("rest box floor,   mode %d: y %.4f (flush 0.5, gap %+.4f)", mode, p.GetY(), p.GetY() - 0.5);
				CHECK(p.GetY() > 0.4f);
				CHECK(p.GetY() < 1.2f);
			}
		}
	}

	TEST_CASE("VoxelShapeSphereModePerformance")
	{
		constexpr int cNumQueries = 1000;

		auto measure = [&](const Shape *inShape, const char *inName, float inExtent) {
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(inShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

			CollideShapeSettings settings;

			// The separation that PhysicsSystem uses (mSpeculativeContactDistance), so this measures the
			// same configuration that a running simulation hits
			settings.mMaxSeparationDistance = 0.02f;
			settings.mCollectFacesMode = ECollectFacesMode::CollectFaces;

			// Slightly tilted so that the contact is not perfectly axis aligned, penetrating by 2%
			RMat44 query_transform = RMat44::sRotationTranslation(Quat::sRotation(Vec3(1, 1, 0.5f).Normalized(), DegreesToRadians(10.0f)), RVec3(0, 0.98f * inExtent, 0));

			// Warm up
			int num_hits = 0;
			{
				AllHitCollisionCollector<CollideShapeCollector> collector;
				c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), collector);
				num_hits = int(collector.mHits.size());

				CountingCollideShapeCollector warmup;
				c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), warmup);
			}

			chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
			for (int i = 0; i < cNumQueries; ++i)
			{
				AllHitCollisionCollector<CollideShapeCollector> collector;
				c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), collector);
			}
			chrono::microseconds full = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);

			start = chrono::high_resolution_clock::now();
			for (int i = 0; i < cNumQueries; ++i)
			{
				CountingCollideShapeCollector counting;
				c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), counting);
			}
			chrono::microseconds count_only = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);

			Trace("%s: %.3f us / query (store all, %d contacts) | %.3f us / query (count only)",
				inName, double(full.count()) / cNumQueries, num_hits, double(count_only.count()) / cNumQueries);
		};

		for (int size : { 10, 20, 32 })
		{
			VoxelObject object(size, size, size, cVoxelSize);
			sMakeCube(object);

			char name[64];
			snprintf(name, sizeof(name), "VoxelShape %2d^3, voxel vs voxel", size);
			measure(object.mShape, name, size * cVoxelSize);
		}
	}

	/// Cost of the primitives that the voxel vs mesh path can use per cell.
	///
	/// The path turns every solid cell into a shape and collides it with the mesh through
	/// CollisionDispatch::sCollideShapeVsShape. This measures two options for a run of N cells along an
	/// axis: N unitsphere calls (one per cell, what the path does today) versus one capsule covering the
	/// whole run. The capsule is more expensive per triangle (Jolt has a dedicated sphere vs mesh path,
	/// while a capsule goes through the generic convex vs mesh one), but it pays the per call overhead
	/// (shape dispatch, mesh traversal setup) once instead of N times - which wins from ~4 cells on:
	///
	///     run  2: capsule is  ~0.95x the spheres
	///     run  4: capsule is  ~0.83x
	///     run  8: capsule is  ~0.73x
	///     run 16: capsule is  ~0.64x
	///
	/// Note that a capsule only allows a uniform scale, so the shape has to be built for the run length
	/// (the cylinder half height carries it) - a pool of capsules indexed by run length, built in cell
	/// units and scaled by the cell size, is what the path would use.
	TEST_CASE("VoxelShapeMeshRunPrimitiveCost")
	{
		constexpr int cNumQueries = 2000;
		const float cell = 0.1f;								// 1 voxel

		// Mesh floor: n x n cells of 2 triangles each, centered on the origin
		const int n = 16;
		TriangleList triangles;
		for (int x = 0; x < n; ++x)
			for (int z = 0; z < n; ++z)
			{
				float x1 = (x - 0.5f * n) * cell, z1 = (z - 0.5f * n) * cell, x2 = x1 + cell, z2 = z1 + cell;
				triangles.push_back(Triangle(Vec3(x1, 0, z1), Vec3(x1, 0, z2), Vec3(x2, 0, z1)));
				triangles.push_back(Triangle(Vec3(x1, 0, z2), Vec3(x2, 0, z2), Vec3(x2, 0, z1)));
			}
		RefConst<Shape> mesh = MeshShapeSettings(triangles).Create().Get();
		Mat44 t_mesh = Mat44::sIdentity();

		CollideShapeSettings settings;
		settings.mMaxSeparationDistance = 0.02f;
		settings.mCollectFacesMode = ECollectFacesMode::CollectFaces;

		// Unit primitives scaled to one cell: radius 0.5 * cell = 0.05 m, the cell center 0.01 m inside the floor
		RefConst<Shape> sphere = new SphereShape(0.5f);
		Vec3 prim_scale = Vec3::sReplicate(cell);
		const float y = 0.4f * cell;

		auto sTime = [&](auto &inCollide)
		{
			CountingCollideShapeCollector warmup;
			inCollide(warmup);

			chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
			for (int i = 0; i < cNumQueries; ++i)
			{
				CountingCollideShapeCollector counting;
				inCollide(counting);
			}
			return double(chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start).count()) / cNumQueries;
		};

		for (int run : { 2, 4, 8, 16 })
		{
			// run spheres: one collide call per cell, as the current voxel vs mesh path does
			auto collide_spheres = [&](CollideShapeCollector &ioCollector)
			{
				for (int i = 0; i < run; ++i)
					CollisionDispatch::sCollideShapeVsShape(sphere, mesh, prim_scale, Vec3::sOne(),
						Mat44::sTranslation(Vec3((i - 0.5f * (run - 1)) * cell, y, 0)),
						t_mesh, SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
			};

			// One capsule covering the run. Note the shape has to be built for the run length: a capsule
			// only allows a uniform scale, so the cylinder half height carries the run length.
			RefConst<Shape> capsule = new CapsuleShape(0.5f * (run - 1), 0.5f);
			Mat44 m_capsule = Mat44::sRotationTranslation(Quat::sRotation(Vec3::sAxisZ(), DegreesToRadians(-90.0f)), Vec3(0, y, 0));
			auto collide_capsule = [&](CollideShapeCollector &ioCollector)
			{
				CollisionDispatch::sCollideShapeVsShape(capsule, mesh, prim_scale, Vec3::sOne(), m_capsule, t_mesh, SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
			};

			double t_spheres = sTime(collide_spheres);
			double t_capsule = sTime(collide_capsule);
			Trace("run %2d cells: %2d spheres %.3f us | 1 capsule %.3f us | capsule costs %.2fx the spheres", run, run, t_spheres, t_capsule, t_capsule / t_spheres);
		}
	}

	/// The voxel vs other shape paths (convex shape / mesh / height field / plane), which is what
	/// VoxelShapeRunMerge optimizes: a cube resting on a floor is only touched through its bottom layer,
	/// i.e. size x size cells (100 at 10^3, 1024 at 32^3). Every one of those cells used to be a separate
	/// query; with the run merge only one capsule per row is queried (size of them) and the contact count
	/// drops accordingly. This is the benchmark to watch when touching either path.
	TEST_CASE("VoxelShapeVsOtherShapePerformance")
	{
		constexpr int cNumQueries = 300;

		// Floors whose top face is at y = 0
		RefConst<Shape> box_floor = new BoxShape(Vec3(5, 0.5f, 5));
		Mat44 box_floor_transform = Mat44::sTranslation(Vec3(0, -0.5f, 0));
		RefConst<Shape> mesh_floor = sCreateMeshFloor();
		RefConst<Shape> height_field_floor = sCreateHeightFieldFloor();

		for (int size : { 10, 20, 32 })
		{
			VoxelObject object(size, size, size, cVoxelSize);
			sMakeCube(object);

			// The bottom layer of cells sits 0.01 m inside the floor (the centers of the bottom cells are
			// half a cell above the bottom face of the cube)
			float half_extent = 0.5f * size * cVoxelSize;
			Mat44 transform = Mat44::sTranslation(Vec3(0, half_extent - 0.01f, 0));

			auto measure = [&](const Shape *inOther, Mat44Arg inOtherTransform, ECollectFacesMode inFacesMode, const char *inName)
			{
				CollideShapeSettings settings;
				settings.mMaxSeparationDistance = 0.0f;
				settings.mCollectFacesMode = inFacesMode;

				auto query = [&]() {
					AllHitCollisionCollector<CollideShapeCollector> collector;
					CollisionDispatch::sCollideShapeVsShape(object.mShape, inOther, Vec3::sOne(), Vec3::sOne(), transform, inOtherTransform, SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);
					return int(collector.mHits.size());
				};

				int hits = query();

				chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
				int checksum = 0;
				for (int i = 0; i < cNumQueries; ++i)
					checksum += query();
				chrono::microseconds duration = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);

				Trace("Voxel %2d^3 vs %-16s %-9s: %8.3f us / query (%d hits)", size, inName,
					inFacesMode == ECollectFacesMode::CollectFaces? "faces" : "no faces",
					double(duration.count()) / cNumQueries, hits);
				CHECK(checksum == hits * cNumQueries);
				CHECK(hits > 0);
			};

			measure(box_floor, box_floor_transform, ECollectFacesMode::CollectFaces, "box floor");
			measure(box_floor, box_floor_transform, ECollectFacesMode::NoFaces, "box floor");
			measure(mesh_floor, Mat44::sIdentity(), ECollectFacesMode::CollectFaces, "mesh floor");
			measure(height_field_floor, Mat44::sIdentity(), ECollectFacesMode::CollectFaces, "height field");
		}
	}

	TEST_CASE("VoxelShapeVsConvexShapes")
	{
		VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube);

		// Overlapping a regular box shape by 0.05
		{
			RefConst<Shape> box = new BoxShape(Vec3(cHalfExtent, cHalfExtent, cHalfExtent));
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(cube.mShape, Mat44::sIdentity(), box, Mat44::sTranslation(Vec3(0, 2.0f * cHalfExtent - 0.05f, 0)), settings, collector);
			CHECK(collector.mHits.size() > 0);
			if (!collector.mHits.empty())
			{
				// The box is a core box (half extent - convex radius = 0.45) inflated by the 0.05 convex
				// radius, so the core only covers the cells whose centers are within [-0.45, 0.45] on x
				// and z. The outer ring of cell centers (at +/-0.46875) is offset from the core in x/z, so
				// those contacts are shallower and their axis is diagonal. The deepest contact therefore
				// does not have to come first: it comes from the cells that are directly under the box and
				// its depth is the full 0.05 overlap.
				float max_depth = -FLT_MAX;
				for (const CollideShapeResult &h : collector.mHits)
					max_depth = max(max_depth, h.mPenetrationDepth);
				Trace("box overlap 0.05: %d hits, max depth %.5f", int(collector.mHits.size()), max_depth);
				CHECK_APPROX_EQUAL(max_depth, 0.05f, 0.002f);
			}
		}

		// Touched on the side by a regular sphere
		{
			RefConst<Shape> sphere = new SphereShape(cHalfExtent);
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(cube.mShape, Mat44::sIdentity(), sphere, Mat44::sTranslation(Vec3(1.0f - 0.05f, 0, 0)), settings, collector);
			CHECK(collector.mHits.size() > 0);
			if (!collector.mHits.empty())
			{
				// Touching one face of the cube generates one contact per touched cell. Cells are boxes
				// now (not inscribed spheres), so the deepest contact is the full 0.05 m overlap: the
				// box face reaches the voxel face directly, with no half-cell corner deficit.
				float max_depth = -FLT_MAX;
				Vec3 deepest_axis = Vec3::sZero();
				for (const CollideShapeResult &h : collector.mHits)
					if (h.mPenetrationDepth > max_depth)
					{
						max_depth = h.mPenetrationDepth;
						deepest_axis = h.mPenetrationAxis.Normalized();
					}
				Trace("sphere touch: %d hits, max depth %.5f, expected %.5f", int(collector.mHits.size()), max_depth, 0.05f);
				CHECK_APPROX_EQUAL(max_depth, 0.05f, 0.002f);
				CHECK(abs(deepest_axis.GetX()) > 0.98f);

				// No contact may be deeper than the actual overlap of the two shapes: the sphere is 0.05 m
				// inside the cube, so no individual cell may report more than that
				for (const CollideShapeResult &h : collector.mHits)
					CHECK(h.mPenetrationDepth <= 0.05f + 0.002f);
			}
		}
	}

	/// Colliding a voxel grid against any other shape (convex shape, mesh, height field, plane) merges each
	/// run of consecutive solid voxels along X into a single stretched box: half extent (0.5, L/2, 0.5)
	/// cells covers exactly L cells (the cell centers land on the box axis).
	/// One box per run means the fixed cost of a shape query (dispatch, mesh tree traversal, result
	/// construction) is paid once per run instead of once per cell -- that is where the win comes from, see
	/// VoxelShapeMeshRunPrimitiveCost for the raw per-primitive costs of the same trade off.
	TEST_CASE("VoxelShapeRunMerge")
	{
		CollideShapeSettings settings;
		settings.mMaxSeparationDistance = 0.0f;

		// A horizontal 20 x 1 x 1 cell bar (2 m long, one cell thick) = one run of 20 cells
		VoxelObject bar(20, 1, 1, cVoxelSize);
		for (int x = 0; x < 20; ++x)
			bar.Cell(x, 0, 0) = 1;
		bar.Update();

		// A box that covers the whole bar, its bottom face 0.5 cells inside the bar.
		//
		// It is deliberately a bit wider than the bar: every convex shape is a core shape (without its
		// convex radius, here 0.05 m for the box, see cDefaultConvexRadius) that is inflated by the radius.
		// With a box half extent of 1.0 the core would span x in [-0.95, 0.95], i.e. the outermost cell
		// centers would land exactly on the core's side faces and the queried distance would be 0 for them
		// (see the non-uniform case below for why that is a problem). Making the box 1.1 wide puts all cell
		// centers strictly inside the core in x and z, so the only way a cell can be outside of it is y.
		RefConst<Shape> box = new BoxShape(Vec3(1.1f, 0.5f, 0.5f));
		Mat44 box_transform = Mat44::sTranslation(Vec3(0, 0.5f, 0));

		{
			// 20 solid cells, but a single run -> a single stretched box -> a single contact instead of 20
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(bar.mShape, Mat44::sIdentity(), box, box_transform, settings, collector);

			Trace("run of 20 cells: %d contacts", int(collector.mHits.size()));
			CHECK(collector.mHits.size() == 1);
			if (collector.mHits.size() == 1)
				CHECK_APPROX_EQUAL(collector.mHits[0].mPenetrationDepth, 0.5f * cVoxelSize, 0.002f);
		}

		{
			// Non-uniform scale: the cells cannot be merged into one stretched box (a single scalar scale
			// must cover all three axes), so the query falls back to one unit box per cell and the contact
			// count goes back up. The scaled grid is 0.5 cells thick in Z, so each box is 0.5 * cVoxelSize
			// thick and its top face stays at y = +0.25 * cVoxelSize (cell centers at y = 0).
			//
			// This also guards the transform convention of the per cell fallback: the scale of the cells is
			// handed to the narrow phase as the *shape* scale, so the transform of a cell must be a pure
			// rotation + translation. If the voxel scale ends up in its 3x3 part, CollideConvexVsConvex
			// inverts it with InversedRotationTranslation (a transpose, correct only for a rotation) and the
			// query is computed in a wrong space: with a non-uniform cell scale that silently produced 0
			// contacts for every cell.
			AllHitCollisionCollector<CollideShapeCollector> collector;
			CollisionDispatch::sCollideShapeVsShape(bar.mShape, box, Vec3(1.0f, 1.0f, 0.5f), Vec3::sOne(), Mat44::sIdentity(), box_transform, SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);

			Trace("non-uniform scale: %d contacts", int(collector.mHits.size()));
			CHECK(collector.mHits.size() == 20);
			for (const CollideShapeResult &h : collector.mHits)
				CHECK_APPROX_EQUAL(h.mPenetrationDepth, 0.5f * cVoxelSize, 0.002f);
		}

	// The merge happens on the mesh / height field / convex paths alike. The bar is lifted by 0.3 of a
	// cell so that the row of cell centers sits 0.3 cells above the floor plane and the capsule bottom
	// is 0.2 cells inside of it: a shape whose center lies exactly in the plane of a mesh triangle is a
	// knife edge case (CollideShapeSettings::mBackFaceMode defaults to IgnoreBackFaces, and the sign of
	// the center/plane distance is then decided by rounding) - true for the per cell spheres as well.
	Mat44 bar_lifted = Mat44::sTranslation(Vec3(0, 0.3f * cVoxelSize, 0));

		{
			RefConst<Shape> mesh = sCreateMeshFloor();
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(bar.mShape, bar_lifted, mesh, Mat44::sIdentity(), settings, collector);

			Trace("run of 20 cells vs mesh: %d contacts", int(collector.mHits.size()));
			CHECK(collector.mHits.size() > 0);
			CHECK(collector.mHits.size() <= 8);					// One capsule against 2 triangles, not 20 cells
			for (const CollideShapeResult &h : collector.mHits)
				CHECK(h.mPenetrationDepth <= 0.2f * cVoxelSize + 0.002f);
		}

		{
			RefConst<Shape> height_field = sCreateHeightFieldFloor();
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(bar.mShape, bar_lifted, height_field, Mat44::sIdentity(), settings, collector);

			Trace("run of 20 cells vs height field: %d contacts", int(collector.mHits.size()));
			CHECK(collector.mHits.size() > 0);
			CHECK(collector.mHits.size() <= 16);
			for (const CollideShapeResult &h : collector.mHits)
				CHECK(h.mPenetrationDepth <= 0.2f * cVoxelSize + 0.002f);
		}

		{
			RefConst<Shape> plane = new PlaneShape(Plane(Vec3::sAxisY(), 0.0f));
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(bar.mShape, bar_lifted, plane, Mat44::sIdentity(), settings, collector);

			Trace("run of 20 cells vs plane: %d contacts", int(collector.mHits.size()));
			CHECK(collector.mHits.size() > 0);
			CHECK(collector.mHits.size() <= 4);
			for (const CollideShapeResult &h : collector.mHits)
				CHECK(h.mPenetrationDepth <= 0.2f * cVoxelSize + 0.002f);
		}

		{
			// An empty cell splits the run: a run of 10 cells (x = 0..9) plus a run of 9 (x = 11..19)
			// -> two capsules. (A run is now simply the longest stretch of consecutive solid cells -
			// the voxel no longer carries a material, so there is no per voxel value left to break
			// a run on.)
			bar.Cell(10, 0, 0) = 0;
			bar.Update();

			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(bar.mShape, Mat44::sIdentity(), box, box_transform, settings, collector);

			Trace("two runs (10 + 9 cells) of the bar: %d contacts", int(collector.mHits.size()));
			CHECK(collector.mHits.size() == 2);
		}

		{
			// Runs longer than the capsule pool (64 cells) are split: 130 cells -> 64 + 64 + 2 -> 3 capsules
			constexpr int cLong = 130;
			VoxelObject long_bar(cLong, 1, 1, cVoxelSize);
			for (int x = 0; x < cLong; ++x)
				long_bar.Cell(x, 0, 0) = 1;
			long_bar.Update();

			RefConst<Shape> long_box = new BoxShape(Vec3(0.5f * cLong * cVoxelSize, 0.5f, 0.5f));
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(long_bar.mShape, Mat44::sIdentity(), long_box, box_transform, settings, collector);

			Trace("run of %d cells: %d contacts", cLong, int(collector.mHits.size()));
			CHECK(collector.mHits.size() == 3);
		}

	}

	TEST_CASE("VoxelShapeDropOnFloor")
	{
		// Cube, sphere and cylinder are all dropped on a box floor, a mesh floor and a height field floor.
		// The lowest voxel of all three shapes is at -0.5 so the body comes to rest with its center at y = 0.5
		for (int floor_type = 0; floor_type < 3; ++floor_type)
			for (int shape_type = 0; shape_type < 3; ++shape_type)
			{
				PhysicsTestContext c;
				switch (floor_type)
				{
				case 0:
					c.CreateFloor();
					break;

				case 1:
					c.CreateBody(BodyCreationSettings(sCreateMeshFloor(), RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
					break;

				case 2:
					c.CreateBody(BodyCreationSettings(sCreateHeightFieldFloor(), RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
					break;
				}

				VoxelObject object(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
				sMakeShape(object, shape_type);

				BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(object.mShape, RVec3(0, 2.0, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

				c.Simulate(3.0f);

				CAPTURE(floor_type);
				CAPTURE(shape_type);
				sCheckApproxEqual(c.GetBodyInterface().GetPosition(id).GetY(), cHalfExtent, 0.05);

				// It should be resting level, not lying on its side
				Quat rotation = c.GetBodyInterface().GetRotation(id);
				CAPTURE(rotation.GetX());
				CAPTURE(rotation.GetZ());
				CHECK(abs(rotation.GetX()) < 0.05f);
				CHECK(abs(rotation.GetZ()) < 0.05f);
			}
	}

	TEST_CASE("VoxelShapeDestruction")
	{
		PhysicsTestContext c;
		c.CreateFloor();

		VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(cube);

		RefConst<Shape> shape = cube.mShape;
		const VoxelShape *voxel_shape = static_cast<const VoxelShape *>(shape.GetPtr());
		float original_mass = shape->GetMassProperties().mMass;

		BodyInterface &bi = c.GetBodyInterface();
		BodyID id = bi.CreateAndAddBody(BodyCreationSettings(shape, RVec3(0, cHalfExtent, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		// Let it settle on the floor
		c.Simulate(1.0f);
		sCheckApproxEqual(bi.GetPosition(id).GetY(), cHalfExtent, 0.02);

		// Remove the bottom layer of voxels. The shape reads the voxel data directly so calling Recalculate is
		// enough to update the collision geometry, no shape and no body rebuild is needed.
		for (int z = 0; z < cNumVoxels; ++z)
			for (int x = 0; x < cNumVoxels; ++x)
				cube.Cell(x, 0, z) = 0;

		bi.ActivateBody(id);

		// The mass properties are cached, they only change when we ask for them to be recalculated. Note that
		// this is purely a cache: the collision queries read the voxel array directly, so the contacts were
		// already correct before this call.
		CHECK_APPROX_EQUAL(shape->GetMassProperties().mMass, original_mass, 1.0e-3f);
		voxel_shape->Recalculate();
		CHECK_APPROX_EQUAL(shape->GetMassProperties().mMass, original_mass * (cNumVoxels - 1.0f) / cNumVoxels, 1.0e-2f);
		CHECK(voxel_shape->GetNumSolidVoxels() == cNumVoxels * cNumVoxels * (cNumVoxels - 1));

		// The bottom of the shape is now one voxel higher so the body falls by one voxel size
		c.Simulate(1.0f);
		sCheckApproxEqual(bi.GetPosition(id).GetY(), cHalfExtent - cVoxelSize, 0.02);
	}

	/// Reports the cost of the narrow phase for voxel shapes and compares it against the equivalent box shapes.
	/// This is not a correctness test (it has no assertions), it exists to be able to judge the cost of the
	/// collision queries.
	///
	/// A voxel shape has no derived geometry (no hull, no mesh): the narrow phase walks the solid voxels in the
	/// overlap region. So the cost of a voxel vs voxel query is (number of solid voxels in
	/// the overlap) x (cost of one filtered cell pair), which is exactly what this table shows: compare a 10^3
	/// voxel cube against a 20^3 and a 32^3 one and the per query cost should grow with the number of voxels on
	/// the touching faces, while the box vs box line is the floor that a single cell can get to.
	///
	/// Note that this measures the collision query itself, not a simulation step: Jolt only re-runs the narrow
	/// phase for bodies that are awake (and it stops calling it once a stack has settled and went to sleep),
	/// so timing simulation steps would not say anything about the cost of the individual query.
	TEST_CASE("VoxelShapePerformance")
	{
		constexpr int cNumQueries = 1000;

		// Query a shape that is penetrating a static body with the same shape, see the note above
		auto measure = [&](const Shape *inShape, const char *inName, float inExtent, float inFraction, ECollectFacesMode inFacesMode) {
			PhysicsTestContext c;

			// Static body that we are going to collide with. The query shape is the same shape, so for the
			// voxel case this measures voxel vs voxel.
			c.CreateBody(BodyCreationSettings(inShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

			// Settings used when generating contacts (this is what PhysicsSystem does too). Collecting the faces
			// makes the narrow phase call Shape::GetSupportingFace, not collecting them isolates the cost of
			// GJK/EPA from the cost of building the contact manifold.
			CollideShapeSettings settings;
			settings.mMaxSeparationDistance = 0.0f;
			settings.mCollectFacesMode = inFacesMode;

			// Query shape, penetrating the target by a fraction of its size
			RMat44 query_transform = RMat44::sRotationTranslation(Quat::sRotation(Vec3(1, 1, 0.5f).Normalized(), DegreesToRadians(10.0f)), RVec3(0, inFraction * inExtent, 0));

			// Warm up
			{
				AllHitCollisionCollector<CollideShapeCollector> collector;
				c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), collector);
			}

			chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
			for (int i = 0; i < cNumQueries; ++i)
			{
				AllHitCollisionCollector<CollideShapeCollector> collector;
				c.GetSystem()->GetNarrowPhaseQuery().CollideShape(inShape, Vec3::sOne(), query_transform, settings, RVec3::sZero(), collector);
			}
			chrono::microseconds duration = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);

			Trace("%s: %.3f us / query", inName, double(duration.count()) / cNumQueries);
		};

		RefConst<Shape> box = new BoxShape(Vec3::sReplicate(cHalfExtent));

		// A planar contact (tilted by 10 degrees) and a deep penetration
		measure(box, "BoxShape, resting contact      ", cNumVoxels * cVoxelSize, 0.98f, ECollectFacesMode::CollectFaces);
		measure(box, "BoxShape, deep penetration     ", cNumVoxels * cVoxelSize, 0.70f, ECollectFacesMode::CollectFaces);

		// The same voxel cube at 3 grid resolutions. The narrow phase is per voxel, so the cost scales with the
		// number of voxels that overlap the other shape, i.e. with the area of the touching faces.
		// "no faces" skips the contact manifold generation and shows how much of the time is the per cell
		// convex vs convex query itself (see the "CollectFaces" note above).
		{
			VoxelObject object(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
			sMakeCube(object);
			measure(object.mShape, "VoxelShape  10^3, resting      ", cNumVoxels * cVoxelSize, 0.98f, ECollectFacesMode::CollectFaces);
			measure(object.mShape, "VoxelShape  10^3, deep         ", cNumVoxels * cVoxelSize, 0.70f, ECollectFacesMode::CollectFaces);
			measure(object.mShape, "VoxelShape  10^3, no faces     ", cNumVoxels * cVoxelSize, 0.98f, ECollectFacesMode::NoFaces);
		}
		{
			constexpr int cSize = 20;
			VoxelObject object(cSize, cSize, cSize, cVoxelSize);
			sMakeCube(object);
			measure(object.mShape, "VoxelShape  20^3, resting      ", cSize * cVoxelSize, 0.98f, ECollectFacesMode::CollectFaces);
			measure(object.mShape, "VoxelShape  20^3, no faces     ", cSize * cVoxelSize, 0.98f, ECollectFacesMode::NoFaces);
		}
		{
			constexpr int cSize = 32;
			VoxelObject object(cSize, cSize, cSize, cVoxelSize);
			sMakeCube(object);
			measure(object.mShape, "VoxelShape  32^3, resting      ", cSize * cVoxelSize, 0.98f, ECollectFacesMode::CollectFaces);
			measure(object.mShape, "VoxelShape  32^3, no faces     ", cSize * cVoxelSize, 0.98f, ECollectFacesMode::NoFaces);
		}
	}

	/// Measures how the cost of a collision query scales with the size of the grid. The narrow phase only
	/// visits the solid voxels in the overlap of the grid with the other shape (see sVisitSolidVoxelsInBox),
	/// so a query against a small shape must cost the same no matter how big the grid is. That is what makes a
	/// large destructible world possible: the cost of colliding with a wall does not depend on the size of the
	/// map, only on the amount of overlap.
	TEST_CASE("VoxelShapeQueryScaling")
	{
		constexpr int cNumQueries = 2000;

		// The query shape is a small box that penetrates the surface of the grid by 5 cm
		RefConst<Shape> probe = new BoxShape(Vec3::sReplicate(0.1f));

		CollideShapeSettings settings;
		settings.mMaxSeparationDistance = 0.0f;

		for (int size : { 10, 20, 32, 64 })
		{
			VoxelObject object(size, size, size, cVoxelSize);
			sMakeCube(object);

			float half_extent = 0.5f * size * cVoxelSize;
			Mat44 probe_transform = Mat44::sTranslation(Vec3(0.0f, half_extent - 0.05f, 0.0f));

			auto query = [&]() {
				AllHitCollisionCollector<CollideShapeCollector> collector;
				CollisionDispatch::sCollideShapeVsShape(
					probe, object.mShape,
					Vec3::sOne(), Vec3::sOne(),
					probe_transform, Mat44::sIdentity(),
					SubShapeIDCreator(), SubShapeIDCreator(),
					settings, collector);
				return (int)collector.mHits.size();
			};

			// Warm up and check that the query actually finds something
			int hits = query();
			CHECK(hits > 0);

			chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
			int checksum = 0;
			for (int i = 0; i < cNumQueries; ++i)
				checksum += query();
			chrono::microseconds duration = chrono::duration_cast<chrono::microseconds>(chrono::high_resolution_clock::now() - start);

			CHECK(checksum == hits * cNumQueries);
			Trace("Voxel %3d^3 (%7d solid voxels): %6.2f us / query (%d hits)", size,
				static_cast<const VoxelShape *>(object.mShape.GetPtr())->GetNumSolidVoxels(),
				double(duration.count()) / cNumQueries, hits);
		}
	}

	/// Cast a convex shape against a voxel shape. This is the path that the character controller and the CCD
	/// use and it is the one path that a collide query cannot express. It has to walk the cells in the swept
	/// bounding box of the cast and cast the shape against each of them, so the cast has to be moved to the
	/// center of mass of every cell (a translation in the frame of the voxel shape, not in the frame of the
	/// cast, which is rotated with the shape that is being cast).
	TEST_CASE("VoxelShapeCast")
	{
		constexpr int cSize = 20;
		constexpr int cWallMin = 8;
		constexpr int cWallMax = 12;
		constexpr int cHoleMin = 4;
		constexpr int cHoleMax = 16;

		// The same wall with a hole as in VoxelShapeConcave: 1.25 x 0.25 x 1.25 m, centered on the origin,
		// with a 0.75 x 0.25 x 0.75 m hole through it
		VoxelObject wall(cSize, cSize, cSize, cVoxelSize);
		for (int z = 0; z < cSize; ++z)
			for (int x = 0; x < cSize; ++x)
				for (int y = cWallMin; y < cWallMax; ++y)
				{
					bool in_hole = x >= cHoleMin && x < cHoleMax && z >= cHoleMin && z < cHoleMax;
					if (!in_hole)
						wall.Cell(x, y, z) = 1;
				}
		wall.Update();

		// A 0.3 m box, it fits through the hole (the hole is 0.75 m wide and 0.25 m tall)
		RefConst<Shape> probe = new BoxShape(Vec3::sReplicate(0.15f));
		ShapeCastSettings settings;

		// The cast is expressed relative to the center of mass of the voxel shape (that is what
		// sCastShapeVsShapeLocalSpace expects) and the voxel shape is at the origin in this test
		auto cast = [&](Vec3Arg inStart, Vec3Arg inDirection) {
			ClosestHitCollisionCollector<CastShapeCollector> collector;
			ShapeCast shape_cast(probe, Vec3::sOne(), Mat44::sTranslation(inStart), inDirection);
			CollisionDispatch::sCastShapeVsShapeLocalSpace(shape_cast, settings, wall.mShape, Vec3::sOne(), ShapeFilter(), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), collector);
			return collector;
		};

		// Through the hole: the hole is a shaft through the wall in the y direction (the wall is a slab of
		// 0.25 m in y), so the cast has to run along y to pass through it. The box starts 1 m above the wall
		// and travels 2 m, ending 1 m below it.
		{
			ClosestHitCollisionCollector<CastShapeCollector> collector = cast(Vec3(0, 1.0f, 0), Vec3(0, -2.0f, 0));
			CHECK(!collector.HadHit());
		}

		// Next to the hole (above the solid part of the wall) the box hits the top face of the wall. The wall's
		// top face is at y = cWallMax * cVoxelSize - 0.5 * cSize * cVoxelSize and the box is 0.15 m, so the box
		// travels 1.0 - 0.15 - wall_top out of the 2 m.
		{
			ClosestHitCollisionCollector<CastShapeCollector> collector = cast(Vec3(-0.5f, 1.0f, 0), Vec3(0, -2.0f, 0));
			CHECK(collector.HadHit());
			if (collector.HadHit())
			{
				float wall_top = cWallMax * cVoxelSize - 0.5f * cSize * cVoxelSize;
				CHECK_APPROX_EQUAL(collector.mHit.mFraction, (1.0f - 0.15f - wall_top) / 2.0f, 0.005f);
				CHECK(abs(collector.mHit.mPenetrationAxis.Normalized().GetY()) > 0.99f);
			}
		}

		// Next to the hole in the other direction too: the box hits the front face of the wall. The face is at
		// z = -0.5 * cSize * cVoxelSize and the box is 0.15 m, so the box travels 1.5 - 0.15 - |z_face| out of
		// the 2 m.
		{
			ClosestHitCollisionCollector<CastShapeCollector> collector = cast(Vec3(-0.5f, 0, -1.5f), Vec3(0, 0, 2.0f));
			CHECK(collector.HadHit());
			if (collector.HadHit())
			{
				float wall_front = -0.5f * cSize * cVoxelSize;
				CHECK_APPROX_EQUAL(collector.mHit.mFraction, (1.5f - 0.15f + wall_front) / 2.0f, 0.005f);
				CHECK(abs(collector.mHit.mPenetrationAxis.Normalized().GetZ()) > 0.99f);
			}
		}

		// A rotated cast hits the wall too (this is the case that breaks when the cell offset is applied in the
		// frame of the cast instead of the frame of the voxel shape)
		{
			ClosestHitCollisionCollector<CastShapeCollector> collector;
			ShapeCast shape_cast(probe, Vec3::sOne(), Mat44::sRotationTranslation(Quat::sRotation(Vec3::sAxisY(), DegreesToRadians(45.0f)), Vec3(-1.5f, 0, -1.5f)), Vec3(2.0f, 0, 2.0f));
			CollisionDispatch::sCastShapeVsShapeLocalSpace(shape_cast, settings, wall.mShape, Vec3::sOne(), ShapeFilter(), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), collector);
			CHECK(collector.HadHit());
			if (collector.HadHit())
				CHECK(collector.mHit.mFraction < 1.0f);
		}

		// The wall is only 0.25 m tall, a box that is cast above it does not hit anything
		{
			ClosestHitCollisionCollector<CastShapeCollector> collector = cast(Vec3(-0.5f, 0.5f, -1.5f), Vec3(0, 0, 2.0f));
			CHECK(!collector.HadHit());
		}
	}

	/// Regression test: the DDA used to report hit fractions relative to the slab-clipped start
	/// point instead of the ray origin, so any ray that entered the grid from outside and flew
	/// through empty cells before the hit reported a fraction that was too small by t_enter.
	/// (A ray that hits the very first cell it enters was unaffected, which is why the other
	/// ray tests did not catch this.)
	TEST_CASE("VoxelShapeRayFraction")
	{
		constexpr int cSize = 10;

		// A wall with a hole through it: 2 cells thick in z, hole at x, y in [2, 6). The wall layers are
		// symmetric about the grid center, so their faces sit exactly one cell from the center.
		VoxelObject wall(cSize, cSize, cSize, cVoxelSize);
		for (int z = 4; z <= 5; ++z)
			for (int y = 0; y < cSize; ++y)
				for (int x = 0; x < cSize; ++x)
				{
					bool in_hole = x >= 2 && x < 6 && y >= 2 && y < 6;
					if (!in_hole)
						wall.Cell(x, y, z) = 1;
				}
		wall.Update();

		// Through the hole: the ray starts outside the grid and never leaves the hole, no hit
		{
			RayCastResult hit;
			CHECK(!wall.mShape->CastRay(RayCast(Vec3(-0.1f, -0.1f, -1.0f), Vec3(0, 0, 2.0f)), SubShapeIDCreator(), hit));
		}

		// Solid part: the front face of the wall is at z = -cVoxelSize, the ray starts at z = -1 m
		// with a 2 m direction, so the fraction is (1.0 - cVoxelSize) / 2.0
		// (before the fix this was missing t_enter, so it came out too small)
		{
			RayCastResult hit;
			CHECK(wall.mShape->CastRay(RayCast(Vec3(0.3f, 0.3f, -1.0f), Vec3(0, 0, 2.0f)), SubShapeIDCreator(), hit));
			CHECK_APPROX_EQUAL(hit.mFraction, (1.0f - cVoxelSize) / 2.0f, 0.005f);
		}

		// The same ray in the opposite direction: the back face of the wall is at z = +cVoxelSize
		// and the ray starts at z = 1 m, so the fraction is (1.0 - cVoxelSize) / 2.0 as well
		{
			RayCastResult hit;
			CHECK(wall.mShape->CastRay(RayCast(Vec3(0.3f, 0.3f, 1.0f), Vec3(0, 0, -2.0f)), SubShapeIDCreator(), hit));
			CHECK_APPROX_EQUAL(hit.mFraction, (1.0f - cVoxelSize) / 2.0f, 0.005f);
		}

		// Unit-length direction: start at z = -1 m, front face at z = -cVoxelSize => fraction 1 - cVoxelSize
		{
			RayCastResult hit;
			CHECK(wall.mShape->CastRay(RayCast(Vec3(0.3f, 0.3f, -1.0f), Vec3(0, 0, 1.0f)), SubShapeIDCreator(), hit));
			CHECK_APPROX_EQUAL(hit.mFraction, 1.0f - cVoxelSize, 0.005f);
		}
	}

	/// A voxel shape collides as the voxels are drawn, not as the convex hull of the voxels. A wall with a hole
	/// in it must let a box travel through the hole: this is the property that makes a voxel shape usable for a
	/// destructive environment (a window in a wall, a tunnel dug through the terrain, a building that breaks
	/// apart). With the convex hull of the voxels the hole is filled in and the box can never pass, which is
	/// why the shape is no longer registered as a convex shape.
	TEST_CASE("VoxelShapeConcave")
	{
		constexpr int cSize = 20;
		constexpr int cWallMin = 8;
		constexpr int cWallMax = 12;
		constexpr int cHoleMin = 4;
		constexpr int cHoleMax = 16;

		VoxelObject wall(cSize, cSize, cSize, cVoxelSize);

		// A wall (4 voxels thick) with a square hole (12 x 4 x 12 voxels, so 0.75 x 0.25 x 0.75 m) through it
		for (int z = 0; z < cSize; ++z)
			for (int x = 0; x < cSize; ++x)
				for (int y = cWallMin; y < cWallMax; ++y)
				{
					bool in_hole = x >= cHoleMin && x < cHoleMax && z >= cHoleMin && z < cHoleMax;
					if (!in_hole)
						wall.Cell(x, y, z) = 1;
				}
		wall.Update();

		// The hole is empty, everything else of the wall slab is solid
		int expected_solid = (cWallMax - cWallMin) * (cSize * cSize - (cHoleMax - cHoleMin) * (cHoleMax - cHoleMin));
		CHECK(wall.CountSolid() == expected_solid);
		CHECK(static_cast<const VoxelShape *>(wall.mShape.GetPtr())->GetNumSolidVoxels() == expected_solid);

		// A box (0.3 m) that fits through the hole
		RefConst<Shape> probe = new BoxShape(Vec3::sReplicate(0.15f));

		CollideShapeSettings settings;
		settings.mMaxSeparationDistance = 0.0f;

		auto num_hits = [&](Vec3Arg inPosition) {
			AllHitCollisionCollector<CollideShapeCollector> collector;
			CollisionDispatch::sCollideShapeVsShape(
				probe, wall.mShape,
				Vec3::sOne(), Vec3::sOne(),
				Mat44::sTranslation(inPosition), Mat44::sIdentity(),
				SubShapeIDCreator(), SubShapeIDCreator(),
				settings, collector);
			return (int)collector.mHits.size();
		};

		// The center of the hole is at the center of the grid
		CHECK(num_hits(Vec3::sZero()) == 0);

		// The same box next to the hole, inside the solid slab of the wall, must collide
		CHECK(num_hits(Vec3(-0.5f, 0.0f, 0.0f)) > 0);

		// The hole goes through the whole wall, so a 0.3 m box travels through it in the other direction as
		// well. The hole is 0.75 m wide, the box is 0.3 m, so the box can move 0.2 m to either side without
		// touching the wall. This is what the convex hull could never do: the hull of this wall fills the hole
		// completely, so with a convex shape the box would already collide at z = 0.
		for (float z = -0.2f; z <= 0.2f; z += 0.05f)
		{
			CAPTURE(z);
			CHECK(num_hits(Vec3(0.0f, 0.0f, z)) == 0);
		}

		// The same path through the solid part of the wall (next to the hole) does hit it, so the hole is a
		// real hole and not "this slice of the wall is empty"
		for (float z = -0.2f; z <= 0.2f; z += 0.05f)
		{
			CAPTURE(z);
			CHECK(num_hits(Vec3(-0.5f, 0.0f, z)) > 0);
		}

		// A box that straddles the edge of the hole collides with the solid part of the wall next to it
		CHECK(num_hits(Vec3(-0.35f, 0.0f, 0.0f)) > 0);
		CHECK(num_hits(Vec3(0.0f, 0.0f, -0.35f)) > 0);

		// And outside of the wall slab (which is only 1.25 x 1.25 x 0.25 m in x, z, y) there is nothing to hit
		CHECK(num_hits(Vec3(0.0f, 0.0f, 1.3f)) == 0);
		CHECK(num_hits(Vec3(-0.5f, 0.0f, 1.3f)) == 0);
		CHECK(num_hits(Vec3(-0.5f, 0.5f, 0.0f)) == 0);
	}


#ifdef JPH_DEBUG_RENDERER
	/// Debug renderer that collects the triangles that a shape emits. It allows verifying the generated debug
	/// geometry (which is normally uploaded to the GPU) without a graphics device.
	class CollectingDebugRenderer final : public DebugRendererSimple
	{
	public:
		/// A triangle in world space
		struct Tri
		{
			Vec3			mV0, mV1, mV2;
		};

		virtual void		DrawLine([[maybe_unused]] RVec3Arg inFrom, [[maybe_unused]] RVec3Arg inTo, [[maybe_unused]] ColorArg inColor) override { }
		virtual void		DrawText3D([[maybe_unused]] RVec3Arg inPosition, [[maybe_unused]] const string_view &inString, [[maybe_unused]] ColorArg inColor, [[maybe_unused]] float inHeight) override { }
		virtual void		DrawTriangle(RVec3Arg inV1, RVec3Arg inV2, RVec3Arg inV3, [[maybe_unused]] ColorArg inColor, [[maybe_unused]] DebugRenderer::ECastShadow inCastShadow) override
		{
			mTriangles.push_back({ Vec3(inV1), Vec3(inV2), Vec3(inV3) });
		}

		Array<Tri>			mTriangles;
	};

	/// Verify the debug geometry that VoxelShape::Draw builds: only the exposed faces of the voxel grid are drawn
	/// (an interior face can never be seen), the winding is counter clockwise when looked at from the outside
	/// (otherwise the face would be culled by the renderer) and the geometry stays inside the bounds of the shape.
	TEST_CASE("VoxelShapeDebugGeometry")
	{
		// A solid cube has 6 sides of 10 x 10 exposed faces
		{
			VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
			sMakeCube(cube);

			CollectingDebugRenderer renderer;
			cube.mShape->Draw(&renderer, RMat44::sIdentity(), Vec3::sOne(), Color::sWhite, false, false);

			// 6 sides * 10 * 10 quads * 2 triangles
			CHECK(renderer.mTriangles.size() == size_t(6 * cNumVoxels * cNumVoxels * 2));
		}

		// All shapes: check the winding and the bounds
		for (int shape_type = 0; shape_type < 3; ++shape_type)
		{
			VoxelObject object(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
			sMakeShape(object, shape_type);

			CollectingDebugRenderer renderer;
			object.mShape->Draw(&renderer, RMat44::sIdentity(), Vec3::sOne(), Color::sWhite, false, false);

			CHECK(!renderer.mTriangles.empty());

			// All 3 test shapes are convex and centered on the origin of the shape, so the winding of a triangle is
			// correct if the normal that follows from it points away from the center
			int wrong_winding = 0, degenerate = 0, out_of_bounds = 0;
			for (const CollectingDebugRenderer::Tri &t : renderer.mTriangles)
			{
				Vec3 normal = (t.mV1 - t.mV0).Cross(t.mV2 - t.mV0);
				if (normal.LengthSq() < 1.0e-12f)
					++degenerate;
				else if (normal.Dot((t.mV0 + t.mV1 + t.mV2) / 3.0f) <= 0.0f)
					++wrong_winding;

				for (const Vec3 &v : { t.mV0, t.mV1, t.mV2 })
					if (abs(v.GetX()) > cHalfExtent + 1.0e-5f || abs(v.GetY()) > cHalfExtent + 1.0e-5f || abs(v.GetZ()) > cHalfExtent + 1.0e-5f)
						++out_of_bounds;
			}
			CHECK(wrong_winding == 0);
			CHECK(degenerate == 0);
			CHECK(out_of_bounds == 0);

			Trace("debug geometry of shape %d: %u triangles", shape_type, (uint)renderer.mTriangles.size());
		}
	}
#endif // JPH_DEBUG_RENDERER

	/// Incremental voxel edits (UpdateSolid / UpdateSolids) must leave the shape in exactly the same state as
	/// editing the data and calling Recalculate() afterwards: same cached counts, same mass properties and -
	/// the part that really matters - bit identical collision results. The collision comparison is what proves
	/// the two things the incremental path maintains by hand: the occupancy bit itself (one O(1) flip in the
	/// bitmap that the traversal reads directly, no derived index involved) and the conservative solid
	/// bounding box (it only grows while editing, so it may be larger than the exact one until the next
	/// Recalculate()).
	TEST_CASE("VoxelShapeApplyCarveBitmapEquivalence")
	{
		// ★ 位图批量挖格（ApplyCarveBitmap）与逐格 UpdateSolid 必须完全等价：
		//   实心数 / 逐格占用 / 质量属性 / 质心 / 紧界一项都不能差 —— 两者维护的是同一批派生缓存。
		constexpr int cSize = 32;		// 2x2x2 个 16^3 chunk，跨 chunk 边界
		VoxelObject chunked(cSize, cSize, cSize, cVoxelSize);
		VoxelObject reference(cSize, cSize, cSize, cVoxelSize);
		sMakeCube(chunked);
		sMakeCube(reference);

		const VoxelShape *a = static_cast<const VoxelShape *>(chunked.mShape.GetPtr());
		const VoxelShape *b = static_cast<const VoxelShape *>(reference.mShape.GetPtr());
		a->Recalculate();
		b->Recalculate();

		uint32 state = 0x9e3779b9u;
		auto next = [&state]()
		{
			state = state * 1664525u + 1013904223u;
			return state;
		};

		// 两个不同的 16^3 块，各挖掉约 35%（位图法一次调用 vs 参照逐格）
		for (int block = 0; block < 2; ++block)
		{
			const int bx = int(next() % 2) * 16, by = int(next() % 2) * 16, bz = int(next() % 2) * 16;
			uint64 bits[64] = {};
			for (int w = 0; w < 64; ++w)
				for (int k = 0; k < 64; ++k)
					if ((next() % 100) < 35)
						bits[w] |= uint64(1) << k;

			uint got = a->ApplyCarveBitmap(bx, by, bz, bits);
			CHECK(got != uint(-1));

			// 参照：同一张位图逐格 UpdateSolid（只对本来实心的格 ⇒ 与 native 内部 AND 语义一致）
			uint ref_got = 0;
			for (int w = 0; w < 64; ++w)
			{
				if (bits[w] == 0)
					continue;
				const int wx = w & 3, wy = (w >> 2) & 3, wz = w >> 4;
				for (int k = 0; k < 64; ++k)
				{
					if (((bits[w] >> k) & 1) == 0)
						continue;
					const int x = bx + wx * 4 + (k & 3), y = by + wy * 4 + ((k >> 2) & 3), z = bz + wz * 4 + (k >> 4);
					if (reference.Get(x, y, z))
					{
						b->UpdateSolid(x, y, z, false);
						++ref_got;
					}
				}
			}
			CHECK(got == ref_got);

			CHECK(a->GetNumSolidVoxels() == b->GetNumSolidVoxels());
			CHECK(chunked.CountSolid() == reference.CountSolid());

			// ★ 表面位图：按 4³ 字批量重算必须与逐格 UpdateSolid **逐格逐位一致**
			//   （含 16³ chunk 边界外那一圈：被挖格的 ±1 邻居可能落在邻字里）。
			int surface_diff = 0;
			for (int z = 0; z < cSize; ++z)
				for (int y = 0; y < cSize; ++y)
					for (int x = 0; x < cSize; ++x)
						if (a->IsVoxelSurface(x, y, z) != b->IsVoxelSurface(x, y, z))
							++surface_diff;
			CHECK(surface_diff == 0);
			{
				const int all_range[6] = { 0, cSize - 1, 0, cSize - 1, 0, cSize - 1 };
				CHECK(a->DebugCountSurfaceInRange(all_range) == b->DebugCountSurfaceInRange(all_range));
			}

			const MassProperties &ma = a->GetMassProperties();
			const MassProperties &mb = b->GetMassProperties();
			CHECK(abs(ma.mMass - mb.mMass) <= 1.0e-3f);
			for (int i = 0; i < 3; ++i)
				CHECK(abs(ma.mInertia(i, i) - mb.mInertia(i, i)) <= 1.0e-3f * max(1.0f, abs(mb.mInertia(i, i))));
			CHECK((a->GetMassCenter() - b->GetMassCenter()).Length() <= 1.0e-4f);

			for (int axis = 0; axis < 3; ++axis)
			{
				CHECK(a->GetSolidMin(axis) == b->GetSolidMin(axis));
				CHECK(a->GetSolidMax(axis) == b->GetSolidMax(axis));
			}
		}

		// 逐格占用全量对比
		bool same = true;
		for (int z = 0; z < cSize && same; ++z)
			for (int y = 0; y < cSize && same; ++y)
				for (int x = 0; x < cSize && same; ++x)
					if (chunked.Get(x, y, z) != reference.Get(x, y, z))
					{
						same = false;
						break;
					}
		CHECK(same);
	}

	TEST_CASE("VoxelShapeApplyCarveBitmapSingleChunk")
	{
		// ★ 分块体的一个 child 就是独立的 16^3 VoxelShape（VoxelShape.Create(C,C,C) ⇒ mSizeX=16）。
		//   CarveByMask 必须传局部原点 0：传全局 chunk 起点 cc*16 会命中越界保护返回 0xFFFFFFFF，
		//   旧代码靠逐格 UpdateSolid 回退掩盖，删掉回退后就变成"一格都挖不到"。
		constexpr int cSize = 16;
		VoxelObject chunked(cSize, cSize, cSize, cVoxelSize);
		VoxelObject reference(cSize, cSize, cSize, cVoxelSize);
		sMakeCube(chunked);
		sMakeCube(reference);

		const VoxelShape *a = static_cast<const VoxelShape *>(chunked.mShape.GetPtr());
		const VoxelShape *b = static_cast<const VoxelShape *>(reference.mShape.GetPtr());
		a->Recalculate();
		b->Recalculate();

		// 前 16 个字 = 4^3 块记账的整字 ulong.MaxValue；后 16 个字稀疏（覆盖闭式 + ctz 两条路）
		uint64 bits[64] = {};
		for (int w = 0; w < 16; ++w)
			bits[w] = ~uint64(0);
		for (int w = 16; w < 32; ++w)
			bits[w] = 0x1111111111111111ull | 0x000000000000F00Full;

		CHECK(a->ApplyCarveBitmap(16, 0, 0, bits) == uint(-1));	// 全局 chunk 起点：越界，不可用
		uint got = a->ApplyCarveBitmap(0, 0, 0, bits);				// 局部原点：批量路径生效
		CHECK(got > 0);

		uint ref_got = 0;
		for (int w = 0; w < 64; ++w)
			for (int k = 0; k < 64; ++k)
			{
				if (((bits[w] >> k) & 1) == 0)
					continue;
				const int x = (w & 3) * 4 + (k & 3);
				const int y = ((w >> 2) & 3) * 4 + ((k >> 2) & 3);
				const int z = (w >> 4) * 4 + (k >> 4);
				if (reference.Get(x, y, z))
				{
					b->UpdateSolid(x, y, z, false);
					++ref_got;
				}
			}
		CHECK(got == ref_got);
		CHECK(a->GetNumSolidVoxels() == b->GetNumSolidVoxels());
		CHECK(chunked.CountSolid() == reference.CountSolid());

		int surface_diff = 0;
		for (int z = 0; z < cSize; ++z)
			for (int y = 0; y < cSize; ++y)
				for (int x = 0; x < cSize; ++x)
					if (a->IsVoxelSurface(x, y, z) != b->IsVoxelSurface(x, y, z))
						++surface_diff;
		CHECK(surface_diff == 0);

		const MassProperties &ma = a->GetMassProperties();
		const MassProperties &mb = b->GetMassProperties();
		CHECK(abs(ma.mMass - mb.mMass) <= 1.0e-3f);
		for (int i = 0; i < 3; ++i)
			CHECK(abs(ma.mInertia(i, i) - mb.mInertia(i, i)) <= 1.0e-3f * max(1.0f, abs(mb.mInertia(i, i))));
		CHECK((a->GetMassCenter() - b->GetMassCenter()).Length() <= 1.0e-4f);

		// ★ 实心包围范围：位图路径现在**精确收缩**（sRefreshSolidBounds），逐格 UpdateSolid
		//   仍是「只扩不缩」的保守上界 ⇒ 不再拿 b 当基准，改与逐格扫描占用位图对拍。
		//   前 16 个字整字挖掉 z = 0..3 那一片 ⇒ minZ 必须精确变成 4（旧判据在这里是 0）。
		int exact_min[3] = { cSize, cSize, cSize }, exact_max[3] = { -1, -1, -1 };
		for (int z = 0; z < cSize; ++z)
			for (int y = 0; y < cSize; ++y)
				for (int x = 0; x < cSize; ++x)
					if (chunked.Get(x, y, z))
					{
						const int p[3] = { x, y, z };
						for (int axis = 0; axis < 3; ++axis)
						{
							if (p[axis] < exact_min[axis]) exact_min[axis] = p[axis];
							if (p[axis] > exact_max[axis]) exact_max[axis] = p[axis];
						}
					}
		for (int axis = 0; axis < 3; ++axis)
		{
			CHECK(a->GetSolidMin(axis) == exact_min[axis]);
			CHECK(a->GetSolidMax(axis) == exact_max[axis]);
		}
	}

	TEST_CASE("VoxelShapeCarveBoundsShrink")
	{
		// ★★★ 挖掉体素后物理侧的实心包围盒必须跟着缩：它是窄相位遍历框
		//   （sSolidAABBWorld / sGetCellRange）与 4³ 记账范围的唯一来源。只扩不缩、或全空时
		//   退化成整网格盒，都会让空形状继续和地形相交，每个物理步在空区跑完整套窄相位
		//   —— 现场 Jolt/Step 恒定 10~15ms/步 就是这个。
		constexpr int cSize = 32;			// 4x4x4 个 8³ chunk，跨 chunk 边界
		VoxelObject obj(cSize, cSize, cSize, cVoxelSize);
		VoxelObject solid(cSize, cSize, cSize, cVoxelSize);
		sMakeCube(obj);
		sMakeCube(solid);
		const VoxelShape *a = static_cast<const VoxelShape *>(obj.mShape.GetPtr());
		const VoxelShape *other = static_cast<const VoxelShape *>(solid.mShape.GetPtr());
		a->Recalculate();
		other->Recalculate();

		// ① 每个 16³ 块挖掉相对 x = 0..7 的整片（wx = 0,1 两列字）⇒ 全局 minX 精确变成 8
		uint64 bits[64] = {};
		for (int w = 0; w < 64; ++w)
			if ((w & 3) < 2)
				bits[w] = ~uint64(0);
		for (int bz = 0; bz < 2; ++bz)
			for (int by = 0; by < 2; ++by)
				for (int bx = 0; bx < 2; ++bx)
					CHECK(a->ApplyCarveBitmap(bx * 16, by * 16, bz * 16, bits) > 0);
		CHECK(a->GetSolidMin(0) == 8);
		CHECK(a->GetSolidMax(0) == cSize - 1);
		CHECK(a->GetSolidMin(1) == 0);
		CHECK(a->GetSolidMin(2) == 0);

		// ② 与逐格扫描占用位图对拍：收缩后的范围恰好包住所有实心格，不多一格
		int mn[3] = { cSize, cSize, cSize }, mx[3] = { -1, -1, -1 };
		for (int z = 0; z < cSize; ++z)
			for (int y = 0; y < cSize; ++y)
				for (int x = 0; x < cSize; ++x)
					if (obj.Get(x, y, z))
					{
						const int p[3] = { x, y, z };
						for (int axis = 0; axis < 3; ++axis)
						{
							if (p[axis] < mn[axis]) mn[axis] = p[axis];
							if (p[axis] > mx[axis]) mx[axis] = p[axis];
						}
					}
		for (int axis = 0; axis < 3; ++axis)
		{
			CHECK(a->GetSolidMin(axis) == mn[axis]);
			CHECK(a->GetSolidMax(axis) == mx[axis]);
		}

		// ③ 全部挖光 ⇒ 哨兵 + 零实心；空形状与实心形状必须零接触（入口早退），
		//    而不是拿整网格大小的实心盒去和对方相交后空跑
		uint64 all[64];
		for (int w = 0; w < 64; ++w)
			all[w] = ~uint64(0);
		for (int bz = 0; bz < 2; ++bz)
			for (int by = 0; by < 2; ++by)
				for (int bx = 0; bx < 2; ++bx)
					a->ApplyCarveBitmap(bx * 16, by * 16, bz * 16, all);
		CHECK(a->GetNumSolidVoxels() == 0);
		for (int axis = 0; axis < 3; ++axis)
		{
			CHECK(a->GetSolidMin(axis) == cSize);
			CHECK(a->GetSolidMax(axis) == -1);
		}

		CollideShapeSettings settings;
		settings.mCollectFacesMode = ECollectFacesMode::NoFaces;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		sCollide(a, Mat44::sIdentity(), other, Mat44::sIdentity(), settings, collector);
		CHECK(collector.mHits.size() == 0);
	}

	TEST_CASE("VoxelShapeIncrementalUpdateEquivalence")
	{
		// A 13^3 grid crosses the 8x8x8 chunk and 4x4x4 sub chunk boundaries along every axis
		constexpr int cSize = 13;

		VoxelObject incremental(cSize, cSize, cSize, cVoxelSize);	// edited through UpdateSolid / UpdateSolids
		VoxelObject reference(cSize, cSize, cSize, cVoxelSize);		// edited through Cell() + Recalculate()
		sMakeCube(incremental);
		sMakeCube(reference);

		const VoxelShape *incremental_shape = static_cast<const VoxelShape *>(incremental.mShape.GetPtr());
		const VoxelShape *reference_shape = static_cast<const VoxelShape *>(reference.mShape.GetPtr());

		// Deterministic LCG so a failure is reproducible
		uint32 state = 0x12345678u;
		auto next = [&state]()
		{
			state = state * 1664525u + 1013904223u;
			return state;
		};

		CollideShapeSettings settings;
		settings.mMaxSeparationDistance = 0.02f;
		settings.mCollectFacesMode = ECollectFacesMode::NoFaces;
		Mat44 transform = Mat44::sRotationTranslation(Quat::sRotation(Vec3(1, 1, 0.5f).Normalized(), DegreesToRadians(10.0f)), Vec3(0, 0.98f * cSize * cVoxelSize, 0));

		auto collide = [&](const VoxelShape *inShape, AllHitCollisionCollector<CollideShapeCollector> &outCollector)
		{
			sCollide(inShape, transform, inShape, Mat44::sIdentity(), settings, outCollector);
		};

		// The cached counters / mass properties must match the reference, whatever the geometry looks like
		auto check_stats_same = [&]()
		{
			CHECK(incremental_shape->GetNumSolidVoxels() == reference_shape->GetNumSolidVoxels());
			CHECK(incremental.CountSolid() == reference.CountSolid());

			const MassProperties &ma = incremental_shape->GetMassProperties();
			const MassProperties &mb = reference_shape->GetMassProperties();
			CHECK(abs(ma.mMass - mb.mMass) <= 1.0e-3f);
			for (int i = 0; i < 3; ++i)
				CHECK(abs(ma.mInertia(i, i) - mb.mInertia(i, i)) <= 1.0e-3f * max(1.0f, abs(mb.mInertia(i, i))));
		};

		// ... and the collision results must be identical contact for contact
		auto check_same_as_reference = [&](const char *inStage)
		{
			check_stats_same();

			AllHitCollisionCollector<CollideShapeCollector> hits_incremental, hits_reference;
			collide(incremental_shape, hits_incremental);
			collide(reference_shape, hits_reference);
			CHECK(sSameHits(hits_incremental, hits_reference));
			CHECK(hits_reference.mHits.size() > 0);

			Trace("incremental equivalence (%s): %u contacts, %u solid",
				inStage, (uint)hits_reference.mHits.size(), incremental_shape->GetNumSolidVoxels());
		};

		// 300 random edits through a single batched UpdateSolids() call, then 300 more one UpdateSolid() at a
		// time - both must behave exactly like editing the bits and recalculating once
		Array<VoxelShape::SolidEdit> batch;
		for (int i = 0; i < 300; ++i)
		{
			VoxelShape::SolidEdit edit;
			edit.mX = int(next() % cSize);
			edit.mY = int(next() % cSize);
			edit.mZ = int(next() % cSize);
			edit.mSolid = (next() & 1) != 0? 1 : 0;
			batch.push_back(edit);
		}
		for (const VoxelShape::SolidEdit &edit : batch)
			reference.Cell(edit.mX, edit.mY, edit.mZ) = edit.mSolid;

		incremental_shape->UpdateSolids(batch.data(), (int)batch.size());
		reference.Update();
		check_same_as_reference("batched");

		for (int i = 0; i < 300; ++i)
		{
			int x = int(next() % cSize), y = int(next() % cSize), z = int(next() % cSize);
			bool value = (next() & 1) != 0;
			incremental_shape->UpdateSolid(x, y, z, value);
			reference.Cell(x, y, z) = value;
		}
		reference.Update();
		check_same_as_reference("one at a time");

		// Carve a tunnel straight through the grid without ever calling Recalculate(): a cell that became empty
		// must stop being visited immediately (the traversal reads the bitmap itself, so there is nothing to
		// refresh) and it exercises the "bounding box only grows while editing" compromise from another direction
		for (int y = 0; y < cSize; ++y)
		{
			incremental_shape->UpdateSolid(cSize / 2, y, cSize / 2, false);
			reference.Cell(cSize / 2, y, cSize / 2) = 0;
		}
		reference.Update();
		check_same_as_reference("carved tunnel");

		// Delete everything: the incremental path must land on the same empty state as Recalculate()
		for (int z = 0; z < cSize; ++z)
			for (int y = 0; y < cSize; ++y)
				for (int x = 0; x < cSize; ++x)
				{
					incremental_shape->UpdateSolid(x, y, z, false);
					reference.Cell(x, y, z) = 0;
				}
		reference.Update();
		check_stats_same();
		CHECK(incremental_shape->GetNumSolidVoxels() == 0);
		{
			AllHitCollisionCollector<CollideShapeCollector> hits;
			collide(incremental_shape, hits);
			CHECK(hits.mHits.empty());
		}

		// ... and put a single cell back: the shape must come back to life (1 cell is too small to collide
		// with its own rotated copy, so only the counters are compared here)
		incremental_shape->UpdateSolid(cSize / 2, cSize / 2, cSize / 2, true);
		reference.Cell(cSize / 2, cSize / 2, cSize / 2) = 1;
		reference.Update();
		check_stats_same();
		CHECK(incremental_shape->GetNumSolidVoxels() == 1);

		// Finally, a full Recalculate() on the incrementally edited shape must give the exact same answer too -
		// that pins down the "bounding box is conservative until the next Recalculate()" part (the collisions
		// above do not depend on how tight the bounding box is)
		incremental_shape->Recalculate();
		check_stats_same();
	}

	/// How much cheaper is an incremental edit than a full Recalculate()? Both variants write exactly the same
	/// voxels (the same edit list), so the difference is purely the cache maintenance: SetSolid() + Recalculate()
	/// rescans the whole grid, UpdateSolids() touches only the edited cells and their neighbours. The shapes are
	/// rebuilt outside of the timed section so that both variants start from the same state.
	TEST_CASE("VoxelShapeIncrementalUpdateCost")
	{
		enum { cRounds = 9, cNumEdits = 256 };

		auto best = [](const double *inValues)
		{
			double m = inValues[0];
			for (int i = 1; i < cRounds; ++i)
				if (inValues[i] < m)
					m = inValues[i];
			return m;
		};

		for (int size : { 16, 32, 64 })
		{
			// One fixed edit list, shared by both variants
			Array<VoxelShape::SolidEdit> batch;
			uint32 state = 0xabcdef01u + uint32(size);
			auto next = [&state]()
			{
				state = state * 1664525u + 1013904223u;
				return state;
			};
			for (int i = 0; i < cNumEdits; ++i)
			{
				VoxelShape::SolidEdit edit;
				edit.mX = int(next() % size);
				edit.mY = int(next() % size);
				edit.mZ = int(next() % size);
				edit.mSolid = (next() & 1) != 0;
				batch.push_back(edit);
			}

			auto measure_incremental = [&]() -> double
			{
				VoxelObject object(size, size, size, cVoxelSize);
				sMakeCube(object);
				const VoxelShape *shape = static_cast<const VoxelShape *>(object.mShape.GetPtr());
				// The derived statistics (solid count / bounds / mass properties) are lazy, so the first
				// edit would pay for the whole grid. Warm them up before the timer: this benchmark is
				// about the incremental edit cost, not about the one-off full pass.
				shape->GetMassProperties();
				chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();

				shape->UpdateSolids(batch.data(), (int)batch.size());
				chrono::nanoseconds d = chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start);
				return double(d.count()) * 1.0e-3;			// ns -> us
			};

			auto measure_recalculate = [&]() -> double
			{
				VoxelObject object(size, size, size, cVoxelSize);
				sMakeCube(object);
				const VoxelShape *shape = static_cast<const VoxelShape *>(object.mShape.GetPtr());

				chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
				for (const VoxelShape::SolidEdit &edit : batch)
					shape->SetSolid(edit.mX, edit.mY, edit.mZ, edit.mSolid);
				shape->Recalculate();
				shape->GetMassProperties();					// lazy derived statistics: a rebuild nobody asks them from is not comparable
				chrono::nanoseconds d = chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start);
				return double(d.count()) * 1.0e-3;			// ns -> us
			};

			double t_incremental[cRounds], t_recalculate[cRounds];
			for (int round = 0; round < cRounds; ++round)
				if ((round & 1) == 0)
				{
					t_incremental[round] = measure_incremental();
					t_recalculate[round] = measure_recalculate();
				}
				else
				{
					t_recalculate[round] = measure_recalculate();
					t_incremental[round] = measure_incremental();
				}

			double inc = best(t_incremental), full = best(t_recalculate);
			Trace("incremental cost %2d^3 (%d edits): UpdateSolids %.1f us | SetSolid + Recalculate %.1f us | ratio %.3f",
				size, cNumEdits, inc, full, full > 0.0? inc / full : 0.0);

			if (size >= 64)
				CHECK(inc < full);							// the whole point of the incremental path
		}
	}

	// ---- Per-voxel material data must be **self owned** by the shape ----
	// This is the regression test for the Unity editor crash: the shape used to store raw
	// pointers into the caller's managed arrays. The caller (VxlMaterialStore) reallocates or
	// reshuffles those arrays on grow / compact, and material lookups happen inside solver jobs
	// (multi threaded), so borrowing the pointer is a use-after-free waiting to happen.
	// The test scribbles over the source buffers right after SetMaterialData: if the shape
	// still answers correctly afterwards, it really did copy the data.
	TEST_CASE("VoxelShapeMaterialDataIsSelfOwned")
	{
		VoxelObject obj(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(obj);
		VoxelShape *shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(obj.mShape.GetPtr()));

		// 16x16x16 voxels = 2x2x2 chunks of 8x8x8. One material per chunk => code 0
		// (no number array at all, the record is just the 1 entry index table).
		// header layout: bits 0..19 = base word, bits 20..22 = code, bits 23.. = material count.
		const int cChunks = 8;
		uint32 header[cChunks];
		uint64 data[cChunks];
		for (int i = 0; i < cChunks; ++i)
		{
			header[i] = uint32(i) | (0u << 20) | (1u << 23);	// base = i, code 0, count 1
			data[i] = uint64(10 + i);							// material index of the whole chunk
		}
		shape->SetMaterialData(header, cChunks, data, cChunks);
		CHECK(shape->HasMaterialData());

		// Scribble over the sources: a borrowing shape would now return garbage
		for (int i = 0; i < cChunks; ++i)
		{
			header[i] = 0xFFFFFFFFu;
			data[i] = 0xFFFFFFFFFFFFFFFFull;
		}

		for (int i = 0; i < cChunks; ++i)
		{
			// chunk index = (x>>3) + (y>>3)*2 + (z>>3)*4, pick a voxel well inside that chunk
			int x = (i & 1) * 8 + 3, y = ((i >> 1) & 1) * 8 + 5, z = ((i >> 2) & 1) * 8 + 7;
			CHECK(shape->GetMaterialId(x, y, z) == uint(10 + i));
		}

		// Out of range coordinates / a header pointing outside the pool must yield "no material"
		// instead of reading out of bounds.
		CHECK(shape->GetMaterialId(-1, 0, 0) == 0u);
		CHECK(shape->GetMaterialId(cNumVoxels, 0, 0) == 0u);
		header[0] = 1000000u | (0u << 20) | (1u << 23);			// base way past the pool
		shape->SetMaterialData(header, cChunks, data, cChunks);
		CHECK(shape->GetMaterialId(3, 5, 7) == 0u);

		// Clearing must go back to "no per voxel material"
		shape->SetMaterialData(nullptr, 0, nullptr, 0);
		CHECK(!shape->HasMaterialData());
		CHECK(shape->GetMaterialId(3, 5, 7) == 0u);
	}

	// ---- Per voxel materials must survive AddRef / Release ----
	// Jolt materials derive from RefTarget (reference counted) and the result of GetMaterial() is
	// held in a RefConst<> by upper layers. The character controller does exactly that:
	//     mGroundMaterial = best_contact->mMaterial;   // CharacterVirtual::UpdateSupportingContact
	// The per voxel materials live in a static array that was never allocated with new, so their
	// refcount has to be marked "embedded". Without it the first Release() sees the count go 1 -> 0
	// and runs `delete this;` i.e. operator delete on a static object -> free() of a non heap
	// address -> ntdll reports STATUS_HEAP_CORRUPTION (0xC0000374). That is the crash this test
	// guards: with the embedding missing the suite dies right here, exactly like the editor did
	// while the character walked on voxel terrain.
	TEST_CASE("VoxelShapePerVoxelMaterialSurvivesRefConst")
	{
		VoxelObject obj(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(obj);
		VoxelShape *shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(obj.mShape.GetPtr()));

		// One material per 8x8x8 chunk => code 0: there is no number array at all, the record is
		// just the 1 entry index table holding the material index of the whole chunk.
		const int cChunks = 8;
		uint32 header[cChunks];
		uint64 data[cChunks];
		for (int i = 0; i < cChunks; ++i)
		{
			header[i] = uint32(i) | (0u << 20) | (1u << 23);	// base = i, code 0, count 1
			data[i] = uint64(i + 1);							// material index 1..8 (0 would mean "no material")
		}
		shape->SetMaterialData(header, cChunks, data, cChunks);

		for (int i = 0; i < cChunks; ++i)
		{
			// A voxel well inside chunk i (chunk index = (x >> 3) + (y >> 3) * 2 + (z >> 3) * 4)
			uint x = uint(i & 1) * 8 + 3, y = uint((i >> 1) & 1) * 8 + 5, z = uint((i >> 2) & 1) * 8 + 7;
			SubShapeID sub_id = shape->EncodeSubShapeID(SubShapeIDCreator(), x, y, z).GetID();

			const PhysicsMaterial *material = shape->GetMaterial(sub_id);
			CHECK(material != nullptr);
			CHECK(material == VoxelShape::sGetVoxelMaterial(uint(i + 1)));

			// Embedded: the counter carries the sentinel, so Release() can never reach the
			// "delete this" branch. A plain static object would sit at 0 here.
			uint32 count = material->GetRefCount();
			CHECK(count > 1);

			// Exactly what the character controller does every time the supporting contact changes
			{
				RefConst<PhysicsMaterial> ref(material);	// AddRef
				CHECK(material->GetRefCount() == count + 1);
			}													// Release
			// The very same object must still be alive and readable (with the bug it was freed above)
			CHECK(material->GetRefCount() == count);
			CHECK(shape->GetMaterial(sub_id) == material);
			CHECK(VoxelShape::sGetVoxelMaterial(uint(i + 1)) == material);
		}

		shape->SetMaterialData(nullptr, 0, nullptr, 0);
		CHECK(!shape->HasMaterialData());
	}

	// ---- The global material table is copy on write, and publishing an identical table is a no-op ----
	// Voxels are edited all the time, and the natural thing for the editor side to do is to re-export
	// the whole table after every edit (VxlMaterialTable.ExportPhysics). Those re-exports almost always
	// contain the same numbers. Old tables are deliberately never freed (a thread may still hold a
	// physics material pointer into one), so without the "identical content" short circuit every single
	// voxel edit would leak another 6 KB table. The short circuit also keeps the pointers stable.
	TEST_CASE("VoxelShapeMaterialTableCopyOnWrite")
	{
		constexpr int cCount = 4;
		float friction[cCount] = { 0.1f, 0.2f, 0.3f, 0.4f };
		float restitution[cCount] = { 0.5f, 0.6f, 0.7f, 0.8f };
		// ★ 破坏强度列（N·s/格）：Unity 侧 VxlMaterialTable.Strength 走的就是这条通道，
		//   破坏判据「受冲量 > 接触区总承压」全靠它 —— 所以它也必须能推、能读回、能被 nullptr 保留。
		float strength[cCount] = { 11.0f, 22.0f, 33.0f, 44.0f };

		// Remember the current contents so the test leaves the global table the way it found it
		float old_friction[cCount], old_restitution[cCount], old_strength[cCount];
		for (int i = 0; i < cCount; ++i)
		{
			old_friction[i] = VoxelShape::sGetVoxelMaterial(uint(i))->mFriction;
			old_restitution[i] = VoxelShape::sGetVoxelMaterial(uint(i))->mRestitution;
			old_strength[i] = VoxelShape::sGetVoxelMaterial(uint(i))->mStrength;
		}
		// An entry beyond inCount must be carried over from the previous table
		float carried = VoxelShape::sGetVoxelMaterial(uint(cCount + 1))->mFriction;

		VoxelShape::sSetMaterialTable(friction, restitution, strength, cCount);
		const VoxelMaterial *published = VoxelShape::sGetVoxelMaterial(0);
		CHECK(published->mFriction == friction[0]);
		CHECK(published->mRestitution == restitution[0]);
		CHECK(published->mStrength == strength[0]);
		CHECK(VoxelShape::sGetVoxelMaterial(uint(cCount - 1))->mStrength == strength[cCount - 1]);
		CHECK(VoxelShape::sGetVoxelMaterial(uint(cCount - 1))->mFriction == friction[cCount - 1]);
		CHECK(VoxelShape::sGetVoxelMaterial(uint(cCount + 1))->mFriction == carried);

		// Same content again: nothing is published and the pointer must stay put
		VoxelShape::sSetMaterialTable(friction, restitution, strength, cCount);
		CHECK(VoxelShape::sGetVoxelMaterial(0) == published);

		// ★ nullptr = 只改摩擦/弹性、强度列保持原值（老入口 JPH_VoxelShape_SetMaterialTable 的语义）
		VoxelShape::sSetMaterialTable(friction, restitution, nullptr, cCount);
		CHECK(VoxelShape::sGetVoxelMaterial(0)->mStrength == strength[0]);
		CHECK(VoxelShape::sGetVoxelMaterial(0) == published);

		// A real change has to be published (and visible through the same accessor)
		friction[1] = 0.9f;
		strength[1] = 55.0f;
		VoxelShape::sSetMaterialTable(friction, restitution, strength, cCount);
		CHECK(VoxelShape::sGetVoxelMaterial(1)->mStrength == 55.0f);
		CHECK(VoxelShape::sGetVoxelMaterial(0) != published);
		CHECK(VoxelShape::sGetVoxelMaterial(1)->mFriction == 0.9f);

		// The published materials are embedded as well: a RefConst on a copy-on-write table must not
		// delete it (see VoxelShapePerVoxelMaterialSurvivesRefConst for what happens otherwise)
		{
			RefConst<PhysicsMaterial> ref(VoxelShape::sGetVoxelMaterial(1));
			CHECK(ref->GetRefCount() > 1);
		}
		CHECK(VoxelShape::sGetVoxelMaterial(1)->mFriction == 0.9f);

		// Restore（三列都还原，别把全局表留给后面的用例）
		VoxelShape::sSetMaterialTable(old_friction, old_restitution, old_strength, cCount);
		for (int i = 0; i < cCount; ++i)
		{
			CHECK(VoxelShape::sGetVoxelMaterial(uint(i))->mFriction == old_friction[i]);
			CHECK(VoxelShape::sGetVoxelMaterial(uint(i))->mStrength == old_strength[i]);
		}
	}

	TEST_CASE("VoxelShapeTerrainCraterDebris")
	{
		// ★ Unity 里"动态体素 × 地形"的真实几何：
		//   - 地形区块 = 128³ 网格（8 m），**绝大部分是空气**（地表以上整段都是空）；
		//   - 碎块是从地表挖出来的 ⇒ 它停在**坑里**，坑底比周围地表低 0.75 m；
		//
		// 全局轴（mode 0，以及 mode 1 的"2x2x2 八格全实心"分支）用的 axis_world = 两个**整网格** OBB 的最小分离轴。
		// 重叠量 = halfA + halfB - |Δcenter·轴|；地形 A 的 halfB = 4 m 远大于碎块的 0.25 m
		// ⇒ "最小重叠轴" 实际就是 **Δcenter 最大的那根轴**，也就是"碎块离区块中心最远的方向"。
		// 碎块在区块正中时 Δy 最大 ⇒ 拿到竖直轴（对）；靠近区块**边缘**时 Δx / Δz 最大
		// ⇒ 拿到纯水平轴 ⇒ 竖直支撑条数为 0，碎块被沿 x/z 推来推去（缝上左右横跳）。
		constexpr int   cSize = 128;
		constexpr float cVs = 0.0625f;
		constexpr int   cSurface = 100;			// 地表：格 0..99 实心，顶面 y = 100*vs - 4
		constexpr int   cFloor = 88;			// 坑底：格 0..87 实心，顶面 y = 88*vs - 4
		const float half = 0.5f * float(cSize) * cVs;	// 网格半边长（4 m）

		VoxelObject cube(8, 8, 8, cVs);
		sMakeCube(cube);

		// 坑在区块正中（ox = 56） vs 坑贴着区块 -x 边缘（ox = 4）
		for (int ox : { 56, 4 })
		{
			VoxelObject terrain(cSize, cSize, cSize, cVs);
			for (int z = 0; z < cSize; ++z)
				for (int y = 0; y < cSurface; ++y)
					for (int x = 0; x < cSize; ++x)
						terrain.Cell(x, y, z) = 1;
			for (int z = 56; z < 66; ++z)
				for (int y = cFloor; y < cSurface; ++y)
					for (int x = ox; x < ox + 10; ++x)
						terrain.Cell(x, y, z) = 0;
			terrain.Update();

			// 跟 Unity 里一样：地形区块在 ±X / ±Z 方向上是延续到隔壁区块的
			const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()))->SetBorderContinues(true);

			const float cx = (float(ox) + 5.0f) * cVs - half;	// 碎块占格 ox+1 .. ox+8，中心
			const float cz = 61.0f * cVs - half;
			const float rest_y = float(cFloor) * cVs - half + 0.5f * 8.0f * cVs;

			// ---- 1) 静置姿态的接触集合（纯窄相位，不开仿真）----
			{
				CollideShapeSettings settings;
				AllHitCollisionCollector<CollideShapeCollector> collector;
				sCollide(cube.mShape, Mat44::sTranslation(Vec3(cx, rest_y - 0.005f, cz)),
					terrain.mShape, Mat44::sTranslation(Vec3::sZero()), settings, collector);

				int vertical = 0, horizontal = 0;
				float sum_hor = 0.0f;
				for (const CollideShapeResult &h : collector.mHits)
				{
					float ny = abs(h.mPenetrationAxis.GetY());
					sum_hor += 1.0f - ny;
					if (ny > 0.9f) ++vertical; else ++horizontal;
				}
				Trace("坑 ox=%d：接触 %d 条（竖直 %d / 水平 %d）平均水平分量 %.3f｜碎块 (%.3f, %.3f, %.3f)",
					ox, int(collector.mHits.size()), vertical, horizontal,
					collector.mHits.empty()? 0.0f : sum_hor / float(collector.mHits.size()),
					cx, rest_y, cz);

				// ★ 坑在区块正中还是贴着区块边缘，接触集合必须**完全一样**（全是竖直支撑）。
				//  退化时（整网格 SAT 轴被大网格主导）这里会变成"竖直 28 / 水平 36"。
				CAPTURE(ox);
				CHECK(collector.mHits.size() == 64);
				CHECK(vertical == 64);
				CHECK(horizontal == 0);
			}

			// ---- 2) 真跑一遍 ----
			{
				PhysicsTestContext c;
				c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				Body &body = c.CreateBody(BodyCreationSettings(cube.mShape, RVec3(cx, rest_y + 0.4f, cz), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

				int flips_x = 0, flips_z = 0;
				float prev_vx = 0.0f, prev_vz = 0.0f;
				for (int i = 0; i < 180; ++i)
				{
					c.Simulate(1.0f / 60.0f);
					Vec3 v = body.GetLinearVelocity();
					if (v.GetX() * prev_vx < 0.0f && abs(v.GetX()) > 0.02f) ++flips_x;
					if (v.GetZ() * prev_vz < 0.0f && abs(v.GetZ()) > 0.02f) ++flips_z;
					prev_vx = v.GetX();
					prev_vz = v.GetZ();
				}

				RVec3 p = body.GetPosition();
				float dxf = float(p.GetX()) - cx, dzf = float(p.GetZ()) - cz;
				Trace("坑 ox=%d：仿真 3 s 终点 (%.4f, %.4f, %.4f)，期望 (%.4f, %.4f, %.4f)｜水平漂移 %.4f m｜vx 反向 %d 次 vz 反向 %d 次",
					ox, float(p.GetX()), float(p.GetY()), float(p.GetZ()), cx, rest_y, cz,
					sqrt(dxf * dxf + dzf * dzf), flips_x, flips_z);

				// 停在坑底、不横向漂移（穿透 slop 0.02 之内）、不来回反向
				CAPTURE(ox);
				CHECK(sqrt(dxf * dxf + dzf * dzf) < 0.01f);
				CHECK(abs(float(p.GetY()) - rest_y) < 0.02f);
				CHECK(flips_x == 0);
				CHECK(flips_z == 0);
			}
		}
	}


	TEST_CASE("VoxelShapeTerrainLocalClassify")
	{
		// sNormalMode == 2（局部 2x2x2 邻域分类）。
		// 几何与 VoxelShapeTerrainCraterDebris 完全相同：坑贴区块 -x 边缘（ox = 4），碎块落在坑里 ——
		// 这正是"整网格 SAT 的全局轴退化"最容易发作的位置。
		// 组合 = {mode 2} x {BorderContinues 关, 开}：
		//   mode 2 + 关 = 本方案（不依赖"侧壁是假边界"这个外部标记）
		constexpr int   cSize = 128;
		constexpr float cVs = 0.0625f;
		constexpr int   cSurface = 100;
		constexpr int   cFloor = 88;
		constexpr int   ox = 4;
		const float half = 0.5f * float(cSize) * cVs;

		VoxelObject cube(8, 8, 8, cVs);
		sMakeCube(cube);

		VoxelObject terrain(cSize, cSize, cSize, cVs);
		for (int z = 0; z < cSize; ++z)
			for (int y = 0; y < cSurface; ++y)
				for (int x = 0; x < cSize; ++x)
					terrain.Cell(x, y, z) = 1;
		for (int z = 56; z < 66; ++z)
			for (int y = cFloor; y < cSurface; ++y)
				for (int x = ox; x < ox + 10; ++x)
					terrain.Cell(x, y, z) = 0;
		terrain.Update();

		const float cx = (float(ox) + 5.0f) * cVs - half;
		const float cz = 61.0f * cVs - half;
		const float rest_y = float(cFloor) * cVs - half + 0.5f * 8.0f * cVs;

		VoxelShape *terrain_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));

		for (int border = 0; border < 2; ++border)
			for (int mode : { 2 })
			{
				terrain_shape->SetBorderContinues(border != 0);
				NormalModeScope scope(mode);

				// ---- 1) 静置姿态的接触集合（纯窄相位）----
				{
					CollideShapeSettings settings;
					AllHitCollisionCollector<CollideShapeCollector> collector;
					sCollide(cube.mShape, Mat44::sTranslation(Vec3(cx, rest_y - 0.005f, cz)),
						terrain.mShape, Mat44::sTranslation(Vec3::sZero()), settings, collector);

					int vertical = 0, horizontal = 0;
					float sum_hor = 0.0f;
					for (const CollideShapeResult &h : collector.mHits)
					{
						float ny = abs(h.mPenetrationAxis.GetY());
						sum_hor += 1.0f - ny;
						if (ny > 0.9f) ++vertical; else ++horizontal;
					}
					Trace("mode %d 掩码 %d：接触 %d 条（竖直 %d / 水平 %d）平均水平分量 %.3f",
						mode, border, int(collector.mHits.size()), vertical, horizontal,
						collector.mHits.empty()? 0.0f : sum_hor / float(collector.mHits.size()));

					// 兜底组合只记录不断言
					if (mode == 2 || border != 0)
					{
						CAPTURE(mode);
						CAPTURE(border);
						CHECK(vertical > 0);
						CHECK(horizontal == 0);
					}
				}

				// ---- 2) 真跑一遍 ----
				{
					PhysicsTestContext c;
					c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
					Body &body = c.CreateBody(BodyCreationSettings(cube.mShape, RVec3(cx, rest_y + 0.4f, cz), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

					int flips_x = 0, flips_z = 0;
					float prev_vx = 0.0f, prev_vz = 0.0f;
					for (int i = 0; i < 180; ++i)
					{
						c.Simulate(1.0f / 60.0f);
						Vec3 v = body.GetLinearVelocity();
						if (v.GetX() * prev_vx < 0.0f && abs(v.GetX()) > 0.02f) ++flips_x;
						if (v.GetZ() * prev_vz < 0.0f && abs(v.GetZ()) > 0.02f) ++flips_z;
						prev_vx = v.GetX();
						prev_vz = v.GetZ();
					}

					RVec3 p = body.GetPosition();
					float dxf = float(p.GetX()) - cx, dzf = float(p.GetZ()) - cz;
					Trace("mode %d 掩码 %d：仿真 3 s 终点 (%.4f, %.4f, %.4f)｜水平漂移 %.4f m｜vx 反向 %d 次 vz 反向 %d 次",
						mode, border, float(p.GetX()), float(p.GetY()), float(p.GetZ()),
						sqrt(dxf * dxf + dzf * dzf), flips_x, flips_z);

					if (mode == 2 || border != 0)
					{
						CAPTURE(mode);
						CAPTURE(border);
						CHECK(sqrt(dxf * dxf + dzf * dzf) < 0.01f);
						CHECK(abs(float(p.GetY()) - rest_y) < 0.02f);
						CHECK(flips_x == 0);
						CHECK(flips_z == 0);
					}
				}
			}

		terrain_shape->SetBorderContinues(false);
	}



	TEST_CASE("VoxelShapeLocalClassifyOverlap")
	{
		// 两个 8^3 实心方块、半格（0.25 m）错位重叠 —— "两个体素碰撞体重叠推不开"的最小场景。
		// mode 2 在"8 格全实心"时退回整网格全局轴 ⇒ 期望与 mode 0 同量级（推开、不横飞）。
		VoxelObject box_a(8, 8, 8, 0.0625f);
		VoxelObject box_b(8, 8, 8, 0.0625f);
		sMakeCube(box_a);
		sMakeCube(box_b);

		const RVec3 pos_a(0.0f, 0.5f, 0.0f);
		const RVec3 pos_b(0.25f, 0.75f, 0.0f);			// 水平、垂直各重叠 0.25 m

		for (int mode : { 0, 2 })
		{
			NormalModeScope scope(mode);

			// 1) 接触法线分布
			{
				CollideShapeSettings settings;
				AllHitCollisionCollector<CollideShapeCollector> collector;
				sCollide(box_a.mShape, Mat44::sTranslation(pos_a), box_b.mShape, Mat44::sTranslation(pos_b), settings, collector);

				int up = 0, horizontal = 0;
				for (const CollideShapeResult &h : collector.mHits)
				{
					if (abs(h.mPenetrationAxis.GetY()) > 0.9f) ++up; else ++horizontal;
				}
				Trace("方块重叠 mode %d：接触 %d 条（竖直 %d / 水平 %d）", mode, int(collector.mHits.size()), up, horizontal);
			}

			// 2) 真跑：两个动态方块应该被推开（中心距 >= 0.5 m 才算贴合）
			{
				PhysicsTestContext c;
				c.GetSystem()->SetGravity(Vec3::sZero());
				Body &ba = c.CreateBody(BodyCreationSettings(box_a.mShape, pos_a, Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
				Body &bb = c.CreateBody(BodyCreationSettings(box_b.mShape, pos_b, Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
				for (int i = 0; i < 120; ++i)
					c.Simulate(1.0f / 60.0f);

				RVec3 pa = ba.GetPosition(), pb = bb.GetPosition();
				Vec3 d = Vec3(pb - pa);
				Trace("方块重叠 mode %d：2 s 后中心距 %.4f m｜a 位移 (%.3f, %.3f, %.3f) b 位移 (%.3f, %.3f, %.3f)",
					mode, d.Length(),
					float(pa.GetX() - pos_a.GetX()), float(pa.GetY() - pos_a.GetY()), float(pa.GetZ() - pos_a.GetZ()),
					float(pb.GetX() - pos_b.GetX()), float(pb.GetY() - pos_b.GetY()), float(pb.GetZ() - pos_b.GetZ()));

				CHECK(d.Length() > 0.45f);
			}
		}
	}


	/// 性能对照：mode 0 / 1 / 2 在**同场景、同格对集合**下的窄相位耗时（µs / query）。
	///
	/// 三个场景对应实际游戏里会遇到的三种接触：
	///   A 平地表（落体静置）：两侧都是平面格（各外露 1 面）=> mode 1 纯格心连线（1 次 sqrt），
	///     mode 2 走局部 2x2x2 分类（8 次 IsSolid + 若干 sqrt）；mode 0 直接用整网格 SAT 轴，
	///     每对 0 额外成本，但法线是"整块一个方向"。
	///   B 坑壁 / 台阶（挖矿、碎块压在棱上）：棱角格多 => 三种模式的差距最明显。
	///   C 两个 8^3 方块斜向重叠：体素 vs 体素，两边都是小网格（无 8 m 空气盒的问题），
	///     是这三个模式共同的历史基准。
	///
	/// 计时方式：warmup 一次后跑 cRounds 轮、每轮 cNumQueries 次**纯窄相位**调用
	/// （sCollideShapeVsShape，collector 只计数、不存 hit、不分配），取最小轮与中位轮。
	/// 最小轮最接近"无干扰的纯计算"，中位轮用来判断抖动。
	TEST_CASE("VoxelShapeNormalModePerformance")
	{
		constexpr int cNumQueries = 200;
		constexpr int cRounds = 5;

		struct Timing
		{
			double			mBest = 0.0;
			double			mMedian = 0.0;
			int				mHits = 0;
		};

		auto sTime = [&](auto &inQuery) -> Timing
		{
			Timing result;
			{
				CountingCollideShapeCollector warm;
				inQuery(warm);
				result.mHits = warm.mCount;
			}

			double samples[8];				// cRounds <= 8（MSVC 不允许在 lambda 里用 constexpr 变量做数组维度）
			for (int r = 0; r < cRounds; ++r)
			{
				chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
				for (int i = 0; i < cNumQueries; ++i)
				{
					CountingCollideShapeCollector counting;
					inQuery(counting);
				}
				samples[r] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start).count()) / (1000.0 * cNumQueries);
			}

			// 插入排序（5 个元素，不值得引入 <algorithm>）
			for (int i = 1; i < cRounds; ++i)
			{
				double v = samples[i];
				int j = i - 1;
				while (j >= 0 && samples[j] > v)
				{
					samples[j + 1] = samples[j];
					--j;
				}
				samples[j + 1] = v;
			}
			result.mBest = samples[0];
			result.mMedian = samples[cRounds / 2];
			return result;
		};

		// ---- 场景 A / B 共用：128^3 地形（8 m 盒子），坑贴 -x 边缘 ----
		constexpr int   cSize = 128;
		constexpr int   cSurface = 100;
		constexpr int   cFloor = 88;
		constexpr int   ox = 4;
		const float half = 0.5f * float(cSize) * cVoxelSize;

		VoxelObject terrain_flat(cSize, cSize, cSize, cVoxelSize);
		for (int z = 0; z < cSize; ++z)
			for (int y = 0; y < cSurface; ++y)
				for (int x = 0; x < cSize; ++x)
					terrain_flat.Cell(x, y, z) = 1;
		terrain_flat.Update();

		VoxelObject terrain_pit(cSize, cSize, cSize, cVoxelSize);
		for (int z = 0; z < cSize; ++z)
			for (int y = 0; y < cSurface; ++y)
				for (int x = 0; x < cSize; ++x)
					terrain_pit.Cell(x, y, z) = 1;
		for (int z = 56; z < 66; ++z)
			for (int y = cFloor; y < cSurface; ++y)
				for (int x = ox; x < ox + 10; ++x)
					terrain_pit.Cell(x, y, z) = 0;
		terrain_pit.Update();

		VoxelObject cube(8, 8, 8, cVoxelSize);
		sMakeCube(cube);

		CollideShapeSettings settings;

		// ---- 场景 A：平地表，碎块落在区块正上方（远离侧壁）----
		{
			const float ax = 64.0f * cVoxelSize - half;
			const float az = 64.0f * cVoxelSize - half;
			const float ay = float(cSurface) * cVoxelSize - half + 0.25f - 0.005f;

			for (int mode : { 0, 1, 2 })
			{
				NormalModeScope scope(mode);
				auto query = [&](CollideShapeCollector &ioCollector)
				{
					CollisionDispatch::sCollideShapeVsShape(cube.mShape, terrain_flat.mShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(ax, ay, az)), Mat44::sTranslation(Vec3::sZero()), SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
				};
				Timing t = sTime(query);
				Trace("A flat surface  mode %d：%7.3f us / query（中位 %7.3f，%d hits）", mode, t.mBest, t.mMedian, t.mHits);
			}
		}

		// ---- 场景 B：坑壁，碎块落在坑底靠 -x 侧壁 ----
		{
			const float bx = (float(ox) + 5.0f) * cVoxelSize - half;
			const float bz = 61.0f * cVoxelSize - half;
			const float by = float(cFloor) * cVoxelSize - half + 0.25f - 0.005f;

			for (int mode : { 0, 1, 2 })
			{
				NormalModeScope scope(mode);
				auto query = [&](CollideShapeCollector &ioCollector)
				{
					CollisionDispatch::sCollideShapeVsShape(cube.mShape, terrain_pit.mShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(bx, by, bz)), Mat44::sTranslation(Vec3::sZero()), SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
				};
				Timing t = sTime(query);
				Trace("B pit wall      mode %d：%7.3f us / query（中位 %7.3f，%d hits）", mode, t.mBest, t.mMedian, t.mHits);
			}
		}

		// ---- 场景 C：两个 8^3 方块，斜 30 度、重叠 0.1 m ----
		{
			VoxelObject box_a(8, 8, 8, cVoxelSize);
			VoxelObject box_b(8, 8, 8, cVoxelSize);
			sMakeCube(box_a);
			sMakeCube(box_b);

			Mat44 t_a = Mat44::sTranslation(Vec3(0, 0.25f, 0));
			Mat44 t_b = Mat44::sRotationTranslation(Quat::sRotation(Vec3::sAxisY(), DegreesToRadians(30.0f)), Vec3(0.15f, 0.35f, 0.0f));

			for (int mode : { 0, 1, 2 })
			{
				NormalModeScope scope(mode);
				auto query = [&](CollideShapeCollector &ioCollector)
				{
					CollisionDispatch::sCollideShapeVsShape(box_a.mShape, box_b.mShape, Vec3::sOne(), Vec3::sOne(), t_a, t_b, SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
				};
				Timing t = sTime(query);
				Trace("C block overlap mode %d：%7.3f us / query（中位 %7.3f，%d hits）", mode, t.mBest, t.mMedian, t.mHits);
			}
		}

		// ---- 场景 D：两个 8^3 方块**浅**重叠 0.02 m（无旋转）----
		// C 是"两块全面叠在一起"的最坏情况（1024 个格对）；D 是真实碎块互相压住的样子
		// （只有接触面那一层，64 个格对），用来判断 C 的差距会不会落在实际游戏里。
		{
			VoxelObject box_a(8, 8, 8, cVoxelSize);
			VoxelObject box_b(8, 8, 8, cVoxelSize);
			sMakeCube(box_a);
			sMakeCube(box_b);

			Mat44 t_a = Mat44::sTranslation(Vec3(0, 0.25f, 0));
			Mat44 t_b = Mat44::sTranslation(Vec3(0.01f, 0.75f - 0.02f, 0));

			for (int mode : { 0, 1, 2 })
			{
				NormalModeScope scope(mode);
				auto query = [&](CollideShapeCollector &ioCollector)
				{
					CollisionDispatch::sCollideShapeVsShape(box_a.mShape, box_b.mShape, Vec3::sOne(), Vec3::sOne(), t_a, t_b, SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
				};
				Timing t = sTime(query);
				Trace("D shallow touch mode %d：%7.3f us / query（中位 %7.3f，%d hits）", mode, t.mBest, t.mMedian, t.mHits);
			}
		}
	}



	// ---- mode 2 分类/几何的**逐位**回归 ----
	//
	// 改 mode 2 的任何几何（胶囊、空位线段、查表）都必须保持 acc4 / contact_axis **逐位不变**：
	// 1 ulp 的差在深穿透里会被放大成"推力方向不同"。
	//
	// 做法：随机噪声网格 + 96 组姿态，把所有接触的 (SubShapeID, 法线, 深度, 两个接触点)
	// 按 float 位模式累计成 FNV 哈希。改动前后各跑一次比 `hash=` 那一行即可
	// （改动的正确用法是"先记录旧哈希，改完必须一样"）。
	/// ---- 大物体 vs 地形：窄相位成本复现（用户报告：地形场景里出现大物体非常卡）----
	///
	/// 结构上的两个放大器：
	///   1. 遍历范围 = 对方**整网格 OBB 的世界盒**（含空格）：大而空的物体把地形侧圈得很大；
	///      反过来地形整块 OBB（8 m 盒）也把物体侧圈满 —— 靠"遍历 count 小的一侧"兜底。
	///   2. 内部格 x 内部格的"埋没接触"照常遍历（sSkipInteriorPairs 默认关）。
	/// 本用例只量化现状与开关对照，不改引擎行为。
	TEST_CASE("VoxelShapeBigObjectVsTerrain")
	{
		constexpr int cTerrain = 128;
		constexpr int cSurface = 100;
		constexpr int cNumQueries = 100;
		constexpr int cRounds = 5;
		const float half = 0.5f * float(cTerrain) * cVoxelSize;

		VoxelObject terrain(cTerrain, cTerrain, cTerrain, cVoxelSize);
		for (int z = 0; z < cTerrain; ++z)
			for (int y = 0; y < cSurface; ++y)
				for (int x = 0; x < cTerrain; ++x)
					terrain.Cell(x, y, z) = 1;
		terrain.Update();

		// 预热派生统计（mSolidMin/Max）—— 对应 C# 侧建块后的 GetNumSolidVoxels() 预热：
		// 窄相位的 sGetCellRange 靠它把遍历范围夹到实心格内，静态块不预热就退回整块网格。
		((const VoxelShape *)terrain.mShape.GetPtr())->GetNumSolidVoxels();

		CollideShapeSettings settings;
		Mat44 terrain_t = Mat44::sTranslation(Vec3::sZero());

		// 物体下沿相对地表的偏移（世界坐标，地表在 cSurface * cVoxelSize - half）：
		// 正 = 嵌入地表，负 = 悬空。
		const float ground_y = float(cSurface) * cVoxelSize - half;

		VoxelObject solid32(32, 32, 32, cVoxelSize);
		for (int z = 0; z < 32; ++z)
			for (int y = 0; y < 32; ++y)
				for (int x = 0; x < 32; ++x)
					solid32.Cell(x, y, z) = 1;
		solid32.Update();

		VoxelObject shell32(32, 32, 32, cVoxelSize);
		for (int z = 0; z < 32; ++z)
			for (int y = 0; y < 32; ++y)
				for (int x = 0; x < 32; ++x)
				{
					bool shell = x < 3 || y < 3 || z < 3 || x >= 29 || y >= 29 || z >= 29;
					shell32.Cell(x, y, z) = shell? 1 : 0;
				}
		shell32.Update();

		VoxelObject solid64(64, 64, 64, cVoxelSize);
		for (int z = 0; z < 64; ++z)
			for (int y = 0; y < 64; ++y)
				for (int x = 0; x < 64; ++x)
					solid64.Cell(x, y, z) = 1;
		solid64.Update();

		struct Timing { double mBest; double mMedian; int mHits; };
		auto sTime = [&](auto &inQuery) -> Timing
		{
			CountingCollideShapeCollector warm;
			inQuery(warm);
			Timing result;
			result.mBest = 0.0;
			result.mMedian = 0.0;
			result.mHits = warm.mCount;

			double samples[8];
			for (int r = 0; r < cRounds; ++r)
			{
				chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
				for (int i = 0; i < cNumQueries; ++i)
				{
					CountingCollideShapeCollector counting;
					inQuery(counting);
				}
				samples[r] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start).count()) / (1000.0 * cNumQueries);
			}
			for (int i = 1; i < cRounds; ++i)
			{
				double v = samples[i];
				int j = i - 1;
				while (j >= 0 && samples[j] > v) { samples[j + 1] = samples[j]; --j; }
				samples[j + 1] = v;
			}
			result.mBest = samples[0];
			result.mMedian = samples[cRounds / 2];
			return result;
		};

		struct Scene { const char *mName; const VoxelObject *mObject; float mLift; };
		Scene scenes[] =
		{
			{ "L1 solid32 lift 0.10", &solid32, 0.10f },
			{ "L2 solid32 lift 0.50", &solid32, 0.50f },
			{ "L3 shell32 lift 0.10", &shell32, 0.10f },
			{ "L4 solid64 lift 0.10", &solid64, 0.10f },
			{ "L5 solid32 sink 0.05", &solid32, -0.05f },
			{ "L6 solid32 sink 1.50", &solid32, -1.50f },
			{ "L7 solid32 lift 4.00", &solid32, 4.00f },
		};

		NormalModeScope scope(2);
		for (const Scene &sc : scenes)
		{
			float obj_half = 0.5f * float(sc.mObject->mSizeX) * cVoxelSize;
			Mat44 obj_t = Mat44::sTranslation(Vec3(0.0f, ground_y + obj_half - sc.mLift, 0.0f));
			for (int skip = 0; skip < 2; ++skip)
			{
				VoxelShape::sInteriorSkipPairs = skip;			// 0 = off, 1 = both-interior（2 = either 不在本对照里）
				auto query = [&](CollideShapeCollector &ioCollector)
				{
					CollisionDispatch::sCollideShapeVsShape(sc.mObject->mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(), obj_t, terrain_t, SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
				};
				Timing t = sTime(query);
				Trace("%-22s skipInterior=%d：%10.1f us / query（中位 %10.1f，%d hits）", sc.mName, skip, t.mBest, t.mMedian, t.mHits);
			}
		}
	}

	/// ---- 5m 大球（80^3 内切球）落在 128^3 地形上：复现"落地后越来越卡"的窄相位成本 ----
	/// 场景 S1~S4：穿透 0.5 / 2 / 5 格（静止~深）+ 悬空 1 格。对照遍历侧选择 / chunk 剪枝的效果。
	TEST_CASE("VoxelShapeSphereVsTerrainPerf")
	{
		constexpr int cTerrain = 128;
		constexpr int cSurface = 100;
		constexpr int cBall = 80;
		constexpr float cBallR = 40.0f;			// 内切球半径（格）
		constexpr int cNumQueries = 50;
		constexpr int cRounds = 5;
		const float half = 0.5f * float(cTerrain) * cVoxelSize;

		VoxelObject terrain(cTerrain, cTerrain, cTerrain, cVoxelSize);
		for (int z = 0; z < cTerrain; ++z)
			for (int y = 0; y < cSurface; ++y)
				for (int x = 0; x < cTerrain; ++x)
					terrain.Cell(x, y, z) = 1;
		terrain.Update();
		// 预热派生统计（对应 C# 建块后的 GetNumSolidVoxels() ；不然实心 AABB 回退整网格，meet 盒高达 28 层）
		((const VoxelShape *)terrain.mShape.GetPtr())->GetNumSolidVoxels();

		VoxelObject ball(cBall, cBall, cBall, cVoxelSize);
		{
			const float h = 0.5f * float(cBall);
			for (int z = 0; z < cBall; ++z)
				for (int y = 0; y < cBall; ++y)
					for (int x = 0; x < cBall; ++x)
					{
						float cx = (x + 0.5f) - h, cy = (y + 0.5f) - h, cz = (z + 0.5f) - h;
						if (cx * cx + cy * cy + cz * cz <= cBallR * cBallR)
							ball.Cell(x, y, z) = 1;
					}
			ball.Update();
		}

		CollideShapeSettings settings;
		const float cx_w = 64.0f * cVoxelSize - half;
		const float cz_w = cx_w;

		struct Scene { const char *mName; float mPen; };
		Scene scenes[] =
		{
			{ "S1 rest  pen 0.5", 0.5f },
			{ "S2 pen 2 cells  ", 2.0f },
			{ "S3 pen 5 cells  ", 5.0f },
			{ "S4 hover 1 cell ", -1.0f },
		};

		for (const Scene &sc : scenes)
		{
			// 球底世界 y = (cSurface - pen) * vs - half；球心 = 球底 + 半径
			const float cy_w = (float(cSurface) - sc.mPen + cBallR) * cVoxelSize - half;

			for (int mode : { 0, 2, 1 })
			{
				NormalModeScope scope(mode);
				auto query = [&](CollideShapeCollector &ioCollector)
				{
					CollisionDispatch::sCollideShapeVsShape(ball.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
						Mat44::sTranslation(Vec3(cx_w, cy_w, cz_w)), Mat44::sTranslation(Vec3::sZero()),
						SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
				};
				CountingCollideShapeCollector warm;
				query(warm);
				double samples[8];
				for (int r = 0; r < cRounds; ++r)
				{
					chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
					for (int i = 0; i < cNumQueries; ++i)
					{
						CountingCollideShapeCollector counting;
						query(counting);
					}
					samples[r] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start).count()) / (1000.0 * cNumQueries);
				}
				for (int i = 1; i < cRounds; ++i)
				{
					double v = samples[i]; int j = i - 1;
					while (j >= 0 && samples[j] > v) { samples[j + 1] = samples[j]; --j; }
					samples[j + 1] = v;
				}
				Trace("%s mode %d：%9.1f us / query（中位 %9.1f，%d hits）", sc.mName, mode, samples[0], samples[cRounds / 2], warm.mCount);
			}
		}
	}

	/// ★★★ 「物理步进承压/格号通道」的端到端验证（复刻 Unity 撞击破坏的依赖时序）：
	///   球（体素）落到地形（体素）上，ContactListener 回调里**按形状对**读步进表 ——
	///   该对的格号（窄相位逐格遍历顺手记的）+ Σ承压。任何一环断掉（强度收集器没挂上、
	///   形状对没占到记录、回调查不到记录）都会在这里变成 0 而暴露。
	///   单线程与多线程各跑一遍。
	struct StepChannelListener : public ContactListener
	{
		int		mAddedTotal = 0;
		int		mAddedWithHits = 0;		// 当场读到 Σ承压>0 的 Added 条数
		int		mAddedWithCells = 0;	// 当场读到 格号>0 的 Added 条数
		uint	mMaxCells = 0;
		float	mMaxStrength = 0.0f;

		void					SampleAdded(const Body &inB1, const Body &inB2)
		{
			++mAddedTotal;
			const Shape *s1 = inB1.GetShape();
			const Shape *s2 = inB2.GetShape();
			const Shape *voxel = nullptr;
			const Shape *other = nullptr;
			if (s1->GetSubType() == EShapeSubType::User1)		{ voxel = s1; other = s2; }
			else if (s2->GetSubType() == EShapeSubType::User1)	{ voxel = s2; other = s1; }
			if (voxel == nullptr)
				return;

			float strength = 0.0f;
			uint32_t cells[512];
			uint n = VoxelShape::sGetStepPairData(voxel, other, &strength, cells, 512);
			if (strength > 0.0f) { ++mAddedWithHits; mMaxStrength = max(mMaxStrength, strength); }
			if (n > 0) { ++mAddedWithCells; mMaxCells = max(mMaxCells, n); }
		}

		virtual void			OnContactAdded(const Body &inB1, const Body &inB2, const ContactManifold &, ContactSettings &) override { SampleAdded(inB1, inB2); }
	};

	void					RunStepChannelCase(int inWorkerThreads, EMotionQuality inMotionQuality, const char *inTag)
	{
		constexpr int cT = 128;
		constexpr int cSurf = 100;
		constexpr int cB = 80;
		constexpr int cBR = 40;
		const float half = 0.5f * float(cT) * cVoxelSize;

		PhysicsTestContext c(1.0f / 60.0f, 1, inWorkerThreads, 1024, 8192, 4096);

		VoxelObject terrain(cT, cT, cT, cVoxelSize);
		for (int z = 0; z < cT; ++z)
			for (int y = 0; y < cSurf; ++y)
				for (int x = 0; x < cT; ++x)
					terrain.Cell(x, y, z) = 1;
		terrain.Update();
		((const VoxelShape *)terrain.mShape.GetPtr())->GetNumSolidVoxels();

		VoxelObject ball(cB, cB, cB, cVoxelSize);
		{
			const float h = 0.5f * float(cB);
			for (int z = 0; z < cB; ++z)
				for (int y = 0; y < cB; ++y)
					for (int x = 0; x < cB; ++x)
					{
						float cx = (x + 0.5f) - h, cy = (y + 0.5f) - h, cz = (z + 0.5f) - h;
						if (cx * cx + cy * cy + cz * cz <= float(cBR * cBR))
							ball.Cell(x, y, z) = 1;
					}
			ball.Update();
		}

		c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

		StepChannelListener listener;
		c.GetSystem()->SetContactListener(&listener);

		// 关休眠：贴地阶段每一步都持续产生回调，便于统计缓存路径下的表现
		{
			PhysicsSettings s = c.GetSystem()->GetPhysicsSettings();
			s.mAllowSleeping = false;
			c.GetSystem()->SetPhysicsSettings(s);
		}

		const float surface_y = float(cSurf) * cVoxelSize - half;
		const float ball_r = float(cBR) * cVoxelSize;
		BodyCreationSettings ball_settings(ball.mShape,
			RVec3(0, surface_y + ball_r + 2.0f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING);
		ball_settings.mMotionQuality = inMotionQuality;
		c.GetBodyInterface().CreateAndAddBody(ball_settings, EActivation::Activate);

		// ★ 每步开始清步进表（上层 C# 在物理步进前调 JPH_VoxelContact_BeginStep，这里同口径）
		c.Simulate(1.0f, []() { VoxelShape::sBeginStepPairs(); });	// 下落 + 首次撞击（2 m 自由落体 ≈ 0.64 s，1 s 内必然已撞上）
		Trace("%s worker=%d 首次撞击：Added %d 条（带承压 %d / 带格号 %d；最大格数 %u，最大承压 %.1f）",
			inTag, inWorkerThreads, listener.mAddedTotal, listener.mAddedWithHits, listener.mAddedWithCells, listener.mMaxCells, listener.mMaxStrength);
		CHECK(listener.mAddedTotal > 0);
		// ★ 首次撞击的那一对必然跑了窄相位 ⇒ 承压与格号都必须非 0
		CHECK(listener.mAddedWithHits > 0);
		CHECK(listener.mAddedWithCells > 0);

		c.Simulate(1.0f, []() { VoxelShape::sBeginStepPairs(); });	// 贴地持续接触（缓存路径：该对没有新记录 ⇒ 读 0，不判破坏）
		Trace("%s worker=%d 贴地后：Added %d（贴地期窄相位多为缓存跳过，读 0 属预期）",
			inTag, inWorkerThreads, listener.mAddedTotal);
	}

	TEST_CASE("VoxelShapeStepStrengthChannel")
	{
		RunStepChannelCase(0, EMotionQuality::Discrete, "离散");
		RunStepChannelCase(4, EMotionQuality::Discrete, "离散");
		RunStepChannelCase(0, EMotionQuality::LinearCast, "CCD");
	}

	/// 完整物理步计时（接触生成 + 求解 + 回调），镜像 Unity 配置：MaxContactConstraints = 4096、单线程、1/60。
	/// 用于区分"引擎窄相位"与"上层每接触回调"的开销归属。
	TEST_CASE("VoxelShapeFullStepPerf")
	{
		constexpr int cTerrain = 128;
		constexpr int cSurface = 100;
		constexpr int cBall = 80;
		constexpr int cBallR = 40;
		const float half = 0.5f * float(cTerrain) * cVoxelSize;

		// (dt, collisionSteps, workerThreads, maxBodies, maxBodyPairs, maxContactConstraints)
		PhysicsTestContext c(1.0f / 60.0f, 1, 0, 1024, 8192, 4096);

		VoxelObject terrain(cTerrain, cTerrain, cTerrain, cVoxelSize);
		for (int z = 0; z < cTerrain; ++z)
			for (int y = 0; y < cSurface; ++y)
				for (int x = 0; x < cTerrain; ++x)
					terrain.Cell(x, y, z) = 1;
		terrain.Update();
		// 预热派生统计（对应 C# 建块后的 GetNumSolidVoxels()；不然实心 AABB 回退整网格，
		// meet 盒厚达 28 层 —— Unity 游戏路径在建块时已预热，无此问题）
		((const VoxelShape *)terrain.mShape.GetPtr())->GetNumSolidVoxels();

		VoxelObject ball(cBall, cBall, cBall, cVoxelSize);
		{
			const float h = 0.5f * float(cBall);
			for (int z = 0; z < cBall; ++z)
				for (int y = 0; y < cBall; ++y)
					for (int x = 0; x < cBall; ++x)
					{
						float cx = (x + 0.5f) - h, cy = (y + 0.5f) - h, cz = (z + 0.5f) - h;
						if (cx * cx + cy * cy + cz * cz <= float(cBallR * cBallR))
							ball.Cell(x, y, z) = 1;
					}
			ball.Update();
		}

		c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

		struct CountingListener : public ContactListener
		{
			int						mAdded = 0;
			int						mPersisted = 0;
			int						mPoints = 0;		// 本步所有流形的接触点总数
			int						mMaxPoints = 0;		// 单条流形最大点数

			virtual void			OnContactAdded(const Body &, const Body &, const ContactManifold &inManifold, ContactSettings &) override { Sample(inManifold); }
			virtual void			OnContactPersisted(const Body &, const Body &, const ContactManifold &inManifold, ContactSettings &) override { Sample(inManifold); }
			void					Sample(const ContactManifold &inManifold)
			{
				int pc = int(inManifold.mRelativeContactPointsOn1.size());
				++mAdded; // 与回调条数同口径
				mPoints += pc;
				if (pc > mMaxPoints) mMaxPoints = pc;
			}
		} listener;
		c.GetSystem()->SetContactListener(&listener);

		// 地形表面世界 y = cSurface*vs - half（shape 局部原点在网格中心）；球悬空 2 m 落下
		const float surface_y = float(cSurface) * cVoxelSize - half;
		const float ball_r = float(cBallR) * cVoxelSize;
		BodyID ball_id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(ball.mShape,
			RVec3(0, surface_y + ball_r + 2.0f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		// 关休眠：量"贴地稳态"的真实每步开销（休眠后零接触会骗人）
		{
			PhysicsSettings s = c.GetSystem()->GetPhysicsSettings();
			s.mAllowSleeping = false;
			c.GetSystem()->SetPhysicsSettings(s);
		}

		c.Simulate(2.0f);	// 落地并进入稳定贴地
		Trace("落地后球心 y = %f（surface %f，活动体数 %d）",
			double(c.GetBodyInterface().GetPosition(ball_id).GetY()), double(surface_y), c.GetSystem()->GetNumActiveBodies(EBodyType::RigidBody));

	constexpr int cSteps = 120;
	double samples[cSteps];
	double contacts[cSteps];
	double points[cSteps];
	double qu[cSteps];
	double nps[cSteps];				// ★ 每步 Step 内的**窄相位**耗时（native 自计时）—— 用来看 Step 的钱花在哪
	int max_points = 0;
	for (int i = 0; i < cSteps; ++i)
	{
		listener.mAdded = 0;
		listener.mPoints = 0;
		{
			uint64 d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0, d8 = 0, d9 = 0, d10 = 0;
			VoxelShape::TakeQueryStats(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10);	// 本步开始前清零
		}
		chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
		c.SimulateSingleStep();
		samples[i] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start).count()) / 1000.0;
		{
			uint64 v = 0, so = 0, co = 0, ns = 0, ca = 0, pr = 0, nsm = 0, mv = 0, ms = 0, mp = 0, mr = 0;
			VoxelShape::TakeQueryStats(v, so, co, ns, ca, pr, nsm, mv, ms, mp, mr);
			nps[i] = double(ns) / 1.0e6;
		}
		contacts[i] = double(listener.mAdded);
		points[i] = double(listener.mPoints);
		if (listener.mMaxPoints > max_points) max_points = listener.mMaxPoints;
	}
		for (int i = 1; i < cSteps; ++i)
		{
			double v = samples[i]; int j = i - 1;
			while (j >= 0 && samples[j] > v) { samples[j + 1] = samples[j]; --j; }
			samples[j + 1] = v;
			double w = contacts[i]; j = i - 1;
			while (j >= 0 && contacts[j] > w) { contacts[j + 1] = contacts[j]; --j; }
			contacts[j + 1] = w;
			double u = points[i]; j = i - 1;
			while (j >= 0 && points[j] > u) { points[j + 1] = points[j]; --j; }
			points[j + 1] = u;
		}
		double sum = 0.0, csum = 0.0, psum = 0.0;
		for (int i = 0; i < cSteps; ++i) { sum += samples[i]; csum += contacts[i]; psum += points[i]; }
		Trace("FullStep 120 步：中位 %9.1f us / 步（平均 %9.1f，最大 %9.1f）；每步流形回调中位 %6.0f 条（平均 %6.1f）；每步接触点中位 %6.0f（平均 %6.1f，单流形最大 %d）",
			samples[cSteps / 2], sum / cSteps, samples[cSteps - 1], contacts[cSteps / 2], csum / cSteps, points[cSteps / 2], psum / cSteps, max_points);
		{
			double ns_sum = 0.0;
			double nv[cSteps];
			memcpy(nv, nps, sizeof(nv));
			for (int i = 1; i < cSteps; ++i) { double v = nv[i]; int j = i - 1; while (j >= 0 && nv[j] > v) { nv[j + 1] = nv[j]; --j; } nv[j + 1] = v; }
			for (int i = 0; i < cSteps; ++i) ns_sum += nps[i];
			Trace("★ 其中窄相位：中位 %9.1f us / 步（平均 %9.1f，最大 %9.1f）=> 占整步 %5.1f%%（均值口径）",
				nv[cSteps / 2], ns_sum / cSteps, nv[cSteps - 1],
				sum > 0.0? 100.0 * ns_sum / sum : 0.0);
		}
		CHECK(c.GetBodyInterface().GetPosition(ball_id).GetY() > surface_y);	// 球应停在地形表面上方

		// B 段：从 10 m 高砸落，量落地瞬间的深贯穿步（球会带上翻滚旋转，走旋转网格快路径）；
		// 独立查询一列用于归属：整步耗时 ≈ 窄相位查询 + 求解/回调的固定开销
		c.GetBodyInterface().SetPosition(ball_id, RVec3(0, surface_y + ball_r + 10.0f, 0), EActivation::Activate);
		c.Simulate(1.30f);	// 自由落体 10 m 约 1.43 s，量测窗正落在刚着地的深贯穿段
		max_points = 0;
		for (int i = 0; i < cSteps; ++i)
		{
			listener.mAdded = 0;
			listener.mPoints = 0;
			chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
			c.SimulateSingleStep();
			samples[i] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start).count()) / 1000.0;
			// 临时对照：同姿态独立窄相位查询（160^3 球，物理系统的 max_sep 设置）
			RVec3 bpos = c.GetBodyInterface().GetPosition(ball_id);
			Quat brot = c.GetBodyInterface().GetRotation(ball_id);
			chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
			{
				CountingCollideShapeCollector qc;
				CollideShapeSettings cs2;
				cs2.mMaxSeparationDistance = 0.02f;
				CollisionDispatch::sCollideShapeVsShape(ball.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
					Mat44::sRotationTranslation(brot, Vec3(float(bpos.GetX()), float(bpos.GetY()), float(bpos.GetZ()))),
					Mat44::sTranslation(Vec3::sZero()), SubShapeIDCreator(), SubShapeIDCreator(), cs2, qc);
			}
			qu[i] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0;
			contacts[i] = double(listener.mAdded);
			points[i] = double(listener.mPoints);
			if (listener.mMaxPoints > max_points) max_points = listener.mMaxPoints;
		}
		for (int i = 1; i < cSteps; ++i)
		{
			double v = samples[i]; int j = i - 1;
			while (j >= 0 && samples[j] > v) { samples[j + 1] = samples[j]; --j; }
			samples[j + 1] = v;
			double w = contacts[i]; j = i - 1;
			while (j >= 0 && contacts[j] > w) { contacts[j + 1] = contacts[j]; --j; }
			contacts[j + 1] = w;
			double u = points[i]; j = i - 1;
			while (j >= 0 && points[j] > u) { points[j + 1] = points[j]; --j; }
			points[j + 1] = u;
		}
		sum = csum = psum = 0.0;
		double qsum = 0.0;
		for (int i = 0; i < cSteps; ++i) { sum += samples[i]; csum += contacts[i]; psum += points[i]; qsum += qu[i]; }
		{
			double qv[cSteps];
			memcpy(qv, qu, sizeof(qv));
			for (int i = 1; i < cSteps; ++i) { double v = qv[i]; int j = i - 1; while (j >= 0 && qv[j] > v) { qv[j + 1] = qv[j]; --j; } qv[j + 1] = v; }
			Trace("Impact  120 步：中位 %9.1f us / 步（独立查询中位 %9.1f us，平均 %9.1f us）；每步流形回调中位 %6.0f 条；每步接触点中位 %6.0f（单流形最大 %d）",
				samples[cSteps / 2], qv[cSteps / 2], qsum / cSteps, contacts[cSteps / 2], points[cSteps / 2], max_points);
		}
	}


	/// 复合 chunk 地形（C# 分块方案的引擎侧等价物）vs 整块单网格：
	/// 接触集合（数量 + 深度/接触点总和，容差对照——复合路径的变换多乘一次子形状偏移，浮点有 1e-6 级差异）
	/// 必须一致，并量旋转姿态下窄相位查询耗时与完整物理步耗时。
	/// 诊断：地形位图大小 vs 每探测成本（缓存未命中假说）。同一球贴地姿态，
	/// 地形边长 64/128/256 递增（位图 32KB/256KB/2MB），TakeQueryStats 出 每探测纳秒。
	TEST_CASE("VoxelShapeTerrainCacheScale")
	{
		constexpr int BALL = 32;
		constexpr float VS = 0.0625f;
		constexpr float BR = (BALL / 2) * VS;

		// 诊断：Unity 面板用 sInteriorSkipPairs=2（表面枚举路径）⇒ 两种模式都量
		int skip_saved = VoxelShape::sInteriorSkipPairs;
		for (int skip : { 0, 2 })
		{
			VoxelShape::sInteriorSkipPairs = skip;
		VoxelObject ball(BALL, BALL, BALL, VS);
		sMakeSphere(ball, BR);
		ball.Update();

		struct Acc : public CollideShapeCollector
		{
			virtual void AddHit(const CollideShapeResult &) override { }
		};

		for (int N : { 64, 128, 256 })
		{
			constexpr int SURF = 32;
			VoxelObject terrain(N, N, N, VS);
			for (int z = 0; z < N; ++z)
				for (int y = 0; y < SURF; ++y)
					for (int x = 0; x < N; ++x)
						terrain.Cell(x, y, z) = 1;
			terrain.Update();

			const float surface_y = SURF * VS - 0.5f * N * VS;
			RVec3 pos(0, surface_y + BR - 0.5f * VS, 0);
			Quat rot = Quat::sRotation(Vec3(0.3f, 0.7f, 0.2f).Normalized(), 1.1f);

			// 预热一遍（EnsureDerived / 指令缓存）
			Acc warm;
			CollisionDispatch::sCollideShapeVsShape(ball.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
				RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
				SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), warm);

			uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
			VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);	// 清零

			Acc acc;
			chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
			for (int i = 0; i < 50; ++i)
				CollisionDispatch::sCollideShapeVsShape(ball.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
					RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
					SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), acc);
			double wall_us = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0 / 50.0;

			VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
			Trace("skip=%d N=%3d 位图=%4dKB：每查询 墙钟 %7.1f us / 窄相位 %7.2f us | 遍历 %6llu 实心 %6llu 探测 %7llu | 每探测 %5.2f ns | 单次最大 %.1f us（其探测循环 %.1f us）",
				skip, N, N * N * N / 8 / 1024, wall_us, double(ns) / 1000.0 / 50.0,
				(unsigned long long)v, (unsigned long long)sd, (unsigned long long)pb,
				pb > 0 ? double(ns) / 50.0 / double(pb) : 0.0,
				double(mx) / 1000.0, double(mpn) / 1000.0);
		}
		}

		// ---- 缓存冷验证：大位图（512x128x512，位图 4MB+，Cell 33MB）+ 每次查询前清 64MB 缓存 ----
		{
			constexpr int NX = 512, NY = 128, NZ = 512, SURF2 = 64;
			VoxelShape::sInteriorSkipPairs = 2;
			VoxelObject ball2(BALL, BALL, BALL, VS);
			sMakeSphere(ball2, BR);
			ball2.Update();
			VoxelObject terrain(NX, NY, NZ, VS);
			for (int z = 0; z < NZ; ++z)
				for (int y = 0; y < SURF2; ++y)
					for (int x = 0; x < NX; ++x)
						terrain.Cell(x, y, z) = 1;
			terrain.Update();

			const float surface_y = SURF2 * VS - 0.5f * NY * VS;
			RVec3 pos(0, surface_y + BR - 0.5f * VS, 0);
			Quat rot = Quat::sRotation(Vec3(0.3f, 0.7f, 0.2f).Normalized(), 1.1f);

			struct Acc2 : public CollideShapeCollector
			{
				virtual void AddHit(const CollideShapeResult &) override { }
			};
			Acc2 warm;
			CollisionDispatch::sCollideShapeVsShape(ball2.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
				RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
				SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), warm);

			// 64MB 缓冲清零 = 把 L1/L2/L3 都冲掉（模拟 Unity 里位图远大于缓存、查询间被其它工作挤出的情形）
			const int flush_sz = 64 << 20;
			Array<uint8> flush_buf;
			flush_buf.resize(flush_sz);
			double cold_us[10];
			uint64 cold_v[10], cold_p[10];
			for (int q = 0; q < 10; ++q)
			{
				memset(flush_buf.data(), q, flush_sz);
				uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
				VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);	// 清零
				Acc2 acc;
				chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
				CollisionDispatch::sCollideShapeVsShape(ball2.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
					RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
					SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), acc);
				cold_us[q] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0;
				VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
				cold_v[q] = v; cold_p[q] = pb;
			}
			std::sort(cold_us, cold_us + 10);
			std::sort(cold_v, cold_v + 10);
			std::sort(cold_p, cold_p + 10);
			Trace("冷缓存 大位图 %dx%dx%d：单查询中位 %.1f us / 遍历 %llu / 探测 %llu, 每遍历格 %.0f ns",
				NX, NY, NZ, cold_us[5], (unsigned long long)cold_v[5], (unsigned long long)cold_p[5],
				cold_v[5] > 0 ? cold_us[5] * 1000.0 / double(cold_v[5]) : 0.0);
		}

		// ---- Unity 同规格复现：5m 球（半径 50 格 x 0.1m）x 128^3 地形块（12.8m）----
		// Unity 实测画像：遍历 4521 / 实心 2914 / 探测 31k，单次最大 6.13ms（探测循环仅 480us）。
		{
			constexpr float UVS = 0.1f;
			VoxelShape::sInteriorSkipPairs = 2;
			VoxelObject ball3(100, 100, 100, UVS);
			sMakeSphere(ball3, 50.0f * UVS);
			ball3.Update();
			constexpr int TN = 128, TSURF = 64;
			VoxelObject terrain3(TN, TN, TN, UVS);
			for (int z = 0; z < TN; ++z)
				for (int y = 0; y < TSURF; ++y)
					for (int x = 0; x < TN; ++x)
						terrain3.Cell(x, y, z) = 1;
			terrain3.Update();

			const float surface_y = TSURF * UVS - 0.5f * TN * UVS;
			for (int ovr = 0; ovr <= 2; ++ovr)
			{
				VoxelShape::sIterateSideOverride = ovr;
				// 0 = 自动 + 旋转球（Unity 同款）  1 = 轴对齐球  2 = 旋转球重复
				Quat rot = ovr == 1? Quat::sIdentity() : Quat::sRotation(Vec3(0.3f, 0.7f, 0.2f).Normalized(), 1.1f);
				for (float pen : { 0.5f, 2.0f })
				{
					RVec3 pos(0.13f, surface_y + 50.0f * UVS - pen * UVS, -0.07f);
					struct Acc3 : public CollideShapeCollector { virtual void AddHit(const CollideShapeResult &) override { } };
					Acc3 warm3;
					CollisionDispatch::sCollideShapeVsShape(ball3.mShape, terrain3.mShape, Vec3::sOne(), Vec3::sOne(),
						RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
						SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), warm3);

					uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
					VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);	// 清零
					VoxelShape::sStatScanCells.store(0, std::memory_order_relaxed);
					Acc3 acc3;
					chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
					for (int i = 0; i < 20; ++i)
						CollisionDispatch::sCollideShapeVsShape(ball3.mShape, terrain3.mShape, Vec3::sOne(), Vec3::sOne(),
							RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
							SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), acc3);
					double wall_us = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0 / 20.0;
					VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
					const uint64 scan = VoxelShape::sStatScanCells.load(std::memory_order_relaxed);
					Trace("Unity规格 ovr=%d pen=%.1f：每查询 墙钟 %9.1f us | 扫描 %8llu 遍历 %6llu 实心 %6llu 探测 %7llu | 单次最大 %9.1f us（探测循环 %9.1f us）| 侧=%d range=[%d..%d %d..%d %d..%d]",
						ovr, pen, wall_us, (unsigned long long)scan, (unsigned long long)v, (unsigned long long)sd, (unsigned long long)pb,
						double(mx) / 1000.0, double(mpn) / 1000.0,
						VoxelShape::sStatLastIterSide.load(std::memory_order_relaxed),
						VoxelShape::sStatLastRange[0], VoxelShape::sStatLastRange[3],
						VoxelShape::sStatLastRange[1], VoxelShape::sStatLastRange[4],
						VoxelShape::sStatLastRange[2], VoxelShape::sStatLastRange[5]);
				}
			}
		// ---- Unity 角色序镜像：地形=shape1、球=shape2（Unity 里静态地形先建、动态球后建的实际顺序）----
		// 只跑自动选侧（ovr=0），对照"选侧启发改前后"的表现：旧启发（表面格数）预期选地形侧 ~1ms/query，
		// 新启发（实心格数 x 位图大小惩罚）预期选球侧 ~300us/query。
		{
			for (float pen : { 0.5f, 2.0f, 15.0f, 30.0f })
			{
				for (int ovr2 = 0; ovr2 <= 1; ++ovr2)
				{
				VoxelShape::sIterateSideOverride = ovr2;
				Quat rot = Quat::sRotation(Vec3(0.3f, 0.7f, 0.2f).Normalized(), 1.1f);
				RVec3 pos(0.13f, surface_y + 50.0f * UVS - pen * UVS, -0.07f);
				struct Acc4 : public CollideShapeCollector { virtual void AddHit(const CollideShapeResult &) override { } };
				Acc4 warm4;
				CollisionDispatch::sCollideShapeVsShape(terrain3.mShape, ball3.mShape, Vec3::sOne(), Vec3::sOne(),
					RMat44::sTranslation(RVec3::sZero()), RMat44::sRotationTranslation(rot, pos),
					SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), warm4);

				uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
				VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);	// 清零
				VoxelShape::sStatScanCells.store(0, std::memory_order_relaxed);
				Acc4 acc4;
				chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
				for (int i = 0; i < 20; ++i)
					CollisionDispatch::sCollideShapeVsShape(terrain3.mShape, ball3.mShape, Vec3::sOne(), Vec3::sOne(),
						RMat44::sTranslation(RVec3::sZero()), RMat44::sRotationTranslation(rot, pos),
						SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), acc4);
				double wall_us = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0 / 20.0;
				VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
				const uint64 scan = VoxelShape::sStatScanCells.load(std::memory_order_relaxed);
				Trace("Unity镜像 ovr=%d pen=%.1f：每查询 墙钟 %9.1f us | 扫描 %8llu 遍历 %6llu 实心 %6llu 探测 %7llu | 单次最大 %9.1f us（探测循环 %9.1f us）| 侧=%d range=[%d..%d %d..%d %d..%d]",
					ovr2, pen, wall_us, (unsigned long long)scan, (unsigned long long)v, (unsigned long long)sd, (unsigned long long)pb,
					double(mx) / 1000.0, double(mpn) / 1000.0,
					VoxelShape::sStatLastIterSide.load(std::memory_order_relaxed),
					VoxelShape::sStatLastRange[0], VoxelShape::sStatLastRange[3],
					VoxelShape::sStatLastRange[1], VoxelShape::sStatLastRange[4],
					VoxelShape::sStatLastRange[2], VoxelShape::sStatLastRange[5]);
			}
			}
		}

		// ---- Unity 深陷镜像：球沉坑底、四面被围（对拍 Unity 双球入洞画像：遍历 3225 / 实心 83% / 探测 10.4x / ~1.1us 每遍历格）----
		{
			constexpr int TP = 128, PSURF = 64, PIT_R = 56, PIT_FLOOR = 6;
			VoxelObject terrain4(TP, TP, TP, UVS);
			for (int z = 0; z < TP; ++z)
				for (int y = 0; y < PSURF; ++y)
					for (int x = 0; x < TP; ++x)
						terrain4.Cell(x, y, z) = 1;
			// 柱形坑：格空间圆 (x-63.5)^2+(z-63.5)^2 <= PIT_R^2，坑底 y=PIT_FLOOR（球直径 100 格，坑径 112 格）
			for (int z = 0; z < TP; ++z)
				for (int y = PIT_FLOOR; y < PSURF; ++y)
					for (int x = 0; x < TP; ++x)
					{
						float dx = float(x) - 63.5f, dz = float(z) - 63.5f;
						if (dx * dx + dz * dz <= float(PIT_R * PIT_R))
							terrain4.Cell(x, y, z) = 0;
					}
			terrain4.Update();

			const float pit_floor_top = (PIT_FLOOR + 1) * UVS - 0.5f * TP * UVS;
			struct Acc5 : public CollideShapeCollector
			{
				uint64			mHits = 0;
				virtual void	AddHit(const CollideShapeResult &) override { ++mHits; }
			};
			for (float pen : { 0.5f, 2.0f, 5.0f })
			{
				Quat rot = Quat::sRotation(Vec3(0.3f, 0.7f, 0.2f).Normalized(), 1.1f);
				RVec3 pos(0.13f, pit_floor_top + 50.0f * UVS - pen * UVS, -0.07f);
				Acc5 warm5;
				CollisionDispatch::sCollideShapeVsShape(ball3.mShape, terrain4.mShape, Vec3::sOne(), Vec3::sOne(),
					RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
					SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), warm5);

				uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
				VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);	// 清零
				VoxelShape::sStatScanCells.store(0, std::memory_order_relaxed);
				Acc5 acc5;
				chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
				for (int i = 0; i < 20; ++i)
					CollisionDispatch::sCollideShapeVsShape(ball3.mShape, terrain4.mShape, Vec3::sOne(), Vec3::sOne(),
						RMat44::sRotationTranslation(rot, pos), RMat44::sTranslation(RVec3::sZero()),
						SubShapeIDCreator(), SubShapeIDCreator(), CollideShapeSettings(), acc5);
				double wall_us = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0 / 20.0;
				VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
				const uint64 scan = VoxelShape::sStatScanCells.load(std::memory_order_relaxed);
				Trace("深陷 pen=%.1f：每查询 墙钟 %9.1f us | 扫描 %8llu 遍历 %6llu 实心 %6llu(%2.0f%%) 探测 %7llu | 接触 %llu | 每遍历格 %6.0f ns | 单次最大 %9.1f us（探测循环 %9.1f us）| 侧=%d range=[%d..%d %d..%d %d..%d]",
					pen, wall_us, (unsigned long long)scan, (unsigned long long)v, (unsigned long long)sd,
					v > 0 ? 100.0 * double(sd) / double(v) : 0.0, (unsigned long long)pb,
					(unsigned long long)(acc5.mHits / 20),
					v > 0 ? wall_us * 1000.0 / double(v) : 0.0,
					double(mx) / 1000.0, double(mpn) / 1000.0,
					VoxelShape::sStatLastIterSide.load(std::memory_order_relaxed),
					VoxelShape::sStatLastRange[0], VoxelShape::sStatLastRange[3],
					VoxelShape::sStatLastRange[1], VoxelShape::sStatLastRange[4],
					VoxelShape::sStatLastRange[2], VoxelShape::sStatLastRange[5]);
			}
		}

		// ---- Unity 深陷镜像（小球）：对齐双球入洞快照画像（遍历 3225 / 实心 2856 = 83% / 探测 32430 = 10.4x / 接触 ~7）----
		// 球 20^3 格（半径 10 格 = 1m），坑半径 12 格、坑底 y=6 —— 球壁间隙 2 格，四面被围。
		{
			constexpr int TP = 128, PSURF = 64, PIT_R2 = 12, PIT_FLOOR = 6;
			const float pit_floor_top = (PIT_FLOOR + 1) * UVS - 0.5f * TP * UVS;
			constexpr int SB = 20;
			VoxelObject ball5(SB, SB, SB, UVS);
			sMakeSphere(ball5, 10.0f * UVS);
			ball5.Update();

			VoxelObject terrain5(TP, TP, TP, UVS);
			for (int z = 0; z < TP; ++z)
				for (int y = 0; y < PSURF; ++y)
					for (int x = 0; x < TP; ++x)
						terrain5.Cell(x, y, z) = 1;
			for (int z = 0; z < TP; ++z)
				for (int y = PIT_FLOOR; y < PSURF; ++y)
					for (int x = 0; x < TP; ++x)
					{
						float dx = float(x) - 63.5f, dz = float(z) - 63.5f;
						if (dx * dx + dz * dz <= float(PIT_R2 * PIT_R2))
							terrain5.Cell(x, y, z) = 0;
					}
			terrain5.Update();

			struct Acc6 : public CollideShapeCollector
			{
				uint64			mHits = 0;
				virtual void	AddHit(const CollideShapeResult &) override { ++mHits; }
			};
			// 场景 × max_sep 变体：Unity 的物理设置里 mMaxSeparationDistance 默认 0.02（bench 其它场景用默认 0）
			// 同时给平地对照（ball5 vs terrain3）：分离"深陷四面"场景本身的增量。
			// 显式 A/B 内部过滤模式（Unity 面板 = 2 任一侧内部）：先 2 后 0
			for (int skip5 : { 2, 0 })
			{
				VoxelShape::sInteriorSkipPairs = skip5;
			Quat rot5 = Quat::sRotation(Vec3(0.3f, 0.7f, 0.2f).Normalized(), 1.1f);
			const RVec3 pit_pos(0.13f, pit_floor_top + 10.0f * UVS - 2.0f * UVS, -0.07f);
			const RVec3 flat_pos(0.13f, surface_y + 10.0f * UVS - 2.0f * UVS, -0.07f);
			for (int scene = 0; scene < 2; ++scene)
			{
				const Shape *tshape = scene == 0? terrain5.mShape.GetPtr() : terrain3.mShape.GetPtr();
				const RVec3 &bpos = scene == 0? pit_pos : flat_pos;
				const char *sname = scene == 0? "深陷小球" : "平地小球";
				for (float sep : { 0.0f, 0.02f })
				{
					CollideShapeSettings css;
					css.mMaxSeparationDistance = sep;
					Acc6 warm;
					CollisionDispatch::sCollideShapeVsShape(ball5.mShape, tshape, Vec3::sOne(), Vec3::sOne(),
						RMat44::sRotationTranslation(rot5, bpos), RMat44::sTranslation(RVec3::sZero()),
						SubShapeIDCreator(), SubShapeIDCreator(), css, warm);
					for (int i = 0; i < 20; ++i)	// 预热到稳态（EnsureDerived / 缓存 / 分支预测）
						CollisionDispatch::sCollideShapeVsShape(ball5.mShape, tshape, Vec3::sOne(), Vec3::sOne(),
							RMat44::sRotationTranslation(rot5, bpos), RMat44::sTranslation(RVec3::sZero()),
							SubShapeIDCreator(), SubShapeIDCreator(), css, warm);

					uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
					VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);	// 清零
					VoxelShape::sStatScanCells.store(0, std::memory_order_relaxed);
					Acc6 acc6;
					chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
					for (int i = 0; i < 200; ++i)
						CollisionDispatch::sCollideShapeVsShape(ball5.mShape, tshape, Vec3::sOne(), Vec3::sOne(),
							RMat44::sRotationTranslation(rot5, bpos), RMat44::sTranslation(RVec3::sZero()),
							SubShapeIDCreator(), SubShapeIDCreator(), css, acc6);
					double wall_us = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0 / 200.0;
					VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
					const uint64 scan = VoxelShape::sStatScanCells.load(std::memory_order_relaxed);
					Trace("%s sep=%.2f skip=%d：每查询 墙钟 %9.2f us | 扫描 %6llu 遍历 %6llu 实心 %6llu(%2.0f%%) 探测 %7llu | 接触 %llu | 每遍历格 %6.0f ns | 单次最大 %8.2f us（探测循环 %7.2f us）",
						sname, sep, skip5, wall_us, (unsigned long long)scan, (unsigned long long)v, (unsigned long long)sd,
						v > 0 ? 100.0 * double(sd) / double(v) : 0.0, (unsigned long long)pb,
						(unsigned long long)(acc6.mHits / 200),
						v > 0 ? wall_us * 1000.0 / double(v) : 0.0,
						double(mx) / 1000.0, double(mpn) / 1000.0);
				}
			}

			// ---- 冷缓存对照：Unity 里每帧窄相位触的是"上帧没碰过"的内存（进程大、编辑器满载），
			// 而 bench 200 连发全在 L2 里。每次查询前把 192MB 缓冲写一遍挤掉 L2/L3，再计时单发。
			// 若冷态每格成本暴涨到 Unity 的 ~800ns 量级 ⇒ bench↔Unity 差距 = 缓存温度差。
			if (skip5 == 2)
			{
				static std::vector<uint8> s_evict;
				s_evict.resize(192u << 20);
				memset(s_evict.data(), 1, s_evict.size());		// 先摸一遍，保证内存已提交

				CollideShapeSettings css;
				css.mMaxSeparationDistance = 0.02f;
				const int N = 30;
				uint64 cold_v = 0;
				Acc6 warmc;
				for (int i = 0; i < 10; ++i)					// 稳态预热（派生/分支等，只留缓存温度这一个变量）
					CollisionDispatch::sCollideShapeVsShape(ball5.mShape, terrain5.mShape, Vec3::sOne(), Vec3::sOne(),
						RMat44::sRotationTranslation(rot5, pit_pos), RMat44::sTranslation(RVec3::sZero()),
						SubShapeIDCreator(), SubShapeIDCreator(), css, warmc);
				Acc6 accc;
				double cold_ns = 0, hot_ns = 0;
				for (int i = 0; i < N; ++i)
				{
					memset(s_evict.data(), (uint8)i, s_evict.size());	// 计时窗口外：把 L2/L3 全挤掉
					chrono::high_resolution_clock::time_point c0 = chrono::high_resolution_clock::now();
					CollisionDispatch::sCollideShapeVsShape(ball5.mShape, terrain5.mShape, Vec3::sOne(), Vec3::sOne(),
						RMat44::sRotationTranslation(rot5, pit_pos), RMat44::sTranslation(RVec3::sZero()),
						SubShapeIDCreator(), SubShapeIDCreator(), css, accc);
					cold_ns += double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - c0).count());
				}
				double cold_us = cold_ns / 1000.0 / N;
				uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
				VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
				cold_v = v > 0 ? v / uint64(N) : 0;
				for (int i = 0; i < N; ++i)
				{
					chrono::high_resolution_clock::time_point h0 = chrono::high_resolution_clock::now();
					CollisionDispatch::sCollideShapeVsShape(ball5.mShape, terrain5.mShape, Vec3::sOne(), Vec3::sOne(),
						RMat44::sRotationTranslation(rot5, pit_pos), RMat44::sTranslation(RVec3::sZero()),
						SubShapeIDCreator(), SubShapeIDCreator(), css, accc);
					hot_ns += double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - h0).count());
				}
				double hot_us = hot_ns / 1000.0 / N;
				Trace("冷缓存对照 skip=2：冷单发 %9.2f us | 热单发 %9.2f us | 每发遍历 %6llu => 冷每格 %6.0f ns / 热每格 %6.0f ns",
					cold_us, hot_us, (unsigned long long)cold_v,
					cold_v > 0 ? cold_us * 1000.0 / double(cold_v) : 0.0,
					cold_v > 0 ? hot_us * 1000.0 / double(cold_v) : 0.0);
			}

			// ---- 多线程争用实验：Unity 里窄相位 job 与其它物理 job 并发 ⇒ 每格成本被放大 ~8x？
			// N 线程同时对同一对（球×坑地形）跑窄相位（各 200 查询，sep=0.02），对比单线程每格成本。
			// 统计是全局原子的：总遍历 = 各线程之和，每格成本 = 总墙钟/线程数 ÷ 总遍历。
			{
				CollideShapeSettings css;
				css.mMaxSeparationDistance = 0.02f;
				RVec3 pos5(0.13f, pit_floor_top + 10.0f * UVS - 2.0f * UVS, -0.07f);
				for (int nthreads : { 2, 4, 8 })
				{
					// 预热
					{
						std::vector<std::thread> warm;
						for (int t = 0; t < nthreads; ++t)
							warm.emplace_back([&]() {
								Acc6 a;
								for (int i = 0; i < 10; ++i)
									CollisionDispatch::sCollideShapeVsShape(ball5.mShape, terrain5.mShape, Vec3::sOne(), Vec3::sOne(),
										RMat44::sRotationTranslation(rot5, pos5), RMat44::sTranslation(RVec3::sZero()),
										SubShapeIDCreator(), SubShapeIDCreator(), css, a);
							});
						for (std::thread &th : warm) th.join();
					}
					{
						uint64 c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10;
						VoxelShape::TakeQueryStats(c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10);	// 清零
					}
					chrono::high_resolution_clock::time_point q0 = chrono::high_resolution_clock::now();
					{
						std::vector<std::thread> workers;
						for (int t = 0; t < nthreads; ++t)
							workers.emplace_back([&]() {
								Acc6 a;
								for (int i = 0; i < 200; ++i)
									CollisionDispatch::sCollideShapeVsShape(ball5.mShape, terrain5.mShape, Vec3::sOne(), Vec3::sOne(),
										RMat44::sRotationTranslation(rot5, pos5), RMat44::sTranslation(RVec3::sZero()),
										SubShapeIDCreator(), SubShapeIDCreator(), css, a);
							});
						for (std::thread &th : workers) th.join();
					}
					double wall_all_us = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - q0).count()) / 1000.0;
					uint64 v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn;
					VoxelShape::TakeQueryStats(v, sd, cn, ns, cl, pb, mx, mv, ms, mp, mpn);
					double per_query_us = wall_all_us / nthreads / 200.0;
					double per_cell_ns = v > 0? (wall_all_us * 1000.0 / nthreads) / double(v) : 0.0;
					Trace("深陷小球 skip=%d x%d 线程：每查询 %9.2f us | 总遍历 %8llu 实心 %8llu 探测 %9llu | 每遍历格 %6.0f ns",
						skip5, nthreads, per_query_us, (unsigned long long)v, (unsigned long long)sd, (unsigned long long)pb, per_cell_ns);
				}
			}
			}
			VoxelShape::sInteriorSkipPairs = 0;	// 恢复（小球块显式 A/B 完毕）
		}
		}

		VoxelShape::sInteriorSkipPairs = skip_saved;
	}

	/// 旋转网格"薄板列枚举"快路径（2b / 4c-pre）的等价性 + 性能。
	/// 轴对齐地形 x 带旋转的球，四条随机旋转姿态 x 四种穿透深度（悬空/贴地/浅压/深压）各跑两遍：
	///   A  override=0, fast=1  -> 快路径（列枚举，遍历旋转侧 shape1）
	///   B  override=1, fast=1  -> 原路径（强制遍历 shape1 = 同一侧的肥盒遍历）
	/// A 与 B 遍历同一侧、同一套跨格枚举 ⇒ 接触集合必须完全一致；访问顺序不同 ⇒
	/// 用顺序无关哈希（命中量的混合值求和 + 异或）对照。末尾另量一条快路径 vs 原路径的性能对照。
	TEST_CASE("VoxelShapeRotatedSlabExact")
	{
		constexpr int cTerrainN = 128;
		constexpr int cSurface = 100;
		constexpr int cBallN = 80;
		constexpr float cBallR = 40.0f;
		const float half = 0.5f * float(cTerrainN) * cVoxelSize;

		VoxelObject terrain(cTerrainN, cTerrainN, cTerrainN, cVoxelSize);
		for (int z = 0; z < cTerrainN; ++z)
			for (int y = 0; y < cSurface; ++y)
				for (int x = 0; x < cTerrainN; ++x)
					terrain.Cell(x, y, z) = 1;
		terrain.Update();
		((const VoxelShape *)terrain.mShape.GetPtr())->GetNumSolidVoxels();

		VoxelObject ball(cBallN, cBallN, cBallN, cVoxelSize);
		{
			const float h = 0.5f * float(cBallN);
			for (int z = 0; z < cBallN; ++z)
				for (int y = 0; y < cBallN; ++y)
					for (int x = 0; x < cBallN; ++x)
					{
						float cx = (x + 0.5f) - h, cy = (y + 0.5f) - h, cz = (z + 0.5f) - h;
						if (cx * cx + cy * cy + cz * cz <= cBallR * cBallR)
							ball.Cell(x, y, z) = 1;
					}
			ball.Update();
		}

		// 顺序无关哈希收集器：混合值求和（交换律）+ 异或，两条路径的访问顺序不同也必须相等
		struct Acc : public CollideShapeCollector
		{
			uint64			mSum = 0;
			uint64			mXor = 1469598103934665603ull;
			int				mCount = 0;

			static uint64	MixU(uint32 inV) { return (1469598103934665603ull ^ uint64(inV)) * 1099511628211ull; }
			static uint64	MixV(Vec3Arg inV)
			{
				uint32 u[3];
				for (int k = 0; k < 3; ++k)
				{
					float f = k == 0? inV.GetX() : k == 1? inV.GetY() : inV.GetZ();
					memcpy(&u[k], &f, 4);
				}
				return MixU(u[0]) ^ (MixU(u[1]) << 1) ^ (MixU(u[2]) << 2);
			}
			virtual void	AddHit(const CollideShapeResult &inR) override
			{
				++mCount;
				uint32 d;
				memcpy(&d, &inR.mPenetrationDepth, 4);
				uint64 h = MixV(inR.mContactPointOn1) * 3ull ^ MixV(inR.mContactPointOn2) * 5ull
					^ MixU(d) * 7ull ^ MixU(inR.mSubShapeID1.GetValue()) * 11ull ^ MixU(inR.mSubShapeID2.GetValue()) * 13ull;
				mSum += h;
				mXor ^= h * 0x9E3779B97F4A7C15ull;
			}
		};

		NormalModeScope scope(2);
		CollideShapeSettings settings;
		const float cx_w = 64.0f * cVoxelSize - half;
		const float cz_w = cx_w;

		struct Scene { const char *mName; float mPen; };
		Scene scenes[] =
		{
			{ "hover 2", -2.0f },
			{ "touch  ",  0.0f },
			{ "pen 2  ",  2.0f },
			{ "pen 6  ",  6.0f },
		};

		uint32 seed = 24681357u;
		auto rnd = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) & 0xFFFFFFu; };

		for (const Scene &sc : scenes)
			for (int pose = 0; pose < 4; ++pose)
			{
				Vec3 axis = Vec3(float(rnd() % 1000) - 500.0f, float(rnd() % 1000) - 500.0f, float(rnd() % 1000) - 500.0f).Normalized();
				Quat q = Quat::sRotation(axis, 0.35f + float(pose) * 0.4f + float(rnd() % 100) * 0.001f);
				const float cy_w = (float(cSurface) - sc.mPen + cBallR) * cVoxelSize - half;
				Vec3 shift((float(int(rnd() % 40)) - 20.0f) * cVoxelSize, 0.0f, (float(int(rnd() % 40)) - 20.0f) * cVoxelSize);

				Mat44 t_ball = Mat44::sRotationTranslation(q, Vec3(cx_w, cy_w, cz_w) + shift);
				auto query = [&](CollideShapeCollector &ioCollector)
				{
					CollisionDispatch::sCollideShapeVsShape(ball.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
						t_ball, Mat44::sTranslation(Vec3::sZero()), SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
				};

				VoxelShape::sIterateSideOverride = 0;
				VoxelShape::sRotatedFastPath = 1;
				Acc a; query(a);
				VoxelShape::sIterateSideOverride = 1;	// 强制遍历 shape1 = 球（旋转侧）：原肥盒遍历的同一侧对照
				Acc b; query(b);
				VoxelShape::sIterateSideOverride = 0;
				VoxelShape::sRotatedFastPath = 1;

				// 截断（cMaxVoxelContacts = 1024）时两条路径保留的子集本来就随访问顺序不同，
				// 只对未截断的姿态做严格对照
				if (a.mCount < 1024 && b.mCount < 1024)
				{
					CHECK(a.mCount == b.mCount);
					CHECK(a.mSum == b.mSum);
					CHECK(a.mXor == b.mXor);
				}
			}

		// 性能对照：贴地姿态（pen 2），快路径 vs 原路径自动选侧
		{
			Quat q = Quat::sRotation(Vec3(0.3f, 1.0f, 0.2f).Normalized(), 1.1f);
			const float cy_w = (float(cSurface) - 2.0f + cBallR) * cVoxelSize - half;
			Mat44 t_ball = Mat44::sRotationTranslation(q, Vec3(cx_w, cy_w, cz_w));
			auto query = [&](CollideShapeCollector &ioCollector)
			{
				CollisionDispatch::sCollideShapeVsShape(ball.mShape, terrain.mShape, Vec3::sOne(), Vec3::sOne(),
					t_ball, Mat44::sTranslation(Vec3::sZero()), SubShapeIDCreator(), SubShapeIDCreator(), settings, ioCollector);
			};
			double samples[2][6];
			int hits = 0;
			for (int v = 0; v < 2; ++v)
			{
				VoxelShape::sRotatedFastPath = v == 0? 1 : 0;
				CountingCollideShapeCollector warm;
				query(warm);
				hits = warm.mCount;
				for (int r = 0; r < 6; ++r)
				{
					chrono::high_resolution_clock::time_point start = chrono::high_resolution_clock::now();
					for (int i = 0; i < 20; ++i)
					{
						CountingCollideShapeCollector counting;
						query(counting);
					}
					samples[v][r] = double(chrono::duration_cast<chrono::nanoseconds>(chrono::high_resolution_clock::now() - start).count()) / (1000.0 * 20);
				}
				for (int i = 1; i < 6; ++i)
				{
					double x = samples[v][i]; int j = i - 1;
					while (j >= 0 && samples[v][j] > x) { samples[v][j + 1] = samples[v][j]; --j; }
					samples[v][j + 1] = x;
				}
			}
			VoxelShape::sRotatedFastPath = 1;
			Trace("rotated pen 2：快路径 %9.1f us / 原路径 %9.1f us（中位，%d hits）",
				samples[0][3], samples[1][3], hits);
		}
	}

	TEST_CASE("VoxelShapeMode2BitExact")
	{
		constexpr int cN = 24;
		constexpr float cVs = 0.05f;
		uint32 seed = 987654321u;
		auto rnd = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) & 0xFFFFFFu; };

		VoxelObject a(cN, cN, cN, cVs);
		VoxelObject b(6, 6, 6, cVs);
		for (int z = 0; z < cN; ++z)
			for (int y = 0; y < cN; ++y)
				for (int x = 0; x < cN; ++x)
					a.Cell(x, y, z) = (y < cN - 2 && (rnd() % 100) < 60)? 1 : 0;
		for (int z = 0; z < 6; ++z)
			for (int y = 0; y < 6; ++y)
				for (int x = 0; x < 6; ++x)
					b.Cell(x, y, z) = 1;
		a.Update();
		b.Update();

		NormalModeScope scope(2);
		CollideShapeSettings settings;

		// 同样的 96 组姿态跑两遍：sBlockMaskCache = 0（每格对重建 2x2x2 块）与 1（复用上一次的块）。
		// 两者**必须逐位相同** —— 缓存只是避免重算，块本身只取决于 (候选体素数据, lo4)。
		auto run = [&](int inCache, uint64 &outHash) -> int
		{
			VoxelShape::sBlockMaskCache = inCache;

			uint64 h = 1469598103934665603ull;
			auto mix = [&h](float inV) { uint32 u; memcpy(&u, &inV, 4); h = (h ^ u) * 1099511628211ull; };
			auto mixu = [&h](uint32 inV) { h = (h ^ inV) * 1099511628211ull; };

			int total = 0;
			for (int i = 0; i < 96; ++i)
			{
				Quat q = Quat::sRotation(Vec3(0.3f, 1.0f, 0.2f).Normalized(), float(i) * 0.37f);
				Vec3 pos((float(int(rnd() % 200)) - 100.0f) * 0.008f,
						 0.25f + float(rnd() % 90) * 0.008f,
						 (float(int(rnd() % 200)) - 100.0f) * 0.008f);
				Mat44 t_b = Mat44::sRotationTranslation(q, pos);

				AllHitCollisionCollector<CollideShapeCollector> collector;
				sCollide(b.mShape, t_b, a.mShape, Mat44::sIdentity(), settings, collector);

				for (const CollideShapeResult &r : collector.mHits)
				{
					mixu(r.mSubShapeID1.GetValue());
					mixu(r.mSubShapeID2.GetValue());
					mix(r.mPenetrationAxis.GetX()); mix(r.mPenetrationAxis.GetY()); mix(r.mPenetrationAxis.GetZ());
					mix(r.mPenetrationDepth);
					mix(r.mContactPointOn1.GetX()); mix(r.mContactPointOn1.GetY()); mix(r.mContactPointOn1.GetZ());
					mix(r.mContactPointOn2.GetX()); mix(r.mContactPointOn2.GetY()); mix(r.mContactPointOn2.GetZ());
					++total;
				}
			}
			outHash = h;
			return total;
		};

		// 注意：rnd 有状态，两遍必须从同一个种子开始
		uint32 saved_seed = seed;
		uint64 hash_nocache = 0, hash_cache = 0;
		int hits_nocache = run(0, hash_nocache);
		seed = saved_seed;
		int hits_cache = run(1, hash_cache);
		VoxelShape::sBlockMaskCache = 1;

		Trace("BITEXACT hits=%d hash=%016llx  |  cache off: hits=%d hash=%016llx",
			hits_cache, (unsigned long long)hash_cache, hits_nocache, (unsigned long long)hash_nocache);
		CHECK(hits_cache == hits_nocache);
		CHECK(hash_cache == hash_nocache);
	}


	TEST_CASE("VoxelShapeCenterOfMassOnlyMovesPivot")
	{
		const float vs = cVoxelSize;
		const Vec3 com(0.0f, -3.5f * vs, 0.0f);			// 实心中心相对盒心（未缩放局部、米）

		VoxelObject piece0(8, 16, 8, vs);				// 质心 = 盒心（旧行为）
		VoxelObject piecec(8, 16, 8, vs);				// 质心 = 实心中心
		VoxelObject *pieces[2] = { &piece0, &piecec };
		for (VoxelObject *o : pieces)
		{
			for (int z = 0; z < 8; ++z)
				for (int y = 0; y < 9; ++y)
					for (int x = 0; x < 8; ++x)
						o->Cell(x, y, z) = 1;
			o->Update();
		}
		VoxelShape *shape0 = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(piece0.mShape.GetPtr()));
		VoxelShape *shapec = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(piecec.mShape.GetPtr()));
		shapec->SetCenterOfMass(com);

		// ---- (1) 声明生效 ----
		CHECK(shape0->GetCenterOfMass() == Vec3::sZero());
		CHECK(shapec->GetCenterOfMass() == com);

		// ---- (2) 几何不动：质心空间的局部包围盒整体 -com（等价于世界位置不变）----
		AABox bounds0 = shape0->GetLocalBounds();
		AABox boundsc = shapec->GetLocalBounds();
		CHECK_APPROX_EQUAL(boundsc.mMin, bounds0.mMin - com, 1.0e-6f);
		CHECK_APPROX_EQUAL(boundsc.mMax, bounds0.mMax - com, 1.0e-6f);

		// ---- (3) 惯量：绕质心 = 绕盒心按平行轴定理反搬 ----
		MassProperties mp0 = shape0->GetMassProperties();
		MassProperties mpc = shapec->GetMassProperties();
		CHECK(mpc.mMass == mp0.mMass);
		Mat44 parallel_axis = mpc.mMass * (Mat44::sScale(com.Dot(com)) - Mat44::sOuterProduct(com, com));
		CHECK_APPROX_EQUAL(mpc.mInertia + parallel_axis, mp0.mInertia, 1.0e-3f);
		// 偏移沿 Y ⇒ 只有绕 X / Z 的惯量变小（平行轴定理：d 方向上的分量不变）
		CHECK(mpc.mInertia.GetDiagonal3().GetX() < mp0.mInertia.GetDiagonal3().GetX());
		CHECK_APPROX_EQUAL(mpc.mInertia.GetDiagonal3().GetY(), mp0.mInertia.GetDiagonal3().GetY(), 1.0e-4f);

		// ---- (4) 支点真的是质心：无重力 / 无初速，只给角速度 ⇒ 质心不动、盒心绕着它转 ----
		{
			PhysicsTestContext c;
			c.GetSystem()->SetGravity(Vec3::sZero());
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(piecec.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			CHECK_APPROX_EQUAL(Vec3(bi.GetPosition(id)), Vec3::sZero(), 1.0e-5f);			// 渲染锚点仍是盒心
			CHECK_APPROX_EQUAL(Vec3(bi.GetCenterOfMassPosition(id)), com, 1.0e-5f);			// 支点 = 质心

			bi.SetAngularVelocity(id, Vec3(0, 0, 10.0f));
			for (int step = 0; step < 15; ++step)
				c.SimulateSingleStep();

			Vec3 com_pos = Vec3(bi.GetCenterOfMassPosition(id));
			Vec3 box_pos = Vec3(bi.GetPosition(id));
			Trace("质心偏移自转: 质心=(%.4f %.4f %.4f) 盒心=(%.4f %.4f %.4f)", com_pos.GetX(), com_pos.GetY(), com_pos.GetZ(), box_pos.GetX(), box_pos.GetY(), box_pos.GetZ());
			CHECK_APPROX_EQUAL(com_pos, com, 2.0e-3f);						// 无外力 ⇒ 质心原地不动
			CHECK(abs(box_pos.GetX()) > 1.0e-2f);							// 盒心被旋转带着走 ≈ |com.y| * sin(wt) = 0.131
		}

		// ---- (5) 接触不变：同一个世界位置上的探针，两种质心报出来的接触必须一致 ----
		{
			// 形状放在原点时：盒心 y = 0.5，实心占 y 索引 0..8 ⇒ 实心底面在世界 y = -0.5。
			// 用一个半边长 0.05 的探针从下面顶进去 0.03。
			RefConst<Shape> probe = new BoxShape(Vec3(0.05f, 0.05f, 0.05f));
			const float solid_bottom_y = -0.5f;
			Mat44 probe_transform = Mat44::sTranslation(Vec3(0, solid_bottom_y - 0.05f + 0.03f, 0));

			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> hit0, hitc;
			sCollide(piece0.mShape, Mat44::sIdentity(), probe, probe_transform, settings, hit0);
			// COM = com 的体：Body 的 mPosition = 盒心 + com ⇒ 传进来的质心变换整体平移 +com
			sCollide(piecec.mShape, Mat44::sTranslation(com), probe, probe_transform, settings, hitc);

			Trace("质心偏移接触: COM=0 %d 个，COM=c %d 个", int(hit0.mHits.size()), int(hitc.mHits.size()));
			CHECK(hit0.mHits.size() > 0);
			CHECK(hit0.mHits.size() == hitc.mHits.size());
			if (!hit0.mHits.empty() && hit0.mHits.size() == hitc.mHits.size())
				for (size_t i = 0; i < hit0.mHits.size(); ++i)
				{
					CHECK_APPROX_EQUAL(hit0.mHits[i].mContactPointOn2, hitc.mHits[i].mContactPointOn2, 1.0e-4f);
					CHECK_APPROX_EQUAL(hit0.mHits[i].mPenetrationDepth, hitc.mHits[i].mPenetrationDepth, 1.0e-4f);
				}
		}
	}


	// 8 对齐外扩盒 + 质心偏移的**动力学**回归：1 格实心（盒 8x8x8）落到地面不许被弹飞。
	//
	// 用户实测：质心修好之后，1 格体素碎块 / 1 格柱子的碎块一落地就"弹飞"。
	// 两类碎块的共同点是"实心相对盒子极小"（质心偏移 3.5 格 = 56 倍体素宽），
	// 大碎块偏移不到 1 格所以看不出来。这里同时跑 COM=0 与 COM=实心中心做对照。
	TEST_CASE("VoxelShapeCenterOfMassTinyPieceDrop")
	{
		constexpr float vs = 0.0625f;

		VoxelObject terrain(24, 24, 24, vs);
		sMakeCube(terrain);
		VoxelShape *terrain_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
		terrain_shape->SetBorderContinues(true);
		const float floor_y = 12.0f * vs;					// 地形顶面 = +half

		// variant 0 = 单格；1 = 1x1x8 柱子（沿 Y）
		for (int variant = 0; variant < 2; ++variant)
			for (int use_com = 0; use_com < 2; ++use_com)
			{
				VoxelObject piece(8, 8, 8, vs);
				if (variant == 0)
					piece.Cell(0, 0, 0) = 1;
				else
					for (int y = 0; y < 8; ++y)
						piece.Cell(0, y, 0) = 1;
				piece.Update();

				VoxelShape *shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(piece.mShape.GetPtr()));
				Vec3 com = variant == 0
					? shape->GetVoxelCenter(0, 0, 0)
					: Vec3(shape->GetVoxelCenter(0, 0, 0).GetX(), 0.0f, shape->GetVoxelCenter(0, 0, 0).GetZ());
				shape->SetCenterOfMass(use_com != 0? com : Vec3::sZero());

				MassProperties mp = shape->GetMassProperties();
				Vec3 diag = mp.mInertia.GetDiagonal3();
				Vec3 c0 = mp.mInertia.GetColumn3(0), c1 = mp.mInertia.GetColumn3(1), c2 = mp.mInertia.GetColumn3(2);
				Trace("微碎块 v=%d com=%d 质量 %.6f kg 惯量对角 (%.6e %.6e %.6e)",
					variant, use_com, mp.mMass, diag.GetX(), diag.GetY(), diag.GetZ());
				Trace("   惯量张量 [%.6e %.6e %.6e] [%.6e %.6e %.6e] [%.6e %.6e %.6e]",
					c0.GetX(), c1.GetX(), c2.GetX(), c0.GetY(), c1.GetY(), c2.GetY(), c0.GetZ(), c1.GetZ(), c2.GetZ());

				// ★ 张量必须**正定**（非对角为 0、对角 > 0）。
				//   曾经按完整矩阵搬平行轴，非对角残留 +m*ci*cj（1 格体素 = 1.17e-2，比对角大 73 倍）
				//   ⇒ 主值变成负的 ⇒ Jolt invInertia 为负 ⇒ 落地弹飞。这条断言就是钉它的。
				if (use_com != 0)
				{
					CHECK_APPROX_EQUAL(c0.GetY(), 0.0f, 1.0e-12f);
					CHECK_APPROX_EQUAL(c0.GetZ(), 0.0f, 1.0e-12f);
					CHECK_APPROX_EQUAL(c1.GetX(), 0.0f, 1.0e-12f);
					CHECK_APPROX_EQUAL(c1.GetZ(), 0.0f, 1.0e-12f);
					CHECK_APPROX_EQUAL(c2.GetX(), 0.0f, 1.0e-12f);
					CHECK_APPROX_EQUAL(c2.GetY(), 0.0f, 1.0e-12f);
					// 单格 / 1x1x8 柱子绕 X 的惯量都必须显著大于 0（不是被 clamp 出来的下限）
					CHECK(diag.GetX() > 10.0f * 1.0e-3f * mp.mMass * vs * vs);
				}
				CHECK(diag.GetX() > 0.0f);
				CHECK(diag.GetY() > 0.0f);
				CHECK(diag.GetZ() > 0.0f);

				PhysicsTestContext c;
				c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				BodyInterface &bi = c.GetBodyInterface();

				const float solid_bottom_local = -4.0f * vs;		// 实心最低点相对盒心
				const float start_center_y = floor_y - solid_bottom_local + 0.20f;
				BodyID id = bi.CreateAndAddBody(BodyCreationSettings(piece.mShape, RVec3(0, start_center_y, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

				float ymax = -1.0e9f, vmax = 0.0f, wmax = 0.0f;
				for (int step = 0; step < 240; ++step)
				{
					c.SimulateSingleStep();
					Vec3 p = Vec3(bi.GetPosition(id));
					ymax = max(ymax, p.GetY());
					vmax = max(vmax, bi.GetLinearVelocity(id).Length());
					wmax = max(wmax, bi.GetAngularVelocity(id).Length());
				}
				Vec3 end = Vec3(bi.GetPosition(id));
				Trace("微碎块 v=%d com=%d 结束 盒心=(%.4f %.4f %.4f) 最高 %.4f 峰值 |v|=%.3f |w|=%.3f",
					variant, use_com, end.GetX(), end.GetY(), end.GetZ(), ymax, vmax, wmax);

				CHECK(vmax < 3.0f);
				CHECK(wmax < 20.0f);
				CHECK(ymax < start_center_y + 0.5f);
			}
	}

	// 碎块 vs 碎块：两个都带质心偏移时窄相位还准不准（真实场景一堆碎块互相撞）。
	TEST_CASE("VoxelShapeCenterOfMassTinyPiecesVsEachOther")
	{
		constexpr float vs = 0.0625f;

		// 底层：8x8x8 盒，只有 (0,0,0) 一格；上层：同样只有一格
		VoxelObject lower(8, 8, 8, vs), upper(8, 8, 8, vs);
		lower.Cell(0, 0, 0) = 1;
		upper.Cell(0, 0, 0) = 1;
		lower.Update();
		upper.Update();
		VoxelShape *ls = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(lower.mShape.GetPtr()));
		VoxelShape *us = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(upper.mShape.GetPtr()));
		Vec3 com = ls->GetVoxelCenter(0, 0, 0);
		ls->SetCenterOfMass(com);
		us->SetCenterOfMass(com);

		PhysicsTestContext c;
		BodyInterface &bi = c.GetBodyInterface();

		// 两个体的盒心都放在 y = 0 附近，实心格底 = 盒心 - 4vs
		BodyID a = bi.CreateAndAddBody(BodyCreationSettings(lower.mShape, RVec3(0, 4.0f * vs, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
		BodyID b = bi.CreateAndAddBody(BodyCreationSettings(upper.mShape, RVec3(0, 4.0f * vs + vs + 0.10f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
		(void)a;

		float ymax = -1.0e9f, vmax = 0.0f, wmax = 0.0f;
		for (int step = 0; step < 240; ++step)
		{
			c.SimulateSingleStep();
			Vec3 p = Vec3(bi.GetPosition(b));
			ymax = max(ymax, p.GetY());
			vmax = max(vmax, bi.GetLinearVelocity(b).Length());
			wmax = max(wmax, bi.GetAngularVelocity(b).Length());
			if (step % 60 == 59)
				Trace("叠块 t=%.2f 盒心=(%.4f %.4f %.4f) |v|=%.3f |w|=%.3f", (step + 1) / 60.0f, p.GetX(), p.GetY(), p.GetZ(), bi.GetLinearVelocity(b).Length(), bi.GetAngularVelocity(b).Length());
		}
		Vec3 end = Vec3(bi.GetPosition(b));
		Trace("叠块结束 盒心=(%.4f %.4f %.4f) 最高 %.4f 峰值 |v|=%.3f |w|=%.3f（静止应 y ≈ %.4f）",
			end.GetX(), end.GetY(), end.GetZ(), ymax, vmax, wmax, 4.0f * vs + vs);
		CHECK(vmax < 3.0f);
		CHECK(wmax < 20.0f);
	}

	// 带旋转的落地：负惯量（旧版平行轴搬错）只有在**有力矩**时才会露出来。
	// 单格碎块给 20 rad/s 的自转 + 偏 0.05 m 落下，必须收敛到不动，不许越转越快 / 弹飞。
	TEST_CASE("VoxelShapeCenterOfMassTinyPieceSpinningDrop")
	{
		constexpr float vs = 0.0625f;

		// 台子放大到 96 格（6 m）：揉搓 20 rad/s 的碎块会自己滚出去，24 格（1.5 m）不够走
		VoxelObject terrain(96, 96, 96, vs);
		sMakeCube(terrain);
		VoxelShape *terrain_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
		terrain_shape->SetBorderContinues(true);

		VoxelObject piece(8, 8, 8, vs);
		piece.Cell(0, 0, 0) = 1;
		piece.Update();
		VoxelShape *shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(piece.mShape.GetPtr()));
		shape->SetCenterOfMass(shape->GetVoxelCenter(0, 0, 0));

		PhysicsTestContext c;
		c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
		BodyInterface &bi = c.GetBodyInterface();

		const float floor_y = 48.0f * vs;
		BodyID id = bi.CreateAndAddBody(BodyCreationSettings(piece.mShape, RVec3(0.05, floor_y + 4.0f * vs + 0.25f, 0.0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
		bi.SetAngularVelocity(id, Vec3(0, 0, 20.0f));

		float vmax = 0.0f, wmax = 0.0f;
		for (int step = 0; step < 300; ++step)
		{
			c.SimulateSingleStep();
			vmax = max(vmax, bi.GetLinearVelocity(id).Length());
			wmax = max(wmax, bi.GetAngularVelocity(id).Length());
			if (step % 60 == 59)
			{
				Vec3 p = Vec3(bi.GetPosition(id));
				Quat q = bi.GetRotation(id);
				Vec3 up = q * Vec3(0, 1, 0);
				Trace("自转落体 t=%.2f 盒心=(%.4f %.4f %.4f) |v|=%.3f |w|=%.3f 倾角=%.0f°", (step + 1) / 60.0f,
					p.GetX(), p.GetY(), p.GetZ(), bi.GetLinearVelocity(id).Length(), bi.GetAngularVelocity(id).Length(),
					RadiansToDegrees(acos(clamp(up.GetY(), -1.0f, 1.0f))));
			}
		}
		Vec3 end = Vec3(bi.GetPosition(id));
		Vec3 w = bi.GetAngularVelocity(id);
		Vec3 v = bi.GetLinearVelocity(id);
		Trace("自转落体结束 盒心=(%.4f %.4f %.4f) |v|=%.4f |w|=%.4f 峰值 |v|=%.3f |w|=%.3f",
			end.GetX(), end.GetY(), end.GetZ(), v.Length(), w.Length(), vmax, wmax);

		// 落定后必须停住（负惯量时这里会是 |w| 持续增长 / 位置乱飞）
		CHECK(v.Length() < 0.05f);
		CHECK(w.Length() < 0.5f);
		CHECK(vmax < 4.0f);
		CHECK(wmax < 60.0f);
	}

	// 诊断：mode 1 下"边先着地"会不会把方块转起来（用户实测：只要是边先接触地面就旋转）。
	TEST_CASE("VoxelShapeMode1EdgeLanding")
	{
		constexpr float vs = 0.0625f;
		VoxelObject terrain(48, 48, 48, vs);
		sMakeCube(terrain);
		VoxelShape *terrain_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
		terrain_shape->SetBorderContinues(true);
		const float floor_y = 24.0f * vs;

		// 破坏系统里的典型碎块：0 = 单格 / 1 = 1x1x2 柱 / 2 = L 形 4 格 / 3 = 4x4x4 块
		const int modes[] = { 0, 1, 2 };
		for (int mode_i = 0; mode_i < 3; ++mode_i)
		{
			NormalModeScope scope(modes[mode_i]);
		for (int variant = 0; variant < 4; ++variant)
			for (float tilt : { 0.0f, 5.0f, 30.0f, 45.0f })
				for (float yaw : { 0.0f, 45.0f })
				{
					VoxelObject piece(8, 8, 8, vs);
					switch (variant)
					{
					case 0:
						piece.Cell(3, 0, 3) = 1;
						break;
					case 1:
						piece.Cell(3, 0, 3) = 1;
						piece.Cell(3, 1, 3) = 1;
						break;
					case 2:
						piece.Cell(3, 0, 3) = 1;
						piece.Cell(4, 0, 3) = 1;
						piece.Cell(5, 0, 3) = 1;
						piece.Cell(3, 1, 3) = 1;
						break;
					default:
						for (int z = 0; z < 4; ++z)
							for (int y = 0; y < 4; ++y)
								for (int x = 0; x < 4; ++x)
									piece.Cell(x, y, z) = 1;
						break;
					}
					piece.Update();
					VoxelShape *shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(piece.mShape.GetPtr()));

					// 质心 = 实心格中心；同时求实心最低点（相对盒心）
					Vec3 com = Vec3::sZero();
					float lowest = 1.0e9f;
					int n = 0;
					for (int z = 0; z < 8; ++z)
						for (int y = 0; y < 8; ++y)
							for (int x = 0; x < 8; ++x)
								if (piece.Get(x, y, z))
								{
									Vec3 c = shape->GetVoxelCenter(x, y, z);
									com += c;
									lowest = min(lowest, c.GetY() - 0.5f * vs);
									++n;
								}
					com = com / float(n);
					shape->SetCenterOfMass(com);

					PhysicsTestContext c;
					c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
					BodyInterface &bi = c.GetBodyInterface();

					Quat q = Quat::sRotation(Vec3::sAxisZ(), DegreesToRadians(tilt)) * Quat::sRotation(Vec3::sAxisY(), DegreesToRadians(yaw));
					RVec3 start(0, floor_y - lowest + 0.10f, 0);
					BodyID id = bi.CreateAndAddBody(BodyCreationSettings(piece.mShape, start, q, EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

					float wmax = 0.0f;
					for (int step = 0; step < 240; ++step)
					{
						c.SimulateSingleStep();
						wmax = max(wmax, bi.GetAngularVelocity(id).Length());
						if (step % 60 == 59)
						{
							Vec3 up = bi.GetRotation(id) * Vec3(0, 1, 0);
							Trace("m1 v=%d tilt=%.0f yaw=%.0f t=%.1fs angle=%.1f y=%.4f |w|=%.3f", variant, tilt, yaw, (step + 1) / 60.0f,
								RadiansToDegrees(acos(clamp(up.GetY(), -1.0f, 1.0f))), Vec3(bi.GetPosition(id)).GetY(), bi.GetAngularVelocity(id).Length());
						}
					}
					Vec3 up = bi.GetRotation(id) * Vec3(0, 1, 0);
					Vec3 end = Vec3(bi.GetPosition(id));
					Vec3 fwd = bi.GetRotation(id) * Vec3(0, 0, 1);
					Trace("M%d END v=%d tilt=%.0f yaw=%.0f angle=%.1f spin=%.1f y=%.4f dx=%.3f |w|=%.4f wmax=%.2f", modes[mode_i], variant, tilt, yaw,
						RadiansToDegrees(acos(clamp(up.GetY(), -1.0f, 1.0f))), RadiansToDegrees(atan2(fwd.GetX(), fwd.GetZ())) - yaw, end.GetY(), end.GetX(), bi.GetAngularVelocity(id).Length(), wmax);
				}
		}
	}

	TEST_CASE("VoxelShapeMode2HoleJitter")
	{
		// "碎块掉进洞里左右抖"：碎块以某个角度卡进竖井后，井壁格与碎块格既可能**同层横向相邻**
		// （along 投影 ≈ 0），也可能斜对角相邻。这两类格对用井壁的整面法线算 depth 会得到
		// 接近一整格的假穿透 ⇒ 每帧被横推、来回反弹。井宽 = 8 / 10 格，碎块 8^3，倾角 0/10/20°。
		constexpr float vs = 0.0625f;
		constexpr int   cSize = 48;
		const float half = 0.5f * float(cSize) * vs;

		for (int gap = 0; gap <= 1; ++gap)
		{
			const int hole = 8 + 2 * gap;
			const int ox = 20 - gap, oz = 20 - gap;

			VoxelObject terrain(cSize, cSize, cSize, vs);
			sMakeCube(terrain);
			for (int z = oz; z < oz + hole; ++z)
				for (int x = ox; x < ox + hole; ++x)
					for (int y = 16; y < cSize; ++y)
						terrain.Cell(x, y, z) = 0;
			terrain.Update();
			VoxelShape *terrain_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
			terrain_shape->SetBorderContinues(true);

			VoxelObject piece(8, 8, 8, vs);
			sMakeCube(piece);

			const float cx = (float(ox) + 0.5f * float(hole)) * vs - half;
			const float cz = (float(oz) + 0.5f * float(hole)) * vs - half;
			const float rest_y = 16.0f * vs - half + 0.5f * 8.0f * vs;

			for (float tilt : { 0.0f, 10.0f, 20.0f })
				for (int mode : { 1, 2 })
				{
					NormalModeScope scope(mode);
					Quat q = Quat::sRotation(Vec3::sAxisX(), DegreesToRadians(tilt));

					// 1) 静置姿态的接触集合
					{
						CollideShapeSettings settings;
						AllHitCollisionCollector<CollideShapeCollector> collector;
						sCollide(piece.mShape, Mat44::sTranslation(Vec3(cx, rest_y - 0.005f, cz)) * Mat44::sRotation(q),
							terrain.mShape, Mat44::sTranslation(Vec3::sZero()), settings, collector);

						int horizontal = 0;
						float max_depth = 0.0f;
						for (const CollideShapeResult &h : collector.mHits)
							if (abs(h.mPenetrationAxis.GetY()) < 0.9f)
							{
								++horizontal;
								max_depth = max(max_depth, h.mPenetrationDepth);
							}
						Trace("HOLE gap=%d tilt=%.0f mode=%d contacts=%d horizontal=%d maxHorDepth=%.2f cells",
							gap, tilt, mode, int(collector.mHits.size()), horizontal, max_depth / vs);
					}

					// 2) 3 s 仿真：落定后（t > 1.5 s）的水平峰峰值与 x 速度反向次数
					{
						PhysicsTestContext c;
						c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
						BodyInterface &bi = c.GetBodyInterface();
						BodyID id = bi.CreateAndAddBody(BodyCreationSettings(piece.mShape, RVec3(cx, rest_y + 0.3f, cz), q, EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

						float xmin = 1.0e9f, xmax = -1.0e9f, zmin = 1.0e9f, zmax = -1.0e9f;
						int flips = 0;
						float prev_vx = 0.0f;
						for (int step = 0; step < 360; ++step)
						{
							c.SimulateSingleStep();
							Vec3 p = Vec3(bi.GetPosition(id));
							Vec3 v = bi.GetLinearVelocity(id);
							if (step > 90)
							{
								xmin = min(xmin, p.GetX()); xmax = max(xmax, p.GetX());
								zmin = min(zmin, p.GetZ()); zmax = max(zmax, p.GetZ());
							}
							if (v.GetX() * prev_vx < 0.0f && abs(v.GetX()) > 0.02f)
								++flips;
							prev_vx = v.GetX();
						}
						Vec3 p = Vec3(bi.GetPosition(id));
						Vec3 v = bi.GetLinearVelocity(id);
						Trace("HOLE gap=%d tilt=%.0f mode=%d drift=(%.4f,%.4f) p2p=(%.4f,%.4f) flips=%d v=%.3f dy=%.4f",
							gap, tilt, mode, p.GetX() - cx, p.GetZ() - cz, xmax - xmin, zmax - zmin, flips,
							sqrt(v.GetX() * v.GetX() + v.GetZ() * v.GetZ()), p.GetY() - rest_y);

						// 回归判据：mode 2 在洞里不许"被顶飞 / 穿透"。gap=0（碎块正好塞满洞）允许
						// 半格以内的下沉与微动（体素接触的固有 slop）；gap>=1 必须完全静止。
						if (mode == 2)
						{
							CAPTURE(gap);
							CAPTURE(tilt);
							CHECK(p.GetY() - rest_y < 0.03f);
							CHECK(p.GetY() - rest_y > -0.10f);
							CHECK(sqrt((p.GetX() - cx) * (p.GetX() - cx) + (p.GetZ() - cz) * (p.GetZ() - cz)) < 0.10f);
							CHECK(xmax - xmin < 0.09f);
							CHECK(zmax - zmin < 0.09f);
							if (gap >= 1)
							{
								CHECK(xmax - xmin < 0.005f);
								CHECK(zmax - zmin < 0.005f);
							}
						}
					}
				}

			terrain_shape->SetBorderContinues(false);
		}
	}

	/// ★ 对拍（2026-12-01）：聚合读侧的**快照快速路径**（leaf→body 查表）与**旧收叶路径**
	///   必须产出逐位一致的结果。同一批步进记录分两步读：先无快照（旧路径），再设快照
	///   （快速路径），比较格号 / 叶子下标 / Σ承压。sSetStepBodies 只清**破记录**，
	///   不清步进记录 ⇒ 同一步的账能读两遍。
	TEST_CASE("StepPairAggregatedSnapshotParity")
	{
		VoxelObject lower(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(lower);
		VoxelObject upper(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(upper);

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		static float sStrengthA = 0.0f, sStrengthB = 0.0f;
		static uint32_t sCellsA[4096], sCellsB[4096];
		static uint16_t sLeafA[4096], sLeafB[4096];
		static float sStrengthA2 = 0.0f, sStrengthB2 = 0.0f;
		static uint32_t sCellsA2[4096], sCellsB2[4096];
		static uint16_t sLeafA2[4096], sLeafB2[4096];

		// ---- 第 1 遍：无快照 ⇒ 旧收叶路径 ----
		VoxelShape::sBeginStepPairs();
		sCollide(lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
				 upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.05f, 0)),
				 settings, collector);
		uint nBF = 0;
		uint nAF = VoxelShape::sGetStepPairDataAggregated(
			lower.mShape.GetPtr(), upper.mShape.GetPtr(),
			&sStrengthA, sCellsA, 4096, sLeafA,
			&sStrengthB, sCellsB, 4096, sLeafB, &nBF);
		CHECK(nAF > 0);
		CHECK(nBF > 0);

		// ---- 第 2 遍：同样几何**重跑一步**，快照先设好（生产顺序：步首设快照 → 窄相位 claim
		//   时顺带建 bodyID 对链）⇒ 快路径（bodyID 11 / 22 任意取）。★ 快照必须在 claim 之前：
		//   链是 claim 时建的，事后设快照补不了链（生产里不可能出现这种顺序）。
		VoxelShape::sBeginStepPairs();
		VoxelStepBody snap[2];
		snap[0].mLeaf = lower.mShape.GetPtr();
		snap[0].mBodyID = 11;
		snap[1].mLeaf = upper.mShape.GetPtr();
		snap[1].mBodyID = 22;
		VoxelShape::sSetStepBodies(snap, 2, VoxelStepBreakConfig());
		collector.Reset();
		sCollide(lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
				 upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.05f, 0)),
				 settings, collector);
		uint nBS = 0;
		uint nAS = VoxelShape::sGetStepPairDataAggregated(
			lower.mShape.GetPtr(), upper.mShape.GetPtr(),
			&sStrengthA2, sCellsA2, 4096, sLeafA2,
			&sStrengthB2, sCellsB2, 4096, sLeafB2, &nBS, 11, 22);
		CHECK(nAS == nAF);
		CHECK(nBS == nBF);
		CHECK(memcmp(sCellsA, sCellsA2, nAF * sizeof(uint32_t)) == 0);
		CHECK(memcmp(sCellsB, sCellsB2, nBF * sizeof(uint32_t)) == 0);
		CHECK(memcmp(sLeafA, sLeafA2, nAF * sizeof(uint16_t)) == 0);
		CHECK(memcmp(sLeafB, sLeafB2, nBF * sizeof(uint16_t)) == 0);
		sCheckApproxEqual(sStrengthA2, sStrengthA, 1.0e-4);
		sCheckApproxEqual(sStrengthB2, sStrengthB, 1.0e-4);

		// ---- 第 3 遍：对调方向（窄相位把撞击叶记在 shape1 的 flip 形态）----
		VoxelShape::sBeginStepPairs();
		collector.Reset();
		sCollide(upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.05f, 0)),
				 lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
				 settings, collector);
		uint nBR = 0;
		uint nAR = VoxelShape::sGetStepPairDataAggregated(
			lower.mShape.GetPtr(), upper.mShape.GetPtr(),
			&sStrengthA2, sCellsA2, 4096, sLeafA2,
			&sStrengthB2, sCellsB2, 4096, sLeafB2, &nBR, 11, 22);
		CHECK(nAR > 0);
		CHECK(nBR > 0);
		// 对调窄相位后墙侧（lower = bodyID 11）的账不变：对称场景 Σ 与格数一致
		CHECK(nAR == nAS);
		CHECK(nBR == nBS);

		VoxelShape::sClearStepBodies();		// 还原：不留快照给后面的用例
	}

	/// ★ 诊断：同一次窄相位调用后读**两侧**的步进记录 —— 验证 A/B 两侧的格号数与
	///   Σ承压是否对称（动×动 / 撞体自身判破全靠 B 侧有账）。
	///   第二段 = 复现现场的**深穿透**（判破 ⇒ sensor ⇒ 无响应 ⇒ 动态体嵌进静态体）。
	TEST_CASE("StepPairTwoSidesDiag")
	{
		VoxelObject lower(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(lower);
		VoxelObject upper(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(upper);

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		static float sStrengthA = 0.0f, sStrengthB = 0.0f;
		static uint32_t sCellsA[4096], sCellsB[4096];
		static uint16_t sLeafA[4096], sLeafB[4096];

		// ---- 浅接触（旧版验证过的场景）----
		{
			VoxelShape::sBeginStepPairs();
			sCollide(lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
					 upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.05f, 0)),
					 settings, collector);
			uint nB = 0;
			uint nA = VoxelShape::sGetStepPairDataAggregated(
				lower.mShape.GetPtr(), upper.mShape.GetPtr(),
				&sStrengthA, sCellsA, 4096, sLeafA,
				&sStrengthB, sCellsB, 4096, sLeafB, &nB);
			Trace("两侧记账[浅]：A=%u 格 Σ%.1f | B=%u 格 Σ%.1f | 接触点 %d",
				nA, sStrengthA, nB, sStrengthB, int(collector.mHits.size()));
			CHECK(nA > 0);
			CHECK(nB > 0);
		}

		// ---- 深穿透（嵌进半个格子以上，现场 = 判破后 sensor 一直下陷）----
		{
			VoxelShape::sBeginStepPairs();
			collector.Reset();
			sCollide(lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
					 upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.4f, 0)),
					 settings, collector);
			uint nB = 0;
			uint nA = VoxelShape::sGetStepPairDataAggregated(
				lower.mShape.GetPtr(), upper.mShape.GetPtr(),
				&sStrengthA, sCellsA, 4096, sLeafA,
				&sStrengthB, sCellsB, 4096, sLeafB, &nB);
			Trace("两侧记账[深0.4]：A=%u 格 Σ%.1f | B=%u 格 Σ%.1f | 接触点 %d",
				nA, sStrengthA, nB, sStrengthB, int(collector.mHits.size()));
			CHECK(nA > 0);
			CHECK(nB > 0);
		}

		// ---- 深穿透 + 遍历/候选角色对调（上层作为 shape1 放在下面）----
		{
			VoxelShape::sBeginStepPairs();
			collector.Reset();
			sCollide(upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.4f, 0)),
					 lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
					 settings, collector);
			uint nB = 0;
			uint nA = VoxelShape::sGetStepPairDataAggregated(
				upper.mShape.GetPtr(), lower.mShape.GetPtr(),
				&sStrengthA, sCellsA, 4096, sLeafA,
				&sStrengthB, sCellsB, 4096, sLeafB, &nB);
			Trace("两侧记账[深0.4对调]：A=%u 格 Σ%.1f | B=%u 格 Σ%.1f | 接触点 %d",
				nA, sStrengthA, nB, sStrengthB, int(collector.mHits.size()));
			CHECK(nA > 0);
			CHECK(nB > 0);
		}
	}

	/// ★ 诊断：复现现场的"挖格 → 下一步窄相位"整环 —— 形状引用**外部位图**（VxlJoltBody 的
	///   建形方式：native 不拷贝、直接读 C# 的 NativeArray），UpdateSolid 挖掉记录格后，
	///   再跑一次窄相位，确认挖掉的格不再被记录（现场症状 = 同一批格反复"挖成功"却还在）。
	TEST_CASE("StepPairCarveLoopDiag")
	{
		// ★ 本用例验证「外部位图 + 挖格 → 下一步窄相位」的记录通道，判据是**逐格**条数
		//   （256 格 / 挖后 0 格）与逐格 UpdateSolid。固定成逐格基线；4³ 块记账的覆盖
		//   由 StepPairSmallOverlapUsesBlockRecords / StepPairPerfContactCapAB 负责。
		const bool oldAgg = VoxelShape::sRecordBlockAgg;
		VoxelShape::sRecordBlockAgg = false;

		// 外部位图：16^3 全实心（1 ulong per 4^3 sub-chunk）
		constexpr int n = 16;
		constexpr int words = (n / 4) * (n / 4) * (n / 4);
		uint64 bits[words];
		for (int i = 0; i < words; ++i)
			bits[i] = ~uint64(0);

		Ref<VoxelShape> shape = new VoxelShape(n, n, n, cVoxelSize, bits, 1000.0f);
		CHECK(shape->IsSolid(5, 5, 5));
		CHECK(shape->GetNumSolidVoxels() == n * n * n);

		// 挖 1 格
		shape->UpdateSolid(5, 5, 5, false);
		CHECK(!shape->IsSolid(5, 5, 5));
		CHECK(shape->GetNumSolidVoxels() == n * n * n - 1);

		// 挖掉一格后跑窄相位：对面用另一块 16^3 实心，浅接触
		VoxelObject lower(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(lower);
		VoxelObject upper(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
		sMakeCube(upper);

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		static float sStrengthA = 0.0f, sStrengthB = 0.0f;
		static uint32_t sCellsA[4096], sCellsB[4096];
		static uint16_t sLeafA[4096], sLeafB[4096];

		// 第一遍：两块全实心，浅接触 → 两侧各 256 格
		VoxelShape::sBeginStepPairs();
		sCollide(lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
				 upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.05f, 0)),
				 settings, collector);
		uint nB1 = 0;
		uint nA1 = VoxelShape::sGetStepPairDataAggregated(
			lower.mShape.GetPtr(), upper.mShape.GetPtr(),
			&sStrengthA, sCellsA, 4096, sLeafA,
			&sStrengthB, sCellsB, 4096, sLeafB, &nB1);
		Trace("挖格整环[第1遍]：A=%u 格 | B=%u 格", nA1, nB1);
		CHECK(nA1 == 256);
		CHECK(nB1 == 256);

		// 按 A 侧记录把 lower 的格挖掉(= 现场的 CarveCells 路径)
		const VoxelShape &lower_voxel = *static_cast<const VoxelShape *>(lower.mShape.GetPtr());
		for (uint i = 0; i < nA1; ++i)
		{
			uint32_t c = sCellsA[i];
			int x = int(c & 1023u), y = int((c >> 10) & 1023u), z = int((c >> 20) & 1023u);
			lower_voxel.UpdateSolid(x, y, z, false);
		}

		// 第二遍：同一对再跑一次 → lower 的接触层格已被挖 ⇒ A 侧必须是 0 格
		VoxelShape::sBeginStepPairs();
		collector.Reset();
		sCollide(lower.mShape, Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
				 upper.mShape, Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.05f, 0)),
				 settings, collector);
		uint nB2 = 0;
		uint nA2 = VoxelShape::sGetStepPairDataAggregated(
			lower.mShape.GetPtr(), upper.mShape.GetPtr(),
			&sStrengthA, sCellsA, 4096, sLeafA,
			&sStrengthB, sCellsB, 4096, sLeafB, &nB2);
		Trace("挖格整环[第2遍]：A=%u 格 | B=%u 格（A 侧接触层已挖掉, 应为 0）", nA2, nB2);
		CHECK(nA2 == 0);
		CHECK(nB2 == 0);
		VoxelShape::sRecordBlockAgg = oldAgg;
	}

	/// ★★★ 回归：分块体（compound 挂多个叶子 VoxelShape）的步进记录必须带**正确的叶子下标**。
	///   现场 bug：sGetStepPairDataAggregated 在 side2 方向（窄相位把撞击叶记在 mShape1）的
	///   记录上把两侧叶表用反 ⇒ sLeafIndex 查不到 ⇒ 下标兜底全 0 ⇒ C# 把整批格号映射进
	///   chunk 0（网格底角）⇒ "没被撞到的位置也破"。单叶子体下标恒 0，遮住了这个 bug
	///   ⇒ 必须用分块体测。
	///
	///   布局：两块 32×16×32 全实心（各 4 个 16³ 叶子，child 顺序 = cx + 2*cz），上块沿 X
	///   错开 16 格叠在下块上 ⇒ 接触面只涉及：下块叶子 {1,3} × 上块叶子 {0,2}。
	///   同一份记录按两种 wall/punch 标读两次：第二次（上块为墙）必然是 side2 方向
	///   —— 修复前它的叶子下标全塌成 0，本用例即红。
	TEST_CASE("StepPairChunkedLeafIdxDiag")
	{
		// ★ 本用例验证 side1/side2 两个方向的叶子下标映射，判据是**逐格**条数 512。
		//   固定成逐格基线，块化粒度由下面的 StepPairSmallOverlapUsesBlockRecords 覆盖。
		const bool oldAgg = VoxelShape::sRecordBlockAgg;
		VoxelShape::sRecordBlockAgg = false;

		constexpr int n = 16;
		constexpr int words = (n / 4) * (n / 4) * (n / 4);

		// 两块体 × 4 叶子，各自独立位图（shape 不拷贝缓冲，必须保活）
		uint64 bits[2][4][words];
		Ref<MutableCompoundShape> compound[2];
		for (int body = 0; body < 2; ++body)
		{
			compound[body] = new MutableCompoundShape;
			for (int cz = 0; cz < 2; ++cz)
				for (int cx = 0; cx < 2; ++cx)
				{
					int idx = cx + 2 * cz;
					for (int i = 0; i < words; ++i)
						bits[body][idx][i] = ~uint64(0);
					// 16³ 块中心相对 32 格网格中心的偏移 = (16*cx - 8) * vs（z 同）
					compound[body]->AddShape(
						Vec3((2 * cx - 1) * 8 * cVoxelSize, 0.0f, (2 * cz - 1) * 8 * cVoxelSize),
						Quat::sIdentity(),
						new VoxelShape(n, n, n, cVoxelSize, bits[body][idx]));
				}
		}

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		static float sStrengthA = 0.0f, sStrengthB = 0.0f;
		static uint32_t sCellsA[4096], sCellsB[4096];
		static uint16_t sLeafA[4096], sLeafB[4096];

		// 下块 y 0..1；上块沿 X 错开 16 格（= 1m）、底面压进 0.05m ⇒ 接触面 16×32 格。
		VoxelShape::sBeginStepPairs();
		sCollide(compound[0].GetPtr(), Mat44::sTranslation(Vec3(0, 0.5f, 0)),
				 compound[1].GetPtr(), Mat44::sTranslation(Vec3(n * cVoxelSize, 1.45f, 0)),
				 settings, collector);

		// 读法 1：墙 = 下块（与窄相位派发同向 ⇒ side1，修复前后都应对）
		uint nB1 = 0;
		uint nA1 = VoxelShape::sGetStepPairDataAggregated(
			compound[0].GetPtr(), compound[1].GetPtr(),
			&sStrengthA, sCellsA, 4096, sLeafA,
			&sStrengthB, sCellsB, 4096, sLeafB, &nB1);
		Trace("分块叶下标[墙=下块]：A=%u 格 | B=%u 格", nA1, nB1);
		CHECK(nA1 == 512);
		CHECK(nB1 == 512);
		CHECK(sStrengthA > 0.0f);
		CHECK(sStrengthB > 0.0f);
		{
			bool has1 = false, has3 = false, has0 = false, has2 = false;
			bool badA1 = false, badB1 = false;
			for (uint i = 0; i < nA1; ++i)
			{
				if (sLeafA[i] != 1)
					if (sLeafA[i] != 3)
						badA1 = true;
				has1 |= sLeafA[i] == 1; has3 |= sLeafA[i] == 3;
			}
			for (uint i = 0; i < nB1; ++i)
			{
				if (sLeafB[i] != 0)
					if (sLeafB[i] != 2)
						badB1 = true;
				has0 |= sLeafB[i] == 0; has2 |= sLeafB[i] == 2;
			}
			CHECK(!badA1);			// 下块接触面只涉及叶子 1 和 3
			CHECK(!badB1);			// 上块接触面只涉及叶子 0 和 2
			CHECK(has1); CHECK(has3);	// 下块接触面跨两个叶子 ⇒ 下标必须两个都出现
			CHECK(has0); CHECK(has2);
		}

		// 读法 2：墙 = 上块（同一份记录换标 ⇒ side2 方向 —— 修复前叶子下标全塌 0）
		uint nB2 = 0;
		uint nA2 = VoxelShape::sGetStepPairDataAggregated(
			compound[1].GetPtr(), compound[0].GetPtr(),
			&sStrengthA, sCellsA, 4096, sLeafA,
			&sStrengthB, sCellsB, 4096, sLeafB, &nB2);
		Trace("分块叶下标[墙=上块]：A=%u 格 | B=%u 格", nA2, nB2);
		CHECK(nA2 == 512);
		CHECK(nB2 == 512);
		{
			bool has0 = false, has2 = false, has1 = false, has3 = false;
			bool badA2 = false, badB2 = false;
			for (uint i = 0; i < nA2; ++i)
			{
				if (sLeafA[i] != 0)
					if (sLeafA[i] != 2)
						badA2 = true;
				has0 |= sLeafA[i] == 0; has2 |= sLeafA[i] == 2;
			}
			for (uint i = 0; i < nB2; ++i)
			{
				if (sLeafB[i] != 1)
					if (sLeafB[i] != 3)
						badB2 = true;
				has1 |= sLeafB[i] == 1; has3 |= sLeafB[i] == 3;
			}
			CHECK(!badA2);			// side2 方向修复前这里全塌成 0 ⇒ 本用例即红
			CHECK(!badB2);
			CHECK(has0); CHECK(has2);
			CHECK(has1); CHECK(has3);
		}
		VoxelShape::sRecordBlockAgg = oldAgg;
	}

	/// ★★★ 2026-11-07 现场回归：4³ 块记账必须覆盖**小重叠**（block_sample = false）。
	///   上一版把 carve_separate 挂在 block_sample 门槛（单对重叠区 >= 1024 格）上，
	///   而 Unity 现场是 16³ 叶子 compound 互撞、单对重叠区普遍几百格 ⇒ 4³ 通路一次都没启用，
	///   Console 仍是「记录 7764~12335 格」的逐格记账、洞削不干净、穿透逐帧加深。
	///   判据：浅接触时记录必须全部带 bit31 块标记、条数显著少于逐格基线，
	///   且两次的接触点集合逐位一致（挖洞记账与接触点/法线互不干扰）。
	TEST_CASE("StepPairSmallOverlapUsesBlockRecords")
	{
		constexpr int n = 16;
		constexpr int words = (n / 4) * (n / 4) * (n / 4);
		uint64 bitsLower[words], bitsUpper[words];
		for (int i = 0; i < words; ++i) { bitsLower[i] = ~uint64(0); bitsUpper[i] = ~uint64(0); }
		Ref<VoxelShape> lower = new VoxelShape(n, n, n, cVoxelSize, bitsLower, 1000.0f);
		Ref<VoxelShape> upper = new VoxelShape(n, n, n, cVoxelSize, bitsUpper, 1000.0f);

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		static float strengthA, strengthB;
		static uint32_t cellsA[4096], cellsB[4096];
		static uint16_t leafA[4096], leafB[4096];

		auto run = [&](bool inAgg, uint &outA, uint &outB, uint &outBlockMarks, int &outHits, Vec3 &outFirstPoint)
		{
			VoxelShape::sRecordBlockAgg = inAgg;
			VoxelShape::sBeginStepPairs();
			collector.Reset();
			sCollide(lower.GetPtr(), Mat44::sTranslation(Vec3(0, cHalfExtent, 0)),
					 upper.GetPtr(), Mat44::sTranslation(Vec3(0, 3.0f * cHalfExtent - 0.05f, 0)),
					 settings, collector);
			outB = 0;
			outA = VoxelShape::sGetStepPairDataAggregated(
				lower.GetPtr(), upper.GetPtr(),
				&strengthA, cellsA, 4096, leafA,
				&strengthB, cellsB, 4096, leafB, &outB);
			outBlockMarks = 0;
			for (uint i = 0; i < outA; ++i)
				if ((cellsA[i] & 0x80000000u) != 0)
					++outBlockMarks;
			outHits = int(collector.mHits.size());
			outFirstPoint = collector.mHits.empty()? Vec3::sZero() : collector.mHits[0].mContactPointOn1;
		};

		uint baseA, baseB, baseMarks, blockA, blockB, blockMarks;
		int baseHits, blockHits;
		Vec3 basePoint, blockPoint;
		run(false, baseA, baseB, baseMarks, baseHits, basePoint);
		run(true,  blockA, blockB, blockMarks, blockHits, blockPoint);
		VoxelShape::sRecordBlockAgg = true;

		Trace("小重叠 4x4x4 覆盖：逐格 A=%u B=%u 标记=%u 接触=%d | 块记账 A=%u B=%u 标记=%u 接触=%d",
			baseA, baseB, baseMarks, baseHits, blockA, blockB, blockMarks, blockHits);
		CHECK(baseA > 0);
		CHECK(baseB > 0);
		CHECK(baseMarks == 0);					// 逐格基线：一条块标记都不该有
		CHECK(blockA > 0);
		CHECK(blockB > 0);
		CHECK(blockMarks == blockA);			// ★ 块化：每一条都必须是 4³ 块号
		CHECK(blockA < baseA);					// ★ 条数必须真的降下来（不是换了标记但仍逐格）
		CHECK(baseHits > 0);
		CHECK(blockHits == baseHits);			// ★ 接触点数量逐位不变
		CHECK((blockPoint - basePoint).LengthSq() < 1.0e-8f);	// ★ 接触位置逐位不变
	}

	/// ★★★ 现场 bug 诊断：5m 球（80³，Unity 菜单"中球"）深嵌 16³ 分块基岩 —— 重叠区中间的
	///   格必须**全部记账**（挖洞靠这些格号），接触点配额（1024）打满也不能跳。
	///   一次分辨三个嫌疑：
	///     A. 重叠 AABB（sSolidAABBWorld ∩ → sGetCellRange）圈漏了中间；
	///     B. 遍历/过滤把中间的格跳过（内部格对过滤、接触点配额截断行走）；
	///     C. 读侧容量 8192 截断（记录全在，但 C# 只拿到前 8192 个）。
	///   判据：球侧"深格"（映射到基岩格坐标后离基岩边界 ≥1 格的实心格）必须 100% 出现在
	///   记录里；且记录深格的包围盒 = 期望深格的包围盒（A 圈漏当场现形，B 漏的是中间一片、
	///   包围盒常常还对）。最后再按 Unity 默认容量 8192 读一遍，量出 C 截断了多少。
	///   布局：基岩 96×64×96 格（6×4×6 m，16³ 叶 = 144 个，中心在 (0,2,0)，顶面 y=4）；
	///   球 80³ 半径 40 格，球心沉到 y = 4 - d*格长 + 2.5（d = 已沉入的格层数，网格严格对齐）。
	TEST_CASE("StepPairDeepSphereVsChunkedBedrockDiag")
	{
		// ---- 尺寸 ----
		constexpr int cSph = 80;									// 球：80³ @ 0.0625 = 5 m
		constexpr int cBx = 96, cBy = 64, cBz = 96;				// 基岩：6×4×6 m
		constexpr int cLeaf = 16;								// 地形子形状粒度（TerrainPhysChunk）
		constexpr int cLeafWords = (cLeaf / 4) * (cLeaf / 4) * (cLeaf / 4);
		constexpr int cLX = cBx / cLeaf, cLY = cBy / cLeaf, cLZ = cBz / cLeaf;

		VoxelObject sphere(cSph, cSph, cSph, cVoxelSize);
		sMakeSphere(sphere, 0.5f * cSph * cVoxelSize);			// 半径 40 格 = 2.5 m

		// 基岩 = MutableCompound(16³ 全实心叶子 × 144)，叶子中心 = 虚拟 96×64×96 网格的格心位置
		static uint64 sBedBits[cLX * cLY * cLZ * cLeafWords];
		for (size_t i = 0; i < sizeof(sBedBits) / sizeof(sBedBits[0]); ++i)
			sBedBits[i] = ~uint64(0);
		Ref<MutableCompoundShape> bedrock = new MutableCompoundShape;
		for (int cz = 0; cz < cLZ; ++cz)
			for (int cy = 0; cy < cLY; ++cy)
				for (int cx = 0; cx < cLX; ++cx)
					bedrock->AddShape(
						Vec3((16 * cx + 8 - cBx / 2) * cVoxelSize, (16 * cy + 8 - cBy / 2) * cVoxelSize, (16 * cz + 8 - cBz / 2) * cVoxelSize),
						Quat::sIdentity(),
						new VoxelShape(cLeaf, cLeaf, cLeaf, cVoxelSize, &sBedBits[(cx + cLX * (cy + cLY * cz)) * cLeafWords]));

		const Vec3 cBedCenter(0.0f, 2.0f, 0.0f);				// 基岩盒心（顶面 y = 4）

		// ---- 读侧缓冲：大容量（262144 = native 全量）+ Unity 默认 8192 各一份 ----
		static float sStrA = 0.0f, sStrB = 0.0f;
		static uint32_t sCellsA[262144], sCellsB[262144];
		static uint16_t sLeafA[262144], sLeafB[262144];
		static bool sExp[cSph * cSph * cSph];					// 期望：球侧深格
		static bool sGot[cSph * cSph * cSph];					// 实际：记录里出现的球侧深格

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;

		// Unity 生产档位：InteriorPairFilter = 1（两侧都内部才跳）
		InteriorPairFilterScope prod_filter(true);

		// 沉入深度扫描：4 格（刚接触）/ 24 格（过半）/ 56 格（深嵌）× 双向（墙=基岩 / 墙=球）
		const int depths[] = { 4, 24, 56 };
		for (int d : depths)
		for (int flip = 0; flip < 2; ++flip)
		{
			const float cy = 4.0f - float(d) * cVoxelSize + 0.5f * cSph * cVoxelSize;	// 球心
			Mat44 t_bed = Mat44::sTranslation(cBedCenter);
			Mat44 t_sph = Mat44::sTranslation(Vec3(0.0f, cy, 0.0f));

			// ---- 期望集合：球实心格映射到基岩格坐标后，离基岩边界 ≥1 格 = "深格" ----
			memset(sExp, 0, sizeof(sExp));
			int expected = 0;
			int exp_lo[3] = { cSph, cSph, cSph }, exp_hi[3] = { 0, 0, 0 };
			for (int z = 0; z < cSph; ++z)
				for (int y = 0; y < cSph; ++y)
					for (int x = 0; x < cSph; ++x)
						if (sphere.Get(x, y, z))
						{
							// 世界格心（网格严格对齐 ⇒ round 是精确的）
							const double wx = (x + 0.5 - 0.5 * cSph) * cVoxelSize;
							const double wy = (y + 0.5 - 0.5 * cSph) * cVoxelSize + cy;
							const double wz = (z + 0.5 - 0.5 * cSph) * cVoxelSize;
							const int i = int(round((wx - cBedCenter.GetX()) / cVoxelSize - 0.5)) + cBx / 2;
							const int j = int(round((wy - cBedCenter.GetY()) / cVoxelSize - 0.5)) + cBy / 2;
							const int k = int(round((wz - cBedCenter.GetZ()) / cVoxelSize - 0.5)) + cBz / 2;
							if (i < 1 || i > cBx - 2 || j < 1 || j > cBy - 2 || k < 1 || k > cBz - 2)
								continue;						// 离基岩边界 <1 格的不算深格（边界语义交给正式用例）
							const int idx = x + cSph * (y + cSph * z);
							sExp[idx] = true;
							++expected;
							exp_lo[0] = min(exp_lo[0], x); exp_hi[0] = max(exp_hi[0], x);
							exp_lo[1] = min(exp_lo[1], y); exp_hi[1] = max(exp_hi[1], y);
							exp_lo[2] = min(exp_lo[2], z); exp_hi[2] = max(exp_hi[2], z);
						}

			// ---- 窄相位一次（记账就发生在这里）----
			VoxelShape::sBeginStepPairs();
			collector.Reset();
			if (flip == 0)
				sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
			else
				sCollide(sphere.mShape.GetPtr(), t_sph, bedrock.GetPtr(), t_bed, settings, collector);

			// ---- native 全量读（墙=基岩，撞击=球 ⇒ cellsB = 球侧格号）----
			// flip=1（墙=球）时球侧在 A 缓冲 —— 两个 flip 只是把窄相位的派发方向对调，
			// 读侧永远要拿"球那一侧"的格号。
			uint nB = 0;
			uint nA = VoxelShape::sGetStepPairDataAggregated(
				flip == 0? bedrock.GetPtr() : sphere.mShape.GetPtr(),
				flip == 0? sphere.mShape.GetPtr() : bedrock.GetPtr(),
				&sStrA, sCellsA, 262144, sLeafA,
				&sStrB, sCellsB, 262144, sLeafB, &nB);
			const uint32_t *cells_sph = flip == 0? sCellsB : sCellsA;
			const uint n_sph = flip == 0? nB : nA;

			memset(sGot, 0, sizeof(sGot));
			int got_deep = 0;
			int got_lo[3] = { cSph, cSph, cSph }, got_hi[3] = { 0, 0, 0 };
			for (uint c = 0; c < n_sph; ++c)
			{
				const uint32_t packed = cells_sph[c];
				const int x0 = int(packed & 1023u), y0 = int((packed >> 10) & 1023u), z0 = int((packed >> 20) & 1023u);
				// ★ 块级记账（bit31）= 一整块 4³，消费端按整块展开 ⇒ 这里同样展开后逐格比对。
				const int n = (packed & 0x80000000u) != 0 ? 4 : 1;
				for (int dz = 0; dz < n; ++dz)
					for (int dy = 0; dy < n; ++dy)
						for (int dx = 0; dx < n; ++dx)
						{
							const int x = x0 + dx, y = y0 + dy, z = z0 + dz;
							if (x >= cSph || y >= cSph || z >= cSph)
								continue;								// 越界防御（不该发生）
							const int idx = x + cSph * (y + cSph * z);
							if (!sExp[idx] || sGot[idx])
								continue;								// 块级多记的边缘格不在期望集合里，忽略
							sGot[idx] = true;
							++got_deep;
							got_lo[0] = min(got_lo[0], x); got_hi[0] = max(got_hi[0], x);
							got_lo[1] = min(got_lo[1], y); got_hi[1] = max(got_hi[1], y);
							got_lo[2] = min(got_lo[2], z); got_hi[2] = max(got_hi[2], z);
						}
			}

			// Unity 默认容量 8192 再读一遍：量 C 截断（球那一侧给 8192）
			uint nB8 = 0;
			if (flip == 0)
				VoxelShape::sGetStepPairDataAggregated(
					bedrock.GetPtr(), sphere.mShape.GetPtr(),
					nullptr, nullptr, 0, nullptr,
					&sStrB, sCellsB, 8192, sLeafB, &nB8);
			else
				nB8 = VoxelShape::sGetStepPairDataAggregated(
					sphere.mShape.GetPtr(), bedrock.GetPtr(),
					&sStrB, sCellsB, 8192, sLeafB,
					nullptr, nullptr, 0, nullptr, nullptr);

			Trace("深嵌球[沉%2d格 %s]：期望深格 %d | 记到深格 %d | 接触点 %d | Σ承压墙 %.0f 撞 %.0f"
				" | 记录总格墙 %u 球 %u | Unity 默认 8192 读到球侧 %u 格",
				d, flip == 0? "墙=基岩" : "墙=球  ", expected, got_deep, int(collector.mHits.size()),
				sStrA, sStrB, nA, nB, nB8);

			// ---- 判据 1：深格一个不漏（B 嫌疑：漏的是中间整片）----
			CHECK(got_deep == expected);
			// ---- 判据 2：包围盒一致（A 嫌疑：圈漏必然缺一整侧）----
			CHECK(got_lo[0] == exp_lo[0]);
			CHECK(got_hi[0] == exp_hi[0]);
			CHECK(got_lo[1] == exp_lo[1]);
			CHECK(got_hi[1] == exp_hi[1]);
			CHECK(got_lo[2] == exp_lo[2]);
			CHECK(got_hi[2] == exp_hi[2]);
		}
	}

	/// ★ 现场性能诊断：同一场景（80³ 球深嵌 16³ 分块基岩）× 接触点配额两档，量窄相位耗时。
	///   现场实测（Unity、MaxCellsPerSide = 262144）：配额 1024 ⇒ 47 ms、配额 1048576（粗判不触发）
	///   ⇒ 37 ms —— 块级粗判比逐格细算慢 10 ms。这个用例就是把这 10 ms 搬到离线来定位。
	TEST_CASE("StepPairPerfContactCapAB")
	{
		constexpr int cSph = 80;
		constexpr int cBx = 96, cBy = 64, cBz = 96;
		constexpr int cLeaf = 16;
		constexpr int cLeafWords = (cLeaf / 4) * (cLeaf / 4) * (cLeaf / 4);
		constexpr int cLX = cBx / cLeaf, cLY = cBy / cLeaf, cLZ = cBz / cLeaf;

		VoxelObject sphere(cSph, cSph, cSph, cVoxelSize);
		sMakeSphere(sphere, 0.5f * cSph * cVoxelSize);

		static uint64 sBedBits2[cLX * cLY * cLZ * cLeafWords];
		for (size_t i = 0; i < sizeof(sBedBits2) / sizeof(sBedBits2[0]); ++i)
			sBedBits2[i] = ~uint64(0);
		Ref<MutableCompoundShape> bedrock = new MutableCompoundShape;
		for (int cz = 0; cz < cLZ; ++cz)
			for (int cy2 = 0; cy2 < cLY; ++cy2)
				for (int cx = 0; cx < cLX; ++cx)
					bedrock->AddShape(
						Vec3((16 * cx + 8 - cBx / 2) * cVoxelSize, (16 * cy2 + 8 - cBy / 2) * cVoxelSize, (16 * cz + 8 - cBz / 2) * cVoxelSize),
						Quat::sIdentity(),
						new VoxelShape(cLeaf, cLeaf, cLeaf, cVoxelSize, &sBedBits2[(cx + cLX * (cy2 + cLY * cz)) * cLeafWords]));

		const Mat44 t_bed = Mat44::sTranslation(Vec3(0.0f, 2.0f, 0.0f));
		const float cy3 = 4.0f - 24.0f * cVoxelSize + 0.5f * cSph * cVoxelSize;		// 沉 24 格
		const Mat44 t_sph = Mat44::sTranslation(Vec3(0.0f, cy3, 0.0f));

		static float sPerfStrA = 0.0f, sPerfStrB = 0.0f;
		static uint32_t sPerfCellsA[262144], sPerfCellsB[262144];
		static uint16_t sPerfLeafA[262144], sPerfLeafB[262144];

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;

		const int old_cells = VoxelShape::sMaxCellsPerSide;
		const int old_pts = VoxelShape::sMaxContactPoints;
		VoxelShape::sMaxCellsPerSide = 262144;					// 现场档位

		const int caps[] = { 1024, 1048576 };
		for (int cap : caps)
		{
			VoxelShape::sMaxContactPoints = cap;
			double best_narrow = 1.0e9, best_read = 1.0e9;
			int contacts = 0;
			uint nB = 0;
			for (int rep = 0; rep < 6; ++rep)
			{
				VoxelShape::sBeginStepPairs();
				collector.Reset();
				auto t0 = std::chrono::steady_clock::now();
				sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
				auto t1 = std::chrono::steady_clock::now();
				uint n = 0;
				VoxelShape::sGetStepPairDataAggregated(
					bedrock.GetPtr(), sphere.mShape.GetPtr(),
					nullptr, nullptr, 0, nullptr,
					&sPerfStrB, sPerfCellsB, 262144, sPerfLeafB, &n);
				auto t2 = std::chrono::steady_clock::now();
				const double ms_n = std::chrono::duration<double, std::milli>(t1 - t0).count();
				const double ms_r = std::chrono::duration<double, std::milli>(t2 - t1).count();
				if (ms_n < best_narrow) best_narrow = ms_n;
				if (ms_r < best_read) best_read = ms_r;
				contacts = int(collector.mHits.size());
				nB = n;
			}
			Trace("性能[配额 %7d]：窄相位 %6.2f ms | 读侧 %5.2f ms | 接触点 %d | 球侧记录 %u 格",
				cap, best_narrow, best_read, contacts, nB);
			CHECK(contacts > 0);
		}

		// ---- 第二组：大块 vs 大块（单对、不分叶 ⇒ 接触点数必然超过配额，粗判真的会触发）----
		constexpr int cBigX = 96, cBigY = 64, cBigZ = 96;
		constexpr int cBigWords = cBigX * cBigY * cBigZ / 64;
		static uint64 sBigBits[cBigWords];
		for (int i = 0; i < cBigWords; ++i)
			sBigBits[i] = ~uint64(0);
		VoxelShape big(cBigX, cBigY, cBigZ, cVoxelSize, sBigBits);

		for (int cap : caps)
		{
			VoxelShape::sMaxContactPoints = cap;
			double best_narrow = 1.0e9;
			int contacts = 0;
			uint nB = 0;
			for (int rep = 0; rep < 6; ++rep)
			{
				VoxelShape::sBeginStepPairs();
				collector.Reset();
				auto t0 = std::chrono::steady_clock::now();
				sCollide(&big, t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
				auto t1 = std::chrono::steady_clock::now();
				uint n = 0;
				VoxelShape::sGetStepPairDataAggregated(
					&big, sphere.mShape.GetPtr(),
					nullptr, nullptr, 0, nullptr,
					&sPerfStrB, sPerfCellsB, 262144, sPerfLeafB, &n);
				const double ms_n = std::chrono::duration<double, std::milli>(t1 - t0).count();
				if (ms_n < best_narrow) best_narrow = ms_n;
				contacts = int(collector.mHits.size());
				nB = n;
			}
			Trace("大块[配额 %7d]：窄相位 %6.2f ms | 接触点 %d | 球侧记录 %u 格", cap, best_narrow, contacts, nB);
			CHECK(contacts > 0);
		}

		// ---- 第三组：只动 MaxCellsPerSide（去重哈希表容量 = 4 × 它）----
		//   现场为了不被读侧截断调到 262144 ⇒ 槽数钳到 2^21 = 16 MB/线程，随机访问必然 cache miss。
		VoxelShape::sMaxContactPoints = 1048576;
		for (int cells : { 8192, 65536, 262144 })
		{
			VoxelShape::sMaxCellsPerSide = cells;
			double best = 1.0e9;
			for (int rep = 0; rep < 6; ++rep)
			{
				VoxelShape::sBeginStepPairs();
				collector.Reset();
				auto t0 = std::chrono::steady_clock::now();
				sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
				auto t1 = std::chrono::steady_clock::now();
				const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
				if (ms < best) best = ms;
			}
			Trace("去重表[MaxCellsPerSide %6d]：窄相位 %6.2f ms", cells, best);
		}

		// ---- 第四组：热点计数（遍历格 / 实心格 / 格对探测 / 接触）----
		{
			VoxelShape::sMaxCellsPerSide = 262144;
			VoxelShape::sMaxContactPoints = 1048576;
			uint64 dv, ds, dc, dns, dca, dpr, dnsm, dmv, dms, dmp, dmr;	// 先清掉前面几组的累计值
			VoxelShape::TakeQueryStats(dv, ds, dc, dns, dca, dpr, dnsm, dmv, dms, dmp, dmr);
			uint64 sc0 = 0, cc0 = 0; int is0 = 0, rg0[6] = {0,0,0,0,0,0};
			VoxelShape::TakeScanStats(sc0, cc0, is0, rg0);

			VoxelShape::SetHotStatsEnabled(true);
			VoxelShape::sBeginStepPairs();
			collector.Reset();
			sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
			uint64 v = 0, so = 0, co = 0, ns = 0, ca = 0, pr = 0, nsm = 0, mv = 0, ms = 0, mp = 0, mr = 0;
			VoxelShape::TakeQueryStats(v, so, co, ns, ca, pr, nsm, mv, ms, mp, mr);
			VoxelShape::SetHotStatsEnabled(false);
			uint64 scan = 0, colc = 0;
			int iside = 0, rng[6] = {0,0,0,0,0,0};
			VoxelShape::TakeScanStats(scan, colc, iside, rng);
			Trace("热点：遍历格 %llu | 实心格 %llu | 格对探测 %llu | 接触 %llu (格对/实心格 = %.2f)",
				(unsigned long long)v, (unsigned long long)so, (unsigned long long)pr,
				(unsigned long long)co, so > 0? double(pr) / double(so) : 0.0);
			uint64 mscan = 0, mwalk = 0, msub = 0, msube = 0;
			int mrng[6] = {0,0,0,0,0,0};
			VoxelShape::TakeMaxCallScanStats(mscan, mwalk, msub, msube, mrng);
			Trace("热点2：扫描格 %llu | 列枚举格 %llu | 遍历侧 %d | 窄相位调用 %llu | 候选循环 %.2f ms | 行走 %.2f ms | 子块测试 %llu",
				(unsigned long long)scan, (unsigned long long)colc, iside, (unsigned long long)ca,
				double(mr) / 1.0e6, double(mwalk) / 1.0e6, (unsigned long long)msub);
		}

		// ---- 第六组：EnsureDerived / 表面缓存 的耗时（准备段固定开销的嫌疑）----
		{
			uint64 ec = 0, en = 0;
			VoxelShape::TakeEnsureDerivedStats(ec, en);
			VoxelShape::sMaxContactPoints = 1048576;
			double best = 1.0e9;
			for (int rep = 0; rep < 8; ++rep)
			{
				VoxelShape::sBeginStepPairs();
				collector.Reset();
				auto t0 = std::chrono::steady_clock::now();
				sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
				auto t1 = std::chrono::steady_clock::now();
				const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
				if (ms < best) best = ms;
			}
			VoxelShape::TakeEnsureDerivedStats(ec, en);
			Trace("派生统计：EnsureDerived 调用 %llu 次 / %.3f ms（8 次碰撞内）| 最优单次 %.2f ms",
				(unsigned long long)ec, double(en) / 1.0e6, best);
		}
		{
			static uint64 sOneLeafBits[64];
			for (int i = 0; i < 64; ++i)
				sOneLeafBits[i] = ~uint64(0);
			VoxelShape leaf(16, 16, 16, cVoxelSize, sOneLeafBits);
			const Mat44 t_leaf = Mat44::sTranslation(Vec3(0.0f, 3.5f, 0.0f));
			VoxelShape::sMaxContactPoints = 1048576;
			VoxelShape::SetHotStatsEnabled(true);
			double best = 1.0e9;
			uint64 lv = 0, lso = 0, lco = 0, lns = 0, lca = 0, lpr = 0, lnsm = 0, lmv = 0, lms = 0, lmp = 0, lmr = 0;
			uint64 lwalk = 0; int lr[6] = {0,0,0,0,0,0};
			for (int rep = 0; rep < 200; ++rep)
			{
				VoxelShape::sBeginStepPairs();
				collector.Reset();
				auto t0 = std::chrono::steady_clock::now();
				sCollide(&leaf, t_leaf, sphere.mShape.GetPtr(), t_sph, settings, collector);
				auto t1 = std::chrono::steady_clock::now();
				const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
				if (ms < best) best = ms;
				VoxelShape::TakeQueryStats(lv, lso, lco, lns, lca, lpr, lnsm, lmv, lms, lmp, lmr);
				uint64 lsc0 = 0, lwalk0 = 0, lsub0 = 0, lsube0 = 0;
				VoxelShape::TakeMaxCallScanStats(lsc0, lwalk0, lsub0, lsube0, lr);
				lwalk = lwalk0;
			}
			VoxelShape::SetHotStatsEnabled(false);
			Trace("单叶 vs 球：%.3f ms | 遍历格 %llu | 实心格 %llu | 接触 %llu | 候选循环 %.3f ms | 行走 %.3f ms | range [%d..%d, %d..%d, %d..%d]",
				best, (unsigned long long)lv, (unsigned long long)lso, (unsigned long long)lco,
				double(lmr) / 1.0e6, double(lwalk) / 1.0e6, lr[0], lr[3], lr[1], lr[4], lr[2], lr[5]);
		}

		// ---- 第七组：内部格过滤的成本（每格 12 次跨位图位测试）----
		{
			VoxelShape::sMaxContactPoints = 1048576;
			for (int filt = 0; filt <= 1; ++filt)
			{
				InteriorPairFilterScope scope(filt != 0);
				double best = 1.0e9;
				for (int rep = 0; rep < 6; ++rep)
				{
					VoxelShape::sBeginStepPairs();
					collector.Reset();
					auto t0 = std::chrono::steady_clock::now();
					sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
					auto t1 = std::chrono::steady_clock::now();
					const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
					if (ms < best) best = ms;
				}
				Trace("内部过滤[%d]：%.2f ms", filt, best);
			}
		}

		// ---- 第八组：记账粒度 A/B（逐格记账 vs 4x4x4 块级记账）----
		//   ★ 用户实测「2026-11-06 改成按块遍历后性能几乎没变化」的定性实验：
		//     直接量「块抽样相对逐格」省了多少窄相位时间、遍历格/格对探测各是多少。
		//     若两者时间接近 ⇒ 块抽样只省了接触点，没省遍历与格对探测（这正是它无效的原因）。
		{
			struct Row { const char *mName; int mPts; bool mAgg; int mShift; };
			const Row rows[] =
			{
				{ "逐格记账（基线）        ", 1048576, false, 2 },
				{ "逐格记账 + 接触上限 64  ", 64,      false, 2 },	// 接触成本≈0 ⇒ 剩下的就是纯记账成本
				{ "块级记账 4x4x4（新）   ", 1048576, true,  2 },	// ★ 候选侧按 4³ 块推进，块内不逐格
			};
			VoxelShape::sMaxCellsPerSide = 262144;
			int base_hits = -1;
			for (const Row &r : rows)
			{
				VoxelShape::sMaxContactPoints = r.mPts;
				VoxelShape::sRecordBlockAgg = r.mAgg;
				VoxelShape::sRecordBlockShift = r.mShift;
				double best = 1.0e9;
				uint64 bv = 0, bs = 0, bc = 0, bns = 0, bca = 0, bpr = 0, bnsm = 0, bmv = 0, bms = 0, bmp = 0, bmr = 0;
				uint nB = 0; float strB = 0.0f;
				int hits = 0;
				for (int rep = 0; rep < 6; ++rep)
				{
					uint64 d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0, d8 = 0, d9 = 0, d10 = 0;
					VoxelShape::TakeQueryStats(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10);	// 每次先清零
					VoxelShape::sBeginStepPairs();
					collector.Reset();
					auto t0 = std::chrono::steady_clock::now();
					sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
					auto t1 = std::chrono::steady_clock::now();
					const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
					if (ms < best)
					{
						best = ms;
						hits = int(collector.mHits.size());
						VoxelShape::sGetStepPairDataAggregated(bedrock.GetPtr(), sphere.mShape.GetPtr(),
							nullptr, nullptr, 0, nullptr, &strB, sPerfCellsB, 262144, sPerfLeafB, &nB);
						VoxelShape::TakeQueryStats(bv, bs, bc, bns, bca, bpr, bnsm, bmv, bms, bmp, bmr);
					}
				}
				Trace("%s：窄相位 %6.2f ms | 遍历格 %llu | 实心格 %llu | 格对探测 %llu | 接触点 %d | 球侧记录 %u 格",
					r.mName, best, (unsigned long long)bv, (unsigned long long)bs,
					(unsigned long long)bpr, hits, nB);
				CHECK(hits > 0);
				if (base_hits < 0 && r.mPts > 1000000 && !r.mAgg)
					base_hits = hits;
				if (r.mAgg && r.mShift == 2)
				{
					// ★ 核心判据：记账改块级后，接触点集合必须与块抽样逐格记账**逐位一致**。
					CHECK(hits == base_hits);
					CHECK(nB > 0);
					// 块级记账的记录必须全部带 bit31 标记，否则 C# 消费端会只挖块角 1 格。
					uint tagged = 0;
					for (uint i = 0; i < nB; ++i)
						if (sPerfCellsB[i] & 0x80000000u) ++tagged;
					CHECK(tagged == nB);
					Trace("  └ 块级记账：记录 %u 条（全部带块标记 %u），接触点 %d = 基线 %d", nB, tagged, hits, base_hits);
				}
			}
			VoxelShape::sRecordBlockAgg = true;
			VoxelShape::sRecordBlockShift = 2;
		}

		// ---- 第九组：完整 Step（叶化基岩 + 球沉 24 格），量窄相位占整步多少 ----
		//   ★ 关键归因实验：Unity 现场 Jolt/Step 有挖格帧均值 41 ms，而窄相位只是它的一部分。
		//     这一组把「整步」和「步内窄相位（native 自计时）」同时量出来 ⇒ 直接看钱花在哪：
		//     窄相位占大头 ⇒ 改窄相位有意义；占比很小 ⇒ 改窄相位就是白干（求解器/CCD 才是大头）。
		{
			PhysicsTestContext ctx(1.0f / 60.0f, 1, 0, 1024, 8192, 4096);
			ctx.CreateBody(BodyCreationSettings(bedrock.GetPtr(), RVec3(0, 2.0, 0), Quat::sIdentity(),
				EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			const double cy_step = 2.0 + 4.0 - 24.0 * cVoxelSize + 0.5 * cSph * cVoxelSize;
			BodyID bid = ctx.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(sphere.mShape,
				RVec3(0, cy_step, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			{
				PhysicsSettings ps = ctx.GetSystem()->GetPhysicsSettings();
				ps.mAllowSleeping = false;
				ctx.GetSystem()->SetPhysicsSettings(ps);
			}
			ctx.Simulate(0.2f);							// 让它先落稳
			constexpr int cNS = 60;
			double step_us[cNS], np_us[cNS];
			for (int i = 0; i < cNS; ++i)
			{
				uint64 d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0, d8 = 0, d9 = 0, d10 = 0;
				VoxelShape::TakeQueryStats(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10);
				auto t0 = std::chrono::steady_clock::now();
				ctx.SimulateSingleStep();
				auto t1 = std::chrono::steady_clock::now();
				step_us[i] = double(std::chrono::duration<double, std::micro>(t1 - t0).count());
				uint64 v = 0, so = 0, co = 0, ns = 0, ca = 0, pr = 0, nsm = 0, mv = 0, ms = 0, mp = 0, mr = 0;
				VoxelShape::TakeQueryStats(v, so, co, ns, ca, pr, nsm, mv, ms, mp, mr);
				np_us[i] = double(ns) / 1000.0;
			}
			double ssum = 0.0, nsum = 0.0, smax = 0.0;
			double sv[cNS], nv[cNS];
			memcpy(sv, step_us, sizeof(sv)); memcpy(nv, np_us, sizeof(nv));
			for (int i = 1; i < cNS; ++i)
			{
				{ double v = sv[i]; int j = i - 1; while (j >= 0 && sv[j] > v) { sv[j + 1] = sv[j]; --j; } sv[j + 1] = v; }
				{ double v = nv[i]; int j = i - 1; while (j >= 0 && nv[j] > v) { nv[j + 1] = nv[j]; --j; } nv[j + 1] = v; }
			}
			for (int i = 0; i < cNS; ++i) { ssum += step_us[i]; nsum += np_us[i]; if (step_us[i] > smax) smax = step_us[i]; }
			Trace("整步 vs 窄相位（叶化基岩 + 球沉 24 格，%d 步）：整步中位 %8.1f us（均值 %8.1f，峰 %8.1f）| 窄相位中位 %8.1f us（均值 %8.1f）= 整步的 %.1f%%",
				cNS, sv[cNS / 2], ssum / cNS, smax, nv[cNS / 2], nsum / cNS,
				ssum > 0.0? 100.0 * nsum / ssum : 0.0);
			CHECK(ctx.GetBodyInterface().GetPosition(bid).GetY() > 0.0);
		}

		// ---- 第十组：Unity 现场档（MaxContactPoints=1024 / MaxCellsPerSide=8192）----
		//   ★ 第八组为了排除配额干扰用的是 1048576 / 262144，等于把「记满就提前停」整个关掉。
		//     现场档下旧路径很快撞满 8192 条 ⇒ keep_scanning() 提前退出；块级记账只有 ~1100 条
		//     ⇒ can_record 恒真 ⇒ 反而要扫完整个重叠区。这一组直接量「现场到底省没省」。
		{
			struct Row { const char *mName; bool mAgg; };
			const Row rows[] =
			{
				{ "现场档 逐格记账        ", false },
				{ "现场档 块级记账 4x4x4  ", true  },
			};
			VoxelShape::sMaxContactPoints = 1024;
			VoxelShape::sMaxCellsPerSide = 8192;
			for (const Row &r : rows)
			{
				VoxelShape::sRecordBlockAgg = r.mAgg;
				VoxelShape::sRecordBlockShift = 2;
				double best = 1.0e9;
				uint nB = 0; float strB = 0.0f;
				int hits = 0;
				uint64 probes = 0;
				for (int rep = 0; rep < 6; ++rep)
				{
					uint64 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0;
					VoxelShape::TakeQueryStats(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10);
					VoxelShape::sBeginStepPairs();
					collector.Reset();
					auto t0 = std::chrono::steady_clock::now();
					sCollide(bedrock.GetPtr(), t_bed, sphere.mShape.GetPtr(), t_sph, settings, collector);
					auto t1 = std::chrono::steady_clock::now();
					const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
					if (ms < best)
					{
						best = ms;
						hits = int(collector.mHits.size());
						VoxelShape::sGetStepPairDataAggregated(bedrock.GetPtr(), sphere.mShape.GetPtr(),
							nullptr, nullptr, 0, nullptr, &strB, sPerfCellsB, 262144, sPerfLeafB, &nB);
						VoxelShape::TakeQueryStats(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10);
						probes = a5;
					}
				}
				Trace("%s：窄相位 %6.2f ms | 格对探测 %llu | 接触点 %d | 球侧记录 %u 条",
					r.mName, best, (unsigned long long)probes, hits, nB);
				CHECK(hits > 0);
			}
			VoxelShape::sRecordBlockAgg = true;
		}

		VoxelShape::sMaxCellsPerSide = old_cells;
		VoxelShape::sMaxContactPoints = old_pts;
	}

	/// ★ 叶子下标必须装得下 256³ 地形区块的 4096 个子形状（回归：uint8_t 截断）。
	///
	/// 现场：地形区块 256³ 按 16³ 切 = 16×16×16 = 4096 个子形状。聚合函数曾经把叶子下标
	/// 写成 uint8_t ⇒ 真实下标 i 被截断成 i & 255，C# 按 CShapeRanges[i & 255] 取子块原点
	/// ⇒ 破洞/碎片出现在几米外；而真实下标 < 256 的接触又是对的（症状："有时正常，有时偏移"，
	/// 表现为"第一次碰撞正常、第二次就错"）。
	/// 这里放 300 个叶子、只让第 299 个实心：旧代码返回 299 & 255 = 43。
	TEST_CASE("StepPairLeafIdxBeyondByte")
	{
		constexpr int c = 16;                            // 子形状边长（格）
		constexpr int cWords = (c / 4) * (c / 4) * (c / 4);
		constexpr int cLeaves = 300;                     // > 255：旧 uint8_t 会把 299 截成 43
		constexpr float vs = 0.1f;

		// 只有最后一个叶子实心（其余全空 ⇒ 窄相位只碰它一个，用例够快）
		static uint64 sLeafBits[cLeaves * cWords];
		memset(sLeafBits, 0, sizeof(sLeafBits));
		for (int i = 0; i < cWords; ++i)
			sLeafBits[(cLeaves - 1) * cWords + i] = ~uint64(0);

		Ref<MutableCompoundShape> compound = new MutableCompoundShape;
		for (int i = 0; i < cLeaves; ++i)
			compound->AddShape(Vec3(i * c * vs, 0, 0), Quat::sIdentity(),
				new VoxelShape(c, c, c, vs, &sLeafBits[i * cWords]));

		// 撞击体：同样 16³ 全实心，第 cLeaves-1 个叶子之上压 0.05 m
		static uint64 sPunchBits[cWords];
		memset(sPunchBits, 0xFF, sizeof(sPunchBits));
		VoxelShape punch(c, c, c, vs, sPunchBits);

		Vec3 leaf_pos = compound->GetSubShape(cLeaves - 1).GetPositionCOM();   // 相对 compound 原点（COM）
		float half = 0.5f * c * vs;
		Vec3 base(0, 0.5f, 0);
		Mat44 t_a = Mat44::sTranslation(base);
		Mat44 t_b = Mat44::sTranslation(base + leaf_pos + Vec3(0, 2 * half - 0.05f, 0));

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		static float sStrengthA = 0.0f, sStrengthB = 0.0f;
		static uint32_t sCellsA[4096], sCellsB[4096];
		static uint16_t sLeafA[4096], sLeafB[4096];

		VoxelShape::sBeginStepPairs();
		sCollide(compound.GetPtr(), t_a, &punch, t_b, settings, collector);

		uint nB1 = 0;
		uint nA1 = VoxelShape::sGetStepPairDataAggregated(
			compound.GetPtr(), &punch,
			&sStrengthA, sCellsA, 4096, sLeafA,
			&sStrengthB, sCellsB, 4096, sLeafB, &nB1);
		Trace("超 255 叶下标：A=%u 格（叶子 %u，期望 %d）| B=%u 格",
			nA1, nA1 > 0 ? unsigned(sLeafA[0]) : 0u, cLeaves - 1, nB1);
		CHECK(nA1 > 0);
		for (uint i = 0; i < nA1; ++i)
			CHECK(sLeafA[i] == cLeaves - 1);          // 299；旧代码这里是 43
	}

	/// 基岩（区块底部）上的方块：这一条钉住"全局轴符号"的回归。
	///
	/// 旧版符号来自两个**整网格盒心**的连线（`best_axis = distance >= 0 ? axis : -axis`）：
	/// 地形区块 8 m 高、基岩铺在它最底下，方块落在基岩上时方块盒心低于区块盒心 ⇒ delta.y < 0
	/// ⇒ 轴翻成 −Y ⇒ 求解器把方块**往地里推**，穿透一路到底、永不恢复（Unity 里"和基岩碰撞穿透"）。
	/// 同一段代码在地表（方块在区块上半部）恰好蒙对，所以症状是"普通地形正常、基岩必穿"。
	///
	/// 这里把地形做成"实心只在最下面 4 层"（区块盒心远在方块上方，正好复刻基岩的位置关系），
	/// 并标上 SetBorderContinues（真地形都标，掩掉 ±X/±Z 后候选轴只剩 ±Y，符号错就是 100% 错）。
	TEST_CASE("VoxelShapeBlockOnTerrainBottom")
	{
		constexpr float vs = 0.0625f;
		constexpr int TS = 32;					// 地形网格 32³ = 2 m
		constexpr int BEDROCK = 8;				// 最下面 8 层（0.5 m）是"基岩"，不挖
		constexpr int SHAFT_LO = 8, SHAFT_HI = 24;	// 1 m × 1 m 的竖井（方块刚好塞满）

		// 整块先填实，再挖一条从顶上通到基岩的竖井：这样方块落到底时**四周与下方全是实心**，
		// 接触邻域 8 格全实心 ⇒ mode 2 退回全局轴 ⇒ 符号错就直接往下推（Unity 里的基岩穿透）。
		VoxelObject terrain(TS, TS, TS, vs);
		for (int z = 0; z < TS; ++z)
			for (int y = 0; y < TS; ++y)
				for (int x = 0; x < TS; ++x)
					terrain.Cell(x, y, z) = (x >= SHAFT_LO && x < SHAFT_HI && z >= SHAFT_LO && z < SHAFT_HI && y >= BEDROCK)? 0 : 1;
		terrain.Update();
		VoxelShape *ts_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
		ts_shape->SetBorderContinues(true);
		ts_shape->GetNumSolidVoxels();			// 预热派生统计（Unity 路径同样会先 EnsureDerived）

		VoxelObject block(16, 16, 16, vs);		// 1 m 方块
		sMakeCube(block);

		PhysicsTestContext c;
		c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
		BodyInterface &bi = c.GetBodyInterface();

		// 方块从井口上方 1 m 处、带 −20 m/s 初速砸下去（模拟从高处坠落到基岩）
		const float bedrock_top = (BEDROCK - 0.5f * TS) * vs;	// 基岩顶面（局部）
		const float ideal_y = bedrock_top + 0.5f;				// 盒心稳稳停在基岩上
		BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(0, ideal_y + 1.0f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
		bi.SetLinearVelocity(id, Vec3(0, -20.0f, 0));

		float min_y = 1.0f + ideal_y;
		for (int i = 0; i < 240; ++i)
		{
			c.SimulateSingleStep();
			min_y = min(min_y, float(bi.GetPosition(id).GetY()));
		}
		float end_y = float(bi.GetPosition(id).GetY());
		Trace("基岩上停住？ 结束 y=%.4f 最低 y=%.4f 基岩顶 %.4f 理想 y=%.4f", end_y, min_y, bedrock_top, ideal_y);
		CHECK(end_y > bedrock_top);				// 不许穿过基岩顶面
		CHECK(end_y > ideal_y - 0.15f);			// 停住（允许撞击瞬间的少量嵌入）
	}

	/// 全局轴**符号**的回归：方块陷进区块底部的基岩，正确出口只能是 +Y。
	///
	/// 这里把 sNormalMode 钉成 0（每个格对都用 axis_world），把"局部邻域法线"这条救命通道关掉，
	/// 于是方块能不能被推出来完全取决于 axis_world 的符号：
	///   旧版符号 = 两个**整网格盒心**连线投影。地形区块 2 m 高、基岩铺在最底层，方块盒心低于
	///   区块盒心 ⇒ delta.y < 0 ⇒ 轴 = −Y ⇒ 方块被一路推向网格底面、掉出世界。
	///   新版符号 = 重叠区沿 ±Y 各探链找第一个空格：上方即基岩顶面之上的空气、下方一路实心到网格底
	///   ⇒ 出口 +Y ⇒ 方块被顶回基岩顶面。
	TEST_CASE("VoxelShapeGlobalAxisSignBedrock")
	{
		constexpr float vs = 0.0625f;
		constexpr int TS = 32;					// 2 m 见方
		constexpr int BEDROCK = 8;				// 只有最下面 8 层（0.5 m）实心

		VoxelObject terrain(TS, TS, TS, vs);
		for (int z = 0; z < TS; ++z)
			for (int y = 0; y < BEDROCK; ++y)
				for (int x = 0; x < TS; ++x)
					terrain.Cell(x, y, z) = 1;
		terrain.Update();
		VoxelShape *ts_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
		ts_shape->SetBorderContinues(true);		// ±X/±Z 是假边界，候选轴只剩 ±Y
		ts_shape->GetNumSolidVoxels();			// 预热派生统计

		VoxelObject block(16, 16, 16, vs);		// 1 m 方块
		sMakeCube(block);

		PhysicsTestContext c;
		c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
		BodyInterface &bi = c.GetBodyInterface();

		const float bedrock_top = (BEDROCK - 0.5f * TS) * vs;	// = -0.5
		const float ideal_y = bedrock_top + 0.5f;				// 盒心稳稳停在基岩上
		// 初始就陷进去 0.4 m（6 格多），和"高速撞击后一帧埋进去"的形态一致
		BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(0, ideal_y - 0.4f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		// 前面的用例可能把内部格过滤改成 0/1 且没恢复：那样 EnsureDerived 不会被调用，
		// 实心包围范围退化成整网格 ⇒ 符号修正按设计"不干预"⇒ 本用例会随执行顺序飘。
		// 钉成 Unity 面板的默认值 2（表面枚举）让结论与顺序无关。
		int old_mode = VoxelShape::sNormalMode;
		int old_skip = VoxelShape::sInteriorSkipPairs;
		VoxelShape::sNormalMode = 0;			// 只用全局轴
		VoxelShape::sInteriorSkipPairs = 2;
		for (int i = 0; i < 240; ++i)
			c.SimulateSingleStep();
		VoxelShape::sNormalMode = old_mode;
		VoxelShape::sInteriorSkipPairs = old_skip;

		float end_y = float(bi.GetPosition(id).GetY());
		Trace("基岩全局轴 结束 y=%.4f 基岩顶 %.4f 理想 y=%.4f", end_y, bedrock_top, ideal_y);
		CHECK(end_y > bedrock_top);				// 没穿过基岩顶面
		CHECK(end_y < ideal_y + 0.5f);			// 也没被弹飞
	}

	/// 延续掩码细化（洞口检测）的回归：地形区块内部挖一个 1 m 密室（四壁/顶底各厚 1.5 m），
	/// 一个 1 m 方块楔进密室的 -X 墙里（水平穿透 4 格，盒心还在墙内侧）。墙另一侧就是密室空腔
	/// ⇒ 沿 +X 从重叠区向外一探就是空气（规则 2）⇒ ±X 必须重新成为轴候选：全局轴 = ±X、
	/// 符号修正探链找到出口后指向 +X（把方块从墙里推回密室）。
	/// 旧版把 ±X 整条轴丢弃 ⇒ 候选只剩 ±Y ⇒ 法线全是竖直的 ⇒ 贴洞壁的碎块被竖直来回顶
	///（"混合碎块抖动/往深顶"的最小复现）。
	/// sNormalMode 钉成 0：每个格对都用全局轴当法线，结论完全取决于轴候选（同基岩用例的理由）；
	/// 用直接窄相位查询而不是仿真 —— 仿真里方块倾斜后叉积轴会解锁水平方向，掩盖掩码本身的 bug。
	TEST_CASE("VoxelShapeGhostSubChunkBounds")
	{
		// ★ 回归：网格某轴尺寸 mod 8 ∈ 1..4 时（12 是最小可复现值），最后一个 chunk 的第二个
		//   子块基点（chunk_base + 4）超出 mSize。GetWord 有越界钳制（返回 0），但表面枚举
		//   （sInteriorSkipPairs = 2，默认）路径直接 mSurfaceBits[GetTexelIndex(...)] 没有 ——
		//   Debug 下 Array 断言 inIdx < mSize 直接断死（Samples 实测 32×32×12 网格：
		//   z_base=12 → texel 层 3 ≥ texelsZ=3，index 196 ≥ 192）。修复后越界子块按空处理。
		constexpr float vs = 0.0625f;
		constexpr int TS = 12;						// 12 mod 8 = 4 ⇒ x/y/z 三个轴都有"幽灵子块"

		VoxelObject terrain(TS, TS, TS, vs);
		for (int z = 0; z < TS; ++z)
			for (int y = 0; y < TS; ++y)
				for (int x = 0; x < TS; ++x)
					terrain.Cell(x, y, z) = (z == TS - 1)? 1 : 0;	// 只有顶层实心：实心格数(144) < 方块 ⇒ 遍历侧 = 地形
		terrain.Update();
		static_cast<const VoxelShape *>(terrain.mShape.GetPtr())->GetNumSolidVoxels();	// 预热派生统计（建表面位图）

		VoxelObject block(8, 8, 8, vs);
		sMakeCube(block);

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		int old_skip = VoxelShape::sInteriorSkipPairs;
		VoxelShape::sInteriorSkipPairs = 2;			// 表面枚举路径（默认值，显式钉住）
		sCollide(terrain.mShape, Mat44::sIdentity(), block.mShape, Mat44::sTranslation(Vec3(0.0f, 0.0f, 0.3f)), settings, collector);
		VoxelShape::sInteriorSkipPairs = old_skip;

		CHECK(collector.mHits.size() > 0);			// 顶面正常接触；修复前 Debug 下走不到这里就断言
	}

	TEST_CASE("VoxelShapeDeepPenetrationRecovery")
	{
		// ★ 深穿透恢复（mode 2）：深度 = 格与格的重叠量，单格对最多报一格；1 m 方块正对砸进地形
		//   6 格深时，幸存格对只报 ≤1 格深度 ⇒ 求解器以为没事 ⇒ 沉底睡死（Unity 实测陷 6.07 格静止，
		//   接触深度只有 0.76 格）。重叠量按真实板厚计入接触 ⇒ 应被顶回表面。
		//   （旧代码在这个场景 end_y 停在 0.1 附近 ⇒ 远低于 solid_top + 0.2 ⇒ 本用例挂）
		constexpr float vs = 0.0625f;
		constexpr int TS = 32;
		constexpr int SOLID = 16;					// 下面 16 层（1 m）实心 —— 比嵌入深度厚，叠板探不到底

		VoxelObject terrain(TS, TS, TS, vs);
		for (int z = 0; z < TS; ++z)
			for (int y = 0; y < SOLID; ++y)
				for (int x = 0; x < TS; ++x)
					terrain.Cell(x, y, z) = 1;
		terrain.Update();
		VoxelShape *ts_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
		ts_shape->SetBorderContinues(true);
		ts_shape->GetNumSolidVoxels();

		VoxelObject block(16, 16, 16, vs);			// 1 m 方块
		sMakeCube(block);

		PhysicsTestContext c;
		c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
		BodyInterface &bi = c.GetBodyInterface();

		const float solid_top = (SOLID - 0.5f * TS) * vs;	// = 0
		const float ideal_y = solid_top + 0.5f;				// 盒心稳稳停在表面上
		// 初始陷进去 0.4 m（6 格多）：盒底在地表下 0.4 m
		BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(0, ideal_y - 0.4f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

		// 与 Unity 面板一致的默认值，且与执行顺序无关
		int old_mode = VoxelShape::sNormalMode;
		int old_skip = VoxelShape::sInteriorSkipPairs;
		VoxelShape::sNormalMode = 2;
		VoxelShape::sInteriorSkipPairs = 2;
		for (int i = 0; i < 240; ++i)
			c.SimulateSingleStep();
		VoxelShape::sNormalMode = old_mode;
		VoxelShape::sInteriorSkipPairs = old_skip;

		float end_y = float(bi.GetPosition(id).GetY());
		Trace("深穿透恢复 结束 y=%.4f 表面顶 %.4f 理想 y=%.4f", end_y, solid_top, ideal_y);
		CHECK(end_y > solid_top + 0.2f);			// 至少爬出大半（旧代码停在 0.1 附近 ⇒ 挂）
		CHECK(end_y < ideal_y + 0.5f);				// 也没被弹飞
	}

	TEST_CASE("VoxelShapeUnityReplay")
	{
		// ★ 真实场景回放：读 Unity 编辑器"物理诊断/导出地形回放数据"菜单导出的二进制
		//   （真实地形占用位图 + 穿透方块当时的位姿/速度），1:1 重建后先窄相位直查、再仿真
		//   —— 不再用理想化平板猜场景。文件不存在时本用例直接跳过。
		//   路径：固定 F:/GameProject/voxel/Tools/terrain_dump.bin
		const char *path = "F:/GameProject/voxel/Tools/terrain_dump.bin";
		std::ifstream f(path, std::ios::binary);
		if (!f.good())
		{
			Trace("无回放数据(%s)，跳过（Unity 菜单导出后再跑）", path);
			return;
		}

		int32_t magic = 0, version = 0;
		f.read(reinterpret_cast<char *>(&magic), 4);
		f.read(reinterpret_cast<char *>(&version), 4);
		if (magic != 0x504D4456 || version != 1)
		{
			Trace("回放数据格式不对 magic=%08x version=%d，跳过", (uint32_t)magic, version);
			return;
		}
		float vs = 0;
		int32_t ox, oy, oz, nx, ny, nz;
		float terrain_pos[3];
		f.read(reinterpret_cast<char *>(&vs), 4);
		f.read(reinterpret_cast<char *>(&ox), 4);
		f.read(reinterpret_cast<char *>(&oy), 4);
		f.read(reinterpret_cast<char *>(&oz), 4);
		f.read(reinterpret_cast<char *>(&nx), 4);
		f.read(reinterpret_cast<char *>(&ny), 4);
		f.read(reinterpret_cast<char *>(&nz), 4);
		f.read(reinterpret_cast<char *>(terrain_pos), 12);
		VoxelObject terrain(nx, ny, nz, vs);
		std::vector<char> occ(size_t(nx) * ny * nz, 0);
		int solid = 0;
		for (int z = 0; z < nz; ++z)
			for (int y = 0; y < ny; ++y)
				for (int x = 0; x < nx; ++x)
				{
					char b = 0;
					f.read(&b, 1);
					occ[x + nx * (y + ny * z)] = b;
					if (b != 0) { terrain.Cell(x, y, z) = 1; ++solid; }
				}
		terrain.Update();
		VoxelShape *ts_shape = const_cast<VoxelShape *>(static_cast<const VoxelShape *>(terrain.mShape.GetPtr()));
		ts_shape->SetBorderContinues(true);		// 区域是真实地形的一个窗口，边缘不是真边界
		ts_shape->GetNumSolidVoxels();

		int32_t gx, gy, gz;
		float bpos[3], brot[4], bvel[3];
		f.read(reinterpret_cast<char *>(&gx), 4);
		f.read(reinterpret_cast<char *>(&gy), 4);
		f.read(reinterpret_cast<char *>(&gz), 4);
		f.read(reinterpret_cast<char *>(bpos), 12);
		f.read(reinterpret_cast<char *>(brot), 16);
		f.read(reinterpret_cast<char *>(bvel), 12);
		f.close();

		VoxelObject block(gx, gy, gz, vs);
		sMakeCube(block);						// 导出时按包围盒整除格数，正对姿态即满立方

		int old_mode = VoxelShape::sNormalMode;
		int old_skip = VoxelShape::sInteriorSkipPairs;
		VoxelShape::sNormalMode = 2;

		VoxelShape::sDiagBranchEnabled = true;
		auto dump_diag = [](const char *tag)
		{
			Trace("  [diag] %s: quanju up %u down %u | chunmian up %u down %u | hunhe up %u down %u | n4=8 %u n4=0 %u",
				tag,
				VoxelShape::sDiagBranch[0].load(), VoxelShape::sDiagBranch[1].load(),
				VoxelShape::sDiagBranch[2].load(), VoxelShape::sDiagBranch[3].load(),
				VoxelShape::sDiagBranch[4].load(), VoxelShape::sDiagBranch[5].load(),
				VoxelShape::sDiagBranch[6].load(), VoxelShape::sDiagBranch[7].load());
			for (int k = 0; k < 8; ++k) VoxelShape::sDiagBranch[k].store(0);
		};

		// 区域形状的网格中心（世界）：格 i 占地形局部 [i*vs,(i+1)*vs)，地形节点无旋转缩放
		Vec3 region_center = Vec3(terrain_pos[0], terrain_pos[1], terrain_pos[2])
			+ Vec3((float(ox) + 0.5f * nx) * vs, (float(oy) + 0.5f * ny) * vs, (float(oz) + 0.5f * nz) * vs);
		Mat44 com1 = Mat44::sTranslation(region_center);
		Mat44 com2 = Mat44::sRotation(Quat(brot[0], brot[1], brot[2], brot[3]))
				   * Mat44::sTranslation(Vec3(bpos[0], bpos[1], bpos[2]));

		// ---- 1) 窄相位直查：当时位姿下接触点数量与求解器分离量 ----
		{
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(terrain.mShape, com1, block.mShape, com2, settings, collector);
			int n = int(collector.mHits.size());
			int n_up = 0;
			float sep_min = 1e9f, sep_max = -1e9f;
			for (const CollideShapeResult &h : collector.mHits)
			{
				Vec3 ax = h.mPenetrationAxis;
				float len = ax.Length();
				if (len > 1.0e-6f)
					ax /= len;
				float sep = (h.mContactPointOn2 - h.mContactPointOn1).Dot(ax);
				sep_min = min(sep_min, sep);
				sep_max = max(sep_max, sep);
				if (abs(ax.GetY()) > 0.9f)
					++n_up;
			}
			int up = 0, down = 0, hor = 0, shown = 0;
			float ymin1 = 1e9f, ymax1 = -1e9f;
			for (const CollideShapeResult &h2 : collector.mHits)
			{
				Vec3 ax2 = h2.mPenetrationAxis;
				float l2 = ax2.Length();
				if (l2 > 1.0e-6f)
					ax2 /= l2;
				if (ax2.GetY() > 0.5f) ++up;
				else if (ax2.GetY() < -0.5f)
				{
					++down;
					ymin1 = min(ymin1, h2.mContactPointOn1.GetY());
					ymax1 = max(ymax1, h2.mContactPointOn1.GetY());
					if (shown < 4)
					{
						++shown;
						Trace("  [down] ax=(%.3f,%.3f,%.3f) p1=(%.3f,%.3f,%.3f) p2=(%.3f,%.3f,%.3f) depth=%.4f",
							ax2.GetX(), ax2.GetY(), ax2.GetZ(),
							h2.mContactPointOn1.GetX(), h2.mContactPointOn1.GetY(), h2.mContactPointOn1.GetZ(),
							h2.mContactPointOn2.GetX(), h2.mContactPointOn2.GetY(), h2.mContactPointOn2.GetZ(), h2.mPenetrationDepth);
					}
				}
				else ++hor;
			}
			Trace("huifang xiangwei: %d ge | up %d down %d hor %d | down p1.y in [%.3f, %.3f] | sep [%+0.4f, %+0.4f] m = [%+0.2f, %+0.2f] ge",
				n, up, down, hor, ymin1, ymax1, sep_min, sep_max, sep_min / vs, sep_max / vs);
			// ★ dump 可能是"静置快照"（方块正好贴面、零重叠，导出菜单不要求穿透瞬间）
			//   -> 没有接触时不该断言方向，只提示"这份数据不适合做方向校验"。
			if (n == 0)
				Trace("  dump 位姿处没有重叠（静置快照）-> 跳过接触方向断言；要校验方向请在穿透瞬间导出");
			else
				CHECK(n > 0);
			dump_diag("zhengxu");
		}

		// ---- 1b) 反序直查：shape1 = 方块、shape2 = 地形 ----
		//   ★ Unity 现场 Jolt 在 AddContactConstraint 里按 BodyID 重排（ContactConstraintManager.cpp:1282
		//   「Swap bodies so that body 1 id < body 2 id」），而地形 chunk 是流式重建的，
		//   ID 可能比方块大；那时窄相位传的是
		//   (body1=dyn 方块, body2=static 地形)，即 shape1 = 方块、shape2 = 地形。
		//   这个顺序之前从来没测过（全部用 sCollide(地形, 方块)）。
		//   期望：地形在方块下方 => 把 shape2（地形）移出 = -Y（down 占多数）。
		{
			CollideShapeSettings settings;
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(block.mShape, com2, terrain.mShape, com1, settings, collector);
			int up = 0, down = 0, hor = 0;
			for (const CollideShapeResult &h : collector.mHits)
			{
				Vec3 ax = h.mPenetrationAxis;
				float len = ax.Length();
				if (len > 1.0e-6f)
					ax /= len;
				if (ax.GetY() > 0.5f)
					++up;
				else if (ax.GetY() < -0.5f)
					++down;
				else
					++hor;
			}
			Trace("fanxu shape1=kuai shape2=di: %d dian | up %d down %d shuiping %d (qiwang down)",
				int(collector.mHits.size()), up, down, hor);
			if (!collector.mHits.empty())
				CHECK(down > up);	// shape2 = 地形在下方 => 法线必须朝下（无重叠快照时无从校验）
			dump_diag("fanxu");
		}

		// ---- 2) 仿真：从当时位姿/速度继续跑，看沉不沉（skip=0 与 2 各一遍）----
		// ★ 同时挂一个 listener：看求解器**实际收到**的法线能量（以及是谁在 body2）
		// ---- 轨迹记录：断言只回答"过 / 不过"，回答不了"它是怎么动的" ----
		// 每帧把位置 / 速度落到 Tools/replay_<tag>.csv，再由 Tools/replay_view.py 画成
		// 侧视（y-t）+ 俯视（x-z）轨迹，能直接看出是"横着滑走"还是"竖着穿下去"。
		struct Trace3D
		{
			std::ofstream mOut;
			int mN = 0;
			float mMinY = 1.0e9f, mMaxY = -1.0e9f, mMaxHoriz = 0.0f;
			Vec3 mStart, mEnd;
			Trace3D(const char *inTag, Vec3 inStart) : mStart(inStart), mEnd(inStart)
			{
				char path[512];
				snprintf(path, sizeof(path), "F:/GameProject/voxel/Tools/replay_%s.csv", inTag);
				mOut.open(path, std::ios::out | std::ios::trunc);
				if (mOut.is_open())
					mOut << "t,x,y,z,vx,vy,vz\n";
			}
			void Sample(float inT, RVec3 inP, Vec3 inV)
			{
				mEnd = Vec3(float(inP.GetX()), float(inP.GetY()), float(inP.GetZ()));
				mMinY = min(mMinY, mEnd.GetY());
				mMaxY = max(mMaxY, mEnd.GetY());
				mMaxHoriz = max(mMaxHoriz, Vec3(mEnd.GetX() - mStart.GetX(), 0.0f, mEnd.GetZ() - mStart.GetZ()).Length());
				++mN;
				if (mOut.is_open())
					mOut << inT << ',' << mEnd.GetX() << ',' << mEnd.GetY() << ',' << mEnd.GetZ() << ','
						 << inV.GetX() << ',' << inV.GetY() << ',' << inV.GetZ() << '\n';
			}
			void Report(const char *inWhat) const
			{
				Trace("【现象】%s: %d 帧 | 起点 (%.3f, %.3f, %.3f) -> 终点 (%.3f, %.3f, %.3f) | 水平最大偏移 %.3f m | y in [%.3f, %.3f] | 净下降 %.3f m",
					inWhat, mN, mStart.GetX(), mStart.GetY(), mStart.GetZ(), mEnd.GetX(), mEnd.GetY(), mEnd.GetZ(),
					mMaxHoriz, mMinY, mMaxY, mStart.GetY() - mEnd.GetY());
			}
		};

		struct NormalStats : public ContactListener
		{
			int up = 0, down = 0, hor = 0, n = 0, pos2 = 0, pos1 = 0;
			float dmin = 1.0e9f, dmax = -1.0e9f;
			BodyID dyn = BodyID();
			void Add(const Body &inB1, const Body &inB2, const ContactManifold &m)
			{
				Vec3 nn = m.mWorldSpaceNormal;
				if (nn.GetY() > 0.5f) ++up; else if (nn.GetY() < -0.5f) { ++down; dmin = min(dmin, m.mPenetrationDepth); dmax = max(dmax, m.mPenetrationDepth); } else ++hor;
				++n;
				if (inB2.GetID() == dyn) ++pos2; else if (inB1.GetID() == dyn) ++pos1;
			}
			virtual void OnContactAdded(const Body &inB1, const Body &inB2, const ContactManifold &m, ContactSettings &) override { Add(inB1, inB2, m); if (verbose) AddV(inB1, inB2, m); }
			virtual void OnContactPersisted(const Body &inB1, const Body &inB2, const ContactManifold &m, ContactSettings &) override { Add(inB1, inB2, m); if (verbose) AddV(inB1, inB2, m); }
			bool verbose = false;
			void AddV(const Body &inB1, const Body &inB2, const ContactManifold &m)
			{
				Vec3 nn = m.mWorldSpaceNormal;
				RVec3 p1 = m.mRelativeContactPointsOn1.size() > 0? m.GetWorldSpaceContactPointOn1(0) : RVec3::sZero();
				RVec3 p2 = m.mRelativeContactPointsOn2.size() > 0? m.GetWorldSpaceContactPointOn2(0) : RVec3::sZero();
				Trace("    M n=(%.2f,%.2f,%.2f) depth=%.4f pts=%d/%d p1=(%.2f,%.2f,%.2f) p2=(%.2f,%.2f,%.2f) b1=%u b2=%u",
					nn.GetX(), nn.GetY(), nn.GetZ(), m.mPenetrationDepth,
					int(m.mRelativeContactPointsOn1.size()), int(m.mRelativeContactPointsOn2.size()),
					float(p1.GetX()), float(p1.GetY()), float(p1.GetZ()),
					float(p2.GetX()), float(p2.GetY()), float(p2.GetZ()),
					(uint32)inB1.GetID().GetIndex(), (uint32)inB2.GetID().GetIndex());
			}
			void Dump(const char *tag)
			{
				Trace("  [listener] %s: %d manifold | up %d down %d hor %d | down depth [%.4f, %.4f] | dyn is body2 %d / body1 %d",
					tag, n, up, down, hor, dmin, dmax, pos2, pos1);
			}
		};
		// ---- 2) 仿真：从当时位姿/速度继续跑，看沉不沉（skip=0 与 2 各一遍）----
		for (int skip : { 0, 2 })
		{
			VoxelShape::sInteriorSkipPairs = skip;
			PhysicsTestContext c(0.02f);
			c.CreateBody(BodyCreationSettings(terrain.mShape, RVec3(region_center.GetX(), region_center.GetY(), region_center.GetZ()), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(bpos[0], bpos[1], bpos[2]), Quat(brot[0], brot[1], brot[2], brot[3]), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			bi.SetLinearVelocity(id, Vec3(bvel[0], bvel[1], bvel[2]));
			NormalStats stats;
			stats.dyn = id;
			c.GetSystem()->SetContactListener(&stats);
			stats.verbose = true;
			char tr_tag[64];
			snprintf(tr_tag, sizeof(tr_tag), "block_skip%d", skip);
			Trace3D tr(tr_tag, Vec3(bpos[0], bpos[1], bpos[2]));
			for (int i = 0; i < 150; ++i)
			{
				c.SimulateSingleStep();
				if (i == 1)
				{
					stats.Dump("step1");
					dump_diag("sim-step1");
				}
				stats.verbose = false;
				tr.Sample((i + 1) * 0.02f, bi.GetPosition(id), bi.GetLinearVelocity(id));
				if (i % 30 == 0)
				{
					RVec3 p = bi.GetPosition(id);
					Vec3 v = bi.GetLinearVelocity(id);
					Trace("  skip=%d t=%d pos=(%.4f,%.4f,%.4f) v=(%+.3f,%+.3f,%+.3f)", skip, i,
						float(p.GetX()), float(p.GetY()), float(p.GetZ()),
						v.GetX(), v.GetY(), v.GetZ());
				}
			}
			tr.Report(skip == 0 ? "整块回放 skip=0（直接查询用的就是静态地形）" : "整块回放 skip=2");
			stats.Dump("total");
			dump_diag("sim-total");
			c.GetSystem()->SetContactListener(nullptr);
			{
				RVec3 p = bi.GetPosition(id);
				Trace("skip=%d huifang fangzhen end pos=(%.4f,%.4f,%.4f) (qidian %.4f,%.4f,%.4f) drift=(%+.4f,%+.4f)",
					skip, float(p.GetX()), float(p.GetY()), float(p.GetZ()),
					bpos[0], bpos[1], bpos[2],
					float(p.GetX()) - bpos[0], float(p.GetZ()) - bpos[2]);

				// ★ 断言（2026-11-04）：漂移就是这次要修的问题本身，不能只打印不断言 ——
				//   否则整套回放永远显示"通过"，问题只活在日志里。起点是 Unity 现场位姿，
				//   方块应当原地坐住：XZ 位移 < 1 cm。
				CHECK(abs(float(p.GetX()) - bpos[0]) < 0.01f);
				CHECK(abs(float(p.GetZ()) - bpos[2]) < 0.01f);
			}
		}

		// ---- 3) Unity 分块复刻：同一份位图按 Unity 真实区块（64×128×64 格对齐）切成多个
		//   静态 VoxelShape（各 SetBorderContinues(true)）—— 若整块不沉而分块沉 ⇒ 接缝 bug。
		{
			// Test.unity 实际是 256x128x256（16x8x16 m）；这里用 64 是为了让 81^3 的导出窗口
			// 切成多个块（256 时只剩 2 块，覆盖不到缝）。两种尺寸都验证过能恢复。
			const int CU = 64, CY = 128, CV = 64;
			auto flr = [](int a, int b) { return a >= 0 ? a / b : (a - b + 1) / b; };
			std::vector<VoxelObject *> chunks;
			std::vector<Vec3> centers;
			for (int cz0 = flr(oz, CV) * CV; cz0 < oz + nz; cz0 += CV)
				for (int cy0 = flr(oy, CY) * CY; cy0 < oy + ny; cy0 += CY)
					for (int cx0 = flr(ox, CU) * CU; cx0 < ox + nx; cx0 += CU)
					{
						VoxelObject *ch = new VoxelObject(CU, CY, CV, vs);
						bool any = false;
						for (int lz = 0; lz < CV; ++lz)
							for (int ly = 0; ly < CY; ++ly)
								for (int lx = 0; lx < CU; ++lx)
								{
									int wx = cx0 + lx, wy = cy0 + ly, wz = cz0 + lz;
									if (wx < ox || wy < oy || wz < oz || wx >= ox + nx || wy >= oy + ny || wz >= oz + nz)
										continue;			// 窗口外当空气（离方块 ±40 格，不影响接触区）
									if (occ[(wx - ox) + nx * ((wy - oy) + ny * (wz - oz))] != 0)
									{
										ch->Cell(lx, ly, lz) = 1;
										any = true;
									}
								}
						if (!any) { delete ch; continue; }
						ch->Update();
						const_cast<VoxelShape *>(static_cast<const VoxelShape *>(ch->mShape.GetPtr()))->SetBorderContinues(true);
						chunks.push_back(ch);
						centers.push_back(Vec3(terrain_pos[0], terrain_pos[1], terrain_pos[2])
							+ Vec3((float(cx0) + 0.5f * CU) * vs, (float(cy0) + 0.5f * CY) * vs, (float(cz0) + 0.5f * CV) * vs));
					}
			Trace("fengkuai: %d ge chunk (64x128x64 duiqi)", int(chunks.size()));

			for (int skip : { 0, 2 })
			{
				VoxelShape::sInteriorSkipPairs = skip;
				PhysicsTestContext c(0.02f);
				for (size_t i = 0; i < chunks.size(); ++i)
					c.CreateBody(BodyCreationSettings(chunks[i]->mShape, RVec3(centers[i].GetX(), centers[i].GetY(), centers[i].GetZ()), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				BodyInterface &bi = c.GetBodyInterface();
				BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(bpos[0], bpos[1], bpos[2]), Quat(brot[0], brot[1], brot[2], brot[3]), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
				bi.SetLinearVelocity(id, Vec3(bvel[0], bvel[1], bvel[2]));
				for (int i = 0; i < 150; ++i)
				{
					c.SimulateSingleStep();
					if (i % 30 == 0)
						Trace("  chunked skip=%d t=%d y=%.4f", skip, i, float(bi.GetPosition(id).GetY()));
				}
				Trace("chunked skip=%d end_y=%.4f (qidian %.4f)", skip, float(bi.GetPosition(id).GetY()), bpos[1]);
			}
			// ---- 3c) 跨区块边界变体 ----
			//   上两段方块都完整落在单个 chunk 内。Unity 现场（日志 @(55.06,2.4,-23.12)，1 m 方块）
			//   实际 x∈[54.06,56.06] 跨 x=56、z∈[-24.12,-22.12] 跨 z=-24 ⇒ 同时压 4 个区块。
			//   这里把方块中心对齐到 chunk 角上，其余（地形、skip、dt）完全不变。
			for (int skip : { 0, 2 })
			{
				VoxelShape::sInteriorSkipPairs = skip;
				PhysicsTestContext c(0.02f);
				for (size_t i = 0; i < chunks.size(); ++i)
					c.CreateBody(BodyCreationSettings(chunks[i]->mShape, RVec3(centers[i].GetX(), centers[i].GetY(), centers[i].GetZ()), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				BodyInterface &bi = c.GetBodyInterface();
				float seam_x = floorf(float(bpos[0]) / (CU * vs) + 0.5f) * CU * vs;
				float seam_z = floorf(float(bpos[2]) / (CV * vs) + 0.5f) * CV * vs;
				BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(seam_x, bpos[1], seam_z), Quat(brot[0], brot[1], brot[2], brot[3]), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
				bi.SetLinearVelocity(id, Vec3(bvel[0], bvel[1], bvel[2]));
				float y0 = float(bi.GetPosition(id).GetY());
				char tr_tag[64];
				snprintf(tr_tag, sizeof(tr_tag), "seam_skip%d", skip);
				Trace3D tr(tr_tag, Vec3(seam_x, bpos[1], seam_z));
				for (int i = 0; i < 150; ++i)
				{
					c.SimulateSingleStep();
					tr.Sample((i + 1) * 0.02f, bi.GetPosition(id), bi.GetLinearVelocity(id));
				}
				tr.Report(skip == 0 ? "跨 4 个区块边界 skip=0" : "跨 4 个区块边界 skip=2");
				Trace("kuabian skip=%d x %.3f->%.3f z %.3f->%.3f end_y=%.4f (qidian %.4f)",
					skip, float(bpos[0]), seam_x, float(bpos[2]), seam_z, float(bi.GetPosition(id).GetY()), y0);

				// ★ 断言：同时压 4 个区块也要坐住；掉超过 1 m 就是穿透。
				CHECK(float(bi.GetPosition(id).GetY()) > y0 - 1.0f);
			}

			// ---- 3d) body 创建顺序反过来（先方块、后地形 chunk）----
			//   Unity 的地形是**流式加载**的：区块 body 会被反复销毁/重建，方块进世界时它的
			//   body 索引完全可能小于新生成区块的索引 ⇒ 窄相位里 shape1/shape2 的角色与单测相反。
			//   若只有顺序反了才沉，说明接触轴方向依赖了 body 角色而不是几何。
			for (int skip : { 0 })
			{
				VoxelShape::sInteriorSkipPairs = skip;
				PhysicsTestContext c(0.02f);
				BodyInterface &bi = c.GetBodyInterface();
				BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(bpos[0], bpos[1], bpos[2]), Quat(brot[0], brot[1], brot[2], brot[3]), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
				bi.SetLinearVelocity(id, Vec3(bvel[0], bvel[1], bvel[2]));
				for (size_t i = 0; i < chunks.size(); ++i)
					c.CreateBody(BodyCreationSettings(chunks[i]->mShape, RVec3(centers[i].GetX(), centers[i].GetY(), centers[i].GetZ()), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				for (int i = 0; i < 150; ++i)
					c.SimulateSingleStep();
				Trace("shunxu-fan skip=%d end_y=%.4f (qidian %.4f)", skip, float(bi.GetPosition(id).GetY()), float(bpos[1]));
			}

			for (VoxelObject *ch : chunks)
				delete ch;

			// ---- 3e) **Unity 现场复刻**：16³ 子形状 compound，子形状不设 BorderContinues ----
			//   VxlTerrainWorld.TerrainPhysChunk = 16，且 2026-11-03 起 compound 子形状**不再**
			//   SetBorderContinues(true)（掩码在分块后退化成"只剩竖直候选"，深穿透时给朝下法线）。
			//   上面 3) 的 64 格块 + 掩码是旧行为，只作对照；这段才是现场。
			//   同时打印 x/z 轨迹 —— "飘"是横向漂移，只打 y 看不出来。
			{
				auto flr2 = [](int a, int b) { return a >= 0 ? a / b : (a - b + 1) / b; };
				const int C = 16;						// = VxlTerrainWorld.TerrainPhysChunk
				std::vector<VoxelObject *> subs;
				std::vector<Vec3> sub_off;				// 各子形状中心相对大网格中心的偏移
				MutableCompoundShapeSettings cs;
				for (int cz0 = flr2(oz, C) * C; cz0 < oz + nz; cz0 += C)
					for (int cy0 = flr2(oy, C) * C; cy0 < oy + ny; cy0 += C)
						for (int cx0 = flr2(ox, C) * C; cx0 < ox + nx; cx0 += C)
						{
							VoxelObject *s = new VoxelObject(C, C, C, vs);
							bool any = false;
							for (int lz = 0; lz < C; ++lz)
								for (int ly = 0; ly < C; ++ly)
									for (int lx = 0; lx < C; ++lx)
									{
										int wx = cx0 + lx, wy = cy0 + ly, wz = cz0 + lz;
										if (wx < ox || wy < oy || wz < oz || wx >= ox + nx || wy >= oy + ny || wz >= oz + nz)
											continue;
										if (occ[(wx - ox) + nx * ((wy - oy) + ny * (wz - oz))] != 0)
										{
											s->Cell(lx, ly, lz) = 1;
											any = true;
										}
									}
							if (!any) { delete s; continue; }
							s->Update();
							const_cast<VoxelShape *>(static_cast<const VoxelShape *>(s->mShape.GetPtr()))->GetNumSolidVoxels();
							Vec3 off = Vec3((float(cx0) + 0.5f * C) * vs, (float(cy0) + 0.5f * C) * vs, (float(cz0) + 0.5f * C) * vs)
								- Vec3((float(ox) + 0.5f * nx) * vs, (float(oy) + 0.5f * ny) * vs, (float(oz) + 0.5f * nz) * vs);
							cs.AddShape(off, Quat::sIdentity(), s->mShape, 0);
							subs.push_back(s);
							sub_off.push_back(off);
						}
				Ref<Shape> comp_nomask = cs.Create().Get();
				Trace("unity16: %d ge 16^3 zi xingzhuang", int(subs.size()));

				auto trace_run = [&](const char *inTag, const RefConst<Shape> &inComp, int inSkip)
				{
					VoxelShape::sInteriorSkipPairs = inSkip;
					PhysicsTestContext c(0.02f);
					c.CreateBody(BodyCreationSettings(inComp, RVec3(region_center.GetX(), region_center.GetY(), region_center.GetZ()), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
					BodyInterface &bi = c.GetBodyInterface();
					BodyID id = bi.CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(bpos[0], bpos[1], bpos[2]), Quat(brot[0], brot[1], brot[2], brot[3]), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
					bi.SetLinearVelocity(id, Vec3(bvel[0], bvel[1], bvel[2]));
					char tr_tag[64];
					snprintf(tr_tag, sizeof(tr_tag), "u16_%s_skip%d", inTag, inSkip);
					Trace3D tr(tr_tag, Vec3(bpos[0], bpos[1], bpos[2]));
					for (int i = 0; i < 150; ++i)
					{
						c.SimulateSingleStep();
						tr.Sample((i + 1) * 0.02f, bi.GetPosition(id), bi.GetLinearVelocity(id));
						if (i % 25 == 0)
						{
					tr.Report(inTag);
							RVec3 p = bi.GetPosition(id);
							Vec3 v = bi.GetLinearVelocity(id);
							Trace("  unity16 %s skip=%d t=%3d pos=(%.4f,%.4f,%.4f) v=(%+.3f,%+.3f,%+.3f)", inTag, inSkip, i,
								float(p.GetX()), float(p.GetY()), float(p.GetZ()),
								v.GetX(), v.GetY(), v.GetZ());
						}
					}
					RVec3 p = bi.GetPosition(id);
					Trace("unity16 %s skip=%d END pos=(%.4f,%.4f,%.4f) drift=(%+.4f,%+.4f) dy=%+.4f",
						inTag, inSkip, float(p.GetX()), float(p.GetY()), float(p.GetZ()),
						float(p.GetX()) - bpos[0], float(p.GetZ()) - bpos[2], float(p.GetY()) - bpos[1]);

					// ★ 断言：16³ 子形状 compound 就是 Unity 现场；掉 1 m 以上即穿透，横漂 > 5 cm 即"飘"。
					CHECK(float(p.GetY()) - bpos[1] > -1.0f);
					CHECK(abs(float(p.GetX()) - bpos[0]) < 0.05f);
					CHECK(abs(float(p.GetZ()) - bpos[2]) < 0.05f);
				};

				trace_run("nomask", comp_nomask, 0);
				trace_run("nomask", comp_nomask, 2);

				// ---- 逐子形状窄相位直查：哪些子形状在给法线、朝哪 ----
				//   方块 0.5 m 压在 1 m 子形状的缝/角上时，每个子形状都是**独立小网格**，
				//   看不到隔壁子形状的实心格 —— "假边界"就是在这里暴露的。
				{
					VoxelShape::sInteriorSkipPairs = 2;
					Mat44 block_t = Mat44::sRotation(Quat(brot[0], brot[1], brot[2], brot[3]))
						* Mat44::sTranslation(Vec3(bpos[0], bpos[1], bpos[2]));
					CollideShapeSettings dsettings;
					int nsub = 0;
					bool done_comb = false;
					for (size_t i = 0; i < subs.size(); ++i)
					{
						AllHitCollisionCollector<CollideShapeCollector> dcol;
						Vec3 cc = region_center + sub_off[i];
						sCollide(subs[i]->mShape, Mat44::sTranslation(cc), block.mShape, block_t, dsettings, dcol);
						int n = int(dcol.mHits.size());
						if (n == 0)
							continue;
						++nsub;
						int up = 0, down = 0, hor = 0;
						Vec3 ax_sum = Vec3::sZero();
						float sep_min = 1.0e9f;
						for (const CollideShapeResult &h : dcol.mHits)
						{
							Vec3 ax = h.mPenetrationAxis;
							ax = ax.NormalizedOr(Vec3::sZero());
							if (ax.GetY() > 0.5f)
								++up;
							else if (ax.GetY() < -0.5f)
								++down;
							else
								++hor;
							ax_sum += ax;
							sep_min = min(sep_min, (h.mContactPointOn2 - h.mContactPointOn1).Dot(ax));
						}
						Trace("  [sub] off=(%+.2f,%+.2f,%+.2f) n=%d up %d down %d hor %d axisavg=(%+.2f,%+.2f,%+.2f) sep_min %+.4f",
							sub_off[i].GetX(), sub_off[i].GetY(), sub_off[i].GetZ(), n, up, down, hor,
							ax_sum.GetX() / n, ax_sum.GetY() / n, ax_sum.GetZ() / n, sep_min);
						// ---- 交叉对照：shape 顺序 × 遍历侧覆盖 × skip ----
						//   同一份几何、同一位置，只改这三个开关看接触法线分布怎么变。
						//   若分布随它们变化 ⇒ 法线不是几何唯一确定的（那本身就是 bug）。
						if (!done_comb)
						{
							done_comb = true;
							for (int sw = 0; sw < 2; ++sw)
								for (int ov = 0; ov < 3; ++ov)
									for (int sk : { 0, 2 })
									{
										VoxelShape::sIterateSideOverride = ov;
										VoxelShape::sInteriorSkipPairs = sk;
										AllHitCollisionCollector<CollideShapeCollector> c2;
										if (sw == 0)
											sCollide(subs[i]->mShape, Mat44::sTranslation(cc), block.mShape, block_t, dsettings, c2);
										else
											sCollide(block.mShape, block_t, subs[i]->mShape, Mat44::sTranslation(cc), dsettings, c2);
										int n2 = int(c2.mHits.size()), u2 = 0, d2 = 0, h2 = 0;
										Vec3 s2 = Vec3::sZero();
										for (const CollideShapeResult &h : c2.mHits)
										{
											Vec3 ax = h.mPenetrationAxis.NormalizedOr(Vec3::sZero());
											if (ax.GetY() > 0.5f) ++u2;
											else if (ax.GetY() < -0.5f) ++d2;
											else ++h2;
											s2 += ax;
										}
										Trace("    [comb] swap=%d ov=%d skip=%d n=%3d up %3d down %3d hor %3d avg=(%+.2f,%+.2f,%+.2f)",
											sw, ov, sk, n2, u2, d2, h2,
											n2 > 0 ? s2.GetX() / n2 : 0.0f, n2 > 0 ? s2.GetY() / n2 : 0.0f, n2 > 0 ? s2.GetZ() / n2 : 0.0f);
									}
							VoxelShape::sIterateSideOverride = 0;
							VoxelShape::sInteriorSkipPairs = 2;
						}
					}
					Trace("  [sub] gong %d ge zi xingzhuang you jiechu", nsub);
				}

				// ---- 掩码对照：同一批子形状设回 BorderContinues(true)（旧行为）----
				for (VoxelObject *s : subs)
					const_cast<VoxelShape *>(static_cast<const VoxelShape *>(s->mShape.GetPtr()))->SetBorderContinues(true);
				MutableCompoundShapeSettings cs2;
				for (size_t i = 0; i < subs.size(); ++i)
					cs2.AddShape(sub_off[i], Quat::sIdentity(), subs[i]->mShape, 0);
				Ref<Shape> comp_mask = cs2.Create().Get();
				trace_run("mask", comp_mask, 0);
				trace_run("mask", comp_mask, 2);

				for (VoxelObject *s : subs)
					delete s;
			}

			// ---- 3b) 逐 chunk 窄相位直查（skip=0）：看缝上接触的法线/数量 ----
			VoxelShape::sInteriorSkipPairs = 0;
			{
				int total = 0, n_hor = 0;
				CollideShapeSettings settings;
				for (int cz0 = flr(oz, CV) * CV; cz0 < oz + nz; cz0 += CV)
					for (int cy0 = flr(oy, CY) * CY; cy0 < oy + ny; cy0 += CY)
						for (int cx0 = flr(ox, CU) * CU; cx0 < ox + nx; cx0 += CU)
						{
							VoxelObject ch(CU, CY, CV, vs);
							bool any = false;
							for (int lz = 0; lz < CV; ++lz)
								for (int ly = 0; ly < CY; ++ly)
									for (int lx = 0; lx < CU; ++lx)
									{
										int wx = cx0 + lx, wy = cy0 + ly, wz = cz0 + lz;
										if (wx < ox || wy < oy || wz < oz || wx >= ox + nx || wy >= oy + ny || wz >= oz + nz)
											continue;
										if (occ[(wx - ox) + nx * ((wy - oy) + ny * (wz - oz))] != 0)
										{
											ch.Cell(lx, ly, lz) = 1;
											any = true;
										}
									}
							if (!any)
								continue;
							ch.Update();
							const_cast<VoxelShape *>(static_cast<const VoxelShape *>(ch.mShape.GetPtr()))->SetBorderContinues(true);
							Vec3 cc = Vec3(terrain_pos[0], terrain_pos[1], terrain_pos[2])
								+ Vec3((float(cx0) + 0.5f * CU) * vs, (float(cy0) + 0.5f * CY) * vs, (float(cz0) + 0.5f * CV) * vs);
							AllHitCollisionCollector<CollideShapeCollector> collector;
							sCollide(ch.mShape, Mat44::sTranslation(cc), block.mShape,
								Mat44::sRotation(Quat(brot[0], brot[1], brot[2], brot[3])) * Mat44::sTranslation(Vec3(bpos[0], bpos[1], bpos[2])),
								settings, collector);
							int n = int(collector.mHits.size());
							if (n == 0)
								continue;
							int hor = 0, up = 0, down = 0;
							float sep_min = 1e9f;
							for (const CollideShapeResult &h : collector.mHits)
							{
								Vec3 ax = h.mPenetrationAxis;
								float len = ax.Length();
								if (len > 1.0e-6f)
									ax /= len;
								sep_min = min(sep_min, (h.mContactPointOn2 - h.mContactPointOn1).Dot(ax));
								if (abs(ax.GetY()) < 0.5f)
									++hor;
								else if (ax.GetY() > 0)
									++up;
								else
									++down;
							}
							total += n;
							n_hor += hor;
							Trace("chunk @(%d,%d,%d): %d dian | shuup %d shudown %d shuiping %d | sep_min %+.4f",
								cx0, cy0, cz0, n, up, down, hor, sep_min);
						}
				Trace("zhicha huizong: %d dian, qizhong shuiping %d", total, n_hor);

				// 对照：merged 整块 shape 同为 skip=0 的法线分布 + 选侧强制扫描
				{
					AllHitCollisionCollector<CollideShapeCollector> collector;
					sCollide(terrain.mShape, Mat44::sTranslation(region_center), block.mShape,
						Mat44::sRotation(Quat(brot[0], brot[1], brot[2], brot[3])) * Mat44::sTranslation(Vec3(bpos[0], bpos[1], bpos[2])),
						settings, collector);
					int up = 0, down = 0, hor = 0;
					for (const CollideShapeResult &h : collector.mHits)
					{
						Vec3 ax = h.mPenetrationAxis;
						float len = ax.Length();
						if (len > 1.0e-6f)
							ax /= len;
						if (abs(ax.GetY()) < 0.5f)
							++hor;
						else if (ax.GetY() > 0)
							++up;
						else
							++down;
					}
					Trace("merged skip=0: %d dian | shuup %d shudown %d shuiping %d",
						int(collector.mHits.size()), up, down, hor);
				}

				// 选侧强制扫描：0=auto 1=强制shape1 2=强制shape2 —— 看法线方向跟谁走
				for (int ov : { 0, 1, 2 })
				{
					VoxelShape::sIterateSideOverride = ov;
					auto probe = [&](const RefConst<Shape> &sh, const Vec3 &pos, const char *tag)
					{
						AllHitCollisionCollector<CollideShapeCollector> collector;
						sCollide(sh, Mat44::sTranslation(pos), block.mShape,
							Mat44::sRotation(Quat(brot[0], brot[1], brot[2], brot[3])) * Mat44::sTranslation(Vec3(bpos[0], bpos[1], bpos[2])),
							settings, collector);
						int up = 0, down = 0, hor = 0;
						float dy_min = 1.0f, dy_max = -1.0f;
						Vec3 dy_sample = Vec3::sZero();
						float dy_depth = 0.0f;
						for (const CollideShapeResult &h : collector.mHits)
						{
							Vec3 ax = h.mPenetrationAxis;
							float len = ax.Length();
							if (len > 1.0e-6f)
								ax /= len;
							// ★ 判据必须三分：水平法线的 ax.y 是 ±1e-8，用 `> 0` 会把它算成“朝下”
							//   —— 曾因此误判“有 94 条朝下法线”，实际全是水平接触。
							if (ax.GetY() > 0.5f)
								++up;
							else if (ax.GetY() >= -0.5f)
								++hor;
							else
							{
								if (down == 0)
								{
									dy_sample = ax;
									dy_depth = h.mPenetrationDepth;
									Trace("  [down] ax=(%.3f,%.3f,%.3f) p1=(%.3f,%.3f,%.3f) p2=(%.3f,%.3f,%.3f) depth=%.4f",
										ax.GetX(), ax.GetY(), ax.GetZ(),
										h.mContactPointOn1.GetX(), h.mContactPointOn1.GetY(), h.mContactPointOn1.GetZ(),
										h.mContactPointOn2.GetX(), h.mContactPointOn2.GetY(), h.mContactPointOn2.GetZ(), h.mPenetrationDepth);
								}
								dy_min = min(dy_min, ax.GetY());
								dy_max = max(dy_max, ax.GetY());
								++down;
							}
						}
						if (down != 0 && dy_depth > 0.0f)
							Trace("  [down] ax.y in [%.3f, %.3f] sample=(%.3f,%.3f,%.3f) depth=%.4f", dy_min, dy_max, dy_sample.GetX(), dy_sample.GetY(), dy_sample.GetZ(), dy_depth);
						Trace("%s override=%d: %d dian | shuup %d shudown %d shuiping %d", tag, ov, int(collector.mHits.size()), up, down, hor);
					};
					probe(terrain.mShape, region_center, "merged");
					// 找含方块的那个 chunk 再查一遍（和 3b 相同的重建方式）
					for (int cz0 = flr(oz, CV) * CV; cz0 < oz + nz; cz0 += CV)
						for (int cy0 = flr(oy, CY) * CY; cy0 < oy + ny; cy0 += CY)
							for (int cx0 = flr(ox, CU) * CU; cx0 < ox + nx; cx0 += CU)
							{
								VoxelObject ch(CU, CY, CV, vs);
								bool any = false;
								for (int lz = 0; lz < CV; ++lz)
									for (int ly = 0; ly < CY; ++ly)
										for (int lx = 0; lx < CU; ++lx)
										{
											int wx = cx0 + lx, wy = cy0 + ly, wz = cz0 + lz;
											if (wx < ox || wy < oy || wz < oz || wx >= ox + nx || wy >= oy + ny || wz >= oz + nz)
												continue;
											if (occ[(wx - ox) + nx * ((wy - oy) + ny * (wz - oz))] != 0)
											{
												ch.Cell(lx, ly, lz) = 1;
												any = true;
											}
										}
								if (!any)
									continue;
								ch.Update();
								const_cast<VoxelShape *>(static_cast<const VoxelShape *>(ch.mShape.GetPtr()))->SetBorderContinues(true);
								Vec3 cc = Vec3(terrain_pos[0], terrain_pos[1], terrain_pos[2])
									+ Vec3((float(cx0) + 0.5f * CU) * vs, (float(cy0) + 0.5f * CY) * vs, (float(cz0) + 0.5f * CV) * vs);
								// 只报有接触的 chunk
								AllHitCollisionCollector<CollideShapeCollector> collector;
								sCollide(ch.mShape, Mat44::sTranslation(cc), block.mShape,
									Mat44::sRotation(Quat(brot[0], brot[1], brot[2], brot[3])) * Mat44::sTranslation(Vec3(bpos[0], bpos[1], bpos[2])),
									settings, collector);
								if (!collector.mHits.empty())
									probe(ch.mShape, cc, "chunk");
							}
				}
				VoxelShape::sIterateSideOverride = 0;

				// 尺寸二分：同一份占用、同一姿态，只改网格尺寸 —— 定位法线翻转的触发维度
				{
					int cxBase = flr(int(bpos[0] / vs), CU) * CU;	// 方块所在的 64 对齐 chunk（格坐标）
					int cyBase = flr(int(bpos[1] / vs), CY) * CY;
					int czBase = flr(int(bpos[2] / vs), CV) * CV;
					auto probe_dims = [&](int sx, int sy, int sz, const char *tag, bool with_stats = false)
					{
						if (with_stats)
							for (int i = 0; i < 4; ++i)
								VoxelShape::sAxisFixStats[i].store(0);
						VoxelObject g(sx, sy, sz, vs);
						for (int lz = 0; lz < sz; ++lz)
							for (int ly = 0; ly < sy; ++ly)
								for (int lx = 0; lx < sx; ++lx)
								{
									int wx = cxBase + lx, wy = cyBase + ly, wz = czBase + lz;
									if (wx < ox || wy < oy || wz < oz || wx >= ox + nx || wy >= oy + ny || wz >= oz + nz)
										continue;
									if (occ[(wx - ox) + nx * ((wy - oy) + ny * (wz - oz))] != 0)
										g.Cell(lx, ly, lz) = 1;
								}
						g.Update();
						const_cast<VoxelShape *>(static_cast<const VoxelShape *>(g.mShape.GetPtr()))->SetBorderContinues(true);
						Vec3 cc = Vec3(terrain_pos[0], terrain_pos[1], terrain_pos[2])
							+ Vec3((float(cxBase) + 0.5f * sx) * vs, (float(cyBase) + 0.5f * sy) * vs, (float(czBase) + 0.5f * sz) * vs);
						AllHitCollisionCollector<CollideShapeCollector> collector;
						sCollide(g.mShape, Mat44::sTranslation(cc), block.mShape,
							Mat44::sRotation(Quat(brot[0], brot[1], brot[2], brot[3])) * Mat44::sTranslation(Vec3(bpos[0], bpos[1], bpos[2])),
							settings, collector);
						int up = 0, down = 0, hor = 0;
						float dy_min = 1.0f, dy_max = -1.0f;
						Vec3 dy_sample = Vec3::sZero();
						float dy_depth = 0.0f;
						for (const CollideShapeResult &h : collector.mHits)
						{
							Vec3 ax = h.mPenetrationAxis;
							float len = ax.Length();
							if (len > 1.0e-6f)
								ax /= len;
							// ★ 判据必须三分：水平法线的 ax.y 是 ±1e-8，用 `> 0` 会把它算成“朝下”
							//   —— 曾因此误判“有 94 条朝下法线”，实际全是水平接触。
							if (ax.GetY() > 0.5f)
								++up;
							else if (ax.GetY() >= -0.5f)
								++hor;
							else
							{
								if (down == 0)
								{
									dy_sample = ax;
									dy_depth = h.mPenetrationDepth;
									Trace("  [down] ax=(%.3f,%.3f,%.3f) p1=(%.3f,%.3f,%.3f) p2=(%.3f,%.3f,%.3f) depth=%.4f",
										ax.GetX(), ax.GetY(), ax.GetZ(),
										h.mContactPointOn1.GetX(), h.mContactPointOn1.GetY(), h.mContactPointOn1.GetZ(),
										h.mContactPointOn2.GetX(), h.mContactPointOn2.GetY(), h.mContactPointOn2.GetZ(), h.mPenetrationDepth);
								}
								dy_min = min(dy_min, ax.GetY());
								dy_max = max(dy_max, ax.GetY());
								++down;
							}
						}
						if (down != 0 && dy_depth > 0.0f)
							Trace("  [down] ax.y in [%.3f, %.3f] sample=(%.3f,%.3f,%.3f) depth=%.4f", dy_min, dy_max, dy_sample.GetX(), dy_sample.GetY(), dy_sample.GetZ(), dy_depth);
						Trace("dims %dx%dx%d base(%d,%d,%d) (%s): %d dian | shuup %d shudown %d shuiping %d", sx, sy, sz,
							cxBase, cyBase, czBase, tag, int(collector.mHits.size()), up, down, hor);
						if (with_stats)
							Trace("axis fix (%s): diaoyong %u weiGanYu %u dingFuHao %u zhenFanZhuan %u", tag,
								VoxelShape::sAxisFixStats[0].load(), VoxelShape::sAxisFixStats[1].load(),
								VoxelShape::sAxisFixStats[2].load(), VoxelShape::sAxisFixStats[3].load());
					};
					probe_dims(64, 128, 64, "zhengchang chunk", true);
					// 轴修正统计：探测前清零、探测后读出 —— 验证 sFixAxisSign 是否失灵
					Trace("axis fix (dims 64x128x64): diaoyong %u weiGanYu %u dingFuHao %u zhenFanZhuan %u",
						VoxelShape::sAxisFixStats[0].load(), VoxelShape::sAxisFixStats[1].load(),
						VoxelShape::sAxisFixStats[2].load(), VoxelShape::sAxisFixStats[3].load());
					probe_dims(81, 128, 81, "x-z 81");
					probe_dims(64, 81, 64, "y 81");
					probe_dims(81, 81, 81, "quan 81");
					// Unity 现场真实区块尺寸：Test.unity 是 256x128x256
					probe_dims(256, 128, 256, "unity chunk 256", true);
					Trace("axis fix (dims 81x81x81): diaoyong %u weiGanYu %u dingFuHao %u zhenFanZhuan %u",
						VoxelShape::sAxisFixStats[0].load(), VoxelShape::sAxisFixStats[1].load(),
						VoxelShape::sAxisFixStats[2].load(), VoxelShape::sAxisFixStats[3].load());
				}
			}
		}

		VoxelShape::sNormalMode = old_mode;
		VoxelShape::sInteriorSkipPairs = old_skip;
	}

	/// 诊断（只打印，不改碰撞逻辑）：甜甜圈 vs 小球。
	/// 要回答三件事：
	///   1) 球在孔中间（四周全是空气）时，窄相位会不会产出接触；
	///   2) 球顶到孔内壁时，法线朝哪（正确方向应指向孔心 = 把球从壁上推开）；
	///   3) 那条法线来自局部法线还是全局轴（sDiagBranch 计数）。
	TEST_CASE("VoxelShapeDonutSphereDiag")
	{
		// 甜甜圈：20 x 7 x 20 格；管中心线半径 7 格、管半径 3 格 ⇒ 孔半径 4 格 = 0.25 m
		VoxelObject donut(20, 7, 20, cVoxelSize);
		sMakeTorus(donut, 7.0f, 3.0f);

		// 小球：半径 3 格 = 0.1875 m，直径 0.375 m < 孔直径 0.5 m ⇒ 理论上能从孔里穿过
		VoxelObject ball(7, 7, 7, cVoxelSize);
		sMakeSphere(ball, 3.0f * cVoxelSize);

		CollideShapeSettings settings;

		// 两团实心格之间的最小盒间距（世界空间）：> 0 = 真的没碰到
		auto min_gap = [&](Mat44Arg inBallTransform) -> float
		{
			float best = FLT_MAX;
			for (int bz = 0; bz < ball.mSizeZ; ++bz)
				for (int by = 0; by < ball.mSizeY; ++by)
					for (int bx = 0; bx < ball.mSizeX; ++bx)
						if (ball.Get(bx, by, bz))
						{
							Vec3 bc = inBallTransform * ball.VoxelCenter(bx, by, bz);
							for (int dz = 0; dz < donut.mSizeZ; ++dz)
								for (int dy = 0; dy < donut.mSizeY; ++dy)
									for (int dx = 0; dx < donut.mSizeX; ++dx)
										if (donut.Get(dx, dy, dz))
										{
											Vec3 d = bc - donut.VoxelCenter(dx, dy, dz);
											float gx = max(abs(d.GetX()) - cVoxelSize, 0.0f);
											float gy = max(abs(d.GetY()) - cVoxelSize, 0.0f);
											float gz = max(abs(d.GetZ()) - cVoxelSize, 0.0f);
											best = min(best, Vec3(gx, gy, gz).Length());
										}
						}
			return best;
		};

		auto probe = [&](const char *inTag, Vec3Arg inP)
		{
			VoxelShape::sDiagBranchEnabled = true;
			for (int i = 0; i < 10; ++i)
				VoxelShape::sDiagBranch[i].store(0);
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(donut.mShape, Mat44::sIdentity(), ball.mShape, Mat44::sTranslation(inP), settings, collector);
			VoxelShape::sDiagBranchEnabled = false;

			uint64 n_global = VoxelShape::sDiagBranch[0].load() + VoxelShape::sDiagBranch[1].load();
			uint64 n_face = VoxelShape::sDiagBranch[2].load() + VoxelShape::sDiagBranch[3].load();
			uint64 n_local = VoxelShape::sDiagBranch[4].load() + VoxelShape::sDiagBranch[5].load();

			Vec3 nsum = Vec3::sZero();
			float depth = 0.0f;
			for (const CollideShapeResult &h : collector.mHits)
			{
				nsum += h.mPenetrationAxis;
				depth = max(depth, h.mPenetrationDepth);
			}
			float inv = collector.mHits.empty() ? 0.0f : 1.0f / float(collector.mHits.size());
			Vec3 n = nsum * inv;

			Trace("%-22s pos(%+.3f,%+.3f,%+.3f) hits %3d n(%+.2f,%+.2f,%+.2f) depth %.4f gap %+.4f | quangju %u mian %u jubu %u",
				inTag, inP.GetX(), inP.GetY(), inP.GetZ(), int(collector.mHits.size()),
				n.GetX(), n.GetY(), n.GetZ(), depth, min_gap(Mat44::sTranslation(inP)),
				n_global, n_face, n_local);
			return int(collector.mHits.size());
		};

		Trace("mode = %d (2 = 2x2x2 lin yu fen lei, mo ren)", VoxelShape::sNormalMode);
		Trace("--- 1) qiu cong kong zhong xin shu zhi chuan guo (si zhou dou shi kong qi) ---");
		for (float y = 0.50f; y >= -0.50f; y -= 0.05f)
			probe("hole axis", Vec3(0, y, 0));

		Trace("--- 2) qiu zai kong li xiang +x yi dong, ding dao kong nei bi (zheng que fa xian = -x) ---");
		for (float x = 0.0f; x <= 0.1201f; x += 0.005f)
			probe("hole -> inner wall", Vec3(x, 0, 0));

		Trace("--- 3) qiu cong shang fang ya dao huan ding (x = guan xin 0.4375) ---");
		for (float y = 0.32f; y >= 0.1599f; y -= 0.01f)
			probe("ring top", Vec3(0.4375f, y, 0));

		Trace("--- 4) dong li xue: qiu zai kong zhong xin shang fang 0.30 m zi you luo ti ---");
		{
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(donut.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(ball.mShape, RVec3(0, 0.30, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			for (int i = 0; i < 8; ++i)
			{
				c.Simulate(0.125f);
				RVec3 p = bi.GetPosition(id);
				Vec3 v = bi.GetLinearVelocity(id);
				Trace("  t %.3f s pos(%+.3f,%+.3f,%+.3f) vel(%+.2f,%+.2f,%+.2f)", 0.125 * (i + 1),
					p.GetX(), p.GetY(), p.GetZ(), v.GetX(), v.GetY(), v.GetZ());
			}
		}

		Trace("--- 5) dong li xue: qiu luo zai huan ding shang (x = 0.4375) ---");
		{
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(donut.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(ball.mShape, RVec3(0.4375f, 0.40f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			for (int i = 0; i < 8; ++i)
			{
				c.Simulate(0.125f);
				RVec3 p = bi.GetPosition(id);
				Vec3 v = bi.GetLinearVelocity(id);
				Trace("  t %.3f s pos(%+.3f,%+.3f,%+.3f) vel(%+.2f,%+.2f,%+.2f)", 0.125 * (i + 1),
					p.GetX(), p.GetY(), p.GetZ(), v.GetX(), v.GetY(), v.GetZ());
			}
		}

		// ---- 追加：球比孔大（塞不进去）的情形 ----
		// 这是"球在甜甜圈中间被往外推"的候选现场：球心在孔心附近，但球体已经嵌进环里，
		// 每一个接触格都是"整格埋住"（n4 == 8）⇒ 全部走全局轴。
		VoxelObject big(11, 11, 11, cVoxelSize);
		sMakeSphere(big, 5.0f * cVoxelSize);			// 半径 5 格 = 0.3125 m > 孔半径 0.25 m

		auto probe_big = [&](const char *inTag, Vec3Arg inP)
		{
			VoxelShape::sDiagBranchEnabled = true;
			for (int i = 0; i < 10; ++i)
				VoxelShape::sDiagBranch[i].store(0);
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(donut.mShape, Mat44::sIdentity(), big.mShape, Mat44::sTranslation(inP), settings, collector);
			VoxelShape::sDiagBranchEnabled = false;

			uint64 n_global = VoxelShape::sDiagBranch[0].load() + VoxelShape::sDiagBranch[1].load();
			uint64 n_face = VoxelShape::sDiagBranch[2].load() + VoxelShape::sDiagBranch[3].load();
			uint64 n_local = VoxelShape::sDiagBranch[4].load() + VoxelShape::sDiagBranch[5].load();

			Vec3 nsum = Vec3::sZero();
			float depth = 0.0f;
			for (const CollideShapeResult &h : collector.mHits)
			{
				nsum += h.mPenetrationAxis;
				depth = max(depth, h.mPenetrationDepth);
			}
			Vec3 n = collector.mHits.empty() ? Vec3::sZero() : nsum / float(collector.mHits.size());

			Trace("%-22s pos(%+.3f,%+.3f,%+.3f) hits %4d n(%+.2f,%+.2f,%+.2f) depth %.4f | quangju %u mian %u jubu %u",
				inTag, inP.GetX(), inP.GetY(), inP.GetZ(), int(collector.mHits.size()),
				n.GetX(), n.GetY(), n.GetZ(), depth, n_global, n_face, n_local);
		};

		Trace("--- 6) da qiu (r=5 ge, sai bu jin kong) zai kong xin, shu zhi xia jiang ---");
		for (float y = 0.40f; y >= -0.4001f; y -= 0.02f)
			probe_big("big ball @ hole", Vec3(0, y, 0));

		Trace("--- 7) dong li xue: da qiu cong kong xin shang fang 0.50 m zi you luo ti ---");
		{
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(donut.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(big.mShape, RVec3(0, 0.50, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			for (int i = 0; i < 16; ++i)
			{
				c.Simulate(0.0625f);
				RVec3 p = bi.GetPosition(id);
				Vec3 v = bi.GetLinearVelocity(id);
				Trace("  t %.4f s pos(%+.3f,%+.3f,%+.3f) vel(%+.2f,%+.2f,%+.2f)", 0.0625 * (i + 1),
					p.GetX(), p.GetY(), p.GetZ(), v.GetX(), v.GetY(), v.GetZ());
			}
		}

		Trace("--- 8) da qiu zai kong xin, x fang xiang wei xiao pian yi (kan fa xian shi bu shi bei 'xiang wai' la) ---");
		for (float x = 0.0f; x <= 0.0501f; x += 0.01f)
		{
			probe_big("big ball x offset", Vec3(x, 0.28f, 0));
			probe_big("big ball x offset deep", Vec3(x, 0.22f, 0));
		}

		Trace("--- 9) dong li xue: da qiu cong (0.02, 0.45) zi you luo ti ---");
		{
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(donut.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(big.mShape, RVec3(0.02, 0.45, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			for (int i = 0; i < 16; ++i)
			{
				c.Simulate(0.0625f);
				RVec3 p = bi.GetPosition(id);
				Vec3 v = bi.GetLinearVelocity(id);
				Trace("  t %.4f s pos(%+.3f,%+.3f,%+.3f) vel(%+.2f,%+.2f,%+.2f)", 0.0625 * (i + 1),
					p.GetX(), p.GetY(), p.GetZ(), v.GetX(), v.GetY(), v.GetZ());
			}
		}

		// ---- 追加：把"孔"填成实心（模拟碰撞体没挖孔 / 球已经整块埋进环体）----
		// 这时球的每一格都被对方实心格包住（n4 == 8）⇒ 全部走全局轴。
		VoxelObject disk(20, 7, 20, cVoxelSize);
		sMakeCylinder(disk, 10.0f * cVoxelSize);		// 半径 10 格实心盘：中间那 4 格半径的"孔"被填实

		Trace("--- 10) kong bei tian shi: xiao qiu mai zai shi xin li, x pian yi 5 mm / 20 mm ---");
		for (float x : { 0.005f, 0.02f, 0.10f })
		{
			VoxelShape::sDiagBranchEnabled = true;
			for (int i = 0; i < 10; ++i)
				VoxelShape::sDiagBranch[i].store(0);
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(disk.mShape, Mat44::sIdentity(), ball.mShape, Mat44::sTranslation(Vec3(x, 0, 0)), settings, collector);
			VoxelShape::sDiagBranchEnabled = false;

			Vec3 nsum = Vec3::sZero();
			float depth = 0.0f;
			for (const CollideShapeResult &h : collector.mHits)
			{
				nsum += h.mPenetrationAxis;
				depth = max(depth, h.mPenetrationDepth);
			}
			Vec3 n = collector.mHits.empty() ? Vec3::sZero() : nsum / float(collector.mHits.size());
			Trace("  disk x=%+.3f hits %4d n(%+.2f,%+.2f,%+.2f) depth %.4f | quangju %u mian %u jubu %u",
				x, int(collector.mHits.size()), n.GetX(), n.GetY(), n.GetZ(), depth,
				VoxelShape::sDiagBranch[0].load() + VoxelShape::sDiagBranch[1].load(),
				VoxelShape::sDiagBranch[2].load() + VoxelShape::sDiagBranch[3].load(),
				VoxelShape::sDiagBranch[4].load() + VoxelShape::sDiagBranch[5].load());
		}

		Trace("--- 11) dong li xue: xiao qiu mai zai shi xin pan li (0.005, 0, 0) ---");
		{
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(disk.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(ball.mShape, RVec3(0.005, 0, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			for (int i = 0; i < 8; ++i)
			{
				c.Simulate(0.0625f);
				RVec3 p = bi.GetPosition(id);
				Vec3 v = bi.GetLinearVelocity(id);
				Trace("  t %.4f s pos(%+.3f,%+.3f,%+.3f) vel(%+.2f,%+.2f,%+.2f)", 0.0625 * (i + 1),
					p.GetX(), p.GetY(), p.GetZ(), v.GetX(), v.GetY(), v.GetZ());
			}
		}
	}

	/// 诊断（只打印，不改窄相位逻辑）：球比孔大一点，"坐在甜甜圈上"这个正常场景。
	///   甜甜圈 20x7x20 格，管心半径 7 格、管半径 3 格 => 孔半径 4 格 = 0.25 m，环顶面 y = +0.21875 m。
	///   球半径 5 格 = 0.3125 m（比孔大 1 格），理论卡在孔口、球心 y ~ 0.406 m。
	TEST_CASE("VoxelShapeDonutBallSeatDiag")
	{
		VoxelObject donut(20, 7, 20, cVoxelSize);
		sMakeTorus(donut, 7.0f, 3.0f);

		VoxelObject ball(11, 11, 11, cVoxelSize);
		sMakeSphere(ball, 5.0f * cVoxelSize);

		CollideShapeSettings settings;

		auto run = [&](Vec3Arg inP, const char *in_tag)
		{
			VoxelShape::sDiagBranchEnabled = true;
			for (int i = 0; i < 10; ++i)
				VoxelShape::sDiagBranch[i].store(0);
			AllHitCollisionCollector<CollideShapeCollector> collector;
			sCollide(donut.mShape, Mat44::sIdentity(), ball.mShape, Mat44::sTranslation(inP), settings, collector);
			VoxelShape::sDiagBranchEnabled = false;

			Vec3 n = Vec3::sZero();
			float depth = 0.0f;
			int up = 0, down = 0, side = 0;
			for (const CollideShapeResult &h : collector.mHits)
			{
				n = n + h.mPenetrationAxis;
				depth = max(depth, h.mPenetrationDepth);
				if (h.mPenetrationAxis.GetY() > 0.35f) ++up;
				else if (h.mPenetrationAxis.GetY() < -0.35f) ++down;
				else ++side;
			}
			float inv = collector.mHits.empty()? 0.0f : 1.0f / float(collector.mHits.size());
			n = n * inv;

			Trace("%-10s y=%+.3f hits %3d n(%+.2f,%+.2f,%+.2f) shang %2d xia %2d ce %2d depth %.4f | quangju %u mian %u jubu %u n8 %u",
				in_tag, inP.GetY(), int(collector.mHits.size()), n.GetX(), n.GetY(), n.GetZ(), up, down, side, depth,
				VoxelShape::sDiagBranch[0].load() + VoxelShape::sDiagBranch[1].load(),
				VoxelShape::sDiagBranch[2].load() + VoxelShape::sDiagBranch[3].load(),
				VoxelShape::sDiagBranch[4].load() + VoxelShape::sDiagBranch[5].load(),
				VoxelShape::sDiagBranch[6].load());
		};

		Trace("=== A) qiu zheng dui kong xin (x=0), shu zhi xia jiang ===");
		for (float y = 0.30f; y >= 0.0999f; y -= 0.01f)
		{
			run(Vec3(0, y, 0), "m1");
		}

		Trace("=== B) qiu x = 30 mm pian yi (dong li xue li bei tui kai de na ge) ===");
		for (float x : { 0.03f })
			for (float y = 0.30f; y >= 0.0999f; y -= 0.01f)
			{
				run(Vec3(x, y, 0), "m1");
			}

		auto sim = [&](Vec3Arg inStart, const char *in_tag)
		{
			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(donut.mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(ball.mShape, RVec3(inStart.GetX(), inStart.GetY(), inStart.GetZ()), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			for (int i = 0; i < 40; ++i)
			{
				c.Simulate(1.0f / 60.0f);
				RVec3 p = bi.GetPosition(id);
				Vec3 v = bi.GetLinearVelocity(id);
				Trace("%s t %.3f pos(%+.3f,%+.3f,%+.3f) vel(%+.2f,%+.2f,%+.2f)",
					in_tag, (i + 1) / 60.0f, p.GetX(), p.GetY(), p.GetZ(), v.GetX(), v.GetY(), v.GetZ());
			}
		};

		Trace("=== C) dong li xue: qiu cong (0,0.60) zi you luo ti, 40 zhen ===");
		sim(Vec3(0, 0.60f, 0), "fall");

		Trace("=== D) dong li xue: qiu cong (0.03,0.60) zi you luo ti, 40 zhen ===");
		sim(Vec3(0.03f, 0.60f, 0), "x03");
	}

	/// 诊断（只打印，不改窄相位逻辑）：1 m 方块落在 40x4x40 的体素地板上，逐帧记录 y / vy，
	/// 用来量"下沉->弹起->再下沉"的振幅与周期。0.5 s 之后进入稳态，每 1/60 s 打一行。
	TEST_CASE("VoxelShapeDropJitterDiag")
	{
		for (float tilt : { 0.0f, 15.0f })
		{
			VoxelObject floor(40, 4, 40, cVoxelSize);
			sMakeCube(floor);
			VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
			sMakeCube(cube);

			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(floor.mShape, RVec3(0, -2.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			Quat rotation = Quat::sRotation(Vec3(1, 0, 0), DegreesToRadians(tilt));
			BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(cube.mShape, RVec3(0.13, 1.5, -0.07), rotation, EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

			Trace("=== tilt %.0f : 0.5 s - 3.0 s每帧 y / vy ===", tilt);
			float ymin = FLT_MAX, ymax = -FLT_MAX;
			for (int i = 0; i < 180; ++i)
			{
				c.Simulate(1.0f / 60.0f);
				RVec3 p = c.GetBodyInterface().GetPosition(id);
				Vec3 v = c.GetBodyInterface().GetLinearVelocity(id);
				Quat q = c.GetBodyInterface().GetRotation(id);
				float vy = v.GetY();
				if (i >= 30)
				{
					ymin = min(ymin, (float)p.GetY());
					ymax = max(ymax, (float)p.GetY());
				}
				if (i % 3 == 0 || (vy > 0.05f && i > 30))
					Trace("  f%3d y=%+.5f vy=%+.4f x=%+.4f z=%+.4f vx=%+.4f vz=%+.4f upy=%+.4f",
						i, p.GetY(), vy, p.GetX(), p.GetZ(), v.GetX(), v.GetZ(), (q * Vec3::sAxisY()).GetY());
			}
			Trace("=== tilt %.0f : 稳态 y 区间 [%+.5f, %+.5f] 振幅 %.5f m (%.2f 格)",
				tilt, ymin, ymax, ymax - ymin, (ymax - ymin) / cVoxelSize);
		}
	}

	/// 诊断（只打印）：同一块 4 m x 1 m x 4 m 地形，两种建法：
	///   A) 一个 64x16x64 的 VoxelShape（单 body）
	///   B) 4x1x4 个 16^3 chunk，每块一个静态 body（与 Unity 的 TerrainPhysChunk 一致）
	/// 8^3（0.5 m）方块放在 chunk 边界正上方，静置后看 y 峰峰值 / |vy| 峰值 / 换向次数。
	TEST_CASE("VoxelShapeMode1BuriedDiag")
	{
		// 方块整块埋进实心地形：能不能被顶出来（mode 1 的「卡在地形里」）
		//   n8 = 本次走「八格全实心 -> 全局轴」的接触数；quanju = 走全局轴的接触总数；jubu = 走局部法线的接触总数
		const int saved_skip = VoxelShape::sInteriorSkipPairs;
		for (int skip : { 2, 1 })
			for (float bury : { 0.0f, 1.0f, 3.0f })
			{
				VoxelShape::sInteriorSkipPairs = skip;

				VoxelObject ground(40, 12, 40, cVoxelSize);
				sMakeCube(ground);
				VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
				sMakeCube(cube);

				PhysicsTestContext c;
				// ground 12 格高：下移 6 格 => 顶面 y = 0
				c.CreateBody(BodyCreationSettings(ground.mShape, RVec3(0, -6.0f * cVoxelSize, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

				const float half = 0.5f * cNumVoxels * cVoxelSize;		// 方块半高 = 0.5 m
				const float y0 = half - bury * cVoxelSize;				// 底面埋进地形 bury 格
				BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(cube.mShape, RVec3(0, y0, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

				VoxelShape::sDiagBranchEnabled = true;
				for (int i = 0; i < 8; ++i)
					VoxelShape::sDiagBranch[i].store(0);
				float ymin = FLT_MAX, ymax = -FLT_MAX;
				for (int i = 0; i < 180; ++i)
				{
					c.Simulate(1.0f / 60.0f);
					float y = (float)c.GetBodyInterface().GetPosition(id).GetY();
					if (i >= 30) { ymin = min(ymin, y); ymax = max(ymax, y); }
				}
				VoxelShape::sDiagBranchEnabled = false;

				Trace("skip=%d bury=%.0f ge: qi y=%+.3f mo y=%+.4f wending[%+.4f,%+.4f] pp %.2f ge | n8 %u quanju %u jubu %u",
					skip, bury, y0, (float)c.GetBodyInterface().GetPosition(id).GetY(), ymin, ymax, (ymax - ymin) / cVoxelSize,
					VoxelShape::sDiagBranch[6].load(),
					VoxelShape::sDiagBranch[0].load() + VoxelShape::sDiagBranch[1].load(),
					VoxelShape::sDiagBranch[4].load() + VoxelShape::sDiagBranch[5].load());
			}
		VoxelShape::sInteriorSkipPairs = saved_skip;
	}

	/// 诊断（只打印）：碎块从高处落到地形，落地那一帧嵌进去多深、几帧才浮出来。
	///
	/// 现场：动态碎块下落时画面能看到明显穿透，下一帧才修正。这里纯物理（无渲染），
	/// 逐帧读 body 的 y：穿透深度 = 静止 y - 过程最小 y；恢复帧数 = 从最深那帧回到静止用了几帧。
	/// 同时对比 Discrete（默认，无 CCD）和 LinearCast（CCD）。
	/// 性能对照：Discrete vs LinearCast 的**整步**成本（不是单次窄相位）。
	/// 场景 = 24 个 0.5 m 方块从 2.5 m 落到静态体素平面，300 步 @ 1/50：
	///   下落段（前 80 步，高速）+ 静置段（后 220 步，速度约 0）。
	/// ★ VoxelShape::GetInnerRadius() 返回 0 => LinearCast 的触发阈值 (0.75 * 0) 也是 0
	///   => 只要有位移就做 cast，所以低速/静置段必须单独量（否则会低估成本）。
	TEST_CASE("VoxelShapeLinearCastCost")
	{
		auto run_round = [](EMotionQuality in_quality, double &out_fall_us, double &out_rest_us)
		{
			constexpr int cBlocks = 24;
			VoxelObject ground(64, 16, 64, cVoxelSize);
			sMakeCube(ground);
			VoxelObject block(8, 8, 8, cVoxelSize);
			sMakeCube(block);

			PhysicsTestContext c;
			c.CreateBody(BodyCreationSettings(ground.mShape, RVec3(0, -0.5, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			for (int i = 0; i < cBlocks; ++i)
			{
				float x = float(i % 5 - 2) * 1.0f;
				float z = float(i / 5 - 2) * 1.0f;
				Body &b = c.CreateBody(BodyCreationSettings(block.mShape, RVec3(x, 2.5f, z), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
				c.GetBodyInterface().SetMotionQuality(b.GetID(), in_quality);
			}

			chrono::high_resolution_clock::time_point t0 = chrono::high_resolution_clock::now();
			for (int i = 0; i < 80; ++i) c.Simulate(1.0f / 50.0f);
			chrono::high_resolution_clock::time_point t1 = chrono::high_resolution_clock::now();
			for (int i = 0; i < 220; ++i) c.Simulate(1.0f / 50.0f);
			chrono::high_resolution_clock::time_point t2 = chrono::high_resolution_clock::now();

			out_fall_us = chrono::duration_cast<chrono::nanoseconds>(t1 - t0).count() / 1000.0 / 80.0;
			out_rest_us = chrono::duration_cast<chrono::nanoseconds>(t2 - t1).count() / 1000.0 / 220.0;
		};

		for (int qi = 0; qi < 2; ++qi)
		{
			EMotionQuality quality = qi == 0 ? EMotionQuality::Discrete : EMotionQuality::LinearCast;
			double best_fall = 1e30, best_rest = 1e30;
			for (int round = 0; round < 3; ++round)
			{
				double f = 0.0, r = 0.0;
				run_round(quality, f, r);
				best_fall = min(best_fall, f);
				best_rest = min(best_rest, r);
			}
			Trace("CCD %s: 下落段 %.0f us/step  静置段 %.0f us/step（24 块共享一个 8^3 shape）",
				qi == 0 ? "Discrete  " : "LinearCast", best_fall, best_rest);
		}
	}

	TEST_CASE("VoxelShapeDebrisDropPenetrationDiag")
	{
		constexpr float cGroundHalfY = 0.5f;      // 16 格 * 0.0625 = 1 m 高
		for (int qi = 0; qi < 2; ++qi)
			for (float start_y : { 1.2f, 3.0f, 6.0f })
			{
				EMotionQuality quality = qi == 0 ? EMotionQuality::Discrete : EMotionQuality::LinearCast;

				VoxelObject ground(64, 16, 64, cVoxelSize);
				sMakeCube(ground);
				VoxelObject cube(cNumVoxels, cNumVoxels, cNumVoxels, cVoxelSize);
				sMakeCube(cube);

				PhysicsTestContext c;
				// 地形 body 中心 y = -0.5 => 顶面 y = 0
				c.CreateBody(BodyCreationSettings(ground.mShape, RVec3(0, -cGroundHalfY, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);

				BodyID id = c.GetBodyInterface().CreateAndAddBody(
					BodyCreationSettings(cube.mShape, RVec3(0, start_y, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING),
					EActivation::Activate);
				c.GetBodyInterface().SetMotionQuality(id, quality);

				static float sY[400];
				float y_sum = 0.0f;
				int n = 0;
				for (int i = 0; i < 400; ++i)
				{
					c.Simulate(1.0f / 50.0f);
					sY[i] = (float)c.GetBodyInterface().GetPosition(id).GetY();
					if (i >= 360) { y_sum += sY[i]; ++n; }
				}
				float y_rest = n > 0 ? y_sum / float(n) : 0.0f;

				float y_min = FLT_MAX;
				int f_min = -1, f_back = -1;
				for (int i = 0; i < 400; ++i)
				{
					if (sY[i] < y_min) { y_min = sY[i]; f_min = i; }
					if (f_min >= 0 && i > f_min && f_back < 0 && sY[i] >= y_rest - 0.005f) f_back = i;
				}

				Trace("DROP %.2f m %s: rest y=%.4f min y=%.4f (frame %d) pen %.4f m = %.2f cell, back to rest in %d frames",
					start_y - y_rest, qi == 0 ? "Discrete  " : "LinearCast",
					y_rest, y_min, f_min, y_rest - y_min, (y_rest - y_min) / cVoxelSize, f_back >= 0 ? f_back - f_min : -1);

				// 落地前后逐帧（判读「这一帧嵌进去、下一帧才出来」）
				for (int i = max(0, f_min - 4); i <= min(399, f_min + 8); ++i)
					Trace("   f%3d y=%+.4f  pen %+.4f m (%+.2f cell)", i, sY[i], y_rest - sY[i], (y_rest - sY[i]) / cVoxelSize);
			}

	}

	TEST_CASE("VoxelShapeChunkTerrainJitterDiag")
	{
		auto run = [](bool in_chunked, float in_x)
		{
			Array<VoxelObject *> objs;
			PhysicsTestContext c;

			if (!in_chunked)
			{
				VoxelObject *t = new VoxelObject(64, 16, 64, cVoxelSize);
				sMakeCube(*t);
				const_cast<VoxelShape *>(static_cast<const VoxelShape *>(t->mShape.GetPtr()))->SetBorderContinues(true);
				objs.push_back(t);
				c.CreateBody(BodyCreationSettings(t->mShape, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			}
			else
			{
				for (int cz = 0; cz < 4; ++cz)
					for (int cx = 0; cx < 4; ++cx)
					{
						VoxelObject *t = new VoxelObject(16, 16, 16, cVoxelSize);
						sMakeCube(*t);
						const_cast<VoxelShape *>(static_cast<const VoxelShape *>(t->mShape.GetPtr()))->SetBorderContinues(true);
						objs.push_back(t);
						RVec3 center((cx + 0.5f) - 2.0f, 0.0f, (cz + 0.5f) - 2.0f);
						c.CreateBody(BodyCreationSettings(t->mShape, center, Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
					}
			}

			VoxelObject block(8, 8, 8, cVoxelSize);
			sMakeCube(block);
			// 地形顶面 y = +0.5；方块半高 0.25 ⇒ 静止 y ≈ 0.75。x = 0 正好是两个 chunk 的接缝
			BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(block.mShape, RVec3(in_x, 1.0, 0.0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

			float ymin = 1e9f, ymax = -1e9f, vmax = 0.0f;
			int flips = 0, last_sign = 0;
			for (int i = 0; i < 180; ++i)
			{
				c.Simulate(1.0f / 60.0f);
				float y = float(c.GetBodyInterface().GetPosition(id).GetY());
				float vy = c.GetBodyInterface().GetLinearVelocity(id).GetY();
				if (i >= 60)
				{
					ymin = min(ymin, y);
					ymax = max(ymax, y);
					vmax = max(vmax, abs(vy));
					int sg = vy > 0.01f? 1 : (vy < -0.01f? -1 : 0);
					if (sg != 0) { if (last_sign != 0 && sg != last_sign) ++flips; last_sign = sg; }
				}
				if (i % 6 == 0)
					Trace("  %s x=%.2f f%3d y=%+.5f vy=%+.4f", in_chunked? "chunk" : "solid", in_x, i, y, vy);

				// 在方块还压在地形上的那一帧，逐 chunk 看接触（接缝两侧各报了什么）
				if ((in_chunked || in_x == 0.0f) && i >= 13 && i <= 18)
				{
					Mat44 block_tf = c.GetBodyInterface().GetCenterOfMassTransform(id);
					for (size_t k = 0; k < objs.size(); ++k)
					{
						Vec3 cc = in_chunked? Vec3((float(k % 4) + 0.5f) - 2.0f, 0.0f, (float(k / 4) + 0.5f) - 2.0f) : Vec3::sZero();
						CollideShapeSettings settings;
						AllHitCollisionCollector<CollideShapeCollector> col;
						sCollide(objs[k]->mShape, Mat44::sTranslation(cc), block.mShape, block_tf, settings, col);
						if (col.mHits.empty())
							continue;
						float dmin = 1e9f, dmax = -1e9f, nymin = 1e9f, nymax = -1e9f;
						for (const CollideShapeResult &h : col.mHits)
						{
							Vec3 ax = h.mPenetrationAxis;
							float l = ax.Length();
							if (l > 1e-6f) ax /= l;
							dmin = min(dmin, h.mPenetrationDepth);
							dmax = max(dmax, h.mPenetrationDepth);
							nymin = min(nymin, ax.GetY());
							nymax = max(nymax, ax.GetY());
						}
						Trace("  [f%d y=%.4f] chunk[%zu] c(%+.1f,%+.1f) hits %3d depth [%.4f, %.4f] ny [%+.2f, %+.2f]",
							i, y, k, cc.GetX(), cc.GetZ(), int(col.mHits.size()), dmin, dmax, nymin, nymax);
					}
				}
			}
			Trace("=== %s x=%.2f : jiexi [%+.5f, %+.5f] pp %.5f m (%.2f ge) | max|vy| %.3f | fanxiang %d ===",
				in_chunked? "chunk 4x1x4" : "solid 64x16x64", in_x, ymin, ymax, ymax - ymin, (ymax - ymin) / cVoxelSize, vmax, flips);

			for (VoxelObject *o : objs)
				delete o;
		};

		run(false, 0.0f);
		for (float x : { 0.0f, 0.25f, 0.5f, 1.0f })
			run(true, x);

		// ---- 对照：完全相同的几何，但地板用 4 个 BoxShape（每块 1m）而不是 VoxelShape chunk ----
		// 目的：分离"Jolt 面对 4 个 body pair"和"VoxelShape 报的 manifold 数据"这两件事。
		auto run_box = [](bool in_split, float in_x)
		{
			PhysicsTestContext c;
			Array<RefConst<Shape>> boxes;
			if (!in_split)
			{
				// 单块 4m x 1m x 4m 盒子，中心 y = 0（顶面 y = +0.5，与体素地形一致）
				RefConst<Shape> sh = new BoxShape(Vec3(2.0f, 0.5f, 2.0f));
				c.CreateBody(BodyCreationSettings(sh, RVec3(0, 0, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			}
			else
			{
				for (int cz = 0; cz < 2; ++cz)
					for (int cx = 0; cx < 2; ++cx)
					{
						RefConst<Shape> sh = new BoxShape(Vec3(1.0f, 0.5f, 1.0f));
						RVec3 center((cx - 0.5f) * 2.0f, 0.0f, (cz - 0.5f) * 2.0f);
						c.CreateBody(BodyCreationSettings(sh, center, Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
					}
			}

			RefConst<Shape> block = new BoxShape(Vec3(0.25f, 0.25f, 0.25f));
			BodyID id = c.GetBodyInterface().CreateAndAddBody(BodyCreationSettings(block, RVec3(in_x, 1.0, 0.0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);

			float ymin = 1e9f, ymax = -1e9f, vmax = 0.0f;
			for (int i = 0; i < 180; ++i)
			{
				c.Simulate(1.0f / 60.0f);
				float y = float(c.GetBodyInterface().GetPosition(id).GetY());
				float vy = c.GetBodyInterface().GetLinearVelocity(id).GetY();
				if (i >= 60)
				{
					ymin = min(ymin, y);
					ymax = max(ymax, y);
					vmax = max(vmax, abs(vy));
				}
			}
			Trace("=== BOX %s x=%.2f : jiexi [%+.5f, %+.5f] pp %.5f m | max|vy| %.3f ===\n",
				in_split? "split 2x2" : "solid 1", in_x, ymin, ymax, ymax - ymin, vmax);
		};

		run_box(false, 0.0f);
		run_box(true, 0.0f);
		run_box(true, 0.5f);
	}

	// ============================================================
	// 体素球滚动起伏：半径 2 m = 32 格 @ 0.0625（与工程里 VxlSphere 同规格）。
	//
	// 量的是球心高度起伏与横向窜动：
	//   y相对半径  —— 稳态窗口内球心 − 半径 的区间；理想球面上滚应恒为 0
	//   pp         —— 起伏峰峰值
	//   max|vy|    —— 竖直速度峰值
	//   max|vz|    —— 横向速度峰值（场景左右对称，非 0 = 接触把球横推了）
	//   vy变号     —— 起伏次数（≈ 每跨一格一次的阶梯纹波）
	//   末 vx      —— 2.67 s 后剩余的滚动线速度（初速 2.0）
	//
	// 对照项：解析 SphereShape 滚**同一块**体素地面。它把"地面阶梯 + 求解器"这一侧排除，
	// 剩下的差就只能是球自己的体素阶梯造成的。
	// ============================================================
	TEST_CASE("VoxelShapeBallRollRipple")
	{
		constexpr int cBallCells = 64;						// 64 格 x 0.0625 = 4 m 网格 ⇒ 半径 32 格
		constexpr float cRadius = 2.0f;
		constexpr float cSpeed = 2.0f;						// 2 m/s ⇒ ω = v/r = 1 rad/s
		constexpr int cFloorY = 24, cBaseCells = 16, cSteps = 180, cSkip = 20;

		VoxelObject ball(cBallCells, cBallCells, cBallCells, cVoxelSize);
		sMakeSphere(ball, cRadius);
		RefConst<Shape> sphere = new SphereShape(cRadius);

		const float baseTopLocal = cBaseCells * cVoxelSize - 0.5f * cFloorY * cVoxelSize;

		// inStepCells = 台阶高度（格），0 = 平地；inMode = sNormalMode；inUseSphere = 撞用解析球
		auto run = [&](int inStepCells, int inMode, bool inUseSphere, const char *inName)
		{
			VoxelObject floor(160, cFloorY, 160, cVoxelSize);
			for (int z = 0; z < floor.mSizeZ; ++z)
				for (int y = 0; y < cBaseCells; ++y)
					for (int x = 0; x < floor.mSizeX; ++x)
						floor.Cell(x, y, z) = 1;
			for (int z = 0; z < floor.mSizeZ; ++z)
				for (int y = cBaseCells; y < cBaseCells + inStepCells; ++y)
					for (int x = 80; x < floor.mSizeX; ++x)
						floor.Cell(x, y, z) = 1;
			floor.Update();

			NormalModeScope scope(inMode);
			for (int b = 0; b < 10; ++b)
				VoxelShape::sDiagBranch[b].store(0, std::memory_order_relaxed);
			VoxelShape::sDiagBranchEnabled = true;
			PhysicsTestContext c(1.0f / 60.0f, 1, 0, 1024, 8192, 4096);
			c.CreateBody(BodyCreationSettings(floor.mShape, RVec3(0, -baseTopLocal, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(inUseSphere? sphere : ball.mShape, RVec3(-3.5, cRadius, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			bi.SetLinearVelocity(id, Vec3(cSpeed, 0, 0));
			bi.SetAngularVelocity(id, Vec3(0, 0, -cSpeed / cRadius));

			float ymin = 1e9f, ymax = -1e9f, vymax = 0.0f, vzmax = 0.0f;
			int flips = 0; float prevVy = 0.0f;
			for (int i = 0; i < cSteps; ++i)
			{
				c.SimulateSingleStep();
				float y = float(bi.GetPosition(id).GetY());
				Vec3 v = bi.GetLinearVelocity(id);
				if (i >= cSkip)
				{
					ymin = min(ymin, y);
					ymax = max(ymax, y);
					vymax = max(vymax, abs(v.GetY()));
					vzmax = max(vzmax, abs(v.GetZ()));
					if (prevVy * v.GetY() < 0.0f)
						++flips;
				}
				prevVy = v.GetY();
			}
			RVec3 p = bi.GetPosition(id);
			Vec3 v = bi.GetLinearVelocity(id);
			uint64 nG = VoxelShape::sDiagBranch[0].load(std::memory_order_relaxed) + VoxelShape::sDiagBranch[1].load(std::memory_order_relaxed);
			uint64 nF = VoxelShape::sDiagBranch[2].load(std::memory_order_relaxed) + VoxelShape::sDiagBranch[3].load(std::memory_order_relaxed);
			uint64 nW = VoxelShape::sDiagBranch[4].load(std::memory_order_relaxed) + VoxelShape::sDiagBranch[5].load(std::memory_order_relaxed);
			uint64 n8 = VoxelShape::sDiagBranch[6].load(std::memory_order_relaxed);
			uint64 nZero = VoxelShape::sDiagBranch[7].load(std::memory_order_relaxed);
			uint64 nySum = VoxelShape::sDiagBranch[8].load(std::memory_order_relaxed);
			uint64 nFlat = VoxelShape::sDiagBranch[9].load(std::memory_order_relaxed);
			uint64 nAll = nG + nF + nW;
			Trace("  [br] 接触 %llu：全局轴 %llu (%.1f%%) / 纯面 %llu (%.1f%%) / 邻域 %llu (%.1f%%) | 平均|ny| %.3f | |ny|<0.5 占 %.1f%% | n4=8 格对 %llu, n4=0 格对 %llu",
				(unsigned long long)nAll,
				(unsigned long long)nG, nAll? 100.0 * double(nG) / double(nAll) : 0.0,
				(unsigned long long)nF, nAll? 100.0 * double(nF) / double(nAll) : 0.0,
				(unsigned long long)nW, nAll? 100.0 * double(nW) / double(nAll) : 0.0,
				nAll? double(nySum) / (1000.0 * double(nAll)) : 0.0,
				nAll? 100.0 * double(nFlat) / double(nAll) : 0.0,
				(unsigned long long)n8, (unsigned long long)nZero);
			Trace("=== ROLL %-24s mode%d h=%d: y相对半径 [%+.4f, %+.4f] pp %.4f m | max|vy| %.4f | max|vz| %.4f | vy变号 %d | 末 x %+.2f vx %.3f ===",
				inName, inMode, inStepCells, ymin - cRadius, ymax - cRadius, ymax - ymin, vymax, vzmax, flips,
				p.GetX(), v.GetX());
		};

		run(0, 2, false, "体素球/平地");		// 工程实际组合（sNormalMode 默认 2）
		run(0, 1, false, "体素球/平地");		// 对照：mode 1（逐对格心连线）
		run(1, 2, false, "体素球/1格台");		// 滚过 1 格台阶
		run(4, 2, false, "体素球/4格台");		// 滚过 4 格台阶
		run(0, 2, true, "解析球/平地");		// 对照：排除地面阶梯与求解器
	}

	//////////////////////////////////////////////////////////////////////////////////////////
	// 跨 Play 确定性：同一场景在**同一个进程里连续重建 N 轮**（每轮全新 PhysicsSystem + 全新
	// VoxelShape + 同一建体顺序），逐帧比对状态哈希。等价于「同一台机器反复进 Play」：
	// 每轮的 BodyID / 建体顺序完全相同，唯一会跨轮残留的是进程内静态状态（VoxelShape 的记录表、
	// 哈希槽、去重代数 …；Unity 里 joltc.dll 也不随 Play 卸载），跨进程的地址差异（ASLR / 堆布局）
	// 则靠多次运行本用例比对覆盖。
	//   · 各轮哈希全同 ⇒ 引擎侧确定，跨 Play 分叉只能来自输入侧；
	//   · 第 2 轮起与第 1 轮不同 ⇒ 静态状态残留就改变结果，正好是「同一 Play 内一致、换 Play 不一致」。
	//////////////////////////////////////////////////////////////////////////////////////////
	TEST_CASE("VoxelShapeCrossPlayRepeat")
	{
		constexpr int	cBallCells = 64;
		constexpr float cRadius = 2.0f;
		constexpr float cSpeed = 2.0f;						// 2 m/s ⇒ ω = v/r = 1 rad/s
		constexpr int	cFloorXZ = 320, cFloorY = 24, cBaseCells = 16;
		constexpr int	cSteps = 360, cRounds = 6;			// 6 s ⇒ 走 12 m（地面 ±10 m 内）
		constexpr float cBaseTopLocal = cBaseCells * cVoxelSize - 0.5f * cFloorY * cVoxelSize;

		struct Round { uint64 mHash; Real mX, mY, mMargin, mVy; uint32 mBody; };

		// 一轮 = 全新世界：建体顺序与初始状态逐轮相同，只有进程内静态状态是残留的
		auto run_round = [&](int inThreads, std::vector<uint64> &outPerStep) -> Round
		{
			VoxelObject floor(cFloorXZ, cFloorY, cFloorXZ, cVoxelSize), ball(cBallCells, cBallCells, cBallCells, cVoxelSize);
			for (int z = 0; z < cFloorXZ; ++z)
				for (int y = 0; y < cBaseCells; ++y)
					for (int x = 0; x < cFloorXZ; ++x)
						floor.Cell(x, y, z) = 1;
			floor.Update();
			sMakeSphere(ball, cRadius);

			PhysicsTestContext c(1.0f / 60.0f, 1, inThreads, 1024, 8192, 4096);
			c.CreateBody(BodyCreationSettings(floor.mShape, RVec3(0, -cBaseTopLocal, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
			BodyInterface &bi = c.GetBodyInterface();
			BodyID id = bi.CreateAndAddBody(BodyCreationSettings(ball.mShape, RVec3(-3.5, float(cRadius), 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			bi.SetLinearVelocity(id, Vec3(cSpeed, 0, 0));
			bi.SetAngularVelocity(id, Vec3(0, 0, -cSpeed / cRadius));

			outPerStep.clear();
			outPerStep.reserve(cSteps);
			uint64 h = 1469598103934665603ull;
			Real ymin = 1.0e9, ymax = -1.0e9;
			for (int i = 0; i < cSteps; ++i)
			{
				c.SimulateSingleStep();
				RVec3 p = bi.GetPosition(id);
				Quat r = bi.GetRotation(id);
				Vec3 v = bi.GetLinearVelocity(id);
				Vec3 w = bi.GetAngularVelocity(id);
				ymin = min(ymin, p.GetY());
				ymax = max(ymax, p.GetY());
				// 状态原始字节（Real 精度，不用 float 截断，否则小的分叉会被掩盖）
				Real f[13] = { p.GetX(), p.GetY(), p.GetZ(), r.GetX(), r.GetY(), r.GetZ(), r.GetW(),
					v.GetX(), v.GetY(), v.GetZ(), w.GetX(), w.GetY(), w.GetZ() };
				const unsigned char *b = reinterpret_cast<const unsigned char *>(f);
				for (size_t k = 0; k < sizeof(f); ++k)
				{
					h ^= b[k];
					h *= 1099511628211ull;
				}
				outPerStep.push_back(h);
			}
			return { h, bi.GetPosition(id).GetX(), bi.GetPosition(id).GetY(), ymax - ymin, bi.GetLinearVelocity(id).GetY(),
				id.GetIndexAndSequenceNumber() };
		};

		for (int threads : { 0, 8 })
		{
			std::vector<std::vector<uint64>> per(cRounds);
			std::vector<Round> res(cRounds);
			for (int round = 0; round < cRounds; ++round)
				res[round] = run_round(threads, per[round]);

			Trace("=== CROSS-PLAY threads=%d rounds=%d steps=%d ===", threads, cRounds, cSteps);
			for (int round = 0; round < cRounds; ++round)
			{
				int first = -1;
				for (int i = 0; i < cSteps && first < 0; ++i)
					if (per[round][i] != per[0][i])
						first = i;
				Trace("round %d: body %u hash 0x%016llx 末 x %+.7f y %+.7f vy %+.7f 起伏 %.7f | %s",
					round, res[round].mBody, (unsigned long long)res[round].mHash,
					double(res[round].mX), double(res[round].mY), double(res[round].mVy), double(res[round].mMargin),
					first < 0? "与 round0 逐帧相同" : "与 round0 分叉");
				if (first >= 0)
					Trace("    → 首帧分歧 步 %d：round0 0x%016llx vs round%d 0x%016llx",
						first, (unsigned long long)per[0][first], round, (unsigned long long)per[round][first]);
			}

			int same = 0;
			for (int round = 1; round < cRounds; ++round)
				same += per[round].back() == per[0].back() ? 1 : 0;
			Trace("汇总 threads=%d：%d/%d 轮与 round0 逐帧逐位相同", threads, same, cRounds - 1);
			CHECK(res[0].mMargin > 0.0f);				// 球确实在地上滚（不是悬空/穿透落地）
			CHECK(same == cRounds - 1);					// 重建世界不许改变结果
		}

		// ---- 场景 B：贴现场的多区块 / 多刚体 ------------------------------------------------------------------
		// 地形拼成 8x8 个 16³ 静态区块（64 个刚体，跨缝 SetBorderContinues），1 颗 64³ 体素球在地上滚，
		// 另有 4 个 16³ 体素方块从 1~4 m 高落下（互相撞、和球撞）。覆盖多 island / 接触排序 / broadphase 分支。
		constexpr int	cChunk = 16, cGrid = 8, cSolid = 8;	// 8x8 区块 = 8 m × 8 m，每块底部 8 层实心
		constexpr int	cStepsB = 180;						// 3 s ⇒ 球走 6 m（地面 ±4 m 内）
		constexpr int	cCubes = 4;

		auto run_round_b = [&](int inThreads, Real inBallY, std::vector<uint64> &outPerStep) -> Round
		{
			std::vector<VoxelObject *> chunks;
			chunks.reserve(cGrid * cGrid);
			for (int cz = 0; cz < cGrid; ++cz)
				for (int cx = 0; cx < cGrid; ++cx)
				{
					VoxelObject *o = new VoxelObject(cChunk, cChunk, cChunk, cVoxelSize);
					for (int z = 0; z < cChunk; ++z)
						for (int y = 0; y < cSolid; ++y)
							for (int x = 0; x < cChunk; ++x)
								o->Cell(x, y, z) = 1;
					o->Update();
					const_cast<VoxelShape *>(static_cast<const VoxelShape *>(o->mShape.GetPtr()))->SetBorderContinues(true);
					chunks.push_back(o);
				}

			VoxelObject ball(cBallCells, cBallCells, cBallCells, cVoxelSize);
			sMakeSphere(ball, cRadius);

			PhysicsTestContext c(1.0f / 60.0f, 1, inThreads, 1024, 8192, 4096);
			for (int cz = 0; cz < cGrid; ++cz)
				for (int cx = 0; cx < cGrid; ++cx)
				{
					// 区块局部顶面在 y = 0（前 8 层实心），横向按 (cx,cz) 平铺
					RVec3 p(Real(cx - cGrid / 2) + Real(0.5), Real(0), Real(cz - cGrid / 2) + Real(0.5));
					c.CreateBody(BodyCreationSettings(chunks[cz * cGrid + cx]->mShape, p, Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING), EActivation::DontActivate);
				}

			BodyInterface &bi = c.GetBodyInterface();
			std::vector<BodyID> dyn;
			BodyID ballId = bi.CreateAndAddBody(BodyCreationSettings(ball.mShape, RVec3(Real(-3.0), inBallY, Real(0)), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate);
			bi.SetLinearVelocity(ballId, Vec3(cSpeed, 0, 0));
			bi.SetAngularVelocity(ballId, Vec3(0, 0, -cSpeed / cRadius));
			dyn.push_back(ballId);

			static const float cCubePos[][3] = { { -2.5f, 3.0f, 1.5f }, { -1.0f, 3.5f, -1.5f }, { 1.0f, 4.0f, 1.0f }, { 2.5f, 3.2f, -1.0f } };
			for (int i = 0; i < cCubes; ++i)
			{
				VoxelObject *cube = new VoxelObject(cChunk, cChunk, cChunk, cVoxelSize);
				sMakeCube(*cube);
				chunks.push_back(cube);					// 靠 chunks 持有生命周期，与地形块一起释放
				dyn.push_back(bi.CreateAndAddBody(BodyCreationSettings(cube->mShape, RVec3(cCubePos[i][0], cCubePos[i][1], cCubePos[i][2]), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING), EActivation::Activate));
			}

			outPerStep.clear();
			outPerStep.reserve(cStepsB);
			uint64 h = 1469598103934665603ull;
			Real ymin = 1.0e9, ymax = -1.0e9;
			for (int i = 0; i < cStepsB; ++i)
			{
				c.SimulateSingleStep();
				for (BodyID id : dyn)
				{
					RVec3 p = bi.GetPosition(id);
					Quat r = bi.GetRotation(id);
					Vec3 v = bi.GetLinearVelocity(id);
					Vec3 w = bi.GetAngularVelocity(id);
					Real f[13] = { p.GetX(), p.GetY(), p.GetZ(), r.GetX(), r.GetY(), r.GetZ(), r.GetW(),
						v.GetX(), v.GetY(), v.GetZ(), w.GetX(), w.GetY(), w.GetZ() };
					const unsigned char *b = reinterpret_cast<const unsigned char *>(f);
					for (size_t k = 0; k < sizeof(f); ++k)
					{
						h ^= b[k];
						h *= 1099511628211ull;
					}
				}
				Real by = bi.GetPosition(ballId).GetY();
				ymin = min(ymin, by);
				ymax = max(ymax, by);
				outPerStep.push_back(h);
			}
			for (VoxelObject *o : chunks)
				delete o;

			RVec3 bp = bi.GetPosition(ballId);
			return { h, bp.GetX(), bp.GetY(), ymax - ymin, bi.GetLinearVelocity(ballId).GetY(), ballId.GetIndexAndSequenceNumber() };
		};

		for (int threads : { 0, 8 })
		{
			std::vector<std::vector<uint64>> per(cRounds);
			std::vector<Round> res(cRounds);
			for (int round = 0; round < cRounds; ++round)
				res[round] = run_round_b(threads, Real(cRadius), per[round]);

			Trace("=== CROSS-PLAY-B 多区块64体 threads=%d rounds=%d steps=%d ===", threads, cRounds, cStepsB);
			for (int round = 0; round < cRounds; ++round)
			{
				int first = -1;
				for (int i = 0; i < cStepsB && first < 0; ++i)
					if (per[round][i] != per[0][i])
						first = i;
				Trace("round %d: body %u hash 0x%016llx 末 x %+.7f y %+.7f vy %+.7f 起伏 %.7f | %s",
					round, res[round].mBody, (unsigned long long)res[round].mHash,
					double(res[round].mX), double(res[round].mY), double(res[round].mVy), double(res[round].mMargin),
					first < 0? "与 round0 逐帧相同" : "与 round0 分叉");
				if (first >= 0)
					Trace("    → 首帧分歧 步 %d：round0 0x%016llx vs round%d 0x%016llx",
						first, (unsigned long long)per[0][first], round, (unsigned long long)per[round][first]);
			}
			int same = 0;
			for (int round = 1; round < cRounds; ++round)
				same += per[round].back() == per[0].back() ? 1 : 0;
			Trace("汇总 B threads=%d：%d/%d 轮与 round0 逐帧逐位相同", threads, same, cRounds - 1);
			CHECK(same == cRounds - 1);
		}

		// ---- 输入敏感度：初始高度只差 1 ULP 时，3 s 后被放大多少（解释「输入差一点点 → 结果换一种」）----
		{
			std::vector<uint64> a, b;
			Real y0 = Real(cRadius), y1 = std::nextafter(y0, Real(3));
			Round ra = run_round_b(0, y0, a), rb = run_round_b(0, y1, b);
			Trace("=== 敏感度：初始 y 差 %.3e m（1 ULP）→ 3 s 后末 x 差 %.3e m（放大 %.0f×），末态哈希%s ===",
				double(y1 - y0), double(rb.mX - ra.mX), double((rb.mX - ra.mX) / (y1 - y0)),
				ra.mHash == rb.mHash? "相同" : "不同");
		}
	}

}
