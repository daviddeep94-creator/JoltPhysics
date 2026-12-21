// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>

#include <Jolt/Physics/Collision/Shape/TireShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Collision/Shape/VoxelShape.h>

JPH_NAMESPACE_BEGIN

TireShape::TireShape(const ConvexShape *inInner, float inRadius, float inNormalOuterRadiusExtra) :
	ConvexShape(EShapeSubType::UserConvex1, inInner->GetMaterial()),
	mInner(inInner),
	mRadius(inRadius),
	mOuterRadius(inRadius + max(0.0f, inNormalOuterRadiusExtra))
{
	if (mOuterRadius == mRadius) mTread = inInner;
	else if (inInner->GetSubType() == EShapeSubType::Cylinder)
	{
		const auto *c = static_cast<const CylinderShape *>(inInner);
		mTread = new CylinderShape(c->GetHalfHeight(), mOuterRadius, c->GetConvexRadius());
	}
	else mTread = new SphereShape(mOuterRadius);
}

AABox TireShape::GetWorldSpaceBounds(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale) const
{
	return mTread->GetWorldSpaceBounds(inCenterOfMassTransform, inScale);
}

void TireShape::GetSupportingFace(const SubShapeID &inSubShapeID, Vec3Arg inDirection, Vec3Arg inScale, Mat44Arg inCenterOfMassTransform, SupportingFace &outVertices) const
{
	mInner->GetSupportingFace(inSubShapeID, inDirection, inScale, inCenterOfMassTransform, outVertices);
}

const PhysicsMaterial * TireShape::GetMaterial(const SubShapeID &inSubShapeID) const
{
	return mInner->GetMaterial(inSubShapeID);
}

void TireShape::GetSubmergedVolume(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const Plane &inSurface, float &outTotalVolume, float &outSubmergedVolume, Vec3 &outCenterOfBuoyancy JPH_IF_DEBUG_RENDERER(, RVec3Arg inBaseOffset)) const
{
	mInner->GetSubmergedVolume(inCenterOfMassTransform, inScale, inSurface, outTotalVolume, outSubmergedVolume, outCenterOfBuoyancy JPH_IF_DEBUG_RENDERER(, inBaseOffset));
}

void TireShape::CollideSoftBodyVertices(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const CollideSoftBodyVertexIterator &inVertices, uint inNumVertices, int inCollidingShapeIndex) const
{
	mInner->CollideSoftBodyVertices(inCenterOfMassTransform, inScale, inVertices, inNumVertices, inCollidingShapeIndex);
}

#ifdef JPH_DEBUG_RENDERER
void TireShape::Draw(DebugRenderer *inRenderer, RMat44Arg inCenterOfMassTransform, Vec3Arg inScale, ColorArg inColor, bool inUseMaterialColors, bool inDrawWireframe) const
{
	mInner->Draw(inRenderer, inCenterOfMassTransform, inScale, inColor, inUseMaterialColors, inDrawWireframe);
}
#endif // JPH_DEBUG_RENDERER

void TireShape::sRegister()
{
	// 覆盖「轮胎(UserConvex1) × 体素(Voxel)」这对为专用法线合并；
	// 反向对（体素在 shape1、轮胎在 shape2）用 sReversedCollideShape 反转后仍走本函数。
	// 其余（轮胎 × 凸体/mesh/HF）已由 ConvexShape::sRegister 覆盖成通用凸碰撞。
	CollisionDispatch::sRegisterCollideShape(EShapeSubType::UserConvex1, EShapeSubType::User1, VoxelShape::sCollideTireVsVoxel);
	CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, EShapeSubType::UserConvex1, CollisionDispatch::sReversedCollideShape);
}

JPH_NAMESPACE_END
