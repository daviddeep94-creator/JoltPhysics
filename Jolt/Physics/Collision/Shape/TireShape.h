// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/LinearCurve.h>
#include <Jolt/Physics/Collision/Shape/ConvexShape.h>

JPH_NAMESPACE_BEGIN

/// 实体轮胎形状：包装一个内部凸形状（圆柱或球体），几何/支撑/质量全部委托给它，
/// 但作为一个**独立的叶子凸形状**参与碰撞，拥有专属子类型 EShapeSubType::UserConvex1，
/// 用于区分「轮胎」与普通圆柱/球体。
///
/// 碰撞分派：
///   - 轮胎 × 体素（Voxel）   -> VoxelShape::sCollideTireVsVoxel（专用内外圈法线合并）
///   - 轮胎 × 凸体 / mesh / HF -> 通用 convex 通道（ConvexShape::sRegister 已覆盖 UserConvex1）
///
/// 内外圈双半径：
///   - 内圈半径 = 内部形状半径（轮胎半径），定碰撞点。
///   - 外圈半径 = 内圈 + mNormalOuterRadiusExtra，定「多个体素法线加权合并」的范围。
class JPH_EXPORT TireShape final : public ConvexShape
{
public:
	JPH_OVERRIDE_NEW_DELETE

	/// 构造：inInner 必须是圆柱或球体（轮胎的几何形状），inRadius 是轮胎半径（米），
	/// inNormalOuterRadiusExtra 是外圈余量（米）。外圈半径 = 轮胎半径 + 余量。
							TireShape(const ConvexShape *inInner, float inRadius, float inNormalOuterRadiusExtra);

	// WheelPW creates a unique shape for each wheel. No vehicle pointers survive detachment.
	struct Patch
	{
		float mLoad = 0.0f, mWeightSum = 0.0f, mPeak = 0.0f;
		LinearCurve mCompliance;
		// Nearest tread plane on either side of the wheel, per signed grid axis.
		float mPlane[6][2] = {};
		bool mPlanesValid = false;
	};
	mutable Patch mPatch;

	/// 内部形状（圆柱或球体）
	const ConvexShape *		GetInnerShape() const										{ return mInner; }

	/// 轮胎半径（圆柱/球体的真实半径，不是 GetInnerRadius 的内切球半径）
	float					GetTireRadius() const										{ return mRadius; }

	/// 外圈半径（轮胎半径 + 余量，米），外圈内体素参与法线合并
	float					GetOuterRadius() const										{ return mOuterRadius; }

	// See Shape::GetLocalBounds
	const ConvexShape *GetTreadShape() const { return mTread; }
	virtual AABox GetLocalBounds() const override { return mTread->GetLocalBounds(); }

	// See Shape::GetWorldSpaceBounds
	virtual AABox			GetWorldSpaceBounds(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale) const override;
	using Shape::GetWorldSpaceBounds;

	// See Shape::GetInnerRadius（= 内圈半径 = 轮胎半径）
	virtual float			GetInnerRadius() const override								{ return mInner->GetInnerRadius(); }

	// See Shape::GetMassProperties
	virtual MassProperties	GetMassProperties() const override							{ return mInner->GetMassProperties(); }

	// See Shape::GetSurfaceNormal
	virtual Vec3			GetSurfaceNormal(const SubShapeID &inSubShapeID, Vec3Arg inLocalSurfacePosition) const override	{ return mInner->GetSurfaceNormal(inSubShapeID, inLocalSurfacePosition); }

	// See Shape::GetSupportingFace
	virtual void			GetSupportingFace(const SubShapeID &inSubShapeID, Vec3Arg inDirection, Vec3Arg inScale, Mat44Arg inCenterOfMassTransform, SupportingFace &outVertices) const override;

	// See ConvexShape::GetSupportFunction
	virtual const Support *	GetSupportFunction(ESupportMode inMode, SupportBuffer &inBuffer, Vec3Arg inScale) const override	{ return mInner->GetSupportFunction(inMode, inBuffer, inScale); }

	// See Shape::GetMaterial
	virtual const PhysicsMaterial * GetMaterial(const SubShapeID &inSubShapeID) const override;

	// See Shape::GetSubmergedVolume
	virtual void			GetSubmergedVolume(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const Plane &inSurface, float &outTotalVolume, float &outSubmergedVolume, Vec3 &outCenterOfBuoyancy JPH_IF_DEBUG_RENDERER(, RVec3Arg inBaseOffset)) const override;

#ifdef JPH_DEBUG_RENDERER
	// See Shape::Draw
	virtual void			Draw(DebugRenderer *inRenderer, RMat44Arg inCenterOfMassTransform, Vec3Arg inScale, ColorArg inColor, bool inUseMaterialColors, bool inDrawWireframe) const override;
#endif // JPH_DEBUG_RENDERER

	// See Shape::GetStats
	virtual Stats			GetStats() const override									{ return Stats(sizeof(*this), 0); }

	// See Shape::GetVolume
	virtual float			GetVolume() const override									{ return mInner->GetVolume(); }

	// See Shape::IsValidScale
	virtual bool			IsValidScale(Vec3Arg inScale) const override					{ return mInner->IsValidScale(inScale); }

	// See Shape::MakeScaleValid
	virtual Vec3			MakeScaleValid(Vec3Arg inScale) const override				{ return mInner->MakeScaleValid(inScale); }

	// See Shape::GetCenterOfMass
	virtual Vec3			GetCenterOfMass() const override								{ return mInner->GetCenterOfMass(); }

	// See Shape::CollideSoftBodyVertices（纯虚，必须实现，委托内部形状）
	virtual void			CollideSoftBodyVertices(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const CollideSoftBodyVertexIterator &inVertices, uint inNumVertices, int inCollidingShapeIndex) const override;

	// 注册：覆盖「轮胎(UserConvex1) × 体素(Voxel)」为专用法线合并，其余走 ConvexShape 通用通道。
	static void				sRegister();

private:
	// 轮胎半径 / 外圈半径、内部形状
	RefConst<ConvexShape> mTread;
	RefConst<ConvexShape>	mInner;
	float					mRadius = 0.0f;
	float					mOuterRadius = 0.0f;
};

JPH_NAMESPACE_END
