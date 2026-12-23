// Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
// SPDX-FileCopyrightText: 2021 Jorrit Rouwe
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>

#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <Jolt/Physics/Vehicle/PhysicalWheel.h>
#include <Jolt/Physics/Collision/Shape/TireShape.h>

JPH_NAMESPACE_BEGIN

bool VehicleCollisionTesterRay::Collide(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&outBody, SubShapeID &outSubShapeID, RVec3 &outContactPosition, Vec3 &outContactNormal, float &outSuspensionLength) const
{
	const DefaultBroadPhaseLayerFilter default_broadphase_layer_filter = inPhysicsSystem.GetDefaultBroadPhaseLayerFilter(mObjectLayer);
	const BroadPhaseLayerFilter &broadphase_layer_filter = mBroadPhaseLayerFilter != nullptr? *mBroadPhaseLayerFilter : default_broadphase_layer_filter;

	const DefaultObjectLayerFilter default_object_layer_filter = inPhysicsSystem.GetDefaultLayerFilter(mObjectLayer);
	const ObjectLayerFilter &object_layer_filter = mObjectLayerFilter != nullptr? *mObjectLayerFilter : default_object_layer_filter;

	const IgnoreSingleBodyFilter default_body_filter(inVehicleBodyID);
	const BodyFilter &body_filter = mBodyFilter != nullptr? *mBodyFilter : default_body_filter;

	const WheelSettings *wheel_settings = inVehicleConstraint.GetWheel(inWheelIndex)->GetSettings();
	float wheel_radius = wheel_settings->mRadius;
	float ray_length = wheel_settings->mSuspensionMaxLength + wheel_radius;
	RRayCast ray { inOrigin, ray_length * inDirection };

	class MyCollector : public CastRayCollector
	{
	public:
							MyCollector(PhysicsSystem &inPhysicsSystem, const RRayCast &inRay, Vec3Arg inUpDirection, float inCosMaxSlopeAngle) :
			mPhysicsSystem(inPhysicsSystem),
			mRay(inRay),
			mUpDirection(inUpDirection),
			mCosMaxSlopeAngle(inCosMaxSlopeAngle)
		{
		}

		virtual void		AddHit(const RayCastResult &inResult) override
		{
			// Test if this collision is closer than the previous one
			if (inResult.mFraction < GetEarlyOutFraction())
			{
				// Lock the body
				BodyLockRead lock(mPhysicsSystem.GetBodyLockInterfaceNoLock(), inResult.mBodyID);
				JPH_ASSERT(lock.Succeeded()); // When this runs all bodies are locked so this should not fail
				const Body *body = &lock.GetBody();

				if (body->IsSensor())
					return;

				// Test that we're not hitting a vertical wall
				RVec3 contact_pos = mRay.GetPointOnRay(inResult.mFraction);
				Vec3 normal = body->GetWorldSpaceSurfaceNormal(inResult.mSubShapeID2, contact_pos);
				if (normal.Dot(mUpDirection) > mCosMaxSlopeAngle)
				{
					// Update early out fraction to this hit
					UpdateEarlyOutFraction(inResult.mFraction);

					// Get the contact properties
					mBody = body;
					mSubShapeID2 = inResult.mSubShapeID2;
					mContactPosition = contact_pos;
					mContactNormal = normal;
				}
			}
		}

		// Configuration
		PhysicsSystem &		mPhysicsSystem;
		RRayCast			mRay;
		Vec3				mUpDirection;
		float				mCosMaxSlopeAngle;

		// Resulting closest collision
		const Body *		mBody = nullptr;
		SubShapeID			mSubShapeID2;
		RVec3				mContactPosition;
		Vec3				mContactNormal;
	};

	RayCastSettings settings;

	MyCollector collector(inPhysicsSystem, ray, mUp, mCosMaxSlopeAngle);
	inPhysicsSystem.GetNarrowPhaseQueryNoLock().CastRay(ray, settings, collector, broadphase_layer_filter, object_layer_filter, body_filter);
	if (collector.mBody == nullptr)
		return false;

	outBody = const_cast<Body *>(collector.mBody);
	outSubShapeID = collector.mSubShapeID2;
	outContactPosition = collector.mContactPosition;
	outContactNormal = collector.mContactNormal;
	outSuspensionLength = max(0.0f, ray_length * collector.GetEarlyOutFraction() - wheel_radius);

	return true;
}

void VehicleCollisionTesterRay::PredictContactProperties(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&ioBody, SubShapeID &ioSubShapeID, RVec3 &ioContactPosition, Vec3 &ioContactNormal, float &ioSuspensionLength) const
{
	// Recalculate the contact points assuming the contact point is on an infinite plane
	const WheelSettings *wheel_settings = inVehicleConstraint.GetWheel(inWheelIndex)->GetSettings();
	float d_dot_n = inDirection.Dot(ioContactNormal);
	if (d_dot_n < -1.0e-6f)
	{
		// Reproject the contact position using the suspension ray and the plane formed by the contact position and normal
		ioContactPosition = inOrigin + Vec3(ioContactPosition - inOrigin).Dot(ioContactNormal) / d_dot_n * inDirection;

		// The suspension length is simply the distance between the contact position and the suspension origin excluding the wheel radius
		ioSuspensionLength = Clamp(Vec3(ioContactPosition - inOrigin).Dot(inDirection) - wheel_settings->mRadius, 0.0f, wheel_settings->mSuspensionMaxLength);
	}
	else
	{
		// If the normal is pointing away we assume there's no collision anymore
		ioSuspensionLength = wheel_settings->mSuspensionMaxLength;
	}
}

namespace
{
// Sphere/Cylinder 轮胎共用的最近接触收集器：直接用形状在悬挂起点查询，
// 取与轮胎最近的合法地面点。体素侧走同一套 collide 最近点链，不再逐格 cast。
class WheelShapeContactCollector final : public CollideShapeCollector
{
public:
						WheelShapeContactCollector(PhysicsSystem &inPhysicsSystem, RVec3Arg inBaseOffset, Vec3Arg inDirection, Vec3Arg inUpDirection, float inCosMaxSlopeAngle, float inRadius, float inWheelRadius, float inHalfWidth, Vec3Arg inAxleDirection, bool inIsCylinder, float inNormalOuterRadius, bool inNoSlopeFilter = false) :
		mPhysicsSystem(inPhysicsSystem),
		mBaseOffset(inBaseOffset),
		mDirection(inDirection),
		mUpDirection(inUpDirection),
		mCosMaxSlopeAngle(inCosMaxSlopeAngle),
		mRadius(inRadius),
		mWheelRadius(inWheelRadius),
		mHalfWidth(inHalfWidth),
		mAxleDirection(inAxleDirection),
		mIsCylinder(inIsCylinder),
		mNormalOuterRadius(inNormalOuterRadius),
		mNoSlopeFilter(inNoSlopeFilter),
		mInnerRadiusSqTol(Square(inRadius) + 1.0e-4f),
		mWheelRadiusSq(Square(inWheelRadius)),
		mOuterRadiusSq(Square(inNormalOuterRadius)),
		mOuterRadiusSqTol(Square(inNormalOuterRadius) + 1.0e-4f)
	{
	}

	bool mPhysicalTire = false;
	TireShape::Patch *mPatch = nullptr;
	virtual void		AddHit(const CollideShapeResult &inResult) override
	{
		BodyLockRead lock(mPhysicsSystem.GetBodyLockInterfaceNoLock(), inResult.mBodyID2);
		JPH_ASSERT(lock.Succeeded());
		const Body *body = &lock.GetBody();
		if (body->IsSensor())
			return;

		RVec3 contact_position = mBaseOffset + inResult.mContactPointOn2;
		if (mNoSlopeFilter && mPhysicalTire)
		{
			// The physical wheel is queried at its actual center. Do not reconstruct a
			// second gap from a projection along the suspension axis.
			const float gap = -inResult.mPenetrationDepth;
			const Vec3 normal = -inResult.mPenetrationAxis.Normalized();
			const float weight = max(0.0f, mNormalOuterRadius - mRadius - max(0.0f, gap));
			if (mPatch && weight > 0.0f && body->IsStatic())
			{
				const Quat inv = body->GetRotation().Conjugated();
				const Vec3 pos = inv * inResult.mContactPointOn2;
				const int axis = pos.Abs().GetHighestComponentIndex();
				const int face = 2 * axis + int(pos[axis] < 0.0f);
				const int side = int((inv * mAxleDirection).Cross(pos)[axis] < 0.0f);
				float &dist = mPatch->mPlane[face][side];
				dist = min(dist, abs(pos[axis]));
			}
			mNormalAccum += normal * weight;
			mNormalWeight += weight;
			if (mBody == nullptr || gap < mSuspensionLength)
			{
				mBody = body;
				mSubShapeID2 = inResult.mSubShapeID2;
				mContactPosition = contact_position;
				mContactNormal = normal;
				mSuspensionLength = gap;
			}
			return;
		}
		Vec3 rel = Vec3(contact_position - mBaseOffset);
		float along = rel.Dot(mDirection);

		// 接触点相对悬挂轴的横向偏移 = 轮子落到该点时的胎面投影点。
		Vec3 footprint_rel = rel - along * mDirection;

		// 圆柱胎面沿轮轴方向平直：axle 偏移属于轮宽，不属于圆周。Sphere 无轮轴。
		float axle_offset = mIsCylinder ? footprint_rel.Dot(mAxleDirection) : 0.0f;
		Vec3 radial = footprint_rel - axle_offset * mAxleDirection;
		float radial_len_sq = radial.LengthSq();

		// 圆柱只接受落在轮宽内的格子（不用整张含滚动角的轮变换）。
		if (mIsCylinder && (axle_offset > mHalfWidth + 1.0e-2f || axle_offset < -mHalfWidth - 1.0e-2f))
			return;

		// 体素 → 轮胎的径向法线：引擎在最近点查询里算好的 -mPenetrationAxis，
		// 等价于"接触点/体素中心指向轮心"，比自己按胎面圆反推更准，且零额外成本。
		Vec3 radial_normal = Vec3::sZero();
		bool radial_ok = false;
		if (mNormalOuterRadius > 0.0f && radial_len_sq <= mOuterRadiusSqTol)
		{
			Vec3 axis = -inResult.mPenetrationAxis;
			float axis_len = axis.Length();
			if (axis_len > 1.0e-6f)
			{
				radial_normal = axis / axis_len;
				// 物理轮胎与任意方向物体碰撞（撞墙、翻车顶面、侧面路沿），不做斜坡拒绝：
				// 法线恒为体素→轮胎中心的完整三维向量（不去任何分量）。
				radial_ok = mNoSlopeFilter || radial_normal.Dot(mUpDirection) > mCosMaxSlopeAngle;
			}
		}

		// 外圈（径向 <= mNormalOuterRadius）的每个合法体素都贡献法线，按横向距离加权：
		// 台阶棱角单点的倾倒法线被邻域平地体素的竖直法线稀释；近处权重大。
		// 累计用加权和，遍历结束在 Collide() 里一次归一化，零排序零分配。
		if (radial_ok)
		{
			float w = mOuterRadiusSq - radial_len_sq;
			mNormalAccum += radial_normal * w;
			mNormalWeight += w;
		}

		// 接触点/悬挂长度仍只由内圈（径向 <= mRadius = 轮胎半径）决定。
		if (radial_len_sq > mInnerRadiusSqTol)
			return;

		float axial = sqrt(max(0.0f, mWheelRadiusSq - radial_len_sq));
		float suspension_length = along - axial;

		Vec3 normal;
		if (mIsCylinder)
		{
			if (!radial_ok)
				return;
			normal = radial_normal;
		}
		else
		{
			if (mNoSlopeFilter && radial_ok)
				normal = radial_normal;
			else
			{
				normal = (suspension_length * mDirection - (rel - axle_offset * mAxleDirection)) / mWheelRadius;
				if (!mNoSlopeFilter && normal.Dot(mUpDirection) <= mCosMaxSlopeAngle)
					return;
			}
		}

		// 选悬挂最短的支撑点：把轮子顶得最高的那个，不是穿透最深的棱角。
		if (mBody != nullptr && suspension_length >= mSuspensionLength)
			return;

		mBody = body;
		mSubShapeID2 = inResult.mSubShapeID2;
		mContactPosition = contact_position;
		mContactNormal = normal;
		mSuspensionLength = suspension_length;
	}

	PhysicsSystem &		mPhysicsSystem;
	RVec3				mBaseOffset;
	Vec3				mDirection;
	Vec3				mUpDirection;
	float				mCosMaxSlopeAngle;
	float				mRadius;
	float				mWheelRadius;
	float				mHalfWidth;
	Vec3				mAxleDirection;
	bool				mIsCylinder;
	float				mNormalOuterRadius;
	bool				mNoSlopeFilter;
	// 半径平方预计算（构造时算一次，AddHit 每个体素直接读，避免逐格重复 Square）。
	float				mInnerRadiusSqTol;
	float				mWheelRadiusSq;
	float				mOuterRadiusSq;
	float				mOuterRadiusSqTol;

	Vec3				mNormalAccum = Vec3::sZero();
	float				mNormalWeight = 0.0f;

	const Body *		mBody = nullptr;
	SubShapeID			mSubShapeID2;
	RVec3				mContactPosition;
	Vec3				mContactNormal;
	float				mSuspensionLength = 0.0f;

	// 外圈法线有样本时取加权均值，否则退回单点法线（Sphere / 外圈半径=0 的对照路径）。
	Vec3				GetContactNormal() const
	{
		return mNormalWeight > 0.0f ? mNormalAccum / mNormalWeight : mContactNormal;
	}
};
}

bool VehicleCollisionTesterCastSphere::Collide(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&outBody, SubShapeID &outSubShapeID, RVec3 &outContactPosition, Vec3 &outContactNormal, float &outSuspensionLength) const
{
	const DefaultBroadPhaseLayerFilter default_broadphase_layer_filter = inPhysicsSystem.GetDefaultBroadPhaseLayerFilter(mObjectLayer);
	const BroadPhaseLayerFilter &broadphase_layer_filter = mBroadPhaseLayerFilter != nullptr? *mBroadPhaseLayerFilter : default_broadphase_layer_filter;

	const DefaultObjectLayerFilter default_object_layer_filter = inPhysicsSystem.GetDefaultLayerFilter(mObjectLayer);
	const ObjectLayerFilter &object_layer_filter = mObjectLayerFilter != nullptr? *mObjectLayerFilter : default_object_layer_filter;

	const IgnoreSingleBodyFilter default_body_filter(inVehicleBodyID);
	const BodyFilter &body_filter = mBodyFilter != nullptr? *mBodyFilter : default_body_filter;

	const WheelSettings *wheel_settings = inVehicleConstraint.GetWheel(inWheelIndex)->GetSettings();
	float wheel_radius = wheel_settings->mRadius;
	float max_separation = wheel_settings->mSuspensionMaxLength + wheel_radius - mRadius;

	SphereShape sphere(mRadius);
	sphere.SetEmbedded();

	CollideShapeSettings settings;
	settings.mMaxSeparationDistance = max_separation;
	settings.mQueryOnly = true;

	WheelShapeContactCollector collector(inPhysicsSystem, inOrigin, inDirection, mUp, mCosMaxSlopeAngle, mRadius, wheel_radius, 0.0f, Vec3::sZero(), false, 0.0f);
	inPhysicsSystem.GetNarrowPhaseQueryNoLock().CollideShape(&sphere, Vec3::sOne(), RMat44::sTranslation(inOrigin), settings, inOrigin, collector, broadphase_layer_filter, object_layer_filter, body_filter);
	if (collector.mBody == nullptr)
		return false;

	outBody = const_cast<Body *>(collector.mBody);
	outSubShapeID = collector.mSubShapeID2;
	outContactPosition = collector.mContactPosition;
	outContactNormal = collector.GetContactNormal();
	outSuspensionLength = Clamp(collector.mSuspensionLength, 0.0f, wheel_settings->mSuspensionMaxLength);

	return true;
}

void VehicleCollisionTesterCastSphere::PredictContactProperties(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&ioBody, SubShapeID &ioSubShapeID, RVec3 &ioContactPosition, Vec3 &ioContactNormal, float &ioSuspensionLength) const
{
	// Recalculate the contact points assuming the contact point is on an infinite plane
	const WheelSettings *wheel_settings = inVehicleConstraint.GetWheel(inWheelIndex)->GetSettings();
	float d_dot_n = inDirection.Dot(ioContactNormal);
	if (d_dot_n < -1.0e-6f)
	{
		// Reproject the contact position using the suspension cast sphere and the plane formed by the contact position and normal
		// This solves x = inOrigin + fraction * inDirection and (x - ioContactPosition) . ioContactNormal = mRadius for fraction
		float oc_dot_n = Vec3(ioContactPosition - inOrigin).Dot(ioContactNormal);
		float fraction = (mRadius + oc_dot_n) / d_dot_n;
		ioContactPosition = inOrigin + fraction * inDirection - mRadius * ioContactNormal;

		// Calculate the new suspension length in the same way as the cast sphere normally does
		ioSuspensionLength = Clamp(fraction + mRadius - wheel_settings->mRadius, 0.0f, wheel_settings->mSuspensionMaxLength);
	}
	else
	{
		// If the normal is pointing away we assume there's no collision anymore
		ioSuspensionLength = wheel_settings->mSuspensionMaxLength;
	}
}

bool VehicleCollisionTesterCastCylinder::Collide(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&outBody, SubShapeID &outSubShapeID, RVec3 &outContactPosition, Vec3 &outContactNormal, float &outSuspensionLength) const
{
	const DefaultBroadPhaseLayerFilter default_broadphase_layer_filter = inPhysicsSystem.GetDefaultBroadPhaseLayerFilter(mObjectLayer);
	const BroadPhaseLayerFilter &broadphase_layer_filter = mBroadPhaseLayerFilter != nullptr? *mBroadPhaseLayerFilter : default_broadphase_layer_filter;

	const DefaultObjectLayerFilter default_object_layer_filter = inPhysicsSystem.GetDefaultLayerFilter(mObjectLayer);
	const ObjectLayerFilter &object_layer_filter = mObjectLayerFilter != nullptr? *mObjectLayerFilter : default_object_layer_filter;

	const Wheel *wheel = inVehicleConstraint.GetWheel(inWheelIndex);
    const WheelSettings *wheel_settings = wheel->GetSettings();
    class WheelFilter final : public BodyFilter
    {
    public:
        WheelFilter(const VehicleConstraint &v, const BodyFilter *f) : vehicle(v), filter(f) { }
        bool ShouldCollide(const BodyID &id) const override
        {
            return !filter || filter->ShouldCollide(id);
        }
        bool ShouldCollideLocked(const Body &body) const override
        {
            return vehicle.GetVehicleBody()->GetCollisionGroup().CanCollide(body.GetCollisionGroup())
                && (!filter || filter->ShouldCollideLocked(body));
        }
        const VehicleConstraint &vehicle;
        const BodyFilter *filter;
    } physical_filter(inVehicleConstraint, mBodyFilter);
    const IgnoreSingleBodyFilter default_body_filter(inVehicleBodyID);
    const BodyFilter &body_filter = wheel->mPhysical? static_cast<const BodyFilter &>(physical_filter) : (mBodyFilter? *mBodyFilter : default_body_filter);

    // Get the wheel transform given that the cylinder rotates around the Y axis
	RMat44 shape_transform = inVehicleConstraint.GetWheelWorldTransform(inWheelIndex, Vec3::sAxisY(), Vec3::sAxisX());
	shape_transform.SetTranslation(inOrigin);

	// Construct a cylinder with the dimensions of the wheel
	float wheel_half_width = 0.5f * wheel_settings->mWidth;
	CylinderShape cylinder(wheel_half_width, wheel_settings->mRadius, min(wheel_half_width, wheel_settings->mRadius) * mConvexRadiusFraction);
	cylinder.SetEmbedded();

	CollideShapeSettings settings;
	settings.mMaxSeparationDistance = wheel->mPhysical? 0.02f : wheel_settings->mSuspensionMaxLength;
	settings.mQueryOnly = true;

	Vec3 axle_direction = shape_transform.Multiply3x3(Vec3::sAxisY());
	float normal_outer_radius = inWheelIndex < mNormalOuterRadii.size()? mNormalOuterRadii[inWheelIndex] : 0.0f;
	if (wheel->mPhysical) normal_outer_radius = max(normal_outer_radius, wheel_settings->mRadius);
    WheelShapeContactCollector collector(inPhysicsSystem, inOrigin, inDirection, mUp, mCosMaxSlopeAngle, wheel_settings->mRadius, wheel_settings->mRadius, wheel_half_width, axle_direction, true, normal_outer_radius);
	inPhysicsSystem.GetNarrowPhaseQueryNoLock().CollideShape(&cylinder, Vec3::sOne(), shape_transform, settings, inOrigin, collector, broadphase_layer_filter, object_layer_filter, body_filter);
	if (collector.mBody == nullptr)
		return false;

	outBody = const_cast<Body *>(collector.mBody);
	outSubShapeID = collector.mSubShapeID2;
	outContactPosition = collector.mContactPosition;
	outContactNormal = collector.GetContactNormal();
	outSuspensionLength = Clamp(collector.mSuspensionLength, 0.0f, wheel_settings->mSuspensionMaxLength);

	return true;
}

void VehicleCollisionTesterCastCylinder::PredictContactProperties(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&ioBody, SubShapeID &ioSubShapeID, RVec3 &ioContactPosition, Vec3 &ioContactNormal, float &ioSuspensionLength) const
{
	// Recalculate the contact points assuming the contact point is on an infinite plane
	const WheelSettings *wheel_settings = inVehicleConstraint.GetWheel(inWheelIndex)->GetSettings();
	float d_dot_n = inDirection.Dot(ioContactNormal);
	if (d_dot_n < -1.0e-6f)
	{
		// Wheel size
		float half_width = 0.5f * wheel_settings->mWidth;
		float radius = wheel_settings->mRadius;

		// Get the inverse local space contact normal for a cylinder pointing along Y
		RMat44 wheel_transform = inVehicleConstraint.GetWheelWorldTransform(inWheelIndex, Vec3::sAxisY(), Vec3::sAxisX());
		Vec3 inverse_local_normal = -wheel_transform.Multiply3x3Transposed(ioContactNormal);

		// Get the support point of this normal in local space of the cylinder
		// See CylinderShape::Cylinder::GetSupport
		float x = inverse_local_normal.GetX(), y = inverse_local_normal.GetY(), z = inverse_local_normal.GetZ();
		float o = sqrt(Square(x) + Square(z));
		Vec3 support_point;
		if (o > 0.0f)
			support_point = Vec3((radius * x) / o, Sign(y) * half_width, (radius * z) / o);
		else
			support_point = Vec3(0, Sign(y) * half_width, 0);

		// Rotate back to world space
		support_point = wheel_transform.Multiply3x3(support_point);

		// Now we can use inOrigin + support_point as the start of a ray of our suspension to the contact plane
		// as know that it is the first point on the wheel that will hit the plane
		RVec3 origin = inOrigin + support_point;

		// Calculate contact position and suspension length, the is the same as VehicleCollisionTesterRay
		// but we don't need to take the radius into account anymore
		Vec3 oc(ioContactPosition - origin);
		ioContactPosition = origin + oc.Dot(ioContactNormal) / d_dot_n * inDirection;
		ioSuspensionLength = Clamp(oc.Dot(inDirection), 0.0f, wheel_settings->mSuspensionMaxLength);
	}
	else
	{
		// If the normal is pointing away we assume there's no collision anymore
		ioSuspensionLength = wheel_settings->mSuspensionMaxLength;
	}
}

bool VehicleCollisionTesterCastPhysicalWheel::Collide(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&outBody, SubShapeID &outSubShapeID, RVec3 &outContactPosition, Vec3 &outContactNormal, float &outSuspensionLength) const
{
	const DefaultBroadPhaseLayerFilter default_broadphase_layer_filter = inPhysicsSystem.GetDefaultBroadPhaseLayerFilter(mObjectLayer);
	const BroadPhaseLayerFilter &broadphase_layer_filter = mBroadPhaseLayerFilter != nullptr? *mBroadPhaseLayerFilter : default_broadphase_layer_filter;

	const DefaultObjectLayerFilter default_object_layer_filter = inPhysicsSystem.GetDefaultLayerFilter(mObjectLayer);
	const ObjectLayerFilter &object_layer_filter = mObjectLayerFilter != nullptr? *mObjectLayerFilter : default_object_layer_filter;

	// 物理轮与任意方向物体碰撞：用车辆碰撞组过滤同车 body（底盘 + 其它轮），其余全部参与。
	const Wheel *wheel = inVehicleConstraint.GetWheel(inWheelIndex);
	class PhysicalWheelFilter final : public BodyFilter
	{
	public:
		PhysicalWheelFilter(const VehicleConstraint &v, const BodyFilter *f) : vehicle(v), filter(f) { }
		bool ShouldCollide(const BodyID &id) const override { return !filter || filter->ShouldCollide(id); }
		bool ShouldCollideLocked(const Body &body) const override
		{
			return vehicle.GetVehicleBody()->GetCollisionGroup().CanCollide(body.GetCollisionGroup())
				&& (!filter || filter->ShouldCollideLocked(body));
		}
		const VehicleConstraint &vehicle;
		const BodyFilter *filter;
	} physical_filter(inVehicleConstraint, mBodyFilter);
	const IgnoreSingleBodyFilter default_body_filter(inVehicleBodyID);
	const BodyFilter &body_filter = wheel->mPhysical? static_cast<const BodyFilter &>(physical_filter) : (mBodyFilter? *mBodyFilter : default_body_filter);

	const WheelSettings *wheel_settings = wheel->GetSettings();
	bool is_cylinder = inWheelIndex < mWheelShapes.size() && mWheelShapes[inWheelIndex] == 0;
	float inner_radius = inWheelIndex < mInnerRadii.size() && mInnerRadii[inWheelIndex] > 0.0f? mInnerRadii[inWheelIndex] : wheel_settings->mRadius;
	float outer_radius = inWheelIndex < mOuterRadii.size()? mOuterRadii[inWheelIndex] : 0.0f;
	float half_width = 0.5f * wheel_settings->mWidth;
	float convex_radius = min(half_width, inner_radius) * mConvexRadiusFraction;

	// Use the actual TireShape so voxel queries share the rigid body's center-line contacts.
	RMat44 shape_transform;
	const Shape *query_shape = nullptr;
	CylinderShape cylinder(half_width, inner_radius, convex_radius);
	cylinder.SetEmbedded();
	SphereShape sphere(inner_radius);
	sphere.SetEmbedded();
	if (wheel->mPhysical)
	{
		query_shape = wheel->mPhysical->mBody->GetShape();
		shape_transform = wheel->mPhysical->mBody->GetCenterOfMassTransform();
	}
	else if (is_cylinder)
	{
		shape_transform = inVehicleConstraint.GetWheelWorldTransform(inWheelIndex, Vec3::sAxisY(), Vec3::sAxisX());
		shape_transform.SetTranslation(inOrigin);
		query_shape = &cylinder;
	}
	else
	{
		shape_transform = RMat44::sTranslation(inOrigin);
		query_shape = &sphere;
	}

	// 轮轴方向（圆柱法线去宽分量用；球体忽略）。
	Vec3 axle_direction = shape_transform.Multiply3x3(Vec3::sAxisY());

	CollideShapeSettings settings;
	settings.mMaxSeparationDistance = wheel->mPhysical? 0.02f : wheel_settings->mSuspensionMaxLength;
	settings.mQueryOnly = true;

	// mNoSlopeFilter=true：轮胎与任意方向物体碰撞，法线 = 体素→轮胎中心完整三维（不去分量）。
	WheelShapeContactCollector collector(inPhysicsSystem, inOrigin, inDirection, Vec3::sAxisY(), 0.0f, inner_radius, inner_radius, half_width, axle_direction, is_cylinder, outer_radius, true);
	collector.mPhysicalTire = wheel->mPhysical != nullptr;
	if (collector.mPhysicalTire && outer_radius > inner_radius)
	{
		collector.mPatch = &static_cast<const TireShape *>(query_shape)->mPatch;
		collector.mPatch->mPlanesValid = true;
		for (auto &plane : collector.mPatch->mPlane) plane[0] = plane[1] = FLT_MAX;
	}
	inPhysicsSystem.GetNarrowPhaseQueryNoLock().CollideShape(query_shape, Vec3::sOne(), shape_transform, settings, inOrigin, collector, broadphase_layer_filter, object_layer_filter, body_filter);
	if (collector.mBody == nullptr)
		return false;

	if (collector.mPatch)
		wheel->mPhysical->mTreadGap = Clamp(collector.mSuspensionLength, 0.0f, outer_radius - inner_radius);
	outBody = const_cast<Body *>(collector.mBody);
	outSubShapeID = collector.mSubShapeID2;
	outContactPosition = collector.mContactPosition;
	outContactNormal = collector.GetContactNormal();
	outSuspensionLength = Clamp(collector.mSuspensionLength, 0.0f, wheel_settings->mSuspensionMaxLength);

	return true;
}

void VehicleCollisionTesterCastPhysicalWheel::PredictContactProperties(PhysicsSystem &inPhysicsSystem, const VehicleConstraint &inVehicleConstraint, uint inWheelIndex, RVec3Arg inOrigin, Vec3Arg inDirection, const BodyID &inVehicleBodyID, Body *&ioBody, SubShapeID &ioSubShapeID, RVec3 &ioContactPosition, Vec3 &ioContactNormal, float &ioSuspensionLength) const
{
	// 物理轮走最短悬挂，预测只按无穷平面对齐接触点（与 CastCylinder 同口径）。
	const WheelSettings *wheel_settings = inVehicleConstraint.GetWheel(inWheelIndex)->GetSettings();
	float d_dot_n = inDirection.Dot(ioContactNormal);
	if (d_dot_n < -1.0e-6f)
	{
		float oc_dot_n = Vec3(ioContactPosition - inOrigin).Dot(ioContactNormal);
		float fraction = oc_dot_n / d_dot_n;
		ioContactPosition = inOrigin + fraction * inDirection;
		ioSuspensionLength = Clamp(fraction, 0.0f, wheel_settings->mSuspensionMaxLength);
	}
	else
		ioSuspensionLength = wheel_settings->mSuspensionMaxLength;
}

JPH_NAMESPACE_END
