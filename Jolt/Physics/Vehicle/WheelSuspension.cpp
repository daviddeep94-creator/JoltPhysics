// SPDX-License-Identifier: MIT
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Vehicle/WheelSuspension.h>
#include <Jolt/Physics/Collision/Shape/TireShape.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/StateRecorder.h>

JPH_NAMESPACE_BEGIN

namespace
{
class WheelSuspensionDefaultSettings final : public TwoBodyConstraintSettings
{
public:
	virtual TwoBodyConstraint *	Create(Body &, Body &) const override		{ return nullptr; }
};
}

WheelSuspension::WheelSuspension(Body &inAnchor, Body &inWheel, Body &inVehicleBody, WheelPW &inPW,
	Vec3Arg inAnchorLocal, Vec3Arg inDirectionLocal, float inRestLength, float inMinLength, float inMaxLength,
	const VehicleCollisionTesterCastPhysicalWheel &inTester, uint inWheelIndex) :
	TwoBodyConstraint(inAnchor, inWheel, []() -> const TwoBodyConstraintSettings & { static const WheelSuspensionDefaultSettings s; return s; }()),
	mPW(inPW),
	mTester(&inTester),
	mAnchorLocal(inAnchorLocal),
	mDirectionLocal(inDirectionLocal),
	mRestLength(inRestLength),
	mMinLength(inMinLength),
	mMaxLength(inMaxLength),
	mVehicleBody(&inVehicleBody),
	mDriven(&inAnchor == mVehicleBody),
	mWheelIndex(inWheelIndex)
{
	JPH_ASSERT(inPW.mBody == &inWheel);
	JPH_ASSERT(!mPW.mSuspension);
	SetBreakImpulse(static_cast<const WheelSettingsPW &>(*mPW.GetSettings()).mBreakImpulse);
	mPW.mSuspension = this;
	if (!mDriven)
		Rebind(inAnchor, inAnchorLocal);
	mPW.mSuspensionLength = mRestLength;
	mAxis[2] = inAnchor.GetRotation() * mDirectionLocal;
}

bool WheelSuspension::IsActive() const
{
	return !mDetached && TwoBodyConstraint::IsActive();
}

void WheelSuspension::BuildIslands(uint32 inConstraintIndex, IslandBuilder &ioBuilder, BodyManager &inBodyManager)
{
	if (mDetached) return;
	TwoBodyConstraint::BuildIslands(inConstraintIndex, ioBuilder, inBodyManager);
}

uint WheelSuspension::BuildIslandSplits(LargeIslandSplitter &ioSplitter) const
{
	return mDetached ? ioSplitter.AssignToNonParallelSplit(mBody1) : TwoBodyConstraint::BuildIslandSplits(ioSplitter);
}

void WheelSuspension::Detach()
{
	if (mDetached) return;
	mDetached = true;
	mDriven = false;
	for (auto &part : mExtra) part.Deactivate();
	mPW.Detach();
}

void WheelSuspension::Rebind(Body &inAnchor, Vec3Arg inAnchorLocal)
{
	if (mDetached) return;
	mBody1 = &inAnchor;
	mAnchorLocal = inAnchorLocal;
	// A split-off voxel piece has the default collision group; give it the vehicle's
	// filter table with a unique group ID so it and its wheels never self-collide,
	// while still colliding with terrain and the remaining vehicle body.
	CollisionGroup group = inAnchor.GetCollisionGroup();
	if (group.GetGroupFilter() == nullptr)
	{
		group = CollisionGroup(mVehicleBody->GetCollisionGroup().GetGroupFilter(), inAnchor.GetID().GetIndexAndSequenceNumber(), 0);
		inAnchor.SetCollisionGroup(group);
	}
	Wheel().SetCollisionGroup(group);
	mDriven = (mBody1 == mVehicleBody);
	// Drop warm start impulses computed against the old anchor.
	ResetWarmStart();
	mPW.mBrakeImpulse = 0.0f;
	mAxis[2] = inAnchor.GetRotation() * mDirectionLocal;
}

void WheelSuspension::OnStep(const PhysicsStepListenerContext &inContext)
{
	// Motor/brake input is per-step: clear before the controller writes
	// the new values, and keep them constant across all velocity iterations.
	mPW.mMotorTargetOmega = 0.0f;
	mPW.mMotorTorqueLimit = 0.0f;
	mPW.mBrakeBudget = 0.0f;
	if (mDetached) return;

	Body &anchor = Anchor();
	Body &wheel = Wheel();
	const auto &s = static_cast<const WheelSettingsPW &>(*mPW.GetSettings());
	float dt = inContext.mDeltaTime;

	// Keep the prescribed roll axis aligned with the wheel body's actual axle.
	Vec3 axis = wheel.GetRotation() * Vec3::sAxisY();
	Vec3 carrier = anchor.GetAngularVelocity();
	float spin = (wheel.GetAngularVelocity() - carrier).Dot(mPW.mWorldRight);
	mPW.mWorldRight = axis;
	wheel.SetAngularVelocityClamped(carrier + axis * spin);
	mPW.mAngularVelocity = -spin;

	RMat44 anchor_transform = anchor.GetWorldTransform();
	RVec3 ws_origin = anchor_transform * mAnchorLocal;
	Vec3 ws_direction = anchor_transform.Multiply3x3(mDirectionLocal);

	static_cast<const TireShape *>(wheel.GetShape())->mPatch.mPlanesValid = false;
	mPW.mContactBodyID = BodyID();
	mPW.mContactBody = nullptr;
	mPW.mContactSubShapeID = SubShapeID();
	float query_length = mMaxLength;
	float tread_gap = 0.0f;
	if (mTester->CollidePhysicalWheel(*inContext.mPhysicsSystem, wheel, wheel.GetCollisionGroup(), mWheelIndex,
			s.mWidth, mMaxLength, wheel.GetCenterOfMassPosition(), ws_direction,
			mPW.mContactBody, mPW.mContactSubShapeID, mPW.mContactPosition,
			mPW.mContactNormal, query_length, tread_gap))
	{
		mPW.mContactBodyID = mPW.mContactBody->GetID();
	}
	mPW.mTreadGap = tread_gap;

	mPW.mSuspensionLength = Vec3(wheel.GetCenterOfMassPosition() - ws_origin).Dot(ws_direction);
	Vec3 gravity = inContext.mPhysicsSystem->GetGravity();
	mPW.mWeightImpulse = mPW.mContactBody ? -gravity.Dot(mPW.mContactNormal) * dt / wheel.GetMotionProperties()->GetInverseMass() : 0.0f;

	if (mPW.mContactBody != nullptr)
	{
		mPW.mContactPointVelocity = mPW.mContactBody->GetPointVelocity(mPW.mContactPosition);
		mPW.mAxlePlaneConstant = RVec3(mPW.mContactNormal).Dot(ws_origin + mPW.mSuspensionLength * ws_direction);

		Quat steer_rotation = Quat::sRotation(s.mSteeringAxis, mPW.GetSteerAngle());
		Vec3 up = steer_rotation * s.mWheelUp;
		Vec3 forward = steer_rotation * s.mWheelForward;
		Vec3 right = forward.Cross(up).Normalized();
		forward = up.Cross(right).Normalized();
		forward = anchor_transform.Multiply3x3(forward);
		right = anchor_transform.Multiply3x3(right);

		mPW.mContactLongitudinal = mPW.mContactNormal.Cross(right);
		if (mPW.mContactLongitudinal.Dot(forward) < 0.0f)
			mPW.mContactLongitudinal = -mPW.mContactLongitudinal;
		mPW.mContactLongitudinal = mPW.mContactLongitudinal.NormalizedOr(mPW.mContactNormal.GetNormalizedPerpendicular());
		mPW.mContactLateral = mPW.mContactLongitudinal.Cross(mPW.mContactNormal).Normalized();
	}
}

void WheelSuspension::SaveState(StateRecorder &inStream) const
{
	Constraint::SaveState(inStream);
	for (const auto &part : mExtra) part.SaveState(inStream);
	mPW.mSuspensionPart.SaveState(inStream);
	mPW.mSuspensionMaxUpPart.SaveState(inStream);
	inStream.Write(mDetached);
	inStream.Write(mDriven);
	inStream.Write(mBreakImpulse);
}

void WheelSuspension::RestoreState(StateRecorder &inStream)
{
	Constraint::RestoreState(inStream);
	for (auto &part : mExtra) part.RestoreState(inStream);
	mPW.mSuspensionPart.RestoreState(inStream);
	mPW.mSuspensionMaxUpPart.RestoreState(inStream);
	inStream.Read(mDetached);
	inStream.Read(mDriven);
	inStream.Read(mBreakImpulse);
}

float WheelSuspension::GetSupportImpulse() const
{
	if (mDetached || !mPW.mContactBody) return 0.0f;
	return max(0.0f, mPW.mWeightImpulse - (mPW.Wheel::GetSuspensionLambda() + mExtra[2].GetTotalLambda()) * mAxis[2].Dot(mPW.mContactNormal));
}

float WheelSuspension::GetStructuralImpulse() const
{
	if (mDetached) return 0.0f;
	// The two guides and suspension axis are orthogonal. Both stops share
	// that last axis and have opposite signs. Spring travel is not a stop.
	float stop = mPW.mSuspensionMaxUpPart.GetTotalLambda() + mExtra[2].GetTotalLambda();
	return sqrtf(Square(mExtra[0].GetTotalLambda()) + Square(mExtra[1].GetTotalLambda()) + Square(stop));
}

void WheelSuspension::SetupVelocityConstraint(float inDeltaTime)
{
	if (mDetached) return;
	const auto &s = static_cast<const WheelSettingsPW &>(*mPW.GetSettings());

	// Read the converged impulse once, before rebuilding or warm-starting the rows.
	if (mBreakImpulse < FLT_MAX && GetStructuralImpulse() > mBreakImpulse)
	{
		Detach();
		return;
	}

	Body &anchor = Anchor();
	Body &wheel = Wheel();
	Vec3 zero = Vec3::sZero();
	Vec3 r = Vec3(wheel.GetCenterOfMassPosition() - anchor.GetCenterOfMassPosition());
	Vec3 d = anchor.GetRotation() * mDirectionLocal;
	mAxis[2] = d;
	mAxis[0] = anchor.GetRotation() * mDirectionLocal.GetNormalizedPerpendicular();
	mAxis[1] = d.Cross(mAxis[0]);

	Vec3 drift = Vec3(wheel.GetCenterOfMassPosition() - anchor.GetWorldTransform() * mAnchorLocal);
	for (int i = 0; i < 2; ++i)
		mExtra[i].CalculateConstraintProperties(anchor, r, wheel, zero, mAxis[i], 0.2f * drift.Dot(mAxis[i]) / inDeltaTime);

	const auto &spring = s.mSuspensionSpring;
	float k = spring.mStiffness, c = spring.mDamping;
	if (spring.mMode == ESpringMode::FrequencyAndDamping)
	{
		const MotionProperties *mp = anchor.GetMotionProperties();
		Vec3 arm = (mAnchorLocal - anchor.GetShape()->GetCenterOfMass()).Cross(mDirectionLocal);
		float mass = 1.0f / (mp->GetInverseMass() + arm.Dot(mp->GetLocalSpaceInverseInertia().Multiply3x3(arm)));
		float omega = 2.0f * JPH_PI * spring.mFrequency;
		k = mass * Square(omega);
		c *= 2.0f * mass * omega;
	}
	float error = mPW.mSuspensionLength - mRestLength;
	if (mMinLength < mMaxLength)
		mPW.mSuspensionPart.CalculateConstraintPropertiesWithStiffnessAndDamping(inDeltaTime, anchor, r, wheel, zero, d, mPW.mAntiRollBarImpulse, error, k, c);
	else
		mPW.mSuspensionPart.Deactivate();

	if (mPW.mSuspensionLength <= mMinLength)
		mPW.mSuspensionMaxUpPart.CalculateConstraintProperties(anchor, r, wheel, zero, d);
	else
		mPW.mSuspensionMaxUpPart.Deactivate();

	if (mPW.mSuspensionLength >= mMaxLength)
		mExtra[2].CalculateConstraintProperties(anchor, r, wheel, zero, d);
	else
		mExtra[2].Deactivate();

	if (mDriven && mPW.mMotorTorqueLimit > 0.0f)
		mPW.mMotor.CalculateConstraintProperties(anchor, wheel, mPW.mWorldRight, -mPW.mMotorTargetOmega);
	else
		mPW.mMotor.Deactivate();
}

void WheelSuspension::ResetWarmStart()
{
	if (mDetached) return;
	for (auto &part : mExtra) part.Deactivate();
	mPW.mMotor.Deactivate();
	mPW.mSuspensionPart.Deactivate();
	mPW.mSuspensionMaxUpPart.Deactivate();
}

void WheelSuspension::WarmStartVelocityConstraint(float inWarmStartImpulseRatio)
{
	if (mDetached) return;
	Body &anchor = Anchor();
	Body &wheel = Wheel();
	for (int i = 0; i < 3; ++i) mExtra[i].WarmStart(anchor, wheel, mAxis[i], inWarmStartImpulseRatio);
	mPW.mMotor.WarmStart(anchor, wheel, inWarmStartImpulseRatio);
	mPW.mSuspensionPart.WarmStart(anchor, wheel, mAxis[2], inWarmStartImpulseRatio);
	mPW.mSuspensionMaxUpPart.WarmStart(anchor, wheel, mAxis[2], inWarmStartImpulseRatio);
}

bool WheelSuspension::SolveVelocityConstraint(float inDeltaTime)
{
	if (mDetached) return false;
	Body &anchor = Anchor();
	Body &wheel = Wheel();
	bool changed = false;
	if (mDriven && mPW.mMotor.IsActive())
	{
		float max_lambda = mPW.mMotorTorqueLimit * inDeltaTime;
		changed |= mPW.mMotor.SolveVelocityConstraint(anchor, wheel, mPW.mWorldRight, -max_lambda, max_lambda);
	}
	for (int i = 0; i < 2; ++i)
		changed |= mExtra[i].SolveVelocityConstraint(anchor, wheel, mAxis[i], -FLT_MAX, FLT_MAX);

	if (mDriven && mPW.mBrakeBudget > 0.0f)
	{
		float next = Clamp(mPW.mBrakeImpulse - mPW.GetAngularVelocity() * mPW.GetSettings()->mInertia, -mPW.mBrakeBudget, mPW.mBrakeBudget);
		if (next != mPW.mBrakeImpulse)
		{
			wheel.AddAngularImpulse(-mPW.mWorldRight * (next - mPW.mBrakeImpulse));
			mPW.mBrakeImpulse = next;
			changed = true;
		}
	}

	Vec3 d = mAxis[2];
	if (mPW.mSuspensionPart.IsActive()) changed |= mPW.mSuspensionPart.SolveVelocityConstraint(anchor, wheel, d, -FLT_MAX, FLT_MAX);
	if (mPW.mSuspensionMaxUpPart.IsActive()) changed |= mPW.mSuspensionMaxUpPart.SolveVelocityConstraint(anchor, wheel, d, 0.0f, FLT_MAX);
	if (mExtra[2].IsActive()) changed |= mExtra[2].SolveVelocityConstraint(anchor, wheel, d, -FLT_MAX, 0.0f);

	return changed;
}

bool WheelSuspension::SolvePositionConstraint(float inDeltaTime, float inBaumgarte)
{
	if (mDetached) return false;
	Body &anchor = Anchor();
	Body &wheel = Wheel();
	const auto &s = *mPW.GetSettings();
	Vec3 delta(wheel.GetCenterOfMassPosition() - anchor.GetWorldTransform() * mAnchorLocal);
	Vec3 r(wheel.GetCenterOfMassPosition() - anchor.GetCenterOfMassPosition());
	Vec3 d = anchor.GetRotation() * mDirectionLocal;
	mPW.mSuspensionLength = delta.Dot(d);

	auto correct = [&](AxisConstraintPart &part, Vec3Arg axis, float error) {
		part.CalculateConstraintProperties(anchor, r, wheel, Vec3::sZero(), axis);
		return part.SolvePositionConstraint(anchor, wheel, axis, error, inBaumgarte);
	};
	bool changed = false;
	if (mPW.mSuspensionLength < mMinLength)
		changed |= correct(mPW.mSuspensionMaxUpPart, d, mPW.mSuspensionLength - mMinLength);
	if (mPW.mSuspensionLength > mMaxLength)
		changed |= correct(mExtra[2], d, mPW.mSuspensionLength - mMaxLength);

	Quat steer_rotation = Quat::sRotation(s.mSteeringAxis, mPW.GetSteerAngle());
	Vec3 up = steer_rotation * s.mWheelUp;
	Vec3 forward = steer_rotation * s.mWheelForward;
	Vec3 right = forward.Cross(up).Normalized();
	forward = up.Cross(right).Normalized();
	Vec3 local_wheel_pos = mAnchorLocal + mDirectionLocal * mPW.mSuspensionLength;
	Mat44 rotational_to_local(Vec4(right, 0), Vec4(up, 0), Vec4(forward, 0), Vec4(local_wheel_pos, 1));
	Mat44 wheel_to_rotational = Mat44(Vec4(Vec3::sAxisY(), 0), Vec4(Vec3::sAxisX(), 0), Vec4(Vec3::sAxisX().Cross(Vec3::sAxisY()), 0), Vec4(0, 0, 0, 1)).Transposed();
	Quat q_basis = (anchor.GetWorldTransform() * rotational_to_local * Mat44::sRotationX(mPW.GetRotationAngle()) * wheel_to_rotational).GetQuaternion()
		* Quat::sRotation(Vec3::sAxisY(), -mPW.GetRotationAngle());
	Quat q_rel = q_basis.Conjugated() * wheel.GetRotation();
	float roll = 2.0f * atan2f(q_rel.GetY(), q_rel.GetW());
	Quat q = q_basis * Quat::sRotation(Vec3::sAxisY(), roll);
	wheel.SetPositionAndRotationInternal(wheel.GetCenterOfMassPosition() - q * wheel.GetShape()->GetCenterOfMass(), q, false);
	return changed;
}

JPH_NAMESPACE_END
