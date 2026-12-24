// SPDX-License-Identifier: MIT
#pragma once
#include <Jolt/Physics/Constraints/TwoBodyConstraint.h>
#include <Jolt/Physics/PhysicsStepListener.h>
#include <Jolt/Physics/Constraints/ConstraintPart/AxisConstraintPart.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/PhysicalWheel.h>

JPH_NAMESPACE_BEGIN

/// Independent physical wheel suspension that binds a wheel rigid body to an
/// arbitrary anchor body (e.g. the voxel island that owns the mounting voxels).
///
/// VehicleConstraint owns the wheel state and dispatches OnStep before driving.
/// Release this constraint before destroying the wheel bodies or vehicle.
class JPH_EXPORT WheelSuspension : public TwoBodyConstraint
{
public:

	/// @param inAnchor Body that owns the mounting voxels
	/// @param inWheel Wheel rigid body
	/// @param inVehicleBody Body of the driving VehicleConstraint (anchor != this means no drive)
	/// @param inPW Physical wheel state (owned by VehicleConstraint)
	/// @param inAnchorLocal Attachment point (solid voxel center) in anchor body local space
	/// @param inDirectionLocal Suspension axis from anchor to wheel center in anchor body local space
	/// @param inRestLength / inMinLength / inMaxLength Suspension travel along inDirectionLocal
	/// @param inTester Collision tester for tread contact queries
	/// @param inWheelIndex Wheel index inside the tester arrays
							WheelSuspension(Body &inAnchor, Body &inWheel, Body &inVehicleBody, WheelPW &inPW,
		Vec3Arg inAnchorLocal, Vec3Arg inDirectionLocal, float inRestLength, float inMinLength, float inMaxLength,
		const VehicleCollisionTesterCastPhysicalWheel &inTester, uint inWheelIndex);
	~WheelSuspension() override { mPW.mSuspension = nullptr; }

	virtual EConstraintSubType	GetSubType() const override					{ return EConstraintSubType::Vehicle; }
	virtual Ref<ConstraintSettings> GetConstraintSettings() const override	{ return nullptr; }
	virtual bool			IsActive() const override;
	virtual void			NotifyShapeChanged(const BodyID &inBodyID, Vec3Arg inDeltaCOM) override { /* anchor local point is body-space fixed */ }
	virtual void			BuildIslands(uint32 inConstraintIndex, IslandBuilder &ioBuilder, BodyManager &inBodyManager) override;
	virtual uint			BuildIslandSplits(LargeIslandSplitter &ioSplitter) const override;
	virtual void			SetupVelocityConstraint(float inDeltaTime) override;
	virtual void			ResetWarmStart() override;
	virtual void			WarmStartVelocityConstraint(float inWarmStartImpulseRatio) override;
	virtual bool			SolveVelocityConstraint(float inDeltaTime) override;
	virtual bool			SolvePositionConstraint(float inDeltaTime, float inBaumgarte) override;
	virtual Mat44			GetConstraintToBody1Matrix() const override		{ return Mat44::sIdentity(); }
	virtual Mat44			GetConstraintToBody2Matrix() const override		{ return Mat44::sIdentity(); }
	virtual void			SaveState(StateRecorder &inStream) const override;
	virtual void			RestoreState(StateRecorder &inStream) override;
#ifdef JPH_DEBUG_RENDERER
	virtual void			DrawConstraint(DebugRenderer *) const override { }
#endif // JPH_DEBUG_RENDERER

	/// True once the break impulse or the anchor voxel loss detached the wheel
	bool					IsDetached() const							{ return mDetached; }

	/// Drop the suspension (called when the mounting voxels are destroyed)
	void					Detach();

	/// Rebind to the new anchor body / local point after a voxel island split.
	void					Rebind(Body &inAnchor, Vec3Arg inAnchorLocal);

	bool IsDriven() const { return mDriven && !mDetached; }
	float GetSupportImpulse() const;
	/// Magnitude of the last solved guide and travel-stop impulses (N s).
	float GetStructuralImpulse() const;
	void SetBreakImpulse(float inThreshold) { mBreakImpulse = inThreshold > 0.0f? inThreshold : FLT_MAX; }
	void					OnStep(const PhysicsStepListenerContext &inContext);

private:
	Body &					Anchor() const								{ return *mBody1; }
	Body &					Wheel() const								{ return *mBody2; }

	WheelPW &				mPW;
	const VehicleCollisionTesterCastPhysicalWheel *mTester;
	Vec3					mAnchorLocal;
	Vec3					mDirectionLocal;
	float					mRestLength, mMinLength, mMaxLength;
	float mBreakImpulse;
	Body *					mVehicleBody;									///< Body of the driving VehicleConstraint
	bool					mDriven;										///< True only while the anchor is still the vehicle body
	uint					mWheelIndex;
	bool					mDetached = false;

	Vec3					mAxis[3];
	AxisConstraintPart		mExtra[3];									///< Two guide axes and the extension stop
};

JPH_NAMESPACE_END
