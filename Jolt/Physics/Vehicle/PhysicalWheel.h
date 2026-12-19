// SPDX-License-Identifier: MIT
#pragma once
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#include <Jolt/Physics/Collision/CollisionGroup.h>

JPH_NAMESPACE_BEGIN
class BodyInterface;
class JPH_EXPORT WheelSettingsPW final : public WheelSettingsWV
{
    JPH_DECLARE_SERIALIZABLE_VIRTUAL(JPH_EXPORT, WheelSettingsPW)
public:
    float mMass = 20.0f;
    float mVoxelSize = 0.05f;
    uint mGeometry = 0; // 0 cylinder, 1 convex hull, 2 voxel
    void SaveBinaryState(StreamOut &s) const override;
    void RestoreBinaryState(StreamIn &s) override;
};

class JPH_EXPORT WheelPW final : public WheelWV
{
public:
    explicit WheelPW(const WheelSettingsPW &s) : WheelWV(s) { mPhysical = this; }
    static bool CreateBodies(BodyInterface &bi, VehicleConstraint &v);
    static void DestroyBodies(BodyInterface &bi, VehicleConstraint &v);
    Body *mBody = nullptr; // Owned by the world between CreateBodies and DestroyBodies.
    uint mIndex = 0;
    float mWeightImpulse = 0;
    AxisConstraintPart mExtra[3]; // two guides and extension stop
    void Setup(Body &car, float dt);
    void Warm(Body &car, float ratio);
    bool Velocity(Body &car);
    bool Position(VehicleConstraint &v, float beta);
    float GetSuspensionLambda() const override;
    Vec3 GetTireContactVelocity(const VehicleConstraint &) const override;
    bool SolveLongitudinalConstraintPart(const VehicleConstraint &, float lo, float hi) override;
    bool SolveLateralConstraintPart(const VehicleConstraint &, float lo, float hi) override;
private:
    CollisionGroup mPreviousGroup;
    Array<uint64> mBits;
    Vec3 mAxis[3];
    RefConst<Shape> MakeShape(const WheelSettingsPW &s);
};
JPH_NAMESPACE_END
