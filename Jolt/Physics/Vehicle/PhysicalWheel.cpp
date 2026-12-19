// SPDX-License-Identifier: MIT
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Vehicle/PhysicalWheel.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/VoxelShape.h>
#include <Jolt/Core/StreamIn.h>
#include <Jolt/ObjectStream/TypeDeclarations.h>
#include <Jolt/Core/StreamOut.h>

JPH_NAMESPACE_BEGIN
JPH_IMPLEMENT_SERIALIZABLE_VIRTUAL(WheelSettingsPW)
{
    JPH_ADD_BASE_CLASS(WheelSettingsPW, WheelSettingsWV)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mMass)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mVoxelSize)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mGeometry)
}
void WheelSettingsPW::SaveBinaryState(StreamOut &s) const
{
    WheelSettingsWV::SaveBinaryState(s);
    s.Write(mMass); s.Write(mVoxelSize); s.Write(mGeometry);
}
void WheelSettingsPW::RestoreBinaryState(StreamIn &s)
{
    WheelSettingsWV::RestoreBinaryState(s);
    s.Read(mMass); s.Read(mVoxelSize); s.Read(mGeometry);
}
Wheel *WheeledVehicleController::ConstructWheel(const WheelSettings &s) const
{
    JPH_ASSERT(IsKindOf(&s, JPH_RTTI(WheelSettingsWV)));
    if (IsKindOf(&s, JPH_RTTI(WheelSettingsPW)))
        return new WheelPW(static_cast<const WheelSettingsPW &>(s));
    return new WheelWV(static_cast<const WheelSettingsWV &>(s));
}
RefConst<Shape> WheelPW::MakeShape(const WheelSettingsPW &s)
{
    const float h = 0.5f * s.mWidth, r = s.mRadius;
    if (!(h > 0 && r > 0 && s.mMass > 0)) return nullptr;
    if (s.mGeometry == 0) return new CylinderShape(h, r, 0.1f * min(h, r));
    if (s.mGeometry == 1)
    {
        Vec3 points[48];
        for (int i = 0; i < 24; ++i)
        {
            float a = float(i) * JPH_PI / 12;
            points[2*i] = Vec3(r * cos(a), h, r * sin(a));
            points[2*i+1] = Vec3(r * cos(a), -h, r * sin(a));
        }
        auto result = ConvexHullShapeSettings(points, 48, 0.0f).Create();
        if (result.HasError()) return nullptr;
        return result.Get();
    }
    float d = s.mVoxelSize;
    if (s.mGeometry != 2 || !(d > 0 && 2*r/d <= 256 && 2*h/d <= 256)) return nullptr;
    if (d > s.mWidth || r/d < 0.707107f) return nullptr;
    int n = (int(ceil(2*r/d)) + 3) & ~3, w = (int(ceil(2*h/d)) + 3) & ~3;
    int nx = (n+3)/4, ny = (w+3)/4;
    mBits.clear();
    mBits.resize(nx * ny * nx, uint64(0));
    for (int z = 0; z < n; ++z)
        for (int x = 0; x < n; ++x)
            if (Square(float(2*x+1-n)) + Square(float(2*z+1-n)) <= Square(2*r/d))
                for (int y = 0; y < w; ++y)
                    if (abs(float(2*y+1-w)) <= 2*h/d)
                        mBits[x/4 + nx*(y/4 + ny*(z/4))] |= uint64(1) << ((x&3) + 4*(y&3) + 16*(z&3));
    auto *shape = new VoxelShape(n, w, n, d, mBits.data());
    shape->SetBorderContinues(false);
    shape->SetCenterOfMass(Vec3::sZero());
    return shape;
}
bool WheelPW::CreateBodies(BodyInterface &bi, VehicleConstraint &v)
{
    Body &car = *v.GetVehicleBody();
    for (Wheel *w : v.GetWheels())
        if (!w->mPhysical || w->mPhysical->mBody) return false;
    if (v.GetWheels().empty()) return false;
    v.GetWheel(0)->mPhysical->mPreviousGroup = car.GetCollisionGroup();
    CollisionGroup group(new GroupFilterTable(1), car.GetID().GetIndexAndSequenceNumber(), 0);
    car.SetCollisionGroup(group);
    uint i = 0;
    for (Wheel *wheel : v.GetWheels())
    {
        WheelPW &w = *wheel->mPhysical;
        w.mIndex = i++;
        const auto &s = static_cast<const WheelSettingsPW &>(*w.GetSettings());
        RefConst<Shape> shape = w.MakeShape(s);
        if (!shape) { DestroyBodies(bi, v); return false; }
        w.mSuspensionLength = s.mSuspensionMaxLength;
        RMat44 t = v.GetWheelWorldTransform(w.mIndex, Vec3::sAxisY(), Vec3::sAxisX());
        BodyCreationSettings b(shape, t.GetTranslation(), t.GetQuaternion(), EMotionType::Dynamic, car.GetObjectLayer());
        b.mCollisionGroup = group;
        b.mFriction = b.mRestitution = 0;
        b.mLinearVelocity = car.GetPointVelocity(t.GetTranslation());
        b.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        b.mMassPropertiesOverride.mMass = s.mMass;
        w.mBody = bi.CreateBody(b);
        if (!w.mBody) { DestroyBodies(bi, v); return false; }
        // The controller owns rotation. A contact must not spend normal impulse
        // on angular motion that the prescribed orientation will discard.
        w.mBody->GetMotionProperties()->SetInverseInertia(Vec3::sZero(), Quat::sIdentity());
        bi.AddBody(w.mBody->GetID(), EActivation::Activate);
    }
    return true;
}
void WheelPW::DestroyBodies(BodyInterface &bi, VehicleConstraint &v)
{
    for (Wheel *wheel : v.GetWheels())
    {
        WheelPW &w = *wheel->mPhysical;
        if (!w.mBody) continue;
        BodyID id = w.mBody->GetID();
        bi.RemoveBody(id);
        bi.DestroyBody(id);
        w.mBody = nullptr;
    }
    v.GetVehicleBody()->SetCollisionGroup(v.GetWheel(0)->mPhysical->mPreviousGroup);
}
void WheelPW::Setup(Body &car, float dt)
{
    const auto &s = *GetSettings();
    Vec3 zero = Vec3::sZero();
    Vec3 r = Vec3(mBody->GetCenterOfMassPosition() - car.GetCenterOfMassPosition());
    Vec3 d = car.GetRotation() * s.mSuspensionDirection;
    mAxis[2] = d;
    mAxis[0] = car.GetRotation() * s.mSuspensionDirection.GetNormalizedPerpendicular();
    mAxis[1] = d.Cross(mAxis[0]);
    // Correct guide drift through the velocity solver, where normal contacts
    // can oppose it. A direct projection would push a light wheel into walls.
    Vec3 drift = Vec3(mBody->GetCenterOfMassPosition() - car.GetWorldTransform() * s.mPosition);
    for (int i = 0; i < 2; ++i) mExtra[i].CalculateConstraintProperties(car, r, *mBody, zero, mAxis[i], 0.2f * drift.Dot(mAxis[i]) / dt);
    const auto &spring = s.mSuspensionSpring;
    float k = spring.mStiffness, c = spring.mDamping;
    if (spring.mMode == ESpringMode::FrequencyAndDamping)
    {
        const MotionProperties *mp = car.GetMotionProperties();
        Vec3 arm = (s.mPosition - car.GetShape()->GetCenterOfMass()).Cross(s.mSuspensionDirection);
        float mass = 1 / (mp->GetInverseMass() + arm.Dot(mp->GetLocalSpaceInverseInertia().Multiply3x3(arm)));
        float omega = 2 * JPH_PI * spring.mFrequency;
        k = mass * Square(omega);
        c *= 2 * mass * omega;
    }
    float error = mSuspensionLength - s.mSuspensionMaxLength - s.mSuspensionPreloadLength;
    if (s.mSuspensionMinLength < s.mSuspensionMaxLength)
        mSuspensionPart.CalculateConstraintPropertiesWithStiffnessAndDamping(dt, car, r, *mBody, zero, d, mAntiRollBarImpulse, error, k, c);
    else mSuspensionPart.Deactivate();
    if (mSuspensionLength <= s.mSuspensionMinLength) mSuspensionMaxUpPart.CalculateConstraintProperties(car, r, *mBody, zero, d);
    else mSuspensionMaxUpPart.Deactivate();
    if (mSuspensionLength >= s.mSuspensionMaxLength) mExtra[2].CalculateConstraintProperties(car, r, *mBody, zero, d);
    else mExtra[2].Deactivate();
    if (mContactBody)
    {
        Vec3 r2 = Vec3(mContactPosition - mContactBody->GetCenterOfMassPosition());
        mLongitudinalPart.CalculateConstraintProperties(*mBody, zero, *mContactBody, r2, -mContactLongitudinal);
        mLateralPart.CalculateConstraintProperties(*mBody, zero, *mContactBody, r2, -mContactLateral);
    }
    else { mLongitudinalPart.Deactivate(); mLateralPart.Deactivate(); }
}
void WheelPW::Warm(Body &car, float ratio)
{
    for (int i = 0; i < 3; ++i) mExtra[i].WarmStart(car, *mBody, mAxis[i], ratio);
    mSuspensionPart.WarmStart(car, *mBody, mAxis[2], ratio);
    mSuspensionMaxUpPart.WarmStart(car, *mBody, mAxis[2], ratio);
    if (mContactBody)
    {
        mLongitudinalPart.WarmStart(*mBody, *mContactBody, -mContactLongitudinal, 0);
        mLateralPart.WarmStart(*mBody, *mContactBody, -mContactLateral, ratio);
    }
}
bool WheelPW::Velocity(Body &car)
{
    bool changed = false;
    for (int i = 0; i < 2; ++i) changed |= mExtra[i].SolveVelocityConstraint(car, *mBody, mAxis[i], -FLT_MAX, FLT_MAX);
    Vec3 d = mAxis[2];
    if (mSuspensionPart.IsActive()) changed |= mSuspensionPart.SolveVelocityConstraint(car, *mBody, d, -FLT_MAX, FLT_MAX);
    if (mSuspensionMaxUpPart.IsActive()) changed |= mSuspensionMaxUpPart.SolveVelocityConstraint(car, *mBody, d, 0, FLT_MAX);
    if (mExtra[2].IsActive()) changed |= mExtra[2].SolveVelocityConstraint(car, *mBody, d, -FLT_MAX, 0);
    return changed;
}
bool WheelPW::Position(VehicleConstraint &v, float beta)
{
    Body &car = *v.GetVehicleBody();
    const auto &s = *GetSettings();
    Vec3 delta(mBody->GetCenterOfMassPosition() - car.GetWorldTransform() * s.mPosition);
    Vec3 r(mBody->GetCenterOfMassPosition() - car.GetCenterOfMassPosition());
    Vec3 d = car.GetRotation() * s.mSuspensionDirection;
    mSuspensionLength = delta.Dot(d);
    auto correct = [&](AxisConstraintPart &part, Vec3Arg axis, float error) {
        part.CalculateConstraintProperties(car, r, *mBody, Vec3::sZero(), axis);
        return part.SolvePositionConstraint(car, *mBody, axis, error, beta);
    };
    bool changed = false;
    if (mSuspensionLength < s.mSuspensionMinLength) changed |= correct(mSuspensionMaxUpPart, d, mSuspensionLength - s.mSuspensionMinLength);
    if (mSuspensionLength > s.mSuspensionMaxLength) changed |= correct(mExtra[2], d, mSuspensionLength - s.mSuspensionMaxLength);
    Quat q = v.GetWheelWorldTransform(mIndex, Vec3::sAxisY(), Vec3::sAxisX()).GetQuaternion();
    mBody->SetPositionAndRotationInternal(mBody->GetCenterOfMassPosition() - q * mBody->GetShape()->GetCenterOfMass(), q, false);
    return changed;
}
float WheelPW::GetSuspensionLambda() const
{
    return mContactBody? max(0.0f, mWeightImpulse - (Wheel::GetSuspensionLambda() + mExtra[2].GetTotalLambda()) * mAxis[2].Dot(mContactNormal)) : 0;
}
Vec3 WheelPW::GetTireContactVelocity(const VehicleConstraint &) const { return mBody->GetLinearVelocity(); }
bool WheelPW::SolveLongitudinalConstraintPart(const VehicleConstraint &, float lo, float hi)
{
    return mLongitudinalPart.SolveVelocityConstraint(*mBody, *mContactBody, -mContactLongitudinal, lo, hi);
}
bool WheelPW::SolveLateralConstraintPart(const VehicleConstraint &, float lo, float hi)
{
    return mLateralPart.SolveVelocityConstraint(*mBody, *mContactBody, -mContactLateral, lo, hi);
}
JPH_NAMESPACE_END
