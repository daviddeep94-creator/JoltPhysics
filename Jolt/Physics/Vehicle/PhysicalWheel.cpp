// SPDX-License-Identifier: MIT
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Vehicle/PhysicalWheel.h>
#include <Jolt/Physics/Vehicle/WheelSuspension.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/VoxelShape.h>
#include <Jolt/Physics/Collision/Shape/TireShape.h>
#include <Jolt/Core/StreamIn.h>
#include <Jolt/ObjectStream/TypeDeclarations.h>
#include <Jolt/Core/StreamOut.h>

JPH_NAMESPACE_BEGIN
WheelSettingsPW::WheelSettingsPW()
{
    // Physical wheels reuse the serialized curve slot: compression fraction -> slip speed at the limit (m/s).
    mLongitudinalFriction.Clear();
    mLongitudinalFriction.AddPoint(0.0f, 0.30f);
    mLongitudinalFriction.AddPoint(1.0f, 0.05f);
    // Physical wheels use the otherwise unused lateral curve for drive slip -> motor torque fraction.
    mLateralFriction.Clear();
    mLateralFriction.AddPoint(0.10f, 1.0f);
    mLateralFriction.AddPoint(0.50f, 0.0f);
}
JPH_IMPLEMENT_SERIALIZABLE_VIRTUAL(WheelSettingsPW)
{
    JPH_ADD_BASE_CLASS(WheelSettingsPW, WheelSettingsWV)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mMass)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mVoxelSize)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mGeometry)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mBreakImpulse)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mNormalOuterRadiusExtra)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mTreadStiffness)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mTreadDamping)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mFriction)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mSuspensionRestLength)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mDriveTorque)
}
void WheelSettingsPW::SaveBinaryState(StreamOut &s) const
{
    WheelSettingsWV::SaveBinaryState(s);
    s.Write(mMass); s.Write(mVoxelSize); s.Write(mGeometry); s.Write(mBreakImpulse); s.Write(mNormalOuterRadiusExtra); s.Write(mFriction); s.Write(mSuspensionRestLength); s.Write(mDriveTorque);
    s.Write(mTreadStiffness); s.Write(mTreadDamping);
}
void WheelSettingsPW::RestoreBinaryState(StreamIn &s)
{
    WheelSettingsWV::RestoreBinaryState(s);
    s.Read(mMass); s.Read(mVoxelSize); s.Read(mGeometry); s.Read(mBreakImpulse); s.Read(mNormalOuterRadiusExtra); s.Read(mFriction); s.Read(mSuspensionRestLength); s.Read(mDriveTorque);
    s.Read(mTreadStiffness); s.Read(mTreadDamping);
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
    ConvexShape *inner = nullptr;
    if (s.mGeometry == 0) inner = new CylinderShape(h, r, 0.1f * min(h, r));
    // 球体轮胎：全向对称，翻车后顶面也能均匀接触。
    else if (s.mGeometry == 1)
    {
        SphereShape *sphere = new SphereShape(r);
        sphere->SetEmbedded();
        inner = sphere;
    }
    else return nullptr;
    // 包成 TireShape：专属子类型 UserConvex1，携带内外圈半径，走「轮胎 vs 体素」逐点接触。
    auto *tire = new TireShape(inner, r, s.mNormalOuterRadiusExtra);
    tire->mPatch.mStiffness = s.mTreadStiffness;
    tire->mPatch.mDamping = s.mTreadDamping;
    tire->mPatch.mCompliance = s.mLongitudinalFriction;
    return tire;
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
        w.mSuspensionLength = s.mSuspensionRestLength;
        RMat44 t = v.GetWheelWorldTransform(w.mIndex, Vec3::sAxisY(), Vec3::sAxisX());
        BodyCreationSettings b(shape, t.GetTranslation(), t.GetQuaternion(), EMotionType::Dynamic, car.GetObjectLayer());
        b.mCollisionGroup = group;
        // 高抓地力下，轻轮的接触与车身导向约束需要交替收敛。
        b.mNumVelocityStepsOverride = 24;
        // 轮胎刚体摩擦：由 Inspector 可配（橡胶 ~1.0）。轮胎接触地面/体素/碎块由刚体接触自动产生摩擦，
        // 不再由车辆控制器（悬挂 cast + 纵向/横向摩擦约束）代算。
        b.mFriction = s.mFriction;
        b.mRestitution = 0;
        // Motor torque is integrated as angular impulse on the tire and the car.
        // Jolt's default cap (0.25 * PI * 60 ~= 47.1 rad/s) saturates it, so higher
        // torque stops changing wheel speed. Let the tire spin as fast as the motor dictates.
        b.mMaxAngularVelocity = 10000.0f;
        b.mLinearVelocity = car.GetPointVelocity(t.GetTranslation());
        b.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        b.mMassPropertiesOverride.mMass = s.mMass;
        w.mBody = bi.CreateBody(b);
        if (!w.mBody) { DestroyBodies(bi, v); return false; }
        // The controller owns rotation. A contact must not spend normal impulse
        // on angular motion that the prescribed orientation will discard.
        // 保存原始惯量：断轴脱离后轮胎要真实滚动，恢复它。
        // 轮胎刚体保留真实转动惯量：滚动角速度由引擎扭矩/地面摩擦真实积分，不再每步运动学强设。
        w.mRestoreInverseInertia = w.mBody->GetMotionProperties()->GetInverseInertiaDiagonal();
        w.mWorldRight = t.GetQuaternion() * Vec3::sAxisY();
        // 控制器引擎/差速方程用 settings.mInertia 折算轮速增量，同步为刚体绕轮轴的真实惯量。
        // 轮体姿态由控制器运动学给定（转向/轮轴朝向），只有绕轮轴的自旋是真实自由度：
        // 逆惯量只保留轮模型空间 Y（轮轴）分量，垂直轮轴的两个转动自由度置零。
        // 否则接触力对非轮轴的力矩会让轮体获得无法保留的角速度（姿态每帧投影回滚动轴），
        // 摩擦又把该角速度造成的接触点速度转成横向推力（静置横移）。断轴 Detach 时恢复完整惯量。
        w.mBody->GetMotionProperties()->SetInverseInertia(Vec3(0.0f, w.mRestoreInverseInertia.GetY(), 0.0f), Quat::sIdentity());
        const_cast<WheelSettingsWV *>(w.GetSettings())->mInertia = 1.0f / w.mRestoreInverseInertia.GetY();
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
void WheelPW::Detach()
{
    if (mDetached || !mBody) return;
    mDetached = true;
    mBody->SetCollisionGroup(CollisionGroup());
    static_cast<const TireShape *>(mBody->GetShape())->mPatch.mPlanesValid = false;
    // 恢复真实惯量：脱离后轮胎作为独立刚体自由滚动、撞击、摩擦。
    mBody->GetMotionProperties()->SetInverseInertia(mRestoreInverseInertia, Quat::sIdentity());
    // 清空约束部件：本帧及以后不再对锚体施加任何悬挂/保持/摩擦冲量。
    mMotor.Deactivate();
    mSuspensionPart.Deactivate();
    mSuspensionMaxUpPart.Deactivate();
    mLongitudinalPart.Deactivate();
    mLateralPart.Deactivate();
    mContactBody = nullptr;
    mContactBodyID = BodyID();
}
bool WheelPW::IsDriven() const { return mSuspension && mSuspension->IsDriven(); }
float WheelPW::GetSuspensionLambda() const { return mSuspension? mSuspension->GetSupportImpulse() : 0.0f; }
Vec3 WheelPW::GetTireContactVelocity(const VehicleConstraint &) const { return mBody->GetLinearVelocity(); }
float WheelPW::GetAngularVelocity() const
{
    if (mDetached || !mBody || !mSuspension) return WheelWV::GetAngularVelocity();
    // Contact and brake impulses change the relative spin on every solver iteration.
    return -(mBody->GetAngularVelocity() - mSuspension->GetBody1()->GetAngularVelocity()).Dot(mWorldRight);
}
void WheelPW::SetAngularVelocity(float inVelocity)
{
    if (mDetached || !mBody) { WheelWV::SetAngularVelocity(inVelocity); return; }
    float delta = inVelocity - GetAngularVelocity();
    float inv_inertia = mBody->GetMotionProperties()->GetInverseInertiaDiagonal().GetY();
    if (delta != 0.0f && inv_inertia > 0.0f)
        mBody->AddAngularImpulse(-mWorldRight * (delta / inv_inertia));
}
void WheelPW::ApplyTorque(float inTorque, float inDeltaTime)
{
    // Attached physical wheels are driven by mMotor (a real angular constraint), never by
    // a direct angular impulse. Detached wheels are no longer part of the vehicle drivetrain.
    if (mDetached) { WheelWV::ApplyTorque(inTorque, inDeltaTime); return; }
}
void WheelPW::ApplyMotor(float inTargetOmega, float inTorqueLimit)
{
    if (mDetached || !mBody) return;
    mMotorTargetOmega = inTargetOmega;
    mMotorTorqueLimit = max(0.0f, inTorqueLimit);
}
bool WheelPW::SolveLongitudinalConstraintPart(const VehicleConstraint &, float lo, float hi)
{
    return mLongitudinalPart.SolveVelocityConstraint(*mBody, *mContactBody, -mContactLongitudinal, lo, hi);
}
bool WheelPW::SolveLateralConstraintPart(const VehicleConstraint &, float lo, float hi)
{
    return mLateralPart.SolveVelocityConstraint(*mBody, *mContactBody, -mContactLateral, lo, hi);
}
JPH_NAMESPACE_END
