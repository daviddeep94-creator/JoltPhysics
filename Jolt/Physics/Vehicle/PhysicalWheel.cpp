// SPDX-License-Identifier: MIT
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Vehicle/PhysicalWheel.h>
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
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mFriction)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mSuspensionRestLength)
    JPH_ADD_ATTRIBUTE(WheelSettingsPW, mDriveTorque)
}
void WheelSettingsPW::SaveBinaryState(StreamOut &s) const
{
    WheelSettingsWV::SaveBinaryState(s);
    s.Write(mMass); s.Write(mVoxelSize); s.Write(mGeometry); s.Write(mBreakImpulse); s.Write(mNormalOuterRadiusExtra); s.Write(mFriction); s.Write(mSuspensionRestLength); s.Write(mDriveTorque);
}
void WheelSettingsPW::RestoreBinaryState(StreamIn &s)
{
    WheelSettingsWV::RestoreBinaryState(s);
    s.Read(mMass); s.Read(mVoxelSize); s.Read(mGeometry); s.Read(mBreakImpulse); s.Read(mNormalOuterRadiusExtra); s.Read(mFriction); s.Read(mSuspensionRestLength); s.Read(mDriveTorque);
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
    // 包成 TireShape：专属子类型 UserConvex1，携带内外圈半径，走「轮胎 vs 体素」专用法线合并。
    auto *tire = new TireShape(inner, r, s.mNormalOuterRadiusExtra);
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
        w.mCar = &car;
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
    static_cast<const TireShape *>(mBody->GetShape())->mPatch.mLoad = -1.0f;
    // 恢复真实惯量：脱离后轮胎作为独立刚体自由滚动、撞击、摩擦。
    mBody->GetMotionProperties()->SetInverseInertia(mRestoreInverseInertia, Quat::sIdentity());
    // 清空约束部件：本帧及以后不再对车身施加任何悬挂/保持/摩擦冲量。
    for (auto &part : mExtra) part.Deactivate();
    mMotor.Deactivate();
    mSuspensionPart.Deactivate();
    mSuspensionMaxUpPart.Deactivate();
    mLongitudinalPart.Deactivate();
    mLateralPart.Deactivate();
    mContactBody = nullptr;
    mContactBodyID = BodyID();
}
void WheelPW::Setup(Body &car, float dt)
{
    if (mDetached) return;
    // 断轴判据：上一求解步的悬挂支撑冲量超阈值 ⇒ 本步脱离（与 joint 断裂同理）。
    // 检测放在 Setup（solve 前），SetInverseInertia 安全。
    if (mContactBody && GetSuspensionLambda() > static_cast<const WheelSettingsPW &>(*GetSettings()).mBreakImpulse)
    {
        Detach();
        return;
    }
    const auto &s = static_cast<const WheelSettingsPW &>(*GetSettings());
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
    // 双向悬挂：弹簧以静止长度为零点，向上（压缩）/向下（拉伸）都由同一弹簧拉回 0。
    float error = mSuspensionLength - s.mSuspensionRestLength;
    if (s.mSuspensionMinLength < s.mSuspensionMaxLength)
        mSuspensionPart.CalculateConstraintPropertiesWithStiffnessAndDamping(dt, car, r, *mBody, zero, d, mAntiRollBarImpulse, error, k, c);
    else mSuspensionPart.Deactivate();
    if (mSuspensionLength <= s.mSuspensionMinLength) mSuspensionMaxUpPart.CalculateConstraintProperties(car, r, *mBody, zero, d);
    else mSuspensionMaxUpPart.Deactivate();
    if (mSuspensionLength >= s.mSuspensionMaxLength) mExtra[2].CalculateConstraintProperties(car, r, *mBody, zero, d);
    else mExtra[2].Deactivate();
    // Same angular motor used by Hinge/SixDOF, but without duplicating their point/rotation
    // constraints (the vehicle solver already owns suspension, guides and roll orientation).
    if (mMotorTorqueLimit > 0.0f)
        mMotor.CalculateConstraintProperties(car, *mBody, mWorldRight, -mMotorTargetOmega);
    else
        mMotor.Deactivate();
}
void WheelPW::Warm(Body &car, float ratio)
{
    if (mDetached) return;
    for (int i = 0; i < 3; ++i) mExtra[i].WarmStart(car, *mBody, mAxis[i], ratio);
    mMotor.WarmStart(car, *mBody, ratio);
    mSuspensionPart.WarmStart(car, *mBody, mAxis[2], ratio);
    mSuspensionMaxUpPart.WarmStart(car, *mBody, mAxis[2], ratio);
}
bool WheelPW::Velocity(Body &car, float dt)
{
    if (mDetached) return false;
    bool changed = false;
    if (mMotor.IsActive())
    {
        float max_lambda = mMotorTorqueLimit * dt;
        changed |= mMotor.SolveVelocityConstraint(car, *mBody, mWorldRight, -max_lambda, max_lambda);
    }
    for (int i = 0; i < 2; ++i) changed |= mExtra[i].SolveVelocityConstraint(car, *mBody, mAxis[i], -FLT_MAX, FLT_MAX);
    if (mBrakeBudget > 0)
    {
        // 与地面接触交替迭代；只抵消相对自转，整个时间步共用一次制动预算。
        float next = Clamp(mBrakeImpulse - GetAngularVelocity() * GetSettings()->mInertia, -mBrakeBudget, mBrakeBudget);
        if (next != mBrakeImpulse)
        {
            mBody->AddAngularImpulse(-mWorldRight * (next - mBrakeImpulse));
            mBrakeImpulse = next;
            changed = true;
        }
    }
    Vec3 d = mAxis[2];
    if (mSuspensionPart.IsActive()) changed |= mSuspensionPart.SolveVelocityConstraint(car, *mBody, d, -FLT_MAX, FLT_MAX);
    if (mSuspensionMaxUpPart.IsActive()) changed |= mSuspensionMaxUpPart.SolveVelocityConstraint(car, *mBody, d, 0, FLT_MAX);
    if (mExtra[2].IsActive()) changed |= mExtra[2].SolveVelocityConstraint(car, *mBody, d, -FLT_MAX, 0);
    return changed;
}
bool WheelPW::Position(VehicleConstraint &v, float beta)
{
    if (mDetached) return false;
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
    // 姿态：只保留绕轮轴的自由滚动角（真实物理积分），转向/轮轴朝向由控制器运动学约束。
    // q_total = carRot * q_rtl * q_w2r * Ry(mAngle)（滚动轴在模型空间是 Y 轴）
    float ctrl_angle = GetRotationAngle();
    Quat q_basis = v.GetWheelWorldTransform(mIndex, Vec3::sAxisY(), Vec3::sAxisX()).GetQuaternion() * Quat::sRotation(Vec3::sAxisY(), -ctrl_angle);
    Quat q_rel = q_basis.Conjugated() * mBody->GetRotation();
    float roll = 2.0f * atan2f(q_rel.GetY(), q_rel.GetW());
    Quat q = q_basis * Quat::sRotation(Vec3::sAxisY(), roll);
    mBody->SetPositionAndRotationInternal(mBody->GetCenterOfMassPosition() - q * mBody->GetShape()->GetCenterOfMass(), q, false);
    return changed;
}
float WheelPW::GetSuspensionLambda() const
{
    return mContactBody? max(0.0f, mWeightImpulse - (Wheel::GetSuspensionLambda() + mExtra[2].GetTotalLambda()) * mAxis[2].Dot(mContactNormal)) : 0;
}
Vec3 WheelPW::GetTireContactVelocity(const VehicleConstraint &) const { return mBody->GetLinearVelocity(); }
float WheelPW::GetAngularVelocity() const
{
    if (mDetached || !mBody || !mCar) return WheelWV::GetAngularVelocity();
    return -(Vec3(mBody->GetAngularVelocity() - mCar->GetAngularVelocity()).Dot(mWorldRight));
}
void WheelPW::SetAngularVelocity(float inVelocity)
{
    if (mDetached || !mBody || !mCar) { WheelWV::SetAngularVelocity(inVelocity); return; }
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
    if (mDetached || !mBody || !mCar) return;
    mMotorTargetOmega = inTargetOmega;
    mMotorTorqueLimit = max(0.0f, inTorqueLimit);
}
void WheelPW::PrepareTread(Vec3Arg gravity, Vec3Arg down, float dt)
{
    auto &patch = static_cast<const TireShape *>(mBody->GetShape())->mPatch;
    // The step listener runs before parallel collision detection. No cast hit is required.
    Vec3 weight = gravity * (dt / mBody->GetMotionProperties()->GetInverseMass());
    patch.mLoad = (weight + down * (Wheel::GetSuspensionLambda() + mExtra[2].GetTotalLambda())).Length();
    patch.mWeightSum = patch.mPeak = 0.0f;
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
