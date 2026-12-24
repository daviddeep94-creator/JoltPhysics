// SPDX-License-Identifier: MIT
#pragma once
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#include <Jolt/Physics/Collision/CollisionGroup.h>
#include <Jolt/Physics/Constraints/ConstraintPart/AngleConstraintPart.h>

JPH_NAMESPACE_BEGIN
class BodyInterface;
class WheelSuspension;
class JPH_EXPORT WheelSettingsPW final : public WheelSettingsWV
{
    JPH_DECLARE_SERIALIZABLE_VIRTUAL(JPH_EXPORT, WheelSettingsPW)
public:
    WheelSettingsPW();
    float mMass = 20.0f;
    float mVoxelSize = 0.05f;
    uint mGeometry = 0; // 0 cylinder, 1 sphere
    float mBreakImpulse = FLT_MAX; // 断轴阈值（N·s）：悬挂支撑冲量超此值轮胎脱离，FLT_MAX = 永不脱离
    float mNormalOuterRadiusExtra = 0.0f; // Elastic travel outside the hard core (m).
    float mTreadStiffness = 500000.0f; // N/m^3
    float mTreadDamping = 5000.0f; // N s/m^3
    float mFriction = 1.0f; // 轮胎刚体摩擦系数（橡胶 ~1.0）：轮胎接触地面/体素时由刚体接触产生摩擦
    float mSuspensionRestLength = 0.5f; // 悬挂静止长度（米）：不接触地面/无外力时轮胎停在此处，悬挂偏移 0
    float mDriveTorque = 500.0f; // 每轮轮毂电机扭矩上限（N·m）：Jolt 角度电机约束在轮胎与车体之间施加，绕过引擎/差速方程
    void SaveBinaryState(StreamOut &s) const override;
    void RestoreBinaryState(StreamIn &s) override;
};

class JPH_EXPORT WheelPW final : public WheelWV
{
public:
    explicit WheelPW(const WheelSettingsPW &s) : WheelWV(s), mDriveTorque(s.mDriveTorque) { mPhysical = this; }
    float mDriveTorque; // Per-instance runtime setting, never mutate shared wheel settings.
    static bool CreateBodies(BodyInterface &bi, VehicleConstraint &v);
    static void DestroyBodies(BodyInterface &bi, VehicleConstraint &v);
    Body *mBody = nullptr; // Owned by the world between CreateBodies and DestroyBodies.
    WheelSuspension *mSuspension = nullptr; // Non-owning; remove before destroying the wheels.
    bool IsDriven() const;
    float GetSuspensionLambda() const override;
    Vec3 mWorldRight; // 本步世界轮轴（滚动轴），由 WheelSuspension::OnStep 缓存
    uint mIndex = 0;
    float mBrakeBudget = 0, mBrakeImpulse = 0; // 单步制动角冲量上限、已用量
    float mWeightImpulse = 0;
    float mTreadGap = 0.0f; // Loaded radius above the core, from the closest tread hit.
    float mMotorTargetOmega = 0.0f; // 相对锚体的目标自转角速度（rad/s），+ 为前进
    float mMotorTorqueLimit = 0.0f; // 电机扭矩上限（N·m），0 = 关闭
    AngleConstraintPart mMotor; // 轮毂电机：与 Hinge/SixDOF 电机同源的角度约束
    bool mDetached = false; // 断轴后置位：轮胎变独立刚体，不再对锚体施加悬挂/保持/摩擦约束
    Vec3 GetTireContactVelocity(const VehicleConstraint &) const override;
    float GetAngularVelocity() const override;
    void SetAngularVelocity(float inVelocity) override;
    void ApplyTorque(float inTorque, float inDeltaTime) override;
    void ApplyMotor(float inTargetOmega, float inTorqueLimit);
    bool SolveLongitudinalConstraintPart(const VehicleConstraint &, float lo, float hi) override;
    bool SolveLateralConstraintPart(const VehicleConstraint &, float lo, float hi) override;
    void Detach(); // 断轴：恢复真实惯量、清空约束，轮胎变独立刚体
private:
    CollisionGroup mPreviousGroup;
    Array<uint64> mBits;
    Vec3 mRestoreInverseInertia; // 断轴时恢复的原始惯量（创建时保存）
    RefConst<Shape> MakeShape(const WheelSettingsPW &s);
};
JPH_NAMESPACE_END
