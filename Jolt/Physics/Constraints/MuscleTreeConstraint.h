// Native tree muscle executor. Hard joint connections/limits remain separate.
#pragma once
#include <Jolt/Physics/Constraints/Constraint.h>
#include <Jolt/Physics/Body/BodyID.h>
#include "MuscleArticulation.h"

JPH_NAMESPACE_BEGIN
class PhysicsSystem;
class Body;

// Runtime-only settings: generic object/binary configuration serialization is
// deliberately unsupported. SaveState/RestoreState support simulation replay.
struct MuscleTreeConstraintSettings final : ConstraintSettings
{
    std::vector<BodyID> mBodies;
    std::vector<VxlMuscle::ArticulationJoint> mJoints;
    std::vector<size_t> mOrder;
    std::vector<VxlMuscle::ArticulationDrive> mDrives;
    VxlMuscle::ArticulationParameters mArticulation{}; // explicit, no guessed kv
    VxlMuscle::ArticulationDriveParameters mDriveParameters{};
    // Hinge local axis lives in the child BODY COM frame (not principal frame).
    // For a hinge it is derived from mDrives[k].childLocalFrame[2].
    virtual void SaveBinaryState(StreamOut &inStream) const override;
};

struct MuscleJointCoupling
{
    float mBlend;
    float mBudgetBlend;
    uint32 mMode;
};

class JPH_EXPORT MuscleTreeConstraint final : public Constraint
{
public:
    JPH_OVERRIDE_NEW_DELETE
    enum class Status : uint32 { Ready, Applied, InvalidBodies, InvalidInput, NumericalFailure };
    // PhysicsSystem must outlive this constraint. All public mutation/readback,
    // creation and destruction must be outside PhysicsSystem::Update, with
    // exclusive application-level ownership. No worker callback may submit.
    MuscleTreeConstraint(PhysicsSystem &inSystem, const MuscleTreeConstraintSettings &inSettings);
    virtual EConstraintSubType GetSubType() const override { return EConstraintSubType::User1; }
    virtual bool IsActive() const override;
    virtual void NotifyShapeChanged(const BodyID &inBodyID, Vec3Arg inDeltaCOM) override;
    virtual void ResetWarmStart() override;
    virtual void SetupVelocityConstraint(float inDeltaTime) override;
    virtual void WarmStartVelocityConstraint(float inWarmStartImpulseRatio) override;
    virtual bool SolveVelocityConstraint(float inDeltaTime) override;
    virtual bool SolvePositionConstraint(float, float) override { return false; }
    virtual void BuildIslands(uint32 inConstraintIndex, IslandBuilder &ioBuilder, BodyManager &inBodyManager) override;
    virtual uint BuildIslandSplits(LargeIslandSplitter &ioSplitter) const override;
    virtual void SaveState(StateRecorder &inStream) const override;
    virtual void RestoreState(StateRecorder &inStream) override;
    // Explicitly unsupported rather than returning incomplete base settings.
    virtual Ref<ConstraintSettings> GetConstraintSettings() const override { return nullptr; }
#ifdef JPH_DEBUG_RENDERER
    virtual void DrawConstraint(DebugRenderer *) const override { }
#endif
    // Transactional full-frame submission. Does not wake sleeping bodies:
    // caller must activate bodies explicitly after a successful submission.
    bool SubmitFrame(const std::vector<VxlMuscle::ArticulationDrive> &inDrives,
        const std::vector<MuscleJointCoupling> &inCoupling, uint64 inVersion) noexcept;
    // Convenience submission preserving current blend/mode.
    bool SubmitDrives(const std::vector<VxlMuscle::ArticulationDrive> &inDrives, uint64 inVersion) noexcept;
    Status GetStatus() const { return mStatus; }
    uint64 GetSubmittedVersion() const { return mVersion; }
    uint64 GetAppliedVersion() const { return mAppliedVersion; }
    const VxlMuscle::ArticulationDriveResult &GetLastResult() const { return mResult; }

private:
    Body *Resolve(size_t inIndex) const;
    bool BodiesValid(bool inRequireActive) const;
    void ValidateConfiguration() const;
    void Snapshot(std::vector<VxlMuscle::ArticulationLink> &outLinks,
        std::vector<VxlMuscle::ArticulationJoint> &outJoints,
        std::vector<VxlMuscle::ArticulationDrive> &ioDrives) const;
    bool Consume() noexcept;
    PhysicsSystem &mSystem;
    std::vector<BodyID> mBodies;
    std::vector<VxlMuscle::ArticulationJoint> mJoints;
    std::vector<size_t> mOrder;
    std::vector<VxlMuscle::ArticulationDrive> mDrives;
    VxlMuscle::ArticulationParameters mArticulation;
    VxlMuscle::ArticulationDriveParameters mDriveParameters;
    VxlMuscle::ArticulationDriveResult mResult;
    size_t mRoot = 0;
    float mDeltaTime = 0;
    bool mConsumed = true;
    uint64 mVersion = 0, mAppliedVersion = 0;
    Status mStatus = Status::Ready;
};
JPH_NAMESPACE_END
