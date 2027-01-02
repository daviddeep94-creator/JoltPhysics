// Native tree muscle executor. Hard joint connections/limits remain separate.
#pragma once
#include <Jolt/Physics/Constraints/Constraint.h>
#include <Jolt/Physics/Body/BodyID.h>
#include "MuscleArticulation.h"
#include <mutex>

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
    enum class Rules : uint32 { Gta4, Rdr2 };
    // Explicit caller-sourced kv4/kv119/kv51; no locked defaults are inferred.
    bool SetRules(Rules inRules, float inDragSpeedSquaredFloor,
        float inDragConstant, float inDragLinear) noexcept;
    // PhysicsSystem must outlive this constraint. All public mutation/readback,
    // creation and destruction must be outside PhysicsSystem::Update, with
    // exclusive application-level ownership. No worker callback may submit.
    MuscleTreeConstraint(PhysicsSystem &inSystem, const MuscleTreeConstraintSettings &inSettings);
    virtual EConstraintSubType GetSubType() const override { return EConstraintSubType::User1; }
    virtual bool IsActive() const override;
    virtual void NotifyShapeChanged(const BodyID &inBodyID, Vec3Arg inDeltaCOM) override;
    virtual void ResetWarmStart() override;
    virtual void SetupVelocityConstraint(float inDeltaTime) override;
    virtual void PreparePreContact(BroadPhase &inBroadPhase) override;
    virtual void PrepareVelocitySolve() override;
    virtual bool NeedsLateIslandJoin() const override
    { return mPostIntegrationDrive && mFinishPending && mPostStage==0 && IsActive(); }
    bool FinishSleepingStep() noexcept;
    virtual void FinishVelocitySolve() override;
    virtual void WarmStartVelocityConstraint(float inWarmStartImpulseRatio) override;
    virtual bool SolveVelocityConstraint(float inDeltaTime) override;
    virtual void PreparePositionSolve() override;
    virtual bool SolvePositionConstraint(float, float) override;
    virtual void FinishPositionSolve() override;
    virtual void FinishSleepAndMoveEarly(bool inAsleep) override;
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
    // Calculate at the caller's chosen stage without writing body velocities.
    // Same exclusive ownership rules as SubmitFrame; no cached/history state is consumed.
    VxlMuscle::ArticulationDriveResult Evaluate(float inDeltaTime) const;
    // Reference post-integration articulated velocity stage; no writes.
    std::vector<VxlMuscle::ArticulationVelocity> EvaluateVelocities(float inDeltaTime,
        const std::vector<VxlMuscle::ArticulationWrench> &inRates,
        const std::vector<VxlMuscle::ArticulationWrench> *inImpulses = nullptr) const;
    std::vector<VxlMuscle::ArticulationVelocity> EvaluateImpulse(
        const std::vector<VxlMuscle::ArticulationWrench> &inImpulses,
        const std::vector<float> *inInverseMassScale = nullptr,
        const std::vector<float> *inInverseInertiaScale = nullptr) const;
    // Enable only outside Update. Free loads are consumed once before island
    // warm start; hard velocity limits iterate together with native contacts.
    bool SetPostIntegrationDrive(float inDamping, float inLinearCap, float inAngularCap,
        float inPositionCap, float inRotationCap) noexcept;
    // Snapshot/evaluate once before Jolt warm-start can alter velocities.
    bool PrepareSharedDrive(float inDeltaTime) noexcept;
    void ReleaseVelocityOwnership() noexcept;
    // Native discrete/cache geometry, or accepted CCD geometry after endpoint
    // publication. No solver lambda is used as held evidence. Worker-safe.
    static void RecordContactGeometry(const Body &a, const Body &b,
        const class ContactManifold &manifold, bool sensor, bool continuous=false) noexcept;
    static void RecordContactRejection(const Body &a, const Body &b,
        const class SubShapeID &partA, const class SubShapeID &partB, bool rejectPair) noexcept;
    // Native hierarchy filter rejection: expand only existing held descendants,
    // never reinterpret a rejected branch as a geometrically accepted contact.
    static void RecordShapeFilterRejection(const Body &a, const class Shape *shapeA, const class SubShapeID &partA,
        const Body &b, const class Shape *shapeB, const class SubShapeID &partB) noexcept;
    static void RecordContactPair(const Body &a, const Body &b) noexcept;

    // Exclusive post-Update completion. Velocity cap/damping and positional
    // pushes have already run on the complete island; never run them twice.
    bool FinishSharedStep() noexcept;
    // Position rows accumulate at a fixed solve pose; publish once in FinishPositionSolve.
    // The complete island is exclusively owned. Validate every scatter target
    // before committing any; no target may be changed between these passes.
    bool CanAccumulatePositionPush(size_t index, Vec3Arg linear, Vec3Arg angular) const noexcept;
    void AccumulatePositionPush(size_t index, Vec3Arg linear, Vec3Arg angular) noexcept;
    Vec3 GetPositionPush(size_t index) const { return mLimitPositionPush[index]; }
    Vec3 GetRotationPush(size_t index) const { return mLimitRotationPush[index]; }
    // Scatter a unit joint response to ALL links, including ancestors/siblings.
    // Must be called outside Update under exclusive application ownership.
    bool ApplyJointResponse(const std::vector<VxlMuscle::ArticulationVelocity> &response,
        float velocityImpulse, float positionImpulse) noexcept;
    // Reference connector topology, in body COM-local coordinates. Configured
    // by connector binding, never inferred from a drifting post-step pose.
    bool ConfigureReferenceJoint(size_t parent, size_t child, Vec3Arg parentAnchor,
        Vec3Arg childAnchor, const VxlMuscle::Frame &parentFrame, const VxlMuscle::Frame &childFrame,
        float lower, float upper, Vec3Arg ballLimits) noexcept;
    void ClearReferenceJoint(size_t child) noexcept;
    bool QueueExternalImpulse(size_t body, Vec3Arg linear, Vec3Arg angular) noexcept;
    bool RejoinReferenceTree() noexcept;
    // An unsuccessful native update may have partially written bodies/loads.
    // Freeze further stages until recreation or explicit state restoration.
    void MarkStepFailed(Status inStatus = Status::NumericalFailure) noexcept;
    // Opt-in diagnostics only; call outside Update. No simulation state writes.
    void TraceStage(const char *stage) const;
    bool BelongsToSystem(const PhysicsSystem &system) const { return &mSystem==&system; }
    size_t GetBodyCount() const { return mBodies.size(); }
    BodyID GetBodyID(size_t index) const { return mBodies.at(index); }
    size_t GetRootIndex() const { return mRoot; }
    bool IsSharedStepPrepared() const { return mPostIntegrationDrive && (mPostStage==1 || mPostStage==2 || mPostStage==4 || mPostStage==5); }
    bool IsSharedPositionPrepared() const { return mPostIntegrationDrive && mPostStage==6; }
    size_t GetBodyIndex(const BodyID &inID) const;
    bool MatchesJoint(size_t parent, size_t child, bool ball) const
    {
        return child < mJoints.size() && parent < mJoints.size()
            && mJoints[child].parent == parent
            && mJoints[child].kind == (ball ? VxlMuscle::ArticulationJoint::Kind::Ball : VxlMuscle::ArticulationJoint::Kind::Hinge);
    }
    Status GetStatus() const { return mStatus; }
    uint64 GetSubmittedVersion() const { return mVersion; }
    uint64 GetTopologyRevision() const { return mTopologyRevision; }
    uint64 GetAppliedVersion() const { return mAppliedVersion; }
    const VxlMuscle::ArticulationDriveResult &GetLastResult() const { return mResult; }

private:
    Body *Resolve(size_t inIndex) const;
    bool BodiesValid(bool inRequireActive) const;
    void ValidateConfiguration() const;
    void Snapshot(std::vector<VxlMuscle::ArticulationLink> &outLinks,
        std::vector<VxlMuscle::ArticulationJoint> &outJoints,
        std::vector<VxlMuscle::ArticulationDrive> &ioDrives, bool heldSolvePose=false) const;
    bool Consume() noexcept;
    void ConsumePendingImpulses();
    bool ApplyPreparedFreeMotion() noexcept;
    bool SolveSharedLimitVelocities() noexcept;
    struct ReferenceLimitRow
    {
        size_t parent,child;
        Vec3 axis;
        float over,scale,acceleration,speed;
        bool softActive;
        uint32 slot; // Stable hinge/swing=0, transverse=1, twist=2 identity.
    };
    struct HeldPoint
    {
        Vec3 local, ground, normal;
        float gap;
        uint16 age=0;
    };
    struct HeldManifold
    {
        BodyID own, other;
        uint32 ownPart=0, otherPart=0;
        uint64 ownRevision=0, otherRevision=0;
        std::vector<HeldPoint> points;
    };
    struct HeldCandidate
    {
        BodyID own, other;
        uint32 ownPart, otherPart;
        HeldPoint point;
        bool sensor=false; // Listener decision retires this identity's old held points.
        uint8 rejection=0; // 1: retire identity history; 2: reject the complete body pair.
    };
    std::mutex mHeldInputMutex;
    bool mHeldInputOpen=false; // Protected by the input mutex; derived from replay stage.
    std::vector<HeldCandidate> mHeldInput;
    std::vector<std::pair<BodyID,BodyID>> mHeldPairs;
    std::vector<HeldManifold> mHeld, mHeldScratch;
    std::vector<uint8> mTouched;
    bool mHeldPoseValid=false; // GTA4: idle fingerprint, then setup geometry until CCD finish.
    uint64 mHeldListenerIdentity=0, mHeldFilterIdentity=0;
    uint64 mHeldCollisionConfigurationRevision=0; // Configuration identity, never dereferenced.
    void ClearHeldGeometry() noexcept;
    void CommitHeldGeometry(bool continuous=false);
    void CollectReferenceLimitRows(std::vector<ReferenceLimitRow> &rows, bool hard, bool heldSolvePose=false) const;
    void PrepareReferenceSoftLimits(const VxlMuscle::MuscleArticulation &tree,
        std::vector<VxlMuscle::ArticulationWrench> &rates);
    void PrepareReferenceHardLimits(bool append=false);
    void CollectReferenceJointRows(size_t k, std::vector<ReferenceLimitRow> &rows, bool hard, bool heldSolvePose=false) const;
    bool SolveSharedLimitPositions();
    void RejoinStagedTree();
    // Build only: no body/broadphase writes and no free-load consumption. The
    // publication boundary must also own CCD registration and integration dedup.
    void StagePreContactPose();
    // Re-express staged COM velocities after rejoin. The caller supplies the
    // root delta: position pushes preserve origin velocity, rigid::moved does not
    // alter root COM velocity. Dependent links always follow rigid::join.
    void RejoinStagedVelocities(Vec3Arg inRootLinearDelta);
    void ValidateStagedPosition();
    struct LimitVelocityRow
    {
        size_t parent,child;
        Vec3 axis;
        float scale,allowance,inverseMass,lambda=0;
        std::vector<VxlMuscle::ArticulationVelocity> response;
    };
    // Unloaded moved-pose spins survive contact discovery until hard-row setup.
    std::vector<Vec3> mLimitBaseAngular, mLimitFreeAngular;
    std::vector<LimitVelocityRow> mLimitVelocityRows;
    struct LimitPositionRow
    {
        // Same fixed-pose row/order as mLimitVelocityRows; reuse its response.
        float error,lambda=0;
    };
    std::vector<LimitPositionRow> mLimitPositionRows;
    PhysicsSystem &mSystem;
    std::vector<BodyID> mBodies;
    std::vector<VxlMuscle::ArticulationJoint> mJoints;
    std::vector<size_t> mOrder;
    std::vector<VxlMuscle::ArticulationDrive> mDrives;
    VxlMuscle::ArticulationParameters mArticulation;
    VxlMuscle::ArticulationDriveParameters mDriveParameters;
    VxlMuscle::ArticulationDriveResult mResult;
    // Captured pre-move application/drag loads. World vectors; torque includes
    // the pre-move root moment. Reference begin() retains these components
    // unchanged across moved()/recentre(), then adds moved-pose gravity moments.
    std::vector<VxlMuscle::ArticulationWrench> mExternalRates;
    std::vector<VxlMuscle::ArticulationWrench> mPendingImpulses;
    // Computed beside force-only free motion, applied once after native velocity
    // iterations and before cap/damp. Includes removal of the qd0 root offset,
    // never removal/replay of native contact impulses. In-flight replay state.
    std::vector<VxlMuscle::ArticulationVelocity> mDeferredVelocity;
    // Fixed-pose row aggregates remain displacements, including after publication.
    // Cap/damp and angular-velocity conversion never change their units/content.
    std::vector<Vec3> mLimitPositionPush, mLimitRotationPush;
    struct StagedPosition
    {
        Body *body;
        // COM remains available to pose/CCD consumers; validation derives the
        // shape origin separately, before any body writes.
        RVec3 position, origin;
        Quat rotation;
        Vec3 linearDelta, angularDelta;
    };
    // Constructor-sized scratch; fully rebuilt before use, not replay state.
    std::vector<StagedPosition> mStagedPosition;
    struct BeforeMotion
    {
        // Original COM/rotation are also the explicit sweep-start geometry.
        // Never recover them from a body after pre-contact publication.
        RVec3 position = RVec3::sZero();
        Quat rotation = Quat::sIdentity();
        Vec3 linear = Vec3::sZero(), angular = Vec3::sZero();
    };
    // Reference begin() captures these BEFORE muscles, gravity and contact
    // impulses. Retained across the pre-Update / worker boundary, hence replay
    // state rather than an implicit read of the current solver velocities.
    std::vector<BeforeMotion> mBeforeMotion;
    bool mBeforeMotionValid = false;
    // Persistent early sweep start and post-early external-edit fingerprint.
    // Unlike MotionProperties' transient marker these survive Update cleanup.
    std::vector<BeforeMotion> mEarlySweep, mEarlyState;
    bool mEarlyValid = false, mUsingEarly = false;
    RVec3 mPositionRootStart = RVec3::sZero();
    // begin() only retains root vo; dependent links are resampled after rejoin.
    // Store it about the previous root COM, never about the large world origin.
    Vec3 mRootOriginLinear = Vec3::sZero();
    RVec3 mHistoryOrigin = RVec3::sZero();
    Quat mHistoryRotation = Quat::sIdentity();
    Vec3 mHistoryLinear = Vec3::sZero(), mHistoryAngular = Vec3::sZero();
    bool mOriginHistoryValid = false;
    struct ReferenceJoint
    {
        Vec3 parentAnchor=Vec3::sZero(), childAnchor=Vec3::sZero();
        Vec3 ballLimits=Vec3::sZero();
        float lower=0, upper=0;
        bool configured=false;
    };
    std::vector<ReferenceJoint> mReferenceJoints;
    size_t mRoot = 0;
    float mDeltaTime = 0;
    bool mConsumed = true;
    bool mPostIntegrationDrive = false, mFinishPending = false;
    // 0: idle/prepared, 1: free motion installed, 2: velocity iterations,
    // 3: incomplete/failed, 4: velocity finished, 5: unpublished position aggregate,
    // 6: all body writes finished before island bounds/sleep.
    // Stages are consumed once; state 3 requires explicit replay/recreation.
    uint32 mPostStage = 0;
    Rules mRules = Rules::Gta4;
    float mDragSpeedSquaredFloor = 0, mDragConstant = 0, mDragLinear = 0;
    float mGlobalDamping = 0;
    float mLinearCap = 0, mAngularCap = 0;
    float mPositionCap = 0, mRotationCap = 0; // Per-step displacement: kv559, kv588.
    // Transient diagnostic data, not simulation/replay state.
    Vec3 mTraceDriveRelative = Vec3::sZero(), mTraceDriveAxis = Vec3::sZero();
    uint64 mVersion = 0, mAppliedVersion = 0;
    uint64 mTopologyRevision = 0; // Lifetime configuration identity; never rewound.
    Status mStatus = Status::Ready;
};
JPH_NAMESPACE_END
