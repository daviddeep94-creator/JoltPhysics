#include <Jolt/Jolt.h>
#include "MuscleTreeConstraint.h"
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>
#include <Jolt/Physics/Body/MotionProperties.h>
#include <Jolt/Physics/IslandBuilder.h>
#include <Jolt/Physics/LargeIslandSplitter.h>
#include <Jolt/Physics/StateRecorder.h>
#include <limits>

JPH_NAMESPACE_BEGIN
namespace
{
using namespace VxlMuscle;
VxlMuscle::Vector ToVector(Vec3Arg v) { return {v.GetX(),v.GetY(),v.GetZ()}; }
Vec3 ToVec3(const VxlMuscle::Vector &v) { return Vec3(v[0],v[1],v[2]); }
Frame RotateFrame(QuatArg q, const Frame &f)
{
    return {ToVector(q*ToVec3(f[0])),ToVector(q*ToVec3(f[1])),ToVector(q*ToVec3(f[2]))};
}
void ValidateDrives(const std::vector<ArticulationDrive> &drives,
    const std::vector<ArticulationJoint> &joints, const ArticulationDriveParameters &p)
{
    if (drives.size()!=joints.size() || p.useRdr2Lazy)
        throw std::invalid_argument("Invalid muscle frame or unsupported Lazy path");
    RequireNonNegative(p.crossingThreshold); RequireNonNegative(p.hingeResponseFloor);
    RequireNonNegative(p.responseAbsoluteFloor); RequireNonNegative(p.responseRelativeTolerance);
    RequireFinite(p.budgetDenominatorFloor); RequireFinite(p.swingSingularFloor);
    if (p.budgetDenominatorFloor<=0 || p.swingSingularFloor<=0)
        throw std::invalid_argument("Invalid muscle thresholds");
    for (size_t k=0;k<drives.size();++k)
    {
        const auto &d=drives[k];
        RequireFinite(joints[k].blend);
        RequireFinite(joints[k].budgetBlend);
        if (joints[k].blend<0 || joints[k].blend>1 || joints[k].budgetBlend<0 || joints[k].budgetBlend>1)
            throw std::invalid_argument("Muscle coupling/budget blend outside [0,1]");
        if (joints[k].kind==ArticulationJoint::Kind::Root)
        {
            if (d.enabled) throw std::invalid_argument("Root muscle must be disabled");
            continue;
        }
        ValidateFrame(d.parentLocalFrame); ValidateFrame(d.childLocalFrame);
        ArticDetail::Finite(d.target); RequireNonNegative(d.strength); RequireNonNegative(d.damping);
        TorqueBudget(d.swingBaseBudget,joints[k].budgetBlend,p.budgetDenominatorFloor,d.cap);
        TorqueBudget(d.twistBaseBudget,joints[k].budgetBlend,p.budgetDenominatorFloor,d.cap);
    }
}
void WriteDrive(StateRecorder &s,const ArticulationDrive &d)
{
    s.Write(d.enabled);
    for (const auto &v:d.parentLocalFrame) s.Write(v);
    for (const auto &v:d.childLocalFrame) s.Write(v);
    s.Write(d.target); s.Write(d.strength); s.Write(d.damping);
    s.Write(d.swingBaseBudget); s.Write(d.twistBaseBudget); s.Write(d.cap); s.Write(d.unlimitedTwist);
}
void ReadDrive(StateRecorder &s,ArticulationDrive &d)
{
    s.Read(d.enabled);
    for (auto &v:d.parentLocalFrame) s.Read(v);
    for (auto &v:d.childLocalFrame) s.Read(v);
    s.Read(d.target); s.Read(d.strength); s.Read(d.damping);
    s.Read(d.swingBaseBudget); s.Read(d.twistBaseBudget); s.Read(d.cap); s.Read(d.unlimitedTwist);
}
}

void MuscleTreeConstraintSettings::SaveBinaryState(StreamOut &) const
{
    throw std::logic_error("MuscleTreeConstraint configuration serialization is not supported");
}

MuscleTreeConstraint::MuscleTreeConstraint(PhysicsSystem &system,const MuscleTreeConstraintSettings &s)
    : Constraint(s),mSystem(system),mBodies(s.mBodies),mJoints(s.mJoints),mOrder(s.mOrder),
      mDrives(s.mDrives),mArticulation(s.mArticulation),mDriveParameters(s.mDriveParameters)
{
    if (mBodies.empty() || mBodies.size()>size_t(std::numeric_limits<int>::max()) ||
        mJoints.size()!=mBodies.size() || mOrder.size()!=mBodies.size())
        throw std::invalid_argument("Invalid muscle tree dimensions");
    for (size_t k=0;k<mBodies.size();++k)
    {
        if (mBodies[k].IsInvalid()) throw std::invalid_argument("Invalid muscle body ID");
        for (size_t p=0;p<k;++p) if (mBodies[p]==mBodies[k])
            throw std::invalid_argument("Duplicate muscle body ID");
        if (mJoints[k].kind==VxlMuscle::ArticulationJoint::Kind::Root) mRoot=k;
    }
    BodyLockMultiRead lock(system.GetBodyLockInterface(),mBodies.data(),int(mBodies.size()));
    ValidateConfiguration();
    mResult.jointTorque.resize(mBodies.size()); mResult.delta.resize(mBodies.size());
}

Body *MuscleTreeConstraint::Resolve(size_t k) const
{
    return mSystem.GetBodyLockInterfaceNoLock().TryGetBody(mBodies[k]);
}

bool MuscleTreeConstraint::BodiesValid(bool requireActive) const
{
    for (size_t k=0;k<mBodies.size();++k)
    {
        const Body *b=Resolve(k);
        if (!b || !b->IsRigidBody() || !b->IsDynamic() || !b->IsInBroadPhase() || (requireActive && !b->IsActive()))
            return false;
    }
    return true;
}

bool MuscleTreeConstraint::IsActive() const
{
    if (!GetEnabled() || !BodiesValid(false)) return false;
    for (size_t k=0;k<mBodies.size();++k) if (Resolve(k)->IsActive()) return true;
    return false;
}

void MuscleTreeConstraint::Snapshot(std::vector<VxlMuscle::ArticulationLink> &links,
    std::vector<VxlMuscle::ArticulationJoint> &joints,std::vector<VxlMuscle::ArticulationDrive> &drives) const
{
    using namespace VxlMuscle;
    if (!BodiesValid(false)) throw std::invalid_argument("Muscle body removed or not dynamic/in world");
    links.resize(mBodies.size()); joints=mJoints;
    const RVec3 origin=Resolve(mRoot)->GetCenterOfMassPosition();
    const Frame identity=ArticDetail::Identity();
    for (size_t k=0;k<mBodies.size();++k)
    {
        const Body *b=Resolve(k); const MotionProperties *mp=b->GetMotionProperties();
        if (mp->GetAllowedDOFs()!=EAllowedDOFs::All)
            throw std::invalid_argument("Muscle tree requires all six body DOFs");
        const float invMass=mp->GetInverseMass(); const VxlMuscle::Vector invI=ToVector(mp->GetInverseInertiaDiagonal());
        RequireFinite(invMass);
        if (invMass<=0) throw std::invalid_argument("Muscle tree requires positive inverse mass");
        for (float v:invI) if (!std::isfinite(v) || v<=0)
            throw std::invalid_argument("Muscle tree requires positive inverse inertia");
        const Quat inertia=mp->GetInertiaRotation();
        const Frame columns=RotateFrame(b->GetRotation()*inertia,identity);
        links[k]={ArticDetail::Transpose(columns),ToVector(Vec3(b->GetCenterOfMassPosition()-origin)),
            CheckedFloat(1.0/double(invMass)),{CheckedFloat(1.0/double(invI[0])),CheckedFloat(1.0/double(invI[1])),CheckedFloat(1.0/double(invI[2]))}};
        if (joints[k].kind==ArticulationJoint::Kind::Root) continue;
        joints[k].childAnchor=ToVector(inertia.Conjugated()*ToVec3(mJoints[k].childAnchor));
        const size_t parent=joints[k].parent;
        if (parent>=mBodies.size()) throw std::invalid_argument("Invalid muscle parent");
        const Quat parentInertia=Resolve(parent)->GetMotionProperties()->GetInertiaRotation();
        if (joints[k].kind==ArticulationJoint::Kind::Hinge)
            joints[k].worldAxis=ToVector(b->GetRotation()*ToVec3(drives[k].childLocalFrame[2]));
        drives[k].parentLocalFrame=RotateFrame(parentInertia.Conjugated(),drives[k].parentLocalFrame);
        drives[k].childLocalFrame=RotateFrame(inertia.Conjugated(),drives[k].childLocalFrame);
    }
}

void MuscleTreeConstraint::ValidateConfiguration() const
{
    ValidateDrives(mDrives,mJoints,mDriveParameters);
    std::vector<VxlMuscle::ArticulationLink> links;
    std::vector<VxlMuscle::ArticulationJoint> joints;
    auto drives=mDrives;
    Snapshot(links,joints,drives);
    VxlMuscle::MuscleArticulation tree(links,joints,mOrder,mArticulation);
}

bool MuscleTreeConstraint::SubmitFrame(const std::vector<VxlMuscle::ArticulationDrive> &drives,
    const std::vector<MuscleJointCoupling> &coupling,uint64 version) noexcept
{
    try
    {
        if (version<=mVersion || coupling.size()!=mJoints.size()) return false;
        auto joints=mJoints;
        for (size_t k=0;k<joints.size();++k)
        {
            joints[k].blend=coupling[k].mBlend;
            joints[k].budgetBlend=coupling[k].mBudgetBlend;
            joints[k].mode=coupling[k].mMode;
        }
        ValidateDrives(drives,joints,mDriveParameters);
        auto next=drives;
        // All allocations and validation finish before either live vector changes.
        mDrives.swap(next); mJoints.swap(joints); mVersion=version; mStatus=Status::Ready;
        return true;
    }
    catch (...) { return false; }
}

bool MuscleTreeConstraint::SubmitDrives(const std::vector<VxlMuscle::ArticulationDrive> &drives,uint64 version) noexcept
{
    try
    {
        if (version<=mVersion) return false;
        ValidateDrives(drives,mJoints,mDriveParameters);
        auto next=drives; // allocation before modifying live state
        mDrives.swap(next); mVersion=version; mStatus=Status::Ready;
        return true;
    }
    catch (...) { return false; }
}

void MuscleTreeConstraint::SetupVelocityConstraint(float dt)
{
    // No velocity reads here: this stage can overlap ApplyGravity.
    mDeltaTime=dt; mConsumed=false; mStatus=Status::Ready;
}
void MuscleTreeConstraint::ResetWarmStart()
{
    // There is no historical muscle lambda to discard. Do not re-arm the step.
}
void MuscleTreeConstraint::WarmStartVelocityConstraint(float)
{
    // New per-substep output, not a recycled/scaled warm-start impulse.
    Consume();
}
bool MuscleTreeConstraint::SolveVelocityConstraint(float) { return Consume(); }

bool MuscleTreeConstraint::Consume() noexcept
{
    using namespace VxlMuscle;
    if (mConsumed) return false;
    mConsumed=true;
    try
    {
        if (!GetEnabled() || !BodiesValid(true)) { mStatus=Status::InvalidBodies; return false; }
        std::vector<ArticulationLink> links;
        std::vector<ArticulationJoint> joints;
        auto drives=mDrives;
        Snapshot(links,joints,drives);
        MuscleArticulation tree(links,joints,mOrder,mArticulation);
        std::vector<VxlMuscle::Vector> spin(mBodies.size());
        for (size_t k=0;k<mBodies.size();++k) spin[k]=ToVector(Resolve(k)->GetAngularVelocity());
        auto result=tree.EvaluateDrives(drives,spin,mDeltaTime,mDriveParameters);
        bool changed=false;
        // Validate every prospective write before mutating any body.
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *b=Resolve(k);
            ArticDetail::Finite(Add(ToVector(b->GetLinearVelocity()),result.delta[k].linear));
            ArticDetail::Finite(Add(spin[k],result.delta[k].angular));
            changed|=result.delta[k].linear!=VxlMuscle::Vector{} || result.delta[k].angular!=VxlMuscle::Vector{};
        }
        mResult=std::move(result);
        for (size_t k=0;k<mBodies.size();++k)
        {
            MotionProperties *mp=Resolve(k)->GetMotionProperties();
            mp->AddLinearVelocityStep(ToVec3(mResult.delta[k].linear));
            mp->AddAngularVelocityStep(ToVec3(mResult.delta[k].angular));
        }
        mAppliedVersion=mVersion; mStatus=Status::Applied;
        return changed;
    }
    catch (const std::invalid_argument &) { mStatus=Status::InvalidInput; }
    catch (...) { mStatus=Status::NumericalFailure; }
    return false;
}

void MuscleTreeConstraint::BuildIslands(uint32 index,IslandBuilder &builder,BodyManager &manager)
{
    if (!BodiesValid(false)) { mStatus=Status::InvalidBodies; return; }
    // Same update-wide body lock / activation grant as native TwoBodyConstraint.
    for (size_t k=0;k<mBodies.size();++k) if (!Resolve(k)->IsActive())
        manager.ActivateBodies(&mBodies[k],1);
    const uint32 root=Resolve(mRoot)->GetIndexInActiveBodiesInternal();
    for (size_t k=0;k<mBodies.size();++k) if (k!=mRoot)
        builder.LinkBodies(root,Resolve(k)->GetIndexInActiveBodiesInternal());
    builder.LinkConstraint(index,root,root);
}
uint MuscleTreeConstraint::BuildIslandSplits(LargeIslandSplitter &splitter) const
{
    uint split=0;
    for (size_t k=0;k<mBodies.size();++k)
        if (const Body *b=Resolve(k)) split=splitter.AssignToNonParallelSplit(b);
    return split;
}
void MuscleTreeConstraint::NotifyShapeChanged(const BodyID &id,Vec3Arg delta)
{
    using namespace VxlMuscle;
    for (size_t k=0;k<mBodies.size();++k) if (mBodies[k]==id)
        mJoints[k].childAnchor=ArticDetail::Sub(mJoints[k].childAnchor,ToVector(delta));
    // Body-local frame orientations do not change when COM translates.
}

void MuscleTreeConstraint::SaveState(StateRecorder &s) const
{
    Constraint::SaveState(s);
    s.Write(mVersion); s.Write(mAppliedVersion); s.Write(mDeltaTime); s.Write(mConsumed); s.Write(mStatus);
    for (const auto &j:mJoints) { s.Write(j.blend); s.Write(j.budgetBlend); s.Write(j.mode); }
    for (const auto &d:mDrives) WriteDrive(s,d);
    for (const auto &v:mResult.jointTorque) s.Write(v);
    for (const auto &v:mResult.delta) { s.Write(v.linear); s.Write(v.angular); }
}
void MuscleTreeConstraint::RestoreState(StateRecorder &s)
{
    Constraint::RestoreState(s);
    // Fixed topology and body IDs are configuration, not replay state.
    auto drives=mDrives; auto result=mResult; auto joints=mJoints;
    uint64 version=mVersion,applied=mAppliedVersion;
    float dt=mDeltaTime; bool consumed=mConsumed; Status status=mStatus;
    s.Read(version); s.Read(applied); s.Read(dt); s.Read(consumed); s.Read(status);
    for (auto &j:joints) { s.Read(j.blend); s.Read(j.budgetBlend); s.Read(j.mode); }
    for (auto &d:drives) ReadDrive(s,d);
    for (auto &v:result.jointTorque) s.Read(v);
    for (auto &v:result.delta) { s.Read(v.linear); s.Read(v.angular); }
    try
    {
        if (static_cast<const StreamIn &>(s).IsFailed() || s.IsEOF() || applied>version || uint32(status)>uint32(Status::NumericalFailure))
            throw std::invalid_argument("Invalid muscle replay state");
        VxlMuscle::RequireNonNegative(dt);
        if (!consumed && dt==0) throw std::invalid_argument("Invalid pending muscle timestep");
        ValidateDrives(drives,joints,mDriveParameters);
        for (const auto &v:result.jointTorque) VxlMuscle::ArticDetail::Finite(v);
        for (const auto &v:result.delta) { VxlMuscle::ArticDetail::Finite(v.linear); VxlMuscle::ArticDetail::Finite(v.angular); }
        mDrives.swap(drives); mJoints.swap(joints); mResult=std::move(result);
        mVersion=version; mAppliedVersion=applied; mDeltaTime=dt; mConsumed=consumed; mStatus=status;
    }
    catch (...) { SetEnabled(false); mConsumed=true; mStatus=Status::InvalidInput; }
}
JPH_NAMESPACE_END
