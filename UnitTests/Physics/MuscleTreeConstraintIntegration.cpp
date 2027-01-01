// Native integration tests: real Jolt bodies, solver lifecycle and PhysicsSystem jobs.
// Engineering test values below are not claimed to be reference runtime parameters.
#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/LargeIslandSplitter.h>
#include <atomic>
#include <algorithm>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/StateRecorderImpl.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>
#include <Jolt/Physics/Body/BodyAccess.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/MuscleTreeConstraint.h>
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <limits>

using namespace JPH;
namespace M = VxlMuscle;
static int checks = 0;
static void Check(bool ok, const char *name)
{
    if (!ok) throw std::runtime_error(name);
    ++checks;
}
static bool Near(Vec3Arg a, Vec3Arg b, float eps=2.e-5f) { return (a-b).Length() < eps; }
static Vec3 V(const M::Vector &v) { return Vec3(v[0],v[1],v[2]); }
static M::Vector A(Vec3Arg v) { return {v.GetX(),v.GetY(),v.GetZ()}; }
static M::Frame Frame(QuatArg q)
{
    return {A(q*Vec3::sAxisX()),A(q*Vec3::sAxisY()),A(q*Vec3::sAxisZ())};
}
#ifdef JPH_ENABLE_ASSERTS
static bool Assertion(const char *expr,const char *msg,const char *file,uint line)
{
    std::cerr << "JOLT ASSERT " << file << ':' << line << ' ' << expr << ' ' << (msg?msg:"") << '\n';
    std::abort(); // Never swallow a Jolt assertion in integration tests.
}
#endif
class Broad final : public BroadPhaseLayerInterface
{
public:
    uint GetNumBroadPhaseLayers() const override { return 1; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer) const override { return BroadPhaseLayer(0); }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char *GetBroadPhaseLayerName(BroadPhaseLayer) const override { return "test"; }
#endif
};
class BroadFilter final : public ObjectVsBroadPhaseLayerFilter
{
public: bool ShouldCollide(ObjectLayer,BroadPhaseLayer) const override { return true; }
};
class PairFilter final : public ObjectLayerPairFilter
{
public:
    // Layer 0: test dynamic bodies; layer 1: test static floor only.
    bool ShouldCollide(ObjectLayer a,ObjectLayer b) const override { return (a==0 && b==1) || (a==1 && b==0); }
};
struct World
{
    Broad broad;
    BroadFilter broadFilter;
    PairFilter pairFilter;
    TempAllocatorImpl temp{8*1024*1024};
    JobSystemSingleThreaded jobs{cMaxPhysicsJobs};
    PhysicsSystem system;
    World()
    {
        system.Init(512,0,2048,2048,broad,broadFilter,pairFilter);
        system.SetGravity(Vec3::sZero());
    }
    BodyID BodyAt(RVec3Arg pos,QuatArg orientation,QuatArg inertiaRotation,
        float mass=2,Vec3 principal=Vec3(2,3,4))
    {
        BodyCreationSettings s(new BoxShape(Vec3(.1f,.2f,.3f)),pos,orientation,EMotionType::Dynamic,0);
        s.mLinearDamping=0; s.mAngularDamping=0;
        s.mOverrideMassProperties=EOverrideMassProperties::MassAndInertiaProvided;
        s.mMassPropertiesOverride.mMass=mass;
        const Mat44 r=Mat44::sRotation(inertiaRotation);
        s.mMassPropertiesOverride.mInertia=r*Mat44::sScale(principal)*r.Transposed();
        return system.GetBodyInterface().CreateAndAddBody(s,EActivation::Activate);
    }
    void Step(float dt=.01f)
    {
        Check(system.Update(dt,1,&temp,&jobs)==EPhysicsUpdateError::None,"PhysicsSystem::Update");
    }
};
struct Pair
{
    World world;
    BodyID ids[2];
    MuscleTreeConstraintSettings settings;
    Ref<MuscleTreeConstraint> muscle;
    Pair(M::ArticulationJoint::Kind kind=M::ArticulationJoint::Kind::Ball,
        Quat orientation=Quat::sIdentity(), Quat inertia=Quat::sIdentity(), Quat frame=Quat::sIdentity())
    {
        settings.SetEmbedded();
        ids[0]=world.BodyAt(RVec3(1000,2000,-3000),orientation,inertia);
        ids[1]=world.BodyAt(RVec3(1000,2000,-3000),orientation,inertia);
        settings.mBodies={ids[0],ids[1]};
        settings.mJoints={{M::ArticulationJoint::Kind::Root,0,{},{},0,0,0},{kind,0,{},A(orientation*(frame*Vec3::sAxisZ())),0,0,0}};
        settings.mOrder={0,1};
        settings.mDrives.resize(2);
        settings.mDrives[1]={true,Frame(frame),Frame(frame),{.1f,0,0},100,20,100,100,1000,false};
        settings.mArticulation={0,1.e-7f,3,3};
        settings.mDriveParameters={0,.01f,1.e-8f,1.e-8f,1.e-5f,1.e-8f,false,2};
        muscle=new MuscleTreeConstraint(world.system,settings);
        Check(muscle->SubmitDrives(settings.mDrives,1),"initial submission");
    }
    Vec3 Spin(int k) { return world.system.GetBodyInterface().GetAngularVelocity(ids[k]); }
    void Zero()
    {
        auto &bi=world.system.GetBodyInterface();
        for (BodyID id:ids) { bi.SetAngularVelocity(id,Vec3::sZero()); bi.SetLinearVelocity(id,Vec3::sZero()); }
    }
};
static void Lifecycle()
{
    Pair p;
    {
        // Reproduce the actual rights of JobSetupVelocityConstraints.
        BodyAccess::Grant grant(BodyAccess::EAccess::None,BodyAccess::EAccess::Read);
        p.muscle->SetupVelocityConstraint(.01f);
    }
    Check(Near(p.Spin(0),Vec3::sZero()) && Near(p.Spin(1),Vec3::sZero()),"setup leaves velocities unchanged");
    p.muscle->WarmStartVelocityConstraint(0); // New output must not scale with this ratio.
    Check(p.muscle->GetStatus()==MuscleTreeConstraint::Status::Applied,"warm-start consumes output");
    Check(Near(p.Spin(1),Vec3(0,.05f,0)) && Near(p.Spin(0),Vec3(0,-.05f,0)),"analytic equal-body acceleration");
    Check(p.muscle->GetAppliedVersion()==1,"applied version");
    const Vec3 once=p.Spin(1);
    for (int i=0;i<10;++i) Check(!p.muscle->SolveVelocityConstraint(.01f),"solve does not consume twice");
    p.muscle->ResetWarmStart(); p.muscle->WarmStartVelocityConstraint(100);
    Check(Near(p.Spin(1),once),"reset/second warm-start does not rearm");
    p.muscle->SetupVelocityConstraint(.01f);
    Check(p.muscle->SolveVelocityConstraint(.01f),"next substep solve fallback");
    Check(p.Spin(1).GetY()>once.GetY(),"next substep applies again");
    auto bad=p.settings.mDrives; bad[1].strength=std::numeric_limits<float>::quiet_NaN();
    Check(!p.muscle->SubmitDrives(bad,2),"reject invalid drive");
    Check(p.muscle->GetSubmittedVersion()==1,"failed submission leaves version");
    Check(!p.muscle->SubmitDrives(p.settings.mDrives,1),"reject stale version");
    std::cout << "PASS lifecycle and transactional drive submission\n";
}
static void RotatedInertia()
{
    const Quat body=Quat::sRotation(Vec3(1,2,3).Normalized(),.7f);
    const Quat inertia=Quat::sRotation(Vec3(3,-1,2).Normalized(),.9f);
    const Quat frame=Quat::sRotation(Vec3(2,1,-1).Normalized(),-.4f);
    for (auto kind:{M::ArticulationJoint::Kind::Ball,M::ArticulationJoint::Kind::Hinge})
    {
        Pair p(kind,body,inertia,frame);
        {
            BodyLockRead lock(p.world.system.GetBodyLockInterface(),p.ids[0]);
            Check(std::abs(lock.GetBody().GetMotionProperties()->GetInertiaRotation().GetW())<.999f,"nontrivial Jolt principal inertia rotation");
        }
        p.muscle->SetupVelocityConstraint(.01f); p.muscle->WarmStartVelocityConstraint(.25f);
        const Vec3 axis=body*(frame*(kind==M::ArticulationJoint::Kind::Ball?Vec3::sAxisY():Vec3::sAxisZ()));
        Check(Near(p.Spin(1),.05f*axis),"rotated world acceleration");
        Check(Near(p.Spin(0),-.05f*axis),"rotated opposite parent acceleration");
        if (kind==M::ArticulationJoint::Kind::Ball)
        {
            const Mat44 r=Mat44::sRotation(body*inertia);
            const Vec3 expected=5.0f*(r*Mat44::sScale(Vec3(2,3,4))*r.Transposed()).Multiply3x3(axis);
            Check(Near(V(p.muscle->GetLastResult().jointTorque[1]),expected,1.e-4f),"independent world inertia torque oracle");
        }
    }
    std::cout << "PASS rotated principal inertia and nonidentity frames\n";
}
static void Replay()
{
    Pair p;
    p.muscle->SetupVelocityConstraint(.01f);
    StateRecorderImpl pending;
    p.muscle->SaveState(pending);
    p.muscle->WarmStartVelocityConstraint(1);
    const Vec3 spin=p.Spin(1);
    p.Zero(); pending.Rewind(); p.muscle->RestoreState(pending);
    Check(p.muscle->GetEnabled(),"valid pending replay remains enabled");
    Check(p.muscle->SolveVelocityConstraint(.01f),"pending replay consumes");
    Check(Near(p.Spin(1),spin),"pending replay matches output");
    StateRecorderImpl consumed;
    p.muscle->SaveState(consumed);
    auto drives=p.settings.mDrives; drives[1].target[0]=-.1f;
    Check(p.muscle->SubmitDrives(drives,2),"submit second frame");
    consumed.Rewind(); p.muscle->RestoreState(consumed);
    Check(p.muscle->GetSubmittedVersion()==1 && p.muscle->GetAppliedVersion()==1,"replay restores versions");
    Check(!p.muscle->SolveVelocityConstraint(.01f),"consumed replay does not reapply");
    Check(Near(p.Spin(1),spin),"consumed replay leaves body velocity");
    StateRecorderImpl truncated;
    p.muscle->RestoreState(truncated);
    Check(!p.muscle->GetEnabled() && p.muscle->GetStatus()==MuscleTreeConstraint::Status::InvalidInput,"truncated replay fails closed");
    std::cout << "PASS pending/consumed replay and truncated input\n";
}
static void InvalidBody()
{
    Pair p;
    auto &bi=p.world.system.GetBodyInterface();
    bi.RemoveBody(p.ids[1]);
    Check(!p.muscle->IsActive(),"removed body disables activity");
    p.muscle->SetupVelocityConstraint(.01f);
    Check(!p.muscle->SolveVelocityConstraint(.01f),"removed body no writes");
    Check(p.muscle->GetStatus()==MuscleTreeConstraint::Status::InvalidBodies,"removed body status");
    bi.DestroyBody(p.ids[1]);
    BodyID replacement=p.world.BodyAt(RVec3::sZero(),Quat::sIdentity(),Quat::sIdentity());
    Check(replacement!=p.ids[1],"replacement carries different sequence ID");
    p.muscle->SetupVelocityConstraint(.01f);
    Check(!p.muscle->SolveVelocityConstraint(.01f),"stale BodyID rejected after destruction");
    Check(Near(bi.GetAngularVelocity(replacement),Vec3::sZero()),"replacement body untouched");
    std::cout << "PASS removed/destroyed BodyID handling\n";
}
static void DynamicCoupling()
{
    const auto configure=[](Pair &p,float blend,uint32 mode)
    {
        auto &bi=p.world.system.GetBodyInterface();
        bi.SetPosition(p.ids[1],bi.GetCenterOfMassPosition(p.ids[0])+Vec3(.5f,1,.3f),EActivation::DontActivate);
        p.settings.mJoints[1].childAnchor={-.25f,-.5f,-.15f};
        p.settings.mJoints[1].blend=blend; p.settings.mJoints[1].budgetBlend=blend; p.settings.mJoints[1].mode=mode;
        p.muscle=new MuscleTreeConstraint(p.world.system,p.settings);
    };
    for (auto kind:{M::ArticulationJoint::Kind::Ball,M::ArticulationJoint::Kind::Hinge})
        for (float blend:{.4f,1.0f}) for (uint32 mode:{0U,1U,3U})
    {
        Pair submitted(kind),fresh(kind);
        configure(submitted,0,0); configure(fresh,blend,mode);
        std::vector<MuscleJointCoupling> coupling{{0,0,0},{blend,blend,mode}};
        Check(submitted.muscle->SubmitFrame(submitted.settings.mDrives,coupling,1),"dynamic coupling frame accepted");
        StateRecorderImpl saved;
        submitted.muscle->SaveState(saved);
        auto invalid=coupling; invalid[1].mBlend=-.1f;
        auto changedDrives=submitted.settings.mDrives; changedDrives[1].target[0]=-.3f;
        Check(!submitted.muscle->SubmitFrame(changedDrives,invalid,2),"negative blend rejected atomically");
        invalid[1].mBlend=1.1f;
        Check(!submitted.muscle->SubmitFrame(changedDrives,invalid,2),"blend above one rejected");
        invalid[1].mBlend=std::numeric_limits<float>::quiet_NaN();
        Check(!submitted.muscle->SubmitFrame(changedDrives,invalid,2),"NaN blend rejected");
        Check(!submitted.muscle->SubmitFrame(changedDrives,{},2),"coupling size rejected");
        Check(!submitted.muscle->SubmitFrame(changedDrives,coupling,1),"coupling stale version rejected");
        Check(submitted.muscle->GetSubmittedVersion()==1,"invalid coupling preserves live version");
        for (Pair *p:{&submitted,&fresh})
        {
            p->muscle->SetupVelocityConstraint(.01f); p->muscle->WarmStartVelocityConstraint(1);
            Check(p->muscle->GetStatus()==MuscleTreeConstraint::Status::Applied,"coupled output applied");
        }
        const auto expected=fresh.muscle->GetLastResult();
        for (int k=0;k<2;++k)
        {
            Check(Near(submitted.Spin(k),fresh.Spin(k)),"submitted coupling matches fresh configuration angular output");
            Check(Near(V(submitted.muscle->GetLastResult().delta[k].linear),V(expected.delta[k].linear)),"submitted coupling matches fresh linear output");
            Check(Near(V(submitted.muscle->GetLastResult().jointTorque[k]),V(expected.jointTorque[k])),"submitted coupling matches fresh torque");
        }
        submitted.Zero();
        const std::vector<MuscleJointCoupling> different{{0,0,0},{.2f,.2f,2}};
        Check(submitted.muscle->SubmitFrame(changedDrives,different,2),"change coupling before replay");
        saved.Rewind(); submitted.muscle->RestoreState(saved);
        Check(submitted.muscle->GetEnabled(),"coupling replay enabled");
        submitted.muscle->SetupVelocityConstraint(.01f); submitted.muscle->WarmStartVelocityConstraint(1);
        for (int k=0;k<2;++k)
            Check(Near(V(submitted.muscle->GetLastResult().jointTorque[k]),V(expected.jointTorque[k])),"replay restores coupling and drives together");
    }
    std::cout << "PASS dynamic blend/mode submission and replay (ball/hinge, partial/full coupling)\n";
}
static void PhysicsJobs()
{
    Pair p;
    auto &sys=p.world.system; auto &bi=sys.GetBodyInterface();
    PointConstraintSettings point; point.SetEmbedded();
    point.mPoint1=point.mPoint2=bi.GetCenterOfMassPosition(p.ids[0]);
    Ref<TwoBodyConstraint> hard;
    {
        BodyLockMultiWrite lock(sys.GetBodyLockInterface(),p.ids,2);
        hard=point.Create(*lock.GetBody(0),*lock.GetBody(1));
    }
    sys.AddConstraint(hard); sys.AddConstraint(p.muscle);
    bi.DeactivateBodies(p.ids,2);
    Check(!p.muscle->IsActive(),"fully sleeping tree inactive");
    Check(p.muscle->SubmitDrives(p.settings.mDrives,2),"sleeping submission accepted");
    Check(!bi.IsActive(p.ids[0]) && !bi.IsActive(p.ids[1]),"submission does not wake bodies");
    bi.ActivateBody(p.ids[0]);
    p.world.Step();
    Check(bi.IsActive(p.ids[1]),"island build wakes remaining body");
    Check(p.muscle->GetStatus()==MuscleTreeConstraint::Status::Applied,"real job pipeline applied");
    Check(Near(p.Spin(1),Vec3(0,.05f,0)),"real job pipeline applies once");
    StateRecorderImpl saved;
    sys.SaveState(saved);
    p.world.Step(); const Vec3 next=p.Spin(1);
    saved.Rewind(); Check(sys.RestoreState(saved),"whole PhysicsSystem replay restored");
    p.world.Step(); Check(Near(p.Spin(1),next),"whole-system replay deterministic output");
    Check((bi.GetCenterOfMassPosition(p.ids[0])-bi.GetCenterOfMassPosition(p.ids[1])).Length()<1.e-5f,"hard point connection retained");
    sys.RemoveConstraint(p.muscle); sys.RemoveConstraint(hard);
    std::cout << "PASS real PhysicsSystem jobs, wake propagation, hard point constraint and replay\n";
}
static void HardLimits()
{
    for (int test=0;test<3;++test)
    {
        Pair p(test==0?M::ArticulationJoint::Kind::Hinge:M::ArticulationJoint::Kind::Ball);
        auto &sys=p.world.system; auto &bi=sys.GetBodyInterface();
        Ref<HingeConstraint> hinge;
        Ref<SwingTwistConstraint> swing;
        Ref<TwoBodyConstraint> hard;
        {
            BodyLockMultiWrite lock(sys.GetBodyLockInterface(),p.ids,2);
            if (test==0)
            {
                HingeConstraintSettings h; h.SetEmbedded();
                h.mPoint1=h.mPoint2=lock.GetBody(0)->GetCenterOfMassPosition();
                h.mHingeAxis1=h.mHingeAxis2=Vec3::sAxisZ();
                h.mNormalAxis1=h.mNormalAxis2=Vec3::sAxisX();
                h.mLimitsMin=-.15f; h.mLimitsMax=.15f;
                hinge=static_cast<HingeConstraint *>(h.Create(*lock.GetBody(0),*lock.GetBody(1)));
                hard=hinge;
            }
            else
            {
                SwingTwistConstraintSettings s; s.SetEmbedded();
                s.mPosition1=s.mPosition2=lock.GetBody(0)->GetCenterOfMassPosition();
                s.mTwistAxis1=s.mTwistAxis2=Vec3::sAxisZ();
                s.mPlaneAxis1=s.mPlaneAxis2=Vec3::sAxisX();
                s.mNormalHalfConeAngle=s.mPlaneHalfConeAngle=.15f;
                s.mTwistMinAngle=-.1f; s.mTwistMaxAngle=.1f;
                swing=static_cast<SwingTwistConstraint *>(s.Create(*lock.GetBody(0),*lock.GetBody(1)));
                hard=swing;
            }
        }
        p.settings.mDrives[1].target=test==2?M::Vector{0,0,.8f}:M::Vector{.8f,0,0};
        Check(p.muscle->SubmitDrives(p.settings.mDrives,2),"limit test drive submission");
        sys.AddConstraint(hard); sys.AddConstraint(p.muscle);
        float peakAngle=0,peakLimitImpulse=0,finalAngle=0;
        for (int step=0;step<300;++step)
        {
            p.world.Step(.005f);
            Check(p.muscle->GetStatus()==MuscleTreeConstraint::Status::Applied,"muscle applied alongside hard limits");
            if (hinge!=nullptr)
            {
                finalAngle=std::abs(hinge->GetCurrentAngle());
                peakLimitImpulse=std::max(peakLimitImpulse,std::abs(hinge->GetTotalLambdaRotationLimits()));
                Check(hinge->GetMotorState()==EMotorState::Off && hinge->GetTotalLambdaMotor()==0,"hinge old motor remains off");
            }
            else
            {
                const Quat q=swing->GetRotationInConstraintSpace();
                Quat sw,tw; q.GetSwingTwist(sw,tw);
                const float swingAngle=std::acos(std::clamp((sw*Vec3::sAxisX()).GetX(),-1.0f,1.0f));
                const float twistAngle=std::abs(2*std::atan2(tw.GetX(),tw.GetW()));
                Check(swingAngle<.17f && twistAngle<.12f,"swing and twist stay within hard limit tolerance");
                finalAngle=test==2?twistAngle:swingAngle;
                peakLimitImpulse=std::max(peakLimitImpulse,test==2?std::abs(swing->GetTotalLambdaTwist()):
                    std::abs(swing->GetTotalLambdaSwingY())+std::abs(swing->GetTotalLambdaSwingZ()));
                Check(swing->GetSwingMotorState()==EMotorState::Off && swing->GetTwistMotorState()==EMotorState::Off &&
                    Near(swing->GetTotalLambdaMotor(),Vec3::sZero()),"swing/twist old motors remain off");
            }
            peakAngle=std::max(peakAngle,finalAngle);
            Check(finalAngle<(test==2?.12f:.17f),"hard angular limit bounds driven joint");
            Check((bi.GetCenterOfMassPosition(p.ids[0])-bi.GetCenterOfMassPosition(p.ids[1])).Length()<1.e-4f,"hard limit connection retained");
        }
        Check(finalAngle>(test==2?.08f:.12f) && peakAngle>.08f,"muscle reaches intended hard limit");
        Check(peakLimitImpulse>1.e-5f,"hard limit actually generates opposing impulse");
        sys.RemoveConstraint(p.muscle); sys.RemoveConstraint(hard);
    }
    std::cout << "PASS hard hinge/swing/twist limits under out-of-range muscle targets; old motors off\n";
}
class Contacts final : public ContactListener
{
public:
    std::atomic<uint> added{0},persisted{0};
    void OnContactAdded(const Body &,const Body &,const ContactManifold &,ContactSettings &) override { ++added; }
    void OnContactPersisted(const Body &,const Body &,const ContactManifold &,ContactSettings &) override { ++persisted; }
};
static void GroundContact()
{
    Pair p;
    Contacts listener;
    auto &sys=p.world.system; auto &bi=sys.GetBodyInterface();
    sys.SetContactListener(&listener); sys.SetGravity(Vec3(0,-9.81f,0));
    for (BodyID id:p.ids) bi.SetPosition(id,RVec3(0,.22f,0),EActivation::Activate);
    BodyCreationSettings floor(new BoxShape(Vec3(5,.5f,5)),RVec3(0,-.5f,0),Quat::sIdentity(),EMotionType::Static,1);
    const BodyID floorID=bi.CreateAndAddBody(floor,EActivation::DontActivate);
    PointConstraintSettings s; s.SetEmbedded(); s.mPoint1=s.mPoint2=RVec3(0,.22f,0);
    Ref<TwoBodyConstraint> point;
    {
        BodyLockMultiWrite lock(sys.GetBodyLockInterface(),p.ids,2);
        point=s.Create(*lock.GetBody(0),*lock.GetBody(1));
    }
    sys.AddConstraint(point); sys.AddConstraint(p.muscle);
    for (int i=0;i<240;++i)
    {
        p.world.Step(.005f);
        Check(p.muscle->GetStatus()==MuscleTreeConstraint::Status::Applied,"muscle applied with floor contacts");
        for (BodyID id:p.ids)
        {
            const float y=bi.GetCenterOfMassPosition(id).GetY();
            Check(std::isfinite(y) && y>.17f && y<.5f,"contact prevents fall through floor");
            Check(bi.GetLinearVelocity(id).Length()<2 && bi.GetAngularVelocity(id).Length()<5,"contact run bounded velocities");
        }
    }
    Check(listener.added.load()>0 && listener.persisted.load()>0,"real contact added and persisted callbacks");
    Check(std::abs(bi.GetLinearVelocity(p.ids[0]).GetY())<.1f,"floor supplies support against gravity");
    sys.RemoveConstraint(p.muscle); sys.RemoveConstraint(point); sys.SetContactListener(nullptr);
    bi.RemoveBody(floorID); bi.DestroyBody(floorID);
    std::cout << "PASS real floor contacts, gravity support and muscle/point coexistence\n";
}
// Test-only forwarding constraint. The final production class and its algorithm stay unchanged.
class ObservedMuscle final : public Constraint
{
public:
    Ref<MuscleTreeConstraint> inner;
    mutable std::atomic<uint> splits{0};
    std::atomic<uint> warms{0},setups{0};
    ObservedMuscle(const MuscleTreeConstraintSettings &s,MuscleTreeConstraint *m):Constraint(s),inner(m) { }
    EConstraintSubType GetSubType() const override { return EConstraintSubType::User1; }
    bool IsActive() const override { return GetEnabled() && inner->IsActive(); }
    void NotifyShapeChanged(const BodyID &id,Vec3Arg v) override { inner->NotifyShapeChanged(id,v); }
    void ResetWarmStart() override { inner->ResetWarmStart(); }
    void SetupVelocityConstraint(float dt) override { ++setups; inner->SetupVelocityConstraint(dt); }
    void WarmStartVelocityConstraint(float ratio) override { ++warms; inner->WarmStartVelocityConstraint(ratio); }
    bool SolveVelocityConstraint(float dt) override { return inner->SolveVelocityConstraint(dt); }
    bool SolvePositionConstraint(float dt,float b) override { return inner->SolvePositionConstraint(dt,b); }
    void BuildIslands(uint32 i,IslandBuilder &b,BodyManager &m) override { inner->BuildIslands(i,b,m); }
    uint BuildIslandSplits(LargeIslandSplitter &s) const override { ++splits; return inner->BuildIslandSplits(s); }
    void SaveState(StateRecorder &s) const override { Constraint::SaveState(s); inner->SaveState(s); }
    void RestoreState(StateRecorder &s) override { Constraint::RestoreState(s); inner->RestoreState(s); }
    Ref<ConstraintSettings> GetConstraintSettings() const override { return nullptr; }
#ifdef JPH_DEBUG_RENDERER
    void DrawConstraint(DebugRenderer *) const override { }
#endif
};
struct TreeSample { std::vector<Vec3> position,linear,angular; std::vector<Quat> rotation; };
static TreeSample TreeJobs(bool threaded,bool large,bool splitEnabled=true)
{
    World w;
    JobSystemThreadPool pool(cMaxPhysicsJobs,cMaxPhysicsBarriers,threaded?3:0);
    auto &sys=w.system; auto &bi=sys.GetBodyInterface();
    auto physics=sys.GetPhysicsSettings(); physics.mUseLargeIslandSplitter=splitEnabled; sys.SetPhysicsSettings(physics);
    MuscleTreeConstraintSettings s; s.SetEmbedded();
    s.mArticulation={0,1.e-7f,3,3}; s.mDriveParameters={0,.01f,1.e-8f,1.e-8f,1.e-5f,1.e-8f,false};
    std::vector<BodyID> ids;
    std::vector<Vec3> initial;
    std::vector<Ref<TwoBodyConstraint>> hard;
    std::vector<size_t> parents;
    const int count=large?131:21;
    s.mDriveParameters.authoredDriveCount=uint32_t(count);
    for (int k=0;k<count;++k)
    {
        const size_t parent=k<21?size_t(k?((k-1)/2):0):0;
        const Vec3 pos=k==0?Vec3::sZero():initial[parent]+Vec3(k%2?.45f:-.35f,.5f,.1f);
        ids.push_back(w.BodyAt(RVec3(pos),Quat::sIdentity(),Quat::sIdentity()));
        initial.push_back(pos); parents.push_back(parent);
        if (k>0)
        {
            PointConstraintSettings point; point.SetEmbedded();
            point.mPoint1=point.mPoint2=RVec3(.5f*(initial[parent]+pos));
            const BodyID pair[]={ids[parent],ids[k]};
            BodyLockMultiWrite lock(sys.GetBodyLockInterface(),pair,2);
            hard.push_back(point.Create(*lock.GetBody(0),*lock.GetBody(1)));
            sys.AddConstraint(hard.back());
        }
        if (k<21)
        {
            s.mBodies.push_back(ids.back()); s.mOrder.push_back(size_t(k));
            s.mJoints.push_back({k==0?M::ArticulationJoint::Kind::Root:M::ArticulationJoint::Kind::Ball,
                parent,k==0?M::Vector{}:A(.5f*(initial[parent]-pos)),{},.4f,.4f,0});
            s.mDrives.push_back(k==0?M::ArticulationDrive{}:M::ArticulationDrive{true,Frame(Quat::sIdentity()),Frame(Quat::sIdentity()),
                {.03f*(k%2?1:-1),.02f,-.01f},100,20,100,100,1000,false});
        }
    }
    Ref<MuscleTreeConstraint> muscle=new MuscleTreeConstraint(sys,s);
    Check(muscle->SubmitDrives(s.mDrives,1),"21-body tree submission");
    Ref<ObservedMuscle> observed=new ObservedMuscle(s,muscle);
    sys.AddConstraint(observed);
    bi.DeactivateBodies(ids.data(),int(ids.size())); bi.ActivateBody(ids[0]);
    const auto step=[&]()
    {
        Check(sys.Update(.001f,1,&w.temp,threaded?static_cast<JobSystem *>(&pool):&w.jobs)==EPhysicsUpdateError::None,"tree PhysicsSystem update");
        Check(muscle->GetStatus()==MuscleTreeConstraint::Status::Applied,"21-body multi-drive output applied");
    };
    for (int i=0;i<12;++i) step();
    Check(observed->setups.load()==12 && observed->warms.load()==12,"tree setup/warm-start exactly once per update");
    Check((observed->splits.load()>0)==(large && splitEnabled),"large-island split callback actually exercised");
    if (large) Check(hard.size()+1>=LargeIslandSplitter::cLargeIslandTreshold,"large island exceeds contact-plus-constraint threshold");
    float torque=0;
    for (size_t k=1;k<21;++k) torque+=V(muscle->GetLastResult().jointTorque[k]).Length();
    Check(torque>1.e-3f,"multiple joint drives produce nonzero torque");
    for (size_t k=0;k<ids.size();++k)
    {
        Check(bi.IsActive(ids[k]),"tree and peripheral bodies awake");
        Check(std::isfinite(bi.GetAngularVelocity(ids[k]).LengthSq()) && std::isfinite(bi.GetLinearVelocity(ids[k]).LengthSq()),"tree velocities finite");
        if (k>0)
        {
            const Vec3 p1=Vec3(bi.GetCenterOfMassPosition(ids[parents[k]]))+bi.GetRotation(ids[parents[k]])*(.5f*(initial[k]-initial[parents[k]]));
            const Vec3 p2=Vec3(bi.GetCenterOfMassPosition(ids[k]))+bi.GetRotation(ids[k])*(.5f*(initial[parents[k]]-initial[k]));
            Check((p1-p2).Length()<.002f,"branched tree hard anchor error bounded");
        }
    }
    StateRecorderImpl saved; sys.SaveState(saved); step();
    TreeSample result;
    for (BodyID id:ids)
    {
        result.position.push_back(Vec3(bi.GetCenterOfMassPosition(id)));
        result.linear.push_back(bi.GetLinearVelocity(id)); result.angular.push_back(bi.GetAngularVelocity(id));
    }
    saved.Rewind(); Check(sys.RestoreState(saved),"tree world replay restores"); step();
    for (size_t k=0;k<ids.size();++k)
    {
        Check(Near(Vec3(bi.GetCenterOfMassPosition(ids[k])),result.position[k]),"tree replay position");
        Check(Near(bi.GetLinearVelocity(ids[k]),result.linear[k]),"tree replay linear velocity");
        Check(Near(bi.GetAngularVelocity(ids[k]),result.angular[k]),"tree replay angular velocity");
    }
    sys.RemoveConstraint(observed); for (auto &c:hard) sys.RemoveConstraint(c);
    return result;
}
static void BranchedTreeAndThreads()
{
    for (bool large:{false,true})
    {
        const auto single=TreeJobs(false,large), threaded=TreeJobs(true,large);
        for (size_t k=0;k<single.position.size();++k)
        {
            Check(Near(single.position[k],threaded.position[k]),"single/threaded positions agree");
            Check(Near(single.linear[k],threaded.linear[k]),"single/threaded linear velocities agree");
            Check(Near(single.angular[k],threaded.angular[k]),"single/threaded angular velocities agree");
        }
        if (large)
        {
            const auto unsplit=TreeJobs(true,true,false);
            float maxPosition=0,maxVelocity=0;
            for (size_t k=0;k<unsplit.position.size();++k)
            {
                maxPosition=std::max(maxPosition,(unsplit.position[k]-threaded.position[k]).Length());
                maxVelocity=std::max(maxVelocity,(unsplit.linear[k]-threaded.linear[k]).Length());
            }
            // Split order changes iterative hard-constraint convergence. This is a bounded-difference check, not equivalence.
            Check(maxPosition<.002f && maxVelocity<.02f,"split/unsplit short-run bounded difference");
            std::cout << "INFO split/unsplit max position=" << maxPosition << " max linear velocity=" << maxVelocity << '\n';
        }
    }
    std::cout << "PASS real 21-body/20-joint branched tree, 3-worker pool, replay and observed large-island split\n";
}
static TreeSample MixedTreeJobs(bool threaded)
{
    World w;
    JobSystemThreadPool pool(cMaxPhysicsJobs,cMaxPhysicsBarriers,threaded?3:0);
    auto &sys=w.system; auto &bi=sys.GetBodyInterface();
    MuscleTreeConstraintSettings s; s.SetEmbedded();
    s.mArticulation={0,1.e-7f,3,3}; s.mDriveParameters={0,.01f,1.e-8f,1.e-8f,1.e-5f,1.e-8f,false,21};
    std::vector<Vec3> initial,parentAnchor,childAnchor;
    std::vector<Quat> orientation;
    std::vector<Ref<TwoBodyConstraint>> hard;
    std::vector<Ref<HingeConstraint>> hinges(21);
    for (size_t k=0;k<21;++k)
    {
        const size_t parent=k?(k-1)/2:0;
        const Vec3 pos=k?initial[parent]+Vec3(k%2?.45f:-.35f,.5f,.1f):Vec3(10,-5,3);
        const Quat q=Quat::sRotation(Vec3(1+float(k%3),2,-1).Normalized(),.2f+.031f*float(k));
        const Quat ir=Quat::sRotation(Vec3(2,-1,1+float(k%4)).Normalized(),.35f+.017f*float(k));
        const float mass=1+.23f*float(k);
        const Vec3 principal(.8f+.07f*float(k),1.4f+.09f*float(k),2.2f+.11f*float(k));
        const BodyID id=w.BodyAt(RVec3(pos),q,ir,mass,principal);
        s.mBodies.push_back(id); s.mOrder.push_back(k); initial.push_back(pos); orientation.push_back(q);
        {
            BodyLockRead lock(sys.GetBodyLockInterface(),id);
            const auto *mp=lock.GetBody().GetMotionProperties();
            Check(std::abs(1/mp->GetInverseMass()-mass)<1.e-5f,"mixed tree actual heterogeneous mass");
            Check(std::abs(lock.GetBody().GetRotation().GetW())<.999f,"mixed tree actual nonidentity body rotation");
            const Vec3 inv=mp->GetInverseInertiaDiagonal();
            const Mat44 actualR=Mat44::sRotation(mp->GetInertiaRotation()), expectedR=Mat44::sRotation(ir);
            const Mat44 actual=actualR*Mat44::sScale(Vec3(1/inv.GetX(),1/inv.GetY(),1/inv.GetZ()))*actualR.Transposed();
            const Mat44 expected=expectedR*Mat44::sScale(principal)*expectedR.Transposed();
            for (Vec3 axis:{Vec3::sAxisX(),Vec3::sAxisY(),Vec3::sAxisZ()})
                Check(Near(actual.Multiply3x3(axis),expected.Multiply3x3(axis),2.e-5f),"mixed tree actual rotated inertia tensor");
            Check(std::abs(mp->GetInertiaRotation().GetW())<.999f,"mixed tree nonidentity principal inertia frame");
        }
        if (k==0)
        {
            s.mJoints.push_back({M::ArticulationJoint::Kind::Root,0,{},{},0,0,0});
            s.mDrives.push_back({}); parentAnchor.push_back(Vec3::sZero()); childAnchor.push_back(Vec3::sZero());
            continue;
        }
        const bool hinge=k%2==0;
        const Vec3 anchor=.5f*(initial[parent]+pos);
        const Quat frame=Quat::sRotation(Vec3(1,1+float(k%3),2).Normalized(),.3f+.021f*float(k));
        const Quat parentLocal=orientation[parent].Conjugated()*frame, childLocal=q.Conjugated()*frame;
        const Vec3 pa=orientation[parent].Conjugated()*(anchor-initial[parent]),ca=q.Conjugated()*(anchor-pos);
        parentAnchor.push_back(pa); childAnchor.push_back(ca);
        s.mJoints.push_back({hinge?M::ArticulationJoint::Kind::Hinge:M::ArticulationJoint::Kind::Ball,
            parent,A(ca),A(frame*Vec3::sAxisZ()),.4f,.4f,0});
        s.mDrives.push_back({true,Frame(parentLocal),Frame(childLocal),
            {.05f*(k%3?1:-1),hinge?0.0f:.02f,hinge?0.0f:-.015f},100,20,100,100,1000,false});
        const BodyID pair[]={s.mBodies[parent],id};
        BodyLockMultiWrite lock(sys.GetBodyLockInterface(),pair,2);
        if (hinge)
        {
            HingeConstraintSettings h; h.SetEmbedded(); h.mPoint1=h.mPoint2=RVec3(anchor);
            h.mHingeAxis1=h.mHingeAxis2=frame*Vec3::sAxisZ();
            h.mNormalAxis1=h.mNormalAxis2=frame*Vec3::sAxisX(); h.mLimitsMin=-.2f; h.mLimitsMax=.2f;
            hinges[k]=static_cast<HingeConstraint *>(h.Create(*lock.GetBody(0),*lock.GetBody(1)));
            const auto &c=*hinges[k];
            Check(Near(c.GetLocalSpacePoint1(),pa) && Near(c.GetLocalSpacePoint2(),ca),"mixed hinge actual COM anchors");
            Check(Near(c.GetLocalSpaceHingeAxis1(),parentLocal*Vec3::sAxisZ()) &&
                Near(c.GetLocalSpaceHingeAxis2(),childLocal*Vec3::sAxisZ()),"hard hinge axes agree with muscle frame Z");
            Check(Near(c.GetLocalSpaceNormalAxis1(),parentLocal*Vec3::sAxisX()) &&
                Near(c.GetLocalSpaceNormalAxis2(),childLocal*Vec3::sAxisX()),"hard hinge normals agree with muscle frame X");
            hard.emplace_back(hinges[k].GetPtr());
        }
        else
        {
            PointConstraintSettings p; p.SetEmbedded(); p.mPoint1=p.mPoint2=RVec3(anchor);
            Ref<PointConstraint> point=static_cast<PointConstraint *>(p.Create(*lock.GetBody(0),*lock.GetBody(1)));
            Check(Near(point->GetLocalSpacePoint1(),pa) && Near(point->GetLocalSpacePoint2(),ca),"mixed ball actual COM anchors");
            hard.emplace_back(point.GetPtr());
        }
    }
    for (auto &c:hard) sys.AddConstraint(c);
    Ref<MuscleTreeConstraint> muscle=new MuscleTreeConstraint(sys,s);
    Check(muscle->SubmitDrives(s.mDrives,1),"mixed tree full drive submission");
    Ref<ObservedMuscle> observed=new ObservedMuscle(s,muscle); sys.AddConstraint(observed);
    bi.DeactivateBodies(s.mBodies.data(),21); bi.ActivateBody(s.mBodies[0]);
    float peakAnchor=0,peakAxis=0,ballTorque=0,hingeTorque=0;
    uint steps=0;
    const auto step=[&]()
    {
        Check(sys.Update(.002f,1,&w.temp,threaded?static_cast<JobSystem *>(&pool):&w.jobs)==EPhysicsUpdateError::None,"mixed tree actual update");
        ++steps;
        Check(muscle->GetStatus()==MuscleTreeConstraint::Status::Applied,"mixed tree applied");
        Check(observed->setups.load()==steps && observed->warms.load()==steps,"mixed tree one setup/warm-start per substep");
        for (size_t k=0;k<21;++k)
        {
            const BodyID id=s.mBodies[k];
            Check(bi.IsActive(id),"mixed tree wake propagation");
            Check(std::isfinite(bi.GetLinearVelocity(id).LengthSq()) && bi.GetLinearVelocity(id).Length()<20 &&
                std::isfinite(bi.GetAngularVelocity(id).LengthSq()) && bi.GetAngularVelocity(id).Length()<20,"mixed tree finite bounded velocities");
            if (!k) continue;
            const size_t parent=(k-1)/2;
            const Quat pq=bi.GetRotation(s.mBodies[parent]),cq=bi.GetRotation(id);
            const Vec3 a=Vec3(bi.GetCenterOfMassPosition(s.mBodies[parent]))+pq*parentAnchor[k];
            const Vec3 b=Vec3(bi.GetCenterOfMassPosition(id))+cq*childAnchor[k];
            const float error=(a-b).Length(); peakAnchor=std::max(peakAnchor,error);
            Check(error<.002f,"mixed tree anchor error bounded every step");
            const float torque=V(muscle->GetLastResult().jointTorque[k]).Length();
            if (hinges[k]!=nullptr)
            {
                const auto &h=*hinges[k]; hingeTorque=std::max(hingeTorque,torque);
                const float axisError=(pq*h.GetLocalSpaceHingeAxis1()-cq*h.GetLocalSpaceHingeAxis2()).Length();
                peakAxis=std::max(peakAxis,axisError);
                Check(axisError<.002f,"mixed tree hard hinge axes remain aligned");
                Check(h.GetMotorState()==EMotorState::Off && h.GetTotalLambdaMotor()==0,"mixed tree no old hinge motor impulse");
                M::Frame parentFrame,childFrame;
                for (int c=0;c<3;++c)
                {
                    parentFrame[c]=A(pq*V(s.mDrives[k].parentLocalFrame[c]));
                    childFrame[c]=A(cq*V(s.mDrives[k].childLocalFrame[c]));
                }
                const float angle=M::HingeAngle(parentFrame,childFrame);
                Check(std::abs(angle-h.GetCurrentAngle())<2.e-5f,"muscle hinge coordinate agrees with hard hinge angle");
                Check(std::abs(h.GetCurrentAngle())<.22f,"mixed tree hard hinge angular bounds");
            }
            else ballTorque=std::max(ballTorque,torque);
        }
    };
    for (int i=0;i<120;++i) step();
    Check(ballTorque>1.e-3f && hingeTorque>1.e-3f,"both ball and hinge muscles actually driven");
    StateRecorderImpl saved; sys.SaveState(saved);
    for (int i=0;i<8;++i) step();
    TreeSample result;
    for (BodyID id:s.mBodies)
    {
        result.position.push_back(Vec3(bi.GetCenterOfMassPosition(id))); result.linear.push_back(bi.GetLinearVelocity(id));
        result.angular.push_back(bi.GetAngularVelocity(id)); result.rotation.push_back(bi.GetRotation(id));
    }
    saved.Rewind(); Check(sys.RestoreState(saved),"mixed tree world replay restore");
    for (int i=0;i<8;++i) step();
    for (size_t k=0;k<21;++k)
    {
        const BodyID id=s.mBodies[k];
        Check(Near(Vec3(bi.GetCenterOfMassPosition(id)),result.position[k]),"mixed replay position");
        Check(Near(bi.GetLinearVelocity(id),result.linear[k]),"mixed replay linear velocity");
        Check(Near(bi.GetAngularVelocity(id),result.angular[k]),"mixed replay angular velocity");
        for (Vec3 axis:{Vec3::sAxisX(),Vec3::sAxisY(),Vec3::sAxisZ()})
            Check(Near(bi.GetRotation(id)*axis,result.rotation[k]*axis),"mixed replay rotation");
    }
    sys.RemoveConstraint(observed); for (auto &c:hard) sys.RemoveConstraint(c);
    std::cout << "INFO mixed " << (threaded?"threaded":"single") << " peak anchor=" << peakAnchor << " peak hinge axis=" << peakAxis << '\n';
    return result;
}
static void MixedTreeAndThreads()
{
    const auto single=MixedTreeJobs(false),threaded=MixedTreeJobs(true);
    for (size_t k=0;k<21;++k)
    {
        Check(Near(single.position[k],threaded.position[k]),"mixed single/threaded positions");
        Check(Near(single.linear[k],threaded.linear[k]),"mixed single/threaded linear velocities");
        Check(Near(single.angular[k],threaded.angular[k]),"mixed single/threaded angular velocities");
        for (Vec3 axis:{Vec3::sAxisX(),Vec3::sAxisY(),Vec3::sAxisZ()})
            Check(Near(single.rotation[k]*axis,threaded.rotation[k]*axis),"mixed single/threaded rotations");
    }
    std::cout << "PASS heterogeneous rotated 21-body tree, 10 ball/10 hinge joints, motors off, 3-worker comparison and 8-step replay\n";
}
int main()
{
    RegisterDefaultAllocator();
    JPH_IF_ENABLE_ASSERTS(AssertFailed=Assertion;)
    Factory::sInstance=new Factory(); RegisterTypes();
    int code=0;
    try
    {
        Lifecycle(); RotatedInertia(); Replay(); InvalidBody(); DynamicCoupling(); PhysicsJobs();
        HardLimits(); GroundContact(); BranchedTreeAndThreads(); MixedTreeAndThreads();
        std::cout << "PASS " << checks << " native muscle integration checks\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << "FAIL after " << checks << " checks: " << e.what() << '\n'; code=1;
    }
    UnregisterTypes(); delete Factory::sInstance; Factory::sInstance=nullptr;
    return code;
}
