#include <Jolt/Jolt.h>
#include "MuscleTreeConstraint.h"
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>
#include <Jolt/Physics/Body/MotionProperties.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhase.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/Shape/CompoundShape.h>
#include <Jolt/Physics/Collision/Shape/DecoratedShape.h>
#include <Jolt/Physics/Collision/Shape/VoxelShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <tuple>
#include <Jolt/Physics/IslandBuilder.h>
#include <Jolt/Physics/LargeIslandSplitter.h>
#include <Jolt/Physics/StateRecorder.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/Constraints/CalculateSolverSteps.h>
#include <algorithm>
#include <limits>
#include <cstdlib>
#include <cstring>

JPH_NAMESPACE_BEGIN
namespace
{
using namespace VxlMuscle;
VxlMuscle::Vector ToVector(Vec3Arg v) { return {v.GetX(),v.GetY(),v.GetZ()}; }
Vec3 ToVec3(const VxlMuscle::Vector &v) { return Vec3(v[0],v[1],v[2]); }
bool ValidHeldPart(const Body &body,uint32 value)
{
    SubShapeID part,remaining,tail;
    part.SetValue(value);
    const Shape *leaf=body.GetShape()->GetLeafShape(part,remaining);
    if (!leaf) return false;
    remaining.PopID(leaf->GetSubShapeIDBitsRecursive(),tail);
    if (!tail.IsEmpty()) return false;
    if (leaf->GetSubType()==EShapeSubType::User1)
    {
        const auto *voxel=static_cast<const VoxelShape *>(leaf);
        uint x,y,z;
        voxel->DecodeSubShapeID(remaining,x,y,z);
        return voxel->IsSolid(int(x),int(y),int(z));
    }
    if (leaf->GetSubType()==EShapeSubType::HeightField)
    {
        const auto *heightField=static_cast<const HeightFieldShape *>(leaf);
        const uint count=heightField->GetSampleCount();
        if (count<2) return false;
        uint x,y,triangle;
        heightField->GetSubShapeCoordinates(remaining,x,y,triangle);
        if (x>=count-1 || y>=count-1) return false;
        return !heightField->IsNoCollision(x,y)
            && !heightField->IsNoCollision(x+1,y+1)
            && !heightField->IsNoCollision(x+(triangle!=0),y+(triangle==0));
    }
    return true;
}
// Open-Delirium-PlusPlus 2ff3653, delirium-data collider::held / estimate::frsqrte.
// Keep the explicit single-precision rounding points and two double FMA refinements.
double ReferenceReciprocalSqrtEstimate(double x)
{
    constexpr uint64 table[16]={241,216,192,168,152,136,128,112,96,76,60,48,32,24,16,8};
    constexpr uint64 exponent=0x7ff0000000000000ULL,quietNaN=0x7ff8000000000000ULL;
    uint64 bits; std::memcpy(&bits,&x,sizeof(bits));
    uint64 result;
    if ((bits<<1)==0) result=(bits&(uint64(1)<<63))|exponent;
    else if ((~bits&exponent)==0)
        result=bits==exponent ? 0 : (bits<<12)==0 ? quietNaN : bits|quietNaN;
    else if (bits>>63) result=quietNaN;
    else
    {
        int e=int(bits>>52);
        uint64 mantissa=bits&0x000fffffffffffffULL;
        if (e==0)
        {
            int shift=0;
            while ((mantissa&(uint64(1)<<52))==0) { mantissa<<=1; ++shift; }
            e=1-shift;
        }
        const uint32 index=(uint32((mantissa>>49)&7)|(uint32(e)&1)<<3)^8;
        // Explicit floor division, including negative odd exponents.
        const int delta=e-1023;
        const int half=delta>=0 ? delta/2 : -((-delta+1)/2);
        result=(table[index]<<44)|(uint64(1022-half)<<52);
    }
    double value; std::memcpy(&value,&result,sizeof(value)); return value;
}
Vec3 ReferenceCap(Vec3Arg v,float cap)
{
    auto rounded=[](double x) { return double(float(x)); };
    const double x=v.GetX(),y=v.GetY(),z=v.GetZ();
    const double n2=rounded(std::fma(z,z,rounded(std::fma(x,x,rounded(y*y)))));
    if (!(n2>rounded(double(cap)*cap))) return v;
    double estimate=ReferenceReciprocalSqrtEstimate(n2);
    for (int i=0;i<2;++i)
        estimate=std::fma(-std::fma(estimate*estimate,n2,-1.0),estimate*.5,estimate);
    return v*(float(estimate)*cap);
}
// Open-Delirium-PlusPlus 2ff3653, estimate::vrefp + rigid::recip.
float ReferenceReciprocal(float x)
{
    constexpr uint32 table[32][2]={
        {0x7ff800,0x3e1},{0x783800,0x3a7},{0x70ea00,0x371},{0x6a0800,0x340},
        {0x638800,0x313},{0x5d6200,0x2ea},{0x579000,0x2c4},{0x520800,0x2a0},
        {0x4cc800,0x27f},{0x47ca00,0x261},{0x430800,0x245},{0x3e8000,0x22a},
        {0x3a2c00,0x212},{0x360800,0x1fb},{0x321400,0x1e5},{0x2e4a00,0x1d1},
        {0x2aa800,0x1be},{0x272c00,0x1ac},{0x23d600,0x19b},{0x209e00,0x18b},
        {0x1d8800,0x17c},{0x1a9000,0x16e},{0x17ae00,0x15b},{0x14f800,0x15b},
        {0x124400,0x143},{0x0fbe00,0x143},{0x0d3800,0x12d},{0x0ade00,0x12d},
        {0x088400,0x11a},{0x065000,0x11a},{0x041c00,0x108},{0x020c00,0x106}};
    uint32 bits; std::memcpy(&bits,&x,sizeof(bits));
    const uint32 sign=bits&0x80000000u,e=(bits>>23)&255u,m=bits&0x7fffffu;
    uint32 result;
    if (e==255) result=m ? bits|0x400000u : sign;
    else if (e==0) result=sign|0x7f800000u;
    else if (e>=253) result=sign;
    else result=sign|((253-e)<<23)|(table[m>>18][0]-table[m>>18][1]*((m>>9)&511u));
    float estimate; std::memcpy(&estimate,&result,sizeof(estimate));
    return std::fma(std::fma(-estimate,x,1.f),estimate,estimate);
}
// lib.rs::vd/vm4: held geometry uses double products, rounded once to f32.
float ReferenceHeldDot(Vec3Arg a,Vec3Arg b)
{
    return float((double(a.GetX())*b.GetX()+double(a.GetZ())*b.GetZ())
        +double(a.GetY())*b.GetY());
}
Vec3 ReferenceHeldPoint(const Mat44 &q,Vec3Arg origin,Vec3Arg v)
{
    const Vec3 a=q.GetColumn3(0),b=q.GetColumn3(1),c=q.GetColumn3(2);
    const auto component=[&](uint i) {
        return float((double(a[i])*v.GetX()+double(c[i])*v.GetZ())
            +(double(b[i])*v.GetY()+origin[i]));
    };
    return Vec3(component(0),component(1),component(2));
}
Vec3 ReferenceCross(Vec3Arg a,Vec3Arg b)
{
    return Vec3(std::fma(-a.GetZ(),b.GetY(),a.GetY()*b.GetZ()),
        std::fma(-a.GetX(),b.GetZ(),a.GetZ()*b.GetX()),
        std::fma(-a.GetY(),b.GetX(),a.GetX()*b.GetY()));
}
// The source stores rows; Mat44 stores columns. Keep the source row/FMA order.
Mat44 ReferenceTurn(float c,float s,Vec3Arg a)
{
    const float x=a.GetX(),y=a.GetY(),z=a.GetZ(),t=1.f-c,xt=x*t,zyt=z*y*t;
    return Mat44(Vec4(std::fma(x*x,t,c),z*s+y*xt,z*xt-y*s,0),
        Vec4(y*xt-z*s,std::fma(y*y,t,c),x*s+zyt,0),
        Vec4(y*s+z*xt,zyt-x*s,std::fma(z*z,t,c),0),Vec4(0,0,0,1));
}
Quat ReferenceTurnBody(const Mat44 &turn,QuatArg body)
{
    const Mat44 rotation=Mat44::sRotation(body);
    Mat44 result=Mat44::sIdentity();
    for (uint col=0;col<3;++col)
    {
        const Vec3 v=rotation.GetColumn3(col);
        const Vec3 a=turn.GetColumn3(0),b=turn.GetColumn3(1),c=turn.GetColumn3(2);
        result.SetColumn3(col,Vec3(
            std::fma(c.GetX(),v.GetZ(),std::fma(b.GetX(),v.GetY(),a.GetX()*v.GetX())),
            std::fma(c.GetY(),v.GetZ(),std::fma(b.GetY(),v.GetY(),a.GetY()*v.GetX())),
            std::fma(c.GetZ(),v.GetZ(),std::fma(b.GetZ(),v.GetY(),a.GetZ()*v.GetX()))));
    }
    // Jolt's body representation is a unit quaternion, not the source row matrix.
    return result.GetQuaternion().Normalized();
}
Quat ReferenceArcBody(Vec3Arg a,Vec3Arg b,QuatArg body,float singularFloor)
{
    const Vec3 c=ReferenceCross(a,b);
    const float n2=std::fma(c.GetY(),c.GetY(),std::fma(c.GetZ(),c.GetZ(),c.GetX()*c.GetX()));
    // Deliberately includes the antiparallel case; do not invent a fallback axis.
    if (!(n2>=singularFloor)) return body;
    const float sl=std::sqrt(n2);
    const float aa=std::fma(a.GetZ(),a.GetZ(),std::fma(a.GetX(),a.GetX(),a.GetY()*a.GetY()));
    const float bb=std::fma(b.GetZ(),b.GetZ(),std::fma(b.GetX(),b.GetX(),b.GetY()*b.GetY()));
    const float product=bb*aa;
    float r=std::numeric_limits<float>::max(); // no-game kv3
    if (product>0)
    {
        double y=ReferenceReciprocalSqrtEstimate(double(product));
        for (int i=0;i<2;++i) y=std::fma(-std::fma(y*y,double(product),-1.0),y*.5,y);
        r=float(y);
    }
    const float cosine=std::fma(b.GetY(),a.GetY(),std::fma(a.GetX(),b.GetX(),b.GetZ()*a.GetZ()))*r;
    return ReferenceTurnBody(ReferenceTurn(cosine,r*sl,c*ReferenceReciprocal(sl)),body);
}
Quat ReferenceIntegratedRotation(QuatArg body,Vec3Arg w,float h,float angularFloor)
{
    const float n2=std::fma(w.GetX(),w.GetX(),std::fma(w.GetZ(),w.GetZ(),w.GetY()*w.GetY()));
    if (!(n2>angularFloor)) return body;
    const float len=std::sqrt(n2);
    const double angle=double(len*h);
    return ReferenceTurnBody(ReferenceTurn(float(std::cos(angle)),float(std::sin(angle)),
        w*ReferenceReciprocal(len)),body);
}
Frame RotateFrame(QuatArg q, const Frame &f)
{
    return {ToVector(q*ToVec3(f[0])),ToVector(q*ToVec3(f[1])),ToVector(q*ToVec3(f[2]))};
}
void ValidateDrives(const std::vector<ArticulationDrive> &drives,
    const std::vector<ArticulationJoint> &joints, const ArticulationDriveParameters &p)
{
    if (drives.size()!=joints.size())
        throw std::invalid_argument("Invalid muscle frame");
    RequireNonNegative(p.crossingThreshold); RequireNonNegative(p.hingeResponseFloor);
    RequireNonNegative(p.quaternionResponseFloor);
    if (p.authoredDriveCount>joints.size()) throw std::invalid_argument("Invalid authored drive prefix");
    RequireNonNegative(p.responseAbsoluteFloor); RequireNonNegative(p.responseRelativeTolerance);
    RequireFinite(p.budgetDenominatorFloor); RequireFinite(p.swingSingularFloor);
    if (p.budgetDenominatorFloor<=0 || p.swingSingularFloor<=0)
        throw std::invalid_argument("Invalid muscle thresholds");
    for (size_t k=0;k<drives.size();++k)
    {
        const auto &d=drives[k];
        for (const auto &limit:d.soft) limit.Validate();
        RequireFinite(joints[k].blend);
        RequireFinite(joints[k].budgetBlend);
        if (joints[k].blend<0 || joints[k].blend>1 || joints[k].budgetBlend<0 || joints[k].budgetBlend>1)
            throw std::invalid_argument("Muscle coupling/budget blend outside [0,1]");
        if (p.authoredDriveCount==0)
        {
            RequireNonNegative(d.strength); RequireNonNegative(d.damping);
            float norm=0;
            for (float v:d.quaternionTarget) { RequireFinite(v); norm+=v*v; }
            if (!(norm>0) || !std::isfinite(norm)) throw std::invalid_argument("Invalid quaternion muscle target");
        }
        if (joints[k].kind==ArticulationJoint::Kind::Root)
        {
            if (p.authoredDriveCount!=0 && d.enabled)
                throw std::invalid_argument("Root authored muscle must be disabled");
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
    s.Write(d.quaternionTarget);
    for (const auto &limit:d.soft)
    {
        s.Write(limit.stiffness); s.Write(limit.damping); s.Write(limit.angle); s.Write(limit.dir);
        s.Write(limit.velocityScaled); s.Write(limit.enabled);
    }
}
void ReadDrive(StateRecorder &s,ArticulationDrive &d)
{
    s.Read(d.enabled);
    for (auto &v:d.parentLocalFrame) s.Read(v);
    for (auto &v:d.childLocalFrame) s.Read(v);
    s.Read(d.target); s.Read(d.strength); s.Read(d.damping);
    s.Read(d.swingBaseBudget); s.Read(d.twistBaseBudget); s.Read(d.cap); s.Read(d.unlimitedTwist);
    s.Read(d.quaternionTarget);
    for (auto &limit:d.soft)
    {
        s.Read(limit.stiffness); s.Read(limit.damping); s.Read(limit.angle); s.Read(limit.dir);
        s.Read(limit.velocityScaled); s.Read(limit.enabled);
    }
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
    mResult.hingeSpeed.assign(mBodies.size(),std::numeric_limits<float>::quiet_NaN());
    mExternalRates.resize(mBodies.size());
    mPendingImpulses.resize(mBodies.size());
    mDeferredVelocity.resize(mBodies.size());
    mLimitBaseAngular.resize(mBodies.size(),Vec3::sZero());
    mLimitFreeAngular.resize(mBodies.size(),Vec3::sZero());
    mLimitPositionPush.resize(mBodies.size(),Vec3::sZero());
    mLimitRotationPush.resize(mBodies.size(),Vec3::sZero());
    mStagedPosition.resize(mBodies.size());
    mTouched.resize(mBodies.size(),0);
    mBeforeMotion.resize(mBodies.size());
    mEarlySweep.resize(mBodies.size());
    mEarlyState.resize(mBodies.size());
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
    std::vector<VxlMuscle::ArticulationJoint> &joints,std::vector<VxlMuscle::ArticulationDrive> &drives, bool heldSolvePose) const
{
    using namespace VxlMuscle;
    if (!BodiesValid(false)) throw std::invalid_argument("Muscle body removed or not dynamic/in world");
    links.resize(mBodies.size()); joints=mJoints;
    const RVec3 origin=heldSolvePose ? mEarlyState[mRoot].position:Resolve(mRoot)->GetCenterOfMassPosition();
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
        const Quat rotation=heldSolvePose ? mEarlyState[k].rotation:b->GetRotation();
        const RVec3 position=heldSolvePose ? mEarlyState[k].position:b->GetCenterOfMassPosition();
        const Frame columns=RotateFrame(rotation*inertia,identity);
        links[k]={ArticDetail::Transpose(columns),ToVector(Vec3(position-origin)),
            CheckedFloat(1.0/double(invMass)),{CheckedFloat(1.0/double(invI[0])),CheckedFloat(1.0/double(invI[1])),CheckedFloat(1.0/double(invI[2]))}};
        if (mDriveParameters.authoredDriveCount==0 && drives[k].enabled && drives[k].strength>0)
        {
            const auto &target=drives[k].quaternionTarget;
            const Quat parent=joints[k].kind==ArticulationJoint::Kind::Root ? Quat::sIdentity():Resolve(joints[k].parent)->GetRotation();
            Quat error=(parent*Quat(target[0],target[1],target[2],target[3])*b->GetRotation().Conjugated()).Normalized();
            if (error.GetW()<0) error=-error;
            // Scaled-axis conversion must retain tiny rotations even when w
            // rounds to one. GetAxisAngle uses acos(w) and loses them.
            const Vec3 imaginary=error.GetXYZ();
            const float length=imaginary.Length();
            drives[k].quaternionError=length>=1.e-8f
                ? ToVector((imaginary/length)*(2.f*std::atan2(length,error.GetW())))
                : VxlMuscle::Vector{};
            ArticDetail::Finite(drives[k].quaternionError);
        }
        if (joints[k].kind==ArticulationJoint::Kind::Root) continue;
        joints[k].childAnchor=ToVector(inertia.Conjugated()*ToVec3(mJoints[k].childAnchor));
        const size_t parent=joints[k].parent;
        if (parent>=mBodies.size()) throw std::invalid_argument("Invalid muscle parent");
        const Quat parentInertia=Resolve(parent)->GetMotionProperties()->GetInertiaRotation();
        if (joints[k].kind==ArticulationJoint::Kind::Hinge)
            joints[k].worldAxis=ToVector(rotation*ToVec3(drives[k].childLocalFrame[2]));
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
        if (mFinishPending || mPostStage!=0 || version<=mVersion || coupling.size()!=mJoints.size()) return false;
        auto joints=mJoints;
        for (size_t k=0;k<joints.size();++k)
        {
            joints[k].blend=coupling[k].mBlend;
            joints[k].budgetBlend=coupling[k].mBudgetBlend;
            joints[k].mode=coupling[k].mMode;
        }
        ValidateDrives(drives,joints,mDriveParameters);
        auto next=drives;
        // Bound connector geometry is configuration, not an animated drive input.
        // Keep the same frame for muscles, hinge response, limits and rejoin.
        for (size_t k=0;k<mReferenceJoints.size();++k) if (mReferenceJoints[k].configured)
        {
            next[k].parentLocalFrame=mDrives[k].parentLocalFrame;
            next[k].childLocalFrame=mDrives[k].childLocalFrame;
        }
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
        if (mFinishPending || mPostStage!=0 || version<=mVersion) return false;
        ValidateDrives(drives,mJoints,mDriveParameters);
        auto next=drives;
        // Bound connector geometry is configuration, not an animated drive input.
        // Keep the same frame for muscles, hinge response, limits and rejoin.
        for (size_t k=0;k<mReferenceJoints.size();++k) if (mReferenceJoints[k].configured)
        {
            next[k].parentLocalFrame=mDrives[k].parentLocalFrame;
            next[k].childLocalFrame=mDrives[k].childLocalFrame;
        }
        mDrives.swap(next); mVersion=version; mStatus=Status::Ready;
        return true;
    }
    catch (...) { return false; }
}

void MuscleTreeConstraint::SetupVelocityConstraint(float dt)
{
    if (mPostIntegrationDrive)
    {
        if (mPostStage==3) return;
        if (mPostStage!=1 || !mBeforeMotionValid || dt!=mDeltaTime)
        { MarkStepFailed(Status::InvalidInput); return; }
        try
        {
            // Shared setup runs after discrete/late contact discovery and before
            // warm start, including the CCD late suffix. Never use solver-updated
            // spins to choose a transverse row or its unloaded velocity base.
            CommitHeldGeometry();
            // GTA4 has no early-motion payload. Reuse its replayed pose buffer
            // until FinishSharedStep publishes the next external-edit fingerprint.
            if (mRules==Rules::Gta4)
                for (size_t k=0;k<mBodies.size();++k)
                {
                    mEarlyState[k].position=Resolve(k)->GetCenterOfMassPosition();
                    mEarlyState[k].rotation=Resolve(k)->GetRotation();
                }
            PrepareReferenceHardLimits();
            mPostStage=2;
        }
        catch (...) { MarkStepFailed(); }
        return;
    }
    // Native non-shared setup can overlap ApplyGravity; do not read velocities.
    mDeltaTime=dt; mConsumed=false; mFinishPending=false; mStatus=Status::Ready;
}
void MuscleTreeConstraint::MarkStepFailed(Status status) noexcept
{
    mLimitVelocityRows.clear();
    mLimitPositionRows.clear();
    mBeforeMotionValid=false;
    mOriginHistoryValid=false;
    mEarlyValid=mUsingEarly=false;
    ClearHeldGeometry();
    mFinishPending=false;
    for (auto &v:mDeferredVelocity) v={};
    mConsumed=true;
    mPostStage=3;
    mStatus=status;
    // Before collision workers are released this also disables their shared
    // response path. The world guard rejects the frame after all jobs join.
    if (mPostIntegrationDrive) mSystem.ReportContactVelocityResponseFailure();
}

void MuscleTreeConstraint::ResetWarmStart()
{
    // There is no historical muscle lambda to discard. Do not re-arm the step.
}
void MuscleTreeConstraint::WarmStartVelocityConstraint(float)
{
    // Shared steps are prepared only at the exclusive pre-Update boundary.
    // A contact-woken tree must never sample a partially solved worker state.
    if (!mPostIntegrationDrive) Consume();
}
void MuscleTreeConstraint::PreparePreContact(BroadPhase &broadPhase)
{
    if (!mPostIntegrationDrive || mPostStage==3) return;
    try
    {
        // Initial constraints only; late activation uses PrepareVelocitySolve
        // without moving geometry already referenced by created contacts.
        if (mUsingEarly)
        {
            // Geometry was already moved/rejoined/recentred at the preceding
            // end(). Restore only integration/CCD ownership, never move twice.
            for (size_t k=0;k<mBodies.size();++k)
                if (Resolve(k)->GetMotionProperties()->HasArticulatedPose())
                    throw std::invalid_argument("Duplicate early pose publication");
            for (size_t k=0;k<mBodies.size();++k)
                Resolve(k)->GetMotionProperties()->SetArticulatedPose(
                    &mEarlySweep[k].position,&mEarlySweep[k].rotation);
            return;
        }
        StagePreContactPose();
        for (const auto &staged:mStagedPosition)
            if (staged.body->GetMotionProperties()->HasArticulatedPose())
                throw std::invalid_argument("Duplicate pre-contact pose publication");
        BodyID changed[64];
        int count=0;
        for (size_t k=0;k<mBodies.size();++k)
        {
            auto &staged=mStagedPosition[k];
            Body &body=*staged.body;
            auto *mp=body.GetMotionProperties();
            body.SetPositionAndRotationInternal(staged.origin,staged.rotation,false);
            mp->AddLinearVelocityStep(staged.linearDelta);
            mp->AddAngularVelocityStep(staged.angularDelta);
            mp->SetArticulatedPose(&mBeforeMotion[k].position,&mBeforeMotion[k].rotation);
            changed[count++]=body.GetID();
            if (count==64)
            {
                broadPhase.NotifyBodiesAABBChanged(changed,count,false);
                count=0;
            }
        }
        if (count!=0) broadPhase.NotifyBodiesAABBChanged(changed,count,false);
    }
    catch (...) { MarkStepFailed(); }
}

void MuscleTreeConstraint::PrepareVelocitySolve()
{
    if (!mPostIntegrationDrive) return;
    ApplyPreparedFreeMotion();
}

bool MuscleTreeConstraint::SolveVelocityConstraint(float)
{
    return mPostIntegrationDrive ? SolveSharedLimitVelocities() : Consume();
}

VxlMuscle::ArticulationDriveResult MuscleTreeConstraint::Evaluate(float dt) const
{
    using namespace VxlMuscle;
    std::vector<ArticulationLink> links;
    std::vector<ArticulationJoint> joints;
    auto drives=mDrives;
    Snapshot(links,joints,drives);
    MuscleArticulation tree(links,joints,mOrder,mArticulation);
    std::vector<VxlMuscle::Vector> spin(mBodies.size());
    for (size_t k=0;k<mBodies.size();++k) spin[k]=ToVector(Resolve(k)->GetAngularVelocity());
    std::vector<ArticulationWrench> rates;
    if (mDriveParameters.useRdr2Lazy && mDriveParameters.authoredDriveCount!=0)
    {
        rates.resize(mBodies.size());
        const RVec3 origin=Resolve(mRoot)->GetCenterOfMassPosition();
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *body=Resolve(k);
            const auto *mp=body->GetMotionProperties();
            rates[k].force=ToVector(mp->GetAccumulatedForce());
            rates[k].torque=Add(ToVector(mp->GetAccumulatedTorque()),Cross(
                ToVector(Vec3(body->GetCenterOfMassPosition()-origin)),rates[k].force));
        }
    }
    return tree.EvaluateDrives(drives,spin,dt,mDriveParameters,rates.empty()?nullptr:&rates);
}

std::vector<VxlMuscle::ArticulationVelocity> MuscleTreeConstraint::EvaluateVelocities(float dt,
    const std::vector<VxlMuscle::ArticulationWrench> &rates,
    const std::vector<VxlMuscle::ArticulationWrench> *impulses) const
{
    using namespace VxlMuscle;
    std::vector<ArticulationLink> links;
    std::vector<ArticulationJoint> joints;
    auto drives=mDrives; Snapshot(links,joints,drives);
    MuscleArticulation tree(links,joints,mOrder,mArticulation);
    std::vector<ArticulationVelocity> velocities(mBodies.size());
    for (size_t k=0;k<mBodies.size();++k)
        velocities[k]={ToVector(Resolve(k)->GetLinearVelocity()),ToVector(Resolve(k)->GetAngularVelocity())};
    if (impulses) return tree.Velocities(mRoot,velocities,rates,*impulses,dt,false);
    return tree.Velocities(mRoot,velocities,rates,std::vector<ArticulationWrench>(mBodies.size()),dt,false);
}

std::vector<VxlMuscle::ArticulationVelocity> MuscleTreeConstraint::EvaluateImpulse(
    const std::vector<VxlMuscle::ArticulationWrench> &impulses,
    const std::vector<float> *massScale,const std::vector<float> *inertiaScale) const
{
    using namespace VxlMuscle;
    std::vector<ArticulationLink> links;
    std::vector<ArticulationJoint> joints;
    auto drives=mDrives; Snapshot(links,joints,drives);
    // Zero inverse scale means exactly locked response, not a very large
    // invented mass. Project these COM DOFs out of the positive-scale tree
    // mobility with its Schur complement below.
    struct LockedDof { size_t body; Vec3 axis; bool angular; double weight=1; };
    std::vector<LockedDof> locked;
    if (massScale || inertiaScale)
    {
        if (!massScale || !inertiaScale || massScale->size()!=links.size() || inertiaScale->size()!=links.size())
            throw std::invalid_argument("Invalid articulated contact mass scales");
        for (size_t k=0;k<links.size();++k)
        {
            const float ms=(*massScale)[k],is=(*inertiaScale)[k];
            if (ms<0 || is<0 || !std::isfinite(ms) || !std::isfinite(is))
                throw std::invalid_argument("Invalid articulated contact mass override");
            if (ms>0) links[k].mass/=ms;
            else for (Vec3 axis:{Vec3::sAxisX(),Vec3::sAxisY(),Vec3::sAxisZ()}) locked.push_back({k,axis,false});
            if (is>0) for (auto &value:links[k].principalInertia) value/=is;
            else for (Vec3 axis:{Vec3::sAxisX(),Vec3::sAxisY(),Vec3::sAxisZ()}) locked.push_back({k,axis,true});
        }
    }
    MuscleArticulation tree(links,joints,mOrder,mArticulation);
    const auto motion=tree.Solve(impulses);
    std::vector<ArticulationVelocity> result(mBodies.size());
    for (size_t k=0;k<mBodies.size();++k)
        result[k]={VxlMuscle::Add(motion[k].originLinear,Cross(motion[k].angular,links[k].position)),motion[k].angular};
    if (locked.empty()) return result; // Default contacts allocate no projection workspace.
    // Rank-revealing Schur projection. Float articulation responses can leave a
    // tiny positive residual on dependent locks; dividing by that residual adds
    // energy. Pivot the complete lock block and eliminate in double precision.
    using MotionD = std::array<double,6>;
    using ColumnD = std::vector<MotionD>;
    auto widen=[](const ArticulationVelocity &v) {
        return MotionD{v.linear[0],v.linear[1],v.linear[2],v.angular[0],v.angular[1],v.angular[2]};
    };
    auto sample=[](const LockedDof &d,const ColumnD &column) {
        const size_t offset=d.angular ? 3:0;
        return d.weight*(double(d.axis.GetX())*column[d.body][offset]
            +double(d.axis.GetY())*column[d.body][offset+1]
            +double(d.axis.GetZ())*column[d.body][offset+2]);
    };
    const size_t count=locked.size();
    std::vector<ColumnD> columns(count,ColumnD(links.size()));
    ColumnD projected(links.size());
    for (size_t k=0;k<links.size();++k) projected[k]=widen(result[k]);
    std::vector<std::vector<double>> schur(count,std::vector<double>(count));
    for (size_t i=0;i<count;++i)
    {
        const auto &d=locked[i];
        std::vector<ArticulationWrench> load(links.size());
        if (d.angular) load[d.body].torque=ToVector(d.axis);
        else { load[d.body].force=ToVector(d.axis); load[d.body].torque=Cross(links[d.body].position,ToVector(d.axis)); }
        const auto raw=tree.Solve(load);
        for (size_t k=0;k<links.size();++k)
            columns[i][k]=widen({Add(raw[k].originLinear,Cross(raw[k].angular,links[k].position)),raw[k].angular});
        for (size_t j=0;j<count;++j) schur[j][i]=sample(locked[j],columns[i]);
    }
    // Equilibrate by each lock's own mobility. Comparing raw linear and angular
    // diagonals would make numerical rank depend on length/mass units.
    for (size_t i=0;i<count;++i)
    {
        if (!std::isfinite(schur[i][i]) || schur[i][i]<0)
            throw std::invalid_argument("Invalid locked articulation diagonal");
        locked[i].weight=schur[i][i]>0 ? 1/std::sqrt(schur[i][i]):1;
    }
    for (size_t i=0;i<count;++i)
    {
        for (auto &motion:columns[i]) for (double &value:motion)
        {
            value*=locked[i].weight;
            if (!std::isfinite(value)) throw std::invalid_argument("Invalid locked articulation column");
        }
        for (size_t j=0;j<count;++j)
        {
            schur[i][j]*=locked[i].weight*locked[j].weight;
            if (!std::isfinite(schur[i][j])) throw std::invalid_argument("Invalid locked articulation matrix");
        }
    }
    double scale=0;
    for (size_t i=0;i<count;++i)
    {
        scale=std::max(scale,std::abs(schur[i][i]));
        for (size_t j=0;j<i;++j)
            schur[i][j]=schur[j][i]=.5*(schur[i][j]+schur[j][i]);
    }
    // Rank tolerance describes the float source matrix, not an invented mass.
    const double tolerance=scale*double(std::numeric_limits<float>::epsilon())*double(count)*8;
    for (size_t first=0;first<count;++first)
    {
        size_t pivot=first;
        for (size_t i=first+1;i<count;++i) if (schur[i][i]>schur[pivot][pivot]) pivot=i;
        if (!std::isfinite(schur[pivot][pivot])) throw std::invalid_argument("Invalid locked articulation response");
        if (schur[pivot][pivot]<=tolerance)
        {
            for (size_t i=first;i<count;++i)
            {
                if (!std::isfinite(schur[i][i]) || schur[i][i]<-tolerance)
                    throw std::invalid_argument("Indefinite locked articulation response");
                for (size_t j=first;j<i;++j)
                    if (std::abs(schur[i][j])>tolerance)
                        throw std::invalid_argument("Nonzero dependent articulation block");
            }
            break; // Remaining lock rows are numerically dependent.
        }
        if (pivot!=first)
        {
            std::swap(locked[pivot],locked[first]); std::swap(columns[pivot],columns[first]);
            std::swap(schur[pivot],schur[first]);
            for (auto &row:schur) std::swap(row[pivot],row[first]);
        }
        const double diagonal=schur[first][first];
        const double amount=sample(locked[first],projected)/diagonal;
        for (size_t k=0;k<links.size();++k) for (size_t axis=0;axis<6;++axis)
            projected[k][axis]=std::fma(-amount,columns[first][k][axis],projected[k][axis]);
        for (size_t i=first+1;i<count;++i)
        {
            const double factor=schur[first][i]/diagonal;
            for (size_t k=0;k<links.size();++k) for (size_t axis=0;axis<6;++axis)
                columns[i][k][axis]=std::fma(-factor,columns[first][k][axis],columns[i][k][axis]);
            for (size_t j=i;j<count;++j)
                schur[j][i]=schur[i][j]=std::fma(-factor,schur[j][first],schur[j][i]);
        }
    }
    for (size_t k=0;k<links.size();++k) for (size_t axis=0;axis<3;++axis)
    {
        result[k].linear[axis]=CheckedFloat(projected[k][axis]);
        result[k].angular[axis]=CheckedFloat(projected[k][axis+3]);
    }
    return result;
}

bool MuscleTreeConstraint::Consume() noexcept
{
    using namespace VxlMuscle;
    if (mConsumed) return false;
    mConsumed=true;
    try
    {
        if (!GetEnabled() || !BodiesValid(!mPostIntegrationDrive)) { mStatus=Status::InvalidBodies; return false; }
        if (mBodies.size()==21)
        {
            const size_t child=2, parent=mJoints[child].parent;
            mTraceDriveRelative=Resolve(child)->GetAngularVelocity()-Resolve(parent)->GetAngularVelocity();
            mTraceDriveAxis=Resolve(child)->GetRotation()*ToVec3(mDrives[child].childLocalFrame[2]);
        }
        auto result=Evaluate(mDeltaTime);
        bool changed=false;
        // Validate every prospective write before mutating any body.
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *b=Resolve(k);
            ArticDetail::Finite(Add(ToVector(b->GetLinearVelocity()),result.delta[k].linear));
            ArticDetail::Finite(Add(ToVector(b->GetAngularVelocity()),result.delta[k].angular));
            changed|=result.delta[k].linear!=VxlMuscle::Vector{} || result.delta[k].angular!=VxlMuscle::Vector{};
        }
        mResult=std::move(result);
        if (mPostIntegrationDrive) { mFinishPending=true; return false; }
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

void MuscleTreeConstraint::TraceStage(const char *stage) const
{
    // Disabled unless explicitly enabled for a batch process. Keep worker jobs
    // and the public ABI unchanged; all reads happen at exclusive step boundaries.
    static const bool enabled=std::getenv("VXL_MUSCLE_STAGE_TRACE")!=nullptr;
    if (!enabled || mBodies.size()!=21 || mVersion>100 || !BodiesValid(false)) return;
    const size_t child=2, parent=mJoints[child].parent;
    const Body *c=Resolve(child), *p=Resolve(parent);
    const Vec3 axis=c->GetRotation()*ToVec3(mDrives[child].childLocalFrame[2]);
    const Vec3 relative=c->GetAngularVelocity()-p->GetAngularVelocity();
    const Vec3 delta=ToVec3(mResult.delta[child].angular)-ToVec3(mResult.delta[parent].angular);
    Trace("GTA4_NATIVE_STAGE version=%llu stage=%s kneeSpeed=%.9g driveDelta=%.9g axis=(%.9g,%.9g,%.9g) relative=(%.9g,%.9g,%.9g)",
        static_cast<unsigned long long>(mVersion),stage,double(axis.Dot(relative)),double(axis.Dot(delta)),
        double(axis.GetX()),double(axis.GetY()),double(axis.GetZ()),
        double(relative.GetX()),double(relative.GetY()),double(relative.GetZ()));
    Vec3 momentum=Vec3::sZero();
    double kinetic=0;
    float maxSpeed=0,anchorSpeed=0;
    for (size_t k=0;k<mBodies.size();++k)
    {
        const Body *b=Resolve(k); const auto *mp=b->GetMotionProperties();
        const float mass=1.f/mp->GetInverseMass();
        momentum+=b->GetLinearVelocity()*mass;
        kinetic+=.5*mass*b->GetLinearVelocity().LengthSq();
        maxSpeed=std::max(maxSpeed,b->GetLinearVelocity().Length());
        if (mVersion<=3)
        {
            const Vec3 v=b->GetLinearVelocity(),w=b->GetAngularVelocity();
            if (std::strcmp(stage,"before_jolt")==0)
            {
                const Vec3 t=mp->GetAccumulatedTorque(),f=mp->GetAccumulatedForce();
                Trace("GTA4_NATIVE_EXTERNAL version=%llu body=%u force=(%.9g,%.9g,%.9g) torque=(%.9g,%.9g,%.9g)",
                    static_cast<unsigned long long>(mVersion),unsigned(k),double(f.GetX()),double(f.GetY()),double(f.GetZ()),
                    double(t.GetX()),double(t.GetY()),double(t.GetZ()));
            }
            Trace("GTA4_NATIVE_BODY version=%llu stage=%s body=%u mass=%.9g v=(%.9g,%.9g,%.9g) w=(%.9g,%.9g,%.9g)",
                static_cast<unsigned long long>(mVersion),stage,unsigned(k),double(mass),
                double(v.GetX()),double(v.GetY()),double(v.GetZ()),double(w.GetX()),double(w.GetY()),double(w.GetZ()));
        }
        if (k!=mRoot && mReferenceJoints.size()==mBodies.size() && mReferenceJoints[k].configured)
        {
            const auto &j=mReferenceJoints[k]; const Body *p=Resolve(mJoints[k].parent);
            const Vec3 cv=b->GetLinearVelocity()+b->GetAngularVelocity().Cross(b->GetRotation()*j.childAnchor);
            const Vec3 pv=p->GetLinearVelocity()+p->GetAngularVelocity().Cross(p->GetRotation()*j.parentAnchor);
            anchorSpeed=std::max(anchorSpeed,(cv-pv).Length());
        }
    }
    Trace("GTA4_NATIVE_MOMENTUM version=%llu stage=%s p=(%.9g,%.9g,%.9g) linearEnergy=%.9g maxSpeed=%.9g anchorSpeed=%.9g",
        static_cast<unsigned long long>(mVersion),stage,double(momentum.GetX()),double(momentum.GetY()),double(momentum.GetZ()),
        kinetic,double(maxSpeed),double(anchorSpeed));
    if (std::strcmp(stage,"after_jolt")==0)
        Trace("GTA4_NATIVE_DRIVE_INPUT version=%llu kneeSpeed=%.9g axis=(%.9g,%.9g,%.9g)",
            static_cast<unsigned long long>(mVersion),double(mTraceDriveAxis.Dot(mTraceDriveRelative)),
            double(mTraceDriveAxis.GetX()),double(mTraceDriveAxis.GetY()),double(mTraceDriveAxis.GetZ()));
}

size_t MuscleTreeConstraint::GetBodyIndex(const BodyID &id) const
{
    for (size_t k=0;k<mBodies.size();++k) if (mBodies[k]==id) return k;
    return mBodies.size();
}

bool MuscleTreeConstraint::SetPostIntegrationDrive(float damping, float linearCap, float angularCap,
    float positionCap, float rotationCap) noexcept
{
    if (!std::isfinite(damping) || damping < 0 || !std::isfinite(linearCap) || linearCap < 0
        || !std::isfinite(angularCap) || angularCap < 0
        || !std::isfinite(positionCap) || positionCap < 0
        || !std::isfinite(rotationCap) || rotationCap < 0 || mFinishPending || mPostStage!=0) return false;
    mGlobalDamping=damping; mLinearCap=linearCap; mAngularCap=angularCap;
    mPositionCap=positionCap; mRotationCap=rotationCap;
    mPostIntegrationDrive=true; return true;
}

bool MuscleTreeConstraint::SetRules(Rules rules,float dragFloor,float dragConstant,float dragLinear) noexcept
{
    if (uint32(rules)>uint32(Rules::Rdr2) || mFinishPending || mPostStage!=0
        || !std::isfinite(dragFloor) || dragFloor<0
        || !std::isfinite(dragConstant) || dragConstant<0
        || !std::isfinite(dragLinear) || dragLinear<0) return false;
    if (mRules!=rules || mDragSpeedSquaredFloor!=dragFloor
        || mDragConstant!=dragConstant || mDragLinear!=dragLinear)
    {
        mRules=rules; mDragSpeedSquaredFloor=dragFloor;
        mDragConstant=dragConstant; mDragLinear=dragLinear;
        mOriginHistoryValid=false;
        mEarlyValid=mUsingEarly=false;
        ClearHeldGeometry();
        ++mTopologyRevision;
    }
    return true;
}

void MuscleTreeConstraint::ConsumePendingImpulses()
{
    using namespace VxlMuscle;
    if (mRules!=Rules::Rdr2 || !std::any_of(mPendingImpulses.begin(),mPendingImpulses.end(),
        [](const ArticulationWrench &v) { return v.force!=VxlMuscle::Vector{} || v.torque!=VxlMuscle::Vector{}; })) return;
    // Exclusive body lock is held by PrepareSharedDrive. Preserve before for
    // moved(); only muscles and subsequent velocity stages see this response.
    std::vector<ArticulationLink> links;
    std::vector<ArticulationJoint> joints;
    auto drives=mDrives; Snapshot(links,joints,drives);
    MuscleArticulation tree(links,joints,mOrder,mArticulation);
    auto impulses=mPendingImpulses;
    std::vector<ArticulationVelocity> base(mBodies.size());
    for (size_t k=0;k<mBodies.size();++k)
    {
        base[k]={ToVector(mBeforeMotion[k].linear),ToVector(mBeforeMotion[k].angular)};
        impulses[k].torque=Add(impulses[k].torque,Cross(links[k].position,impulses[k].force));
    }
    const auto next=tree.Velocities(mRoot,base,
        std::vector<ArticulationWrench>(mBodies.size()),impulses,0.f,false);
    const Vec3 dv=ToVec3(ArticDetail::Sub(next[mRoot].linear,base[mRoot].linear));
    const Vec3 dw=ToVec3(ArticDetail::Sub(next[mRoot].angular,base[mRoot].angular));
    const Vec3 history=mRootOriginLinear+dv-dw.Cross(
        Vec3(mBeforeMotion[mRoot].position-mHistoryOrigin));
    if (mOriginHistoryValid) ArticDetail::Finite(ToVector(history));
    // Every response/history value was validated before the first body write.
    for (size_t k=0;k<mBodies.size();++k)
    {
        auto *mp=Resolve(k)->GetMotionProperties();
        mp->AddLinearVelocityStep(ToVec3(ArticDetail::Sub(next[k].linear,base[k].linear)));
        mp->AddAngularVelocityStep(ToVec3(ArticDetail::Sub(next[k].angular,base[k].angular)));
    }
    if (mOriginHistoryValid) mRootOriginLinear=history;
    for (auto &v:mPendingImpulses) v={};
}

void MuscleTreeConstraint::ReleaseVelocityOwnership() noexcept
{
    for (size_t k=0;k<mBodies.size();++k)
        if (Body *body=Resolve(k))
            if (auto *mp=body->GetMotionPropertiesUnchecked())
            {
                if (mp->GetArticulatedVelocityOwner()==this)
                {
                    mp->SetArticulatedVelocityOwner(nullptr);
                    mp->ClearArticulatedPose();
                }
            }
}

bool MuscleTreeConstraint::PrepareSharedDrive(float dt) noexcept
{
    if (!mPostIntegrationDrive) return false;
    if (mPostStage==3) return false; // Failed frames require restore/recreation.
    if (mFinishPending || mPostStage!=0 || !(dt>0) || !std::isfinite(dt)
        || (mRules==Rules::Gta4 && mGlobalDamping*dt>1) || mReferenceJoints.size()!=mBodies.size()
        || mBeforeMotion.size()!=mBodies.size())
    { MarkStepFailed(Status::InvalidInput); return false; }
    for (size_t k:mOrder) if (k!=mRoot && !mReferenceJoints[k].configured)
    { MarkStepFailed(Status::InvalidInput); return false; }
    if (!GetEnabled() || !BodiesValid(false))
    { MarkStepFailed(Status::InvalidBodies); return false; }
    // Only complete an already-active tree. Sleeping trees are sampled without
    // waking; collision activation joins them before island finalization.
    try
    {
        if (IsActive())
            for (size_t k=0;k<mBodies.size();++k)
                if (!Resolve(k)->IsActive()) mSystem.GetBodyInterface().ActivateBody(mBodies[k]);
    }
    catch (...) { MarkStepFailed(); return false; }
    mBeforeMotionValid=false;
    const uint64 listenerIdentity=uint64(reinterpret_cast<uintptr_t>(mSystem.GetContactListener()));
    const uint64 filterIdentity=uint64(reinterpret_cast<uintptr_t>(mSystem.GetSimShapeFilter()));
    const uint64 configurationRevision=mSystem.GetHeldCollisionConfigurationRevision();
    if (listenerIdentity!=mHeldListenerIdentity || filterIdentity!=mHeldFilterIdentity
        || configurationRevision!=mHeldCollisionConfigurationRevision)
    {
        ClearHeldGeometry();
        mHeldListenerIdentity=listenerIdentity;
        mHeldFilterIdentity=filterIdentity;
        mHeldCollisionConfigurationRevision=configurationRevision;
    }
    {
        std::lock_guard<std::mutex> lock(mHeldInputMutex);
        mHeldInputOpen=false;
        mHeldInput.clear(); mHeldPairs.clear();
    }
    std::fill(mTouched.begin(),mTouched.end(),uint8(0));
    try
    {
        BodyLockMultiWrite lock(mSystem.GetBodyLockInterface(),mBodies.data(),int(mBodies.size()));
        if (!BodiesValid(false)) { MarkStepFailed(Status::InvalidBodies); return false; }
        // Reference begin(): capture before Evaluate can consume muscles/soft
        // limits, and before Update's gravity, StepListeners or contact workers.
        auto before=mBeforeMotion;
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *body=Resolve(k);
            before[k]={body->GetCenterOfMassPosition(),body->GetRotation(),
                body->GetLinearVelocity(),body->GetAngularVelocity()};
            if (!std::isfinite(before[k].position.GetX()) || !std::isfinite(before[k].position.GetY())
                || !std::isfinite(before[k].position.GetZ()) || !before[k].rotation.IsNormalized())
                throw std::invalid_argument("Invalid before-motion pose");
            VxlMuscle::ArticDetail::Finite(ToVector(before[k].linear));
            VxlMuscle::ArticDetail::Finite(ToVector(before[k].angular));
        }
        // Explicit pose edits retire only manifolds involving the edited link.
        // Velocity-only impulses do not invalidate geometric held anchors.
        // GTA4 has no move_early state, so reuse its constructor-sized buffer.
        if (mHeldPoseValid)
        {
            for (size_t k=0;k<before.size();++k)
                if (before[k].position!=mEarlyState[k].position || before[k].rotation!=mEarlyState[k].rotation)
                    mHeld.erase(std::remove_if(mHeld.begin(),mHeld.end(),[&](const HeldManifold &h) {
                        return h.own==mBodies[k] || h.other==mBodies[k];
                    }),mHeld.end());
            mHeldPoseValid=false;
        }
        // Public pose/velocity edits invalidate root history without adding
        // callbacks or counters to every native body setter.
        const auto &root=before[mRoot];
        if (mOriginHistoryValid && (root.position!=mHistoryOrigin
            || root.rotation!=mHistoryRotation || root.linear!=mHistoryLinear
            || root.angular!=mHistoryAngular)) mOriginHistoryValid=false;
        mUsingEarly=false;
        if (mEarlyValid)
        {
            bool unchanged=mRules==Rules::Rdr2 && IsActive();
            for (size_t k=0;unchanged && k<before.size();++k)
            {
                const auto &a=before[k],&b=mEarlyState[k];
                unchanged=a.position==b.position && a.rotation==b.rotation
                    && a.linear==b.linear && a.angular==b.angular;
            }
            mUsingEarly=unchanged;
            if (!unchanged) mOriginHistoryValid=false;
            mEarlyValid=false;
        }
        // Commit only after validation, without relocating storage referenced
        // by MotionProperties during pre-contact publication / integration.
        std::copy(before.begin(),before.end(),mBeforeMotion.begin());
        mBeforeMotionValid=true;
        ConsumePendingImpulses();
    }
    catch (...) { MarkStepFailed(); return false; }
    mDeltaTime=dt; mConsumed=false; mStatus=Status::Ready;
    Consume();
    if (!mFinishPending || mStatus!=Status::Ready)
    { MarkStepFailed(mStatus==Status::Ready ? Status::NumericalFailure : mStatus); return false; }
    try
    {
        BodyLockMultiWrite lock(mSystem.GetBodyLockInterface(),mBodies.data(),int(mBodies.size()));
        if (!BodiesValid(false)) { MarkStepFailed(Status::InvalidBodies); return false; }
        std::vector<VxlMuscle::ArticulationWrench> external(mBodies.size());
        for (size_t k=0;k<mBodies.size();++k)
        {
            const auto *mp=Resolve(k)->GetMotionProperties();
            external[k]={ToVector(mp->GetAccumulatedForce()),ToVector(mp->GetAccumulatedTorque())};
            VxlMuscle::ArticDetail::Finite(external[k].force);
            VxlMuscle::ArticDetail::Finite(external[k].torque);
        }
        if (mRules==Rules::Rdr2)
        {
            // ragdoll::begin: drag follows muscles/authored soft limits, using
            // PRE-move velocities and inertia. Application/drag moments are
            // captured about the pre-move root below, before any pose writes.
            const auto drag=[&](Vec3Arg v) {
                const float l2=v.LengthSq(),l=std::sqrt(l2);
                const float c=l2>mDragSpeedSquaredFloor ? mDragConstant/l:0.f;
                return v*std::min(c+mDragConstant+mDragLinear*l,1.f/dt);
            };
            for (size_t k=0;k<mBodies.size();++k)
            {
                const Body *body=Resolve(k); const auto *mp=body->GetMotionProperties();
                const Vec3 force=drag(body->GetLinearVelocity())*(-1.f/mp->GetInverseMass());
                const Quat frame=body->GetRotation()*mp->GetInertiaRotation();
                const Vec3 principal=frame.Conjugated()*drag(body->GetAngularVelocity());
                const Vec3 torque=-(frame*(principal/mp->GetInverseInertiaDiagonal()));
                external[k].force=VxlMuscle::Add(external[k].force,ToVector(force));
                external[k].torque=VxlMuscle::Add(external[k].torque,ToVector(torque));
                VxlMuscle::ArticDetail::Finite(external[k].force);
                VxlMuscle::ArticDetail::Finite(external[k].torque);
            }
        }
        const RVec3 loadOrigin=mBeforeMotion[mRoot].position;
        for (size_t k=0;k<mBodies.size();++k)
        {
            external[k].torque=VxlMuscle::Add(external[k].torque,VxlMuscle::Cross(
                ToVector(Vec3(mBeforeMotion[k].position-loadOrigin)),external[k].force));
            VxlMuscle::ArticDetail::Finite(external[k].torque);
        }
        mExternalRates.swap(external);
        {
            std::lock_guard<std::mutex> inputLock(mHeldInputMutex);
            mHeldInputOpen=mRules==Rules::Gta4;
        }
        // Articulation integrates application loads and world gravity together.
        // Native contact impulses remain owned by Jolt.
        for (size_t k=0;k<mBodies.size();++k)
        {
            auto *mp=Resolve(k)->GetMotionProperties();
            mp->SetArticulatedVelocityOwner(this);
            mp->ResetForce(); mp->ResetTorque();
        }
        return true;
    }
    catch (...) { MarkStepFailed(); return false; }
}

bool MuscleTreeConstraint::ApplyPreparedFreeMotion() noexcept
{
    if (!mPostIntegrationDrive || mPostStage==3) return false;
    if (!mFinishPending || mPostStage!=0 || !mBeforeMotionValid)
    { MarkStepFailed(Status::InvalidInput); return false; }
    try
    {
        // Called at the collision-free constraint boundary, after gravity and before warm
        // start. PhysicsSystem already owns body access; do not acquire locks.
        if (!BodiesValid(true)) { MarkStepFailed(Status::InvalidBodies); return false; }
        if (!std::isfinite(mDeltaTime) || mDeltaTime<=0
            || (mRules==Rules::Gta4 && mGlobalDamping*mDeltaTime>1) || mExternalRates.size()!=mBodies.size()
            || mDeferredVelocity.size()!=mBodies.size())
        { MarkStepFailed(Status::InvalidInput); return false; }
        // Factor the moved pose before adding any loads. Reuse its masses and
        // common-origin COM offsets for gravity and COM-wrench conversion.
        using namespace VxlMuscle;
        std::vector<ArticulationLink> links;
        std::vector<ArticulationJoint> joints;
        auto drives=mDrives; Snapshot(links,joints,drives);
        MuscleArticulation tree(links,joints,mOrder,mArticulation);
        auto rates=mExternalRates;
        const RVec3 origin=Resolve(mRoot)->GetCenterOfMassPosition();
        const Vec3 gravity=mSystem.GetGravity();
        for (size_t k=0;k<mBodies.size();++k)
        {
            // StepListeners run after pre-Update sampling. Consume their loads
            // and gravity once here, without changing the bias input velocity.
            const auto *mp=Resolve(k)->GetMotionProperties();
            const Vec3 gravityForce=gravity*(mp->GetGravityFactor()*links[k].mass);
            // begin() retains PRE-move application/drag root moments across
            // moved()/recentre(); it does not translate them to the new root.
            // Gravity/StepListener loads acquire moments at the solve pose.
            const VxlMuscle::Vector force=Add(ToVector(mp->GetAccumulatedForce()),ToVector(gravityForce));
            rates[k].force=Add(rates[k].force,force);
            rates[k].torque=Add(rates[k].torque,ToVector(mp->GetAccumulatedTorque()));
            rates[k].torque=Add(rates[k].torque,Cross(links[k].position,force));
        }
        for (size_t k:mOrder)
        {
            rates[k].torque=VxlMuscle::Add(rates[k].torque,mResult.jointTorque[k]);
            if (k!=mRoot)
            {
                const size_t p=mJoints[k].parent;
                rates[p].torque=VxlMuscle::ArticDetail::Sub(rates[p].torque,mResult.jointTorque[k]);
            }
        }
        auto impulses=mPendingImpulses;
        for (size_t k=0;k<mBodies.size();++k)
        {
            // Native contact responses stay in solver velocities. Only caller-
            // queued impulses enter the deferred middle()-begin() correction.
            impulses[k].torque=VxlMuscle::Add(impulses[k].torque,VxlMuscle::Cross(
                ToVector(Vec3(Resolve(k)->GetCenterOfMassPosition()-origin)),impulses[k].force));
        }
        // Both responses share the unloaded moved-pose velocity base. Gravity
        // belongs to rates, never to the bias or queued-impulse input sample.
        std::vector<ArticulationVelocity> base(mBodies.size());
        for (size_t k=0;k<mBodies.size();++k)
        {
            mLimitBaseAngular[k]=Resolve(k)->GetAngularVelocity();
            base[k]={ToVector(Resolve(k)->GetLinearVelocity()),ToVector(mLimitBaseAngular[k])};
        }
        mLimitVelocityRows.clear();
        mLimitPositionRows.clear();
        mLimitPositionPush.assign(mBodies.size(),Vec3::sZero());
        mLimitRotationPush.assign(mBodies.size(),Vec3::sZero());
        PrepareReferenceSoftLimits(tree,rates);
        const auto rebuilt=tree.Velocities(mRoot,base,rates,impulses,mDeltaTime,true);
        auto deferred=tree.DeferredVelocityDelta(mRoot,base,impulses,mDeltaTime);
        // Reference qd0 retains root origin-linear velocity across moved(),
        // whereas free_vel retains root COM velocity. Dependent qd0 samples are
        // already the current rejoined velocities. Install only their root
        // difference so native contact rows consume qd0 + force-only motion.
        // Gravity enters rebuilt through rates, independently of this offset.
        const auto &beforeRoot=mBeforeMotion[mRoot];
        const Vec3 rootBase=ToVec3(base[mRoot].linear);
        const Vec3 rootVO=mOriginHistoryValid ? mRootOriginLinear:rootBase;
        const RVec3 oldOrigin=mOriginHistoryValid ? mHistoryOrigin:beforeRoot.position;
        // Reference's component expression is -w x back, where back is old-new.
        // Thus the equivalent world-origin correction is +w x (new-old).
        const Vec3 solverOffset=rootVO+Resolve(mRoot)->GetAngularVelocity().Cross(
            Vec3(origin-oldOrigin))-rootBase;
        ArticDetail::Finite(ToVector(solverOffset));
        deferred[mRoot].linear=ArticDetail::Sub(deferred[mRoot].linear,ToVector(solverOffset));
        std::vector<Vec3> linear(mBodies.size()),angular(mBodies.size());
        for (size_t k=0;k<mBodies.size();++k)
        {
            linear[k]=ToVec3(rebuilt[k].linear)+(k==mRoot ? solverOffset:Vec3::sZero());
            angular[k]=ToVec3(rebuilt[k].angular);
            mLimitFreeAngular[k]=angular[k];
            VxlMuscle::ArticDetail::Finite(ToVector(linear[k]));
            VxlMuscle::ArticDetail::Finite(ToVector(angular[k]));
        }
        for (size_t k=0;k<mBodies.size();++k)
        {
            MotionProperties *mp=Resolve(k)->GetMotionProperties();
            // Free motion is an uncapped solver intermediate. Public setters
            // assert the final body cap, which belongs after the contact solve.
            mp->AddLinearVelocityStep(linear[k]-mp->GetLinearVelocity());
            mp->AddAngularVelocityStep(angular[k]-mp->GetAngularVelocity());
            mp->ResetForce(); mp->ResetTorque();
        }
        // Ownership transfers from queued COM impulses to the prepared response.
        // It remains live only in stages 1/2 and is consumed before cap/damp.
        mDeferredVelocity.swap(deferred);
        for (auto &v:mPendingImpulses) v={};
        mFinishPending=false;
        mPostStage=1;
        return true;
    }
    catch (...) { MarkStepFailed(); return false; }
}

bool MuscleTreeConstraint::ConfigureReferenceJoint(size_t parent,size_t child,Vec3Arg pa,
    Vec3Arg ca,const VxlMuscle::Frame &pf,const VxlMuscle::Frame &cf,
    float lower,float upper,Vec3Arg limits) noexcept
{
    try
    {
        if (child>=mJoints.size() || child==mRoot || mJoints[child].parent!=parent
            || !std::isfinite(lower) || !std::isfinite(upper) || lower>upper) return false;
        VxlMuscle::ArticDetail::Finite(ToVector(pa));
        VxlMuscle::ArticDetail::Finite(ToVector(ca));
        VxlMuscle::ArticDetail::Finite(ToVector(limits));
        VxlMuscle::ValidateFrame(pf); VxlMuscle::ValidateFrame(cf);
        if (mReferenceJoints.empty()) mReferenceJoints.resize(mBodies.size());
        if (mReferenceJoints[child].configured || mFinishPending || mPostStage!=0) return false;
        if (limits.GetX()<0 || limits.GetY()<0 || limits.GetZ()<0) return false;
        mReferenceJoints[child]={pa,ca,limits,lower,upper,true};
        // The articulated response and the geometric rejoin must use the same
        // child COM-local pivot, not two independently supplied anchor copies.
        mJoints[child].childAnchor=ToVector(ca);
        mDrives[child].parentLocalFrame=pf;
        mDrives[child].childLocalFrame=cf;
        mOriginHistoryValid=false;
        mEarlyValid=mUsingEarly=false;
        ClearHeldGeometry();
        ++mTopologyRevision;
        return true;
    }
    catch (...) { return false; }
}

bool MuscleTreeConstraint::QueueExternalImpulse(size_t body,Vec3Arg linear,Vec3Arg angular) noexcept
{
    try
    {
        if (!mPostIntegrationDrive || !GetEnabled() || mFinishPending || mPostStage!=0
            || body>=mBodies.size() || !BodiesValid(false)) return false;
        auto next=mPendingImpulses[body];
        next.force=VxlMuscle::Add(next.force,ToVector(linear));
        next.torque=VxlMuscle::Add(next.torque,ToVector(angular));
        VxlMuscle::ArticDetail::Finite(next.force); VxlMuscle::ArticDetail::Finite(next.torque);
        // Shared pre-step evaluation requires every link awake, not only the
        // struck link. Do not defer sibling activation until island building.
        mSystem.GetBodyInterface().ActivateBodies(mBodies.data(),int(mBodies.size()));
        mPendingImpulses[body]=next;
        return true;
    }
    catch (...) { return false; }
}

void MuscleTreeConstraint::ClearReferenceJoint(size_t child) noexcept
{
    if (child<mReferenceJoints.size())
    {
        if (mReferenceJoints[child].configured) ++mTopologyRevision;
        mReferenceJoints[child].configured=false;
        mOriginHistoryValid=false;
        mEarlyValid=mUsingEarly=false;
        ClearHeldGeometry();
        // Removing topology during an unfinished step invalidates the complete
        // prepared frame. Never silently re-arm it with captured loads lost.
        if (mFinishPending || mPostStage!=0) MarkStepFailed();
    }
}

bool MuscleTreeConstraint::RejoinReferenceTree() noexcept
{
    if (mFinishPending || mPostStage!=0) return false;
    try
    {
        if (mReferenceJoints.size()!=mBodies.size()) return false;
        BodyLockMultiWrite lock(mSystem.GetBodyLockInterface(),mBodies.data(),int(mBodies.size()));
        if (!BodiesValid(false)) return false;
        // Validate the entire topology before the first body write.
        for (size_t k:mOrder) if (k!=mRoot && !mReferenceJoints[k].configured) return false;
        // Explicit out-of-step rejoin is not the continuation of end().
        ClearHeldGeometry();
        mOriginHistoryValid=false;
        mEarlyValid=mUsingEarly=false;
        for (size_t k:mOrder)
        {
            if (k==mRoot) continue;
            Body *p=Resolve(mJoints[k].parent), *c=Resolve(k);
            const auto &j=mReferenceJoints[k];
            if (mJoints[k].kind==VxlMuscle::ArticulationJoint::Kind::Hinge)
            {
                const Vec3 ap=p->GetRotation()*ToVec3(mDrives[k].parentLocalFrame[2]);
                const Vec3 ac=c->GetRotation()*ToVec3(mDrives[k].childLocalFrame[2]);
                const Quat q=ReferenceArcBody(ac,ap,c->GetRotation(),mDriveParameters.swingSingularFloor);
                const RVec3 position=c->GetCenterOfMassPosition()-q*c->GetShape()->GetCenterOfMass();
                mSystem.GetBodyInterfaceNoLock().SetPositionAndRotation(c->GetID(),position,q,EActivation::DontActivate);
                c->GetMotionProperties()->SetAngularVelocity(p->GetAngularVelocity()
                    +ap*(c->GetAngularVelocity()-p->GetAngularVelocity()).Dot(ap));
            }
            const Vec3 rp=p->GetRotation()*j.parentAnchor, rc=c->GetRotation()*j.childAnchor;
            c->AddPositionStep(Vec3(p->GetCenterOfMassPosition()+rp-rc-c->GetCenterOfMassPosition()));
            c->GetMotionProperties()->SetLinearVelocity(p->GetLinearVelocity()
                +p->GetAngularVelocity().Cross(rp)-c->GetAngularVelocity().Cross(rc));
            mSystem.GetBodyInterfaceNoLock().SetPositionAndRotation(c->GetID(),c->GetPosition(),c->GetRotation(),EActivation::DontActivate);
        }
        return true;
    }
    catch (...) { mStatus=Status::NumericalFailure; return false; }
}

void MuscleTreeConstraint::RecordContactPair(const Body &a,const Body &b) noexcept
{
    for (const Body *body:{&a,&b})
    {
        const auto *mp=body->GetMotionPropertiesUnchecked();
        auto *tree=mp ? mp->GetArticulatedVelocityOwner():nullptr;
        if (!tree || tree->mRules!=Rules::Gta4) continue;
        const auto *otherMp=(&a==body ? b:a).GetMotionPropertiesUnchecked();
        if (body==&b && otherMp && otherMp->GetArticulatedVelocityOwner()==tree) continue;
        try
        {
            std::lock_guard<std::mutex> lock(tree->mHeldInputMutex);
            if (!tree->mHeldInputOpen) continue;
            const BodyID x=a.GetID(),y=b.GetID();
            tree->mHeldPairs.emplace_back(x<y ? x:y,x<y ? y:x);
        }
        catch (...) { tree->mSystem.ReportContactVelocityResponseFailure(); }
    }
}

void MuscleTreeConstraint::RecordContactRejection(const Body &a,const Body &b,
    const SubShapeID &partA,const SubShapeID &partB,bool rejectPair) noexcept
{
    for (const Body *body:{&a,&b})
    {
        const auto *mp=body->GetMotionPropertiesUnchecked();
        auto *tree=mp ? mp->GetArticulatedVelocityOwner():nullptr;
        if (!tree || tree->mRules!=Rules::Gta4) continue;
        const auto *otherMp=(&a==body ? b:a).GetMotionPropertiesUnchecked();
        const bool same=otherMp && otherMp->GetArticulatedVelocityOwner()==tree;
        if (body==&b && same) continue;
        const bool flip=body==&b || (same && b.GetID()<a.GetID());
        HeldCandidate c;
        c.own=(flip ? b:a).GetID(); c.other=(flip ? a:b).GetID();
        c.ownPart=(flip ? partB:partA).GetValue();
        c.otherPart=(flip ? partA:partB).GetValue();
        c.point={Vec3::sZero(),Vec3::sZero(),Vec3::sAxisY(),.04f,0};
        c.sensor=true; c.rejection=rejectPair ? 2:1;
        try
        {
            std::lock_guard<std::mutex> lock(tree->mHeldInputMutex);
            if (tree->mHeldInputOpen) tree->mHeldInput.push_back(c);
        }
        catch (...) { tree->mSystem.ReportContactVelocityResponseFailure(); }
    }
}

void MuscleTreeConstraint::RecordShapeFilterRejection(const Body &a,const Shape *shapeA,const SubShapeID &partA,
    const Body &b,const Shape *shapeB,const SubShapeID &partB) noexcept
{
    // Held identities are rigid-body pairs; soft contacts have a separate owner.
    if (!a.IsRigidBody() || !b.IsRigidBody()) return;
    // A filter receives hierarchy prefixes, not full primitive IDs. Walk only
    // the rejected paths, retaining exactly their consumed prefix bits.
    const auto prefixMask=[](const Shape *root,const Shape *target,SubShapeID part,uint32 &mask) {
        SubShapeID rest=part;
        uint bits=0;
        for (;;)
        {
            if (root==target) { mask=uint32((uint64(1)<<bits)-1); return true; }
            if (root->GetType()==EShapeType::Decorated)
                root=static_cast<const DecoratedShape *>(root)->GetInnerShape();
            else if (root->GetType()==EShapeType::Compound)
            {
                const auto *compound=static_cast<const CompoundShape *>(root);
                if (compound->GetNumSubShapes()==0 || !compound->IsSubShapeIDValid(rest)) return false;
                SubShapeID next;
                const uint32 index=compound->GetSubShapeIndexFromID(rest,next);
                bits+=compound->GetSubShapeIDFromIndex(int(index),SubShapeIDCreator()).GetNumBitsWritten();
                rest=next; root=compound->GetSubShape(index).mShape;
            }
            else return false;
        }
    };
    // No held cache exists without a shared owner. Avoid the hierarchy walk on
    // ordinary rigid-body and soft-body filtering paths.
    const auto owner=[](const Body &body) -> MuscleTreeConstraint * {
        const auto *mp=body.GetMotionPropertiesUnchecked();
        return mp ? mp->GetArticulatedVelocityOwner():nullptr;
    };
    MuscleTreeConstraint *ta=owner(a),*tb=owner(b);
    if (!ta && !tb) return;
    uint32 maskA,maskB;
    if (!prefixMask(a.GetShape(),shapeA,partA,maskA)
        || !prefixMask(b.GetShape(),shapeB,partB,maskB)) return;
    if (maskA==0 && maskB==0)
    { RecordContactRejection(a,b,partA,partB,true); return; }
    const auto submit=[&](MuscleTreeConstraint *tree,bool flip) {
        if (!tree || tree->mRules!=Rules::Gta4) return;
        const BodyID own=(flip ? b:a).GetID(),other=(flip ? a:b).GetID();
        const uint32 ownMask=flip ? maskB:maskA,otherMask=flip ? maskA:maskB;
        const uint32 ownPart=(flip ? partB:partA).GetValue(),otherPart=(flip ? partA:partB).GetValue();
        try
        {
            std::lock_guard<std::mutex> lock(tree->mHeldInputMutex);
            if (!tree->mHeldInputOpen) return;
            for (const auto &h:tree->mHeld)
                if (h.own==own && h.other==other && (h.ownPart&ownMask)==(ownPart&ownMask)
                    && (h.otherPart&otherMask)==(otherPart&otherMask))
                {
                    HeldCandidate c;
                    c.own=h.own; c.other=h.other; c.ownPart=h.ownPart; c.otherPart=h.otherPart;
                    c.point={Vec3::sZero(),Vec3::sZero(),Vec3::sAxisY(),.04f,0};
                    c.sensor=true; c.rejection=1;
                    tree->mHeldInput.push_back(c);
                }
        }
        catch (...) { tree->mSystem.ReportContactVelocityResponseFailure(); }
    };
    submit(ta,ta==tb && b.GetID()<a.GetID());
    if (tb!=ta) submit(tb,true);
}

void MuscleTreeConstraint::RecordContactGeometry(const Body &a, const Body &b,
    const ContactManifold &manifold, bool sensor, bool continuous) noexcept
{
    // Sensors are not reference ghost entities. Ghost needs an explicit entity/
    // part adapter; do not manufacture that classification from ContactSettings.
    if (manifold.mRelativeContactPointsOn1.empty()) return;
    const auto owner=[](const Body &body) -> MuscleTreeConstraint * {
        const auto *mp=body.GetMotionPropertiesUnchecked();
        return mp ? mp->GetArticulatedVelocityOwner():nullptr;
    };
    MuscleTreeConstraint *ta=owner(a),*tb=owner(b);
    if (!ta && !tb) return;
    size_t deepest=0;
    float gap=FLT_MAX;
    for (size_t i=0;i<manifold.mRelativeContactPointsOn1.size();++i)
    {
        const Vec3 delta=manifold.mRelativeContactPointsOn2[i]
            -manifold.mRelativeContactPointsOn1[i];
        const float d=ReferenceHeldDot(delta,manifold.mWorldSpaceNormal);
        if (d<gap) { gap=d; deepest=i; }
    }
    const RVec3 pa=manifold.mBaseOffset+manifold.mRelativeContactPointsOn1[deepest];
    const RVec3 pb=manifold.mBaseOffset+manifold.mRelativeContactPointsOn2[deepest];
    const auto submit=[&](MuscleTreeConstraint *tree,bool flip) {
        if (!tree || tree->mRules!=Rules::Gta4) return;
        const Body &own=flip ? b:a,&other=flip ? a:b;
        HeldCandidate c;
        c.sensor=sensor;
        c.own=own.GetID(); c.other=other.GetID();
        c.ownPart=(flip ? manifold.mSubShapeID2:manifold.mSubShapeID1).GetValue();
        c.otherPart=(flip ? manifold.mSubShapeID1:manifold.mSubShapeID2).GetValue();
        const auto local=[](const Body &body,RVec3Arg at) {
            const Mat44 q=Mat44::sRotation(body.GetRotation());
            const Vec3 delta=Vec3(at-body.GetCenterOfMassPosition());
            return Vec3(ReferenceHeldDot(delta,q.GetColumn3(0)),
                ReferenceHeldDot(delta,q.GetColumn3(1)),ReferenceHeldDot(delta,q.GetColumn3(2)));
        };
        c.point={local(own,flip ? pb:pa),local(other,flip ? pa:pb),
            flip ? manifold.mWorldSpaceNormal:-manifold.mWorldSpaceNormal,gap,0};
        try
        {
            std::lock_guard<std::mutex> lock(tree->mHeldInputMutex);
            if (continuous ? tree->mPostStage!=2:!tree->mHeldInputOpen) return;
            tree->mHeldInput.push_back(c);
        }
        catch (...) { tree->mSystem.ReportContactVelocityResponseFailure(); }
    };
    // A same-tree pair has one canonical manifold; commit touches both links.
    submit(ta,ta==tb && b.GetID()<a.GetID());
    if (tb!=ta) submit(tb,true);
}

void MuscleTreeConstraint::ClearHeldGeometry() noexcept
{
    std::lock_guard<std::mutex> lock(mHeldInputMutex);
    mHeldInputOpen=false;
    mHeld.clear(); mHeldScratch.clear(); mHeldInput.clear(); mHeldPairs.clear();
    std::fill(mTouched.begin(),mTouched.end(),uint8(0));
    mHeldPoseValid=false;
}

void MuscleTreeConstraint::CommitHeldGeometry(bool continuous)
{
    // Discovery has joined. Close under the producer lock before consuming;
    // failure cleanup uses this same flag, so late workers cannot refill it.
    std::lock_guard<std::mutex> lock(mHeldInputMutex);
    mHeldInputOpen=false;
    std::fill(mTouched.begin(),mTouched.end(),uint8(0));
    // Pair discovery also refreshes existing held points when narrowphase has
    // no new point. An ordinary contact boolean cannot create held geometry.
    std::sort(mHeldPairs.begin(),mHeldPairs.end());
    for (const auto &h:mHeld)
    {
        const auto pair=h.other<h.own ? std::make_pair(h.other,h.own):std::make_pair(h.own,h.other);
        // Reference world_meet refreshes old world anchors even if its current
        // triangle query adds nothing. Dynamic pairs still require discovery.
        const Body *other=mSystem.GetBodyLockInterfaceNoLock().TryGetBody(h.other);
        if (continuous || (other && other->IsStatic())
            || std::binary_search(mHeldPairs.begin(),mHeldPairs.end(),pair))
            mHeldInput.push_back({h.own,h.other,h.ownPart,h.otherPart,
                {Vec3::sZero(),Vec3::sZero(),Vec3::sAxisY(),.04f,0}});
    }
    // All discrete/late collision workers have joined before this boundary.
    // Sort geometric input rather than preserving nondeterministic worker order.
    const auto key=[](const auto &c) {
        return std::make_tuple(c.own.GetIndexAndSequenceNumber(),c.other.GetIndexAndSequenceNumber(),
            c.ownPart,c.otherPart);
    };
    std::sort(mHeldInput.begin(),mHeldInput.end(),[&](const HeldCandidate &a,const HeldCandidate &b) {
        const auto pa=std::make_pair(a.own,a.other),pb=std::make_pair(b.own,b.other);
        if (pa!=pb) return pa<pb;
        if ((a.rejection==2)!=(b.rejection==2)) return a.rejection==2;
        if (key(a)!=key(b)) return key(a)<key(b);
        if ((a.sensor && a.rejection==0)!=(b.sensor && b.rejection==0))
            return a.sensor && a.rejection==0;
        if (a.rejection!=b.rejection) return a.rejection<b.rejection;
        const auto &p=a.point,&q=b.point;
        return std::make_tuple(p.gap,p.local.GetX(),p.local.GetY(),p.local.GetZ(),
            p.ground.GetX(),p.ground.GetY(),p.ground.GetZ(),
            p.normal.GetX(),p.normal.GetY(),p.normal.GetZ())
            <std::make_tuple(q.gap,q.local.GetX(),q.local.GetY(),q.local.GetZ(),
            q.ground.GetX(),q.ground.GetY(),q.ground.GetZ(),
            q.normal.GetX(),q.normal.GetY(),q.normal.GetZ());
    });
    std::sort(mHeld.begin(),mHeld.end(),[&](const HeldManifold &a,const HeldManifold &b) { return key(a)<key(b); });
    // Move point buffers through reusable scratch. In-place merging would
    // overwrite an old identity when a newly discovered key sorts before it.
    mHeldScratch.clear();
    size_t old=0;
    for (size_t first=0;first<mHeldInput.size();)
    {
        if (mHeldInput[first].rejection==2)
        {
            const auto &rejected=mHeldInput[first];
            size_t end=first+1;
            while (end<mHeldInput.size() && mHeldInput[end].own==rejected.own
                && mHeldInput[end].other==rejected.other) ++end;
            first=end;
            continue;
        }
        size_t end=first+1;
        while (end<mHeldInput.size() && key(mHeldInput[end])==key(mHeldInput[first])) ++end;
        const auto &c=mHeldInput[first];
        while (old<mHeld.size() && key(mHeld[old])<key(c)) ++old;
        HeldManifold h;
        if (old<mHeld.size() && key(mHeld[old])==key(c)) h=std::move(mHeld[old++]);
        else { h.own=c.own; h.other=c.other; h.ownPart=c.ownPart; h.otherPart=c.otherPart; h.points.reserve(6); }
        const Body *a=mSystem.GetBodyLockInterfaceNoLock().TryGetBody(h.own);
        const Body *b=mSystem.GetBodyLockInterfaceNoLock().TryGetBody(h.other);
        if (!a || !b || !a->IsInBroadPhase() || !b->IsInBroadPhase()
            || a->IsSensor() || b->IsSensor() || c.sensor
            || !ValidHeldPart(*a,h.ownPart) || !ValidHeldPart(*b,h.otherPart)
            || !a->GetCollisionGroup().CanCollide(b->GetCollisionGroup())
            || !mSystem.GetObjectLayerPairFilter().ShouldCollide(a->GetObjectLayer(),b->GetObjectLayer())
            || !mSystem.GetObjectVsBroadPhaseLayerFilter().ShouldCollide(a->GetObjectLayer(),b->GetBroadPhaseLayer()))
        { first=end; continue; }
        // Native shape/COM/cache invalidation invalidates the old local witnesses,
        // not the freshly accepted manifold collected after that invalidation.
        if (h.ownRevision!=a->GetHeldGeometryRevision() || h.otherRevision!=b->GetHeldGeometryRevision()
            || (!continuous && (a->IsCollisionCacheInvalid() || b->IsCollisionCacheInvalid()))
            || std::any_of(mHeldInput.begin()+first,mHeldInput.begin()+end,
                [](const HeldCandidate &v) { return v.rejection!=0; })) h.points.clear();
        h.ownRevision=a->GetHeldGeometryRevision(); h.otherRevision=b->GetHeldGeometryRevision();
        // hold(): near replacement only considers aged points. One deepest
        // native candidate per identity, not one point per solver constraint.
        if (c.point.gap<.02f)
        {
            size_t near=h.points.size(); float distance=.0004f;
            for (size_t i=0;i<h.points.size();++i)
            {
                const float d=(h.points[i].local-c.point.local).LengthSq();
                if (d<distance && h.points[i].age!=0) { distance=d; near=i; }
            }
            if (near<h.points.size()) h.points[near]=c.point;
            else if (h.points.size()<6) h.points.push_back(c.point);
            else
            {
                // Reference replaced(): bounded seven-element geometric hull
                // reduction. Reject the new point if it lies behind an edge.
                Vec3 p[7]; size_t idx[7];
                for (size_t i=0;i<6;++i) { p[i]=h.points[i].local; idx[i]=i; }
                p[6]=c.point.local; idx[6]=6;
                const Vec3 axis=p[1]-p[0]; Vec3 n=ReferenceCross(axis,p[2]-p[0]);
                for (size_t i=3;i<6 && n.LengthSq()<1.e-6f;++i) n=ReferenceCross(axis,p[i]-p[0]);
                const Vec3 d=ReferenceCross(n,axis); size_t m=0; Vec3 bar=Vec3::sReplicate(1.e30f);
                for (size_t i=0;i<7;++i)
                    if (ReferenceHeldDot(d,p[i])<bar.ReduceMax()) { m=i; bar=p[i]; }
                std::swap(p[0],p[m]); std::swap(idx[0],idx[m]);
                for (size_t pass=0;pass<6;++pass)
                {
                    bool swapped=false;
                    for (size_t i=1;i<6;++i) if (ReferenceHeldDot(n,ReferenceCross(p[i]-p[0],p[i+1]-p[0]))<0)
                    { std::swap(p[i],p[i+1]); std::swap(idx[i],idx[i+1]); swapped=true; }
                    if (!swapped) break;
                }
                size_t at=0; float least=1.e30f; bool rejected=false;
                for (size_t i=0;i<7;++i)
                {
                    const size_t j=(i+1)%7,l=(i+2)%7;
                    const float area=ReferenceHeldDot(n,ReferenceCross(p[j]-p[i],p[l]-p[i]));
                    if (idx[j]==6) { if (area<0) { rejected=true; break; } }
                    else if (area<least) { at=j; least=area; }
                }
                if (!rejected && idx[at]<6) h.points[idx[at]]=c.point;
            }
        }
        if (continuous)
        {
            // Discrete history was refreshed already. Only newly accepted CCD
            // witnesses enter age 1; never age or slide-retire old points twice.
            for (auto &p:h.points) if (p.age==0) p.age=1;
        }
        else
        {
        const Mat44 qa=Mat44::sRotation(a->GetRotation()),qb=Mat44::sRotation(b->GetRotation());
        // Work relative to the own COM rather than rounding absolute world coordinates.
        const Vec3 otherOrigin=Vec3(b->GetCenterOfMassPosition()-a->GetCenterOfMassPosition());
        const auto ends=[&](const HeldPoint &p) {
            return std::make_pair(ReferenceHeldPoint(qa,Vec3::sZero(),p.local),
                ReferenceHeldPoint(qb,otherOrigin,p.ground));
        };
        // Reference ages all points before swap-removal; a swapped tail must
        // neither age twice nor skip the gap update.
        for (auto &p:h.points)
        {
            if (p.age!=0)
            {
                const auto at=ends(p);
                p.gap=ReferenceHeldDot(at.first-at.second,p.normal);
            }
            p.age=uint16(p.age+(p.age==1 ? 2:1));
        }
        size_t worst=h.points.size(); float slip=0;
        for (size_t i=0;i<h.points.size();)
        {
            auto &p=h.points[i];
            if (p.gap>=.04f) { p=h.points.back(); h.points.pop_back(); continue; }
            const auto at=ends(p);
            // world_meet uses the stored gap for new/clamped polygon points;
            // pair manifolds project the current endpoints directly.
            const float normalGap=b->IsStatic() ? p.gap:ReferenceHeldDot(at.first-at.second,p.normal);
            const Vec3 projected(std::fma(-p.normal.GetX(),normalGap,at.first.GetX()),
                std::fma(-p.normal.GetY(),normalGap,at.first.GetY()),
                std::fma(-p.normal.GetZ(),normalGap,at.first.GetZ()));
            const Vec3 tangent=at.second-projected;
            const float d=ReferenceHeldDot(tangent,tangent);
            if (p.age>4 && d>slip && d>.0004f) { worst=i; slip=d; }
            ++i;
        }
        if (worst<h.points.size())
        { h.points[worst]=h.points.back(); h.points.pop_back(); }
        }
        if (!h.points.empty())
        {
            const size_t own=GetBodyIndex(h.own),other=GetBodyIndex(h.other);
            if (own<mTouched.size()) mTouched[own]=1;
            if (other<mTouched.size()) mTouched[other]=1;
            mHeldScratch.push_back(std::move(h));
        }
        first=end;
    }
    mHeld.swap(mHeldScratch);
    mHeldScratch.clear();
    mHeldInput.clear(); mHeldPairs.clear();
}

void MuscleTreeConstraint::CollectReferenceLimitRows(std::vector<ReferenceLimitRow> &rows, bool hard, bool heldSolvePose) const
{
    for (size_t k:mOrder) if (k!=mRoot) CollectReferenceJointRows(k,rows,hard,heldSolvePose);
}

void MuscleTreeConstraint::CollectReferenceJointRows(size_t k, std::vector<ReferenceLimitRow> &rows, bool hard, bool heldSolvePose) const
{
    using namespace VxlMuscle;
    const auto &j=mReferenceJoints[k];
    if (!j.configured) throw std::invalid_argument("Missing reference joint");
    const size_t p=mJoints[k].parent;
    const Frame pf=RotateFrame(heldSolvePose ? mEarlyState[p].rotation:Resolve(p)->GetRotation(),mDrives[k].parentLocalFrame);
    const Frame cf=RotateFrame(heldSolvePose ? mEarlyState[k].rotation:Resolve(k)->GetRotation(),mDrives[k].childLocalFrame);
    const auto speedOf=[&](Vec3Arg u,bool zyx=false) {
        const auto project=[&](Vec3Arg w) {
            return zyx ? std::fma(w.GetX(),u.GetX(),std::fma(w.GetY(),u.GetY(),w.GetZ()*u.GetZ()))
                : std::fma(w.GetX(),u.GetX(),std::fma(w.GetZ(),u.GetZ(),w.GetY()*u.GetY()));
        };
        return project(mLimitBaseAngular[k])-project(mLimitBaseAngular[p]);
    };
    auto add=[&](Vec3Arg axis,float over,float scale,float acceleration,bool softActive=false,uint32 slot=0) {
        const float speed=speedOf(axis,hard && slot==1);
        const bool stale=hard && mJoints[k].kind==ArticulationJoint::Kind::Hinge
            && over<=0.f && std::isfinite(mResult.hingeSpeed[k]);
        const float base=stale ? mResult.hingeSpeed[k]
            *(axis.Dot(ToVec3(cf[2]))>=0.f ? 1.f:-1.f):speed;
        rows.push_back({p,k,axis,over,scale,acceleration,base,softActive,slot});
    };
    constexpr float margin=.03f,gain=4.f;
    if (mJoints[k].kind==ArticulationJoint::Kind::Hinge)
    {
        float lo=j.lower+margin,hi=j.upper-margin;
        if (lo>hi) lo=hi=(j.lower+j.upper)*.5f;
        const float a=HingeAngle(pf,cf);
        if (!hard)
        {
            // limits(): keep the canonical hinge axis and signed overrun.
            // The soft torque multiplies reciprocal, gain, then f in that order.
            const float oh=a-hi,ol=a-lo;
            if (!(oh>0.f) && ol>=0.f) return;
            const Vec3 axis=ToVec3(cf[2]);
            const float over=oh>=0.f ? oh:ol,w=speedOf(axis);
            float f=over;
            if (!(w*over>=0.f))
            {
                const float sd=w*mDeltaTime;
                f=sd+over;
                if (sd*f>=0.f) return;
            }
            add(axis,over,1.f,f,true);
            return;
        }
        const bool inside=a>lo && a<hi;
        if (inside && (!hard || mRules!=Rules::Gta4 || !mTouched[k])) return;
        // GTA4 touched hinges choose the nearest contracted side; ties use lo.
        const float side=a>=hi || (inside && hi-a<a-lo) ? 1.f:-1.f;
        const float over=side*(side>0 ? a-hi:a-lo);
        const Vec3 axis=ToVec3(cf[2])*side;
        const float speed=speedOf(axis);
        float f=over;
        if (speed*over<0) { const float sd=speed*mDeltaTime; f=sd+over; if (sd*f>=0) f=0; }
        add(axis,over,1.f,-gain*f,f!=0.f);
    }
    else
    {
        const auto st=DecomposeSwing(pf,cf,mDriveParameters.swingSingularFloor);
        // Fixed no-game kv73: lean_limit floors both contracted radii.
        const float l0=std::max(.0001f,j.ballLimits.GetX()-margin);
        const float l1=std::max(.0001f,j.ballLimits.GetY()-margin);
        const auto dotYXZ=[](const VxlMuscle::Vector &a,const VxlMuscle::Vector &b) {
            return std::fma(a[2],b[2],std::fma(a[0],b[0],a[1]*b[1]));
        };
        const float x=dotYXZ(st.s,pf[1])/l0,y=dotYXZ(st.s,pf[0])/l1;
        const float ellipse=(std::fma(y,y,x*x)*st.theta)*st.theta;
        if (!(ellipse<1.f))
        {
            const Vec3 axis=ToVec3(st.s),across=ToVec3(st.across);
            const float over=st.theta-st.theta/std::sqrt(ellipse),speed=speedOf(axis);
            const float f=std::fma(hard ? std::min(0.f,speed):(speed>=0.f ? 0.f:speed),mDeltaTime,over);
            const bool active=f>0 || speed>0;
            add(axis,over,1.f,active ? -gain*f:0.f,active);
            const float crossSpeed=speedOf(across);
            // Keep the transverse equation in the coupled soft solve
            // even when its RHS is zero, as in the mirror connector.
            add(hard && crossSpeed<0 ? -across:across,0,1.f,
                active ? (hard ? -std::abs(crossSpeed):-crossSpeed):0.f,active,1);
        }
        const float twist=std::max(0.f,j.ballLimits.GetZ()-margin);
        if ((!(st.twist-twist<0.f) || !(twist+st.twist>0.f)) && (!hard || st.k>0))
        {
            const float limit=!(st.twist-twist<0.f) ? twist:-twist;
            // With a zero contracted limit, -0 is not a negative limit in
            // limits(); do not flip the soft axis merely because twist < 0.
            const float side=hard ? (limit>0.f ? 1.f:-1.f):(limit<0.f ? -1.f:1.f);
            const Vec3 axis=ToVec3(st.bis)*side;
            const float over=(st.twist-limit)*side;
            const float speed=hard ? speedOf(axis)*st.k:(speedOf(ToVec3(st.bis))*st.k)*side;
            const float f=hard ? std::fma(std::min(0.f,speed),mDeltaTime,std::max(0.f,over))
                : std::fma(speed>=0.f ? 0.f:speed,mDeltaTime,over>=0.f ? over:0.f);
            const bool active=f>0 || speed>=0;
            const float reciprocal=st.k!=0.f ? 1.f/st.k:std::numeric_limits<float>::max();
            add(axis,over,st.k,active ? (hard ? -gain*f/st.k:reciprocal*-(gain*f)):0.f,active,2);
        }
    }
}

void MuscleTreeConstraint::PrepareReferenceSoftLimits(const VxlMuscle::MuscleArticulation &tree,
    std::vector<VxlMuscle::ArticulationWrench> &rates)
{
    using namespace VxlMuscle;
    // Only geometric torque rates belong before free motion/contact discovery.
    // Rdr2 still consumes authored soft limits in EvaluateDrives.
    if (mRules==Rules::Rdr2) return;
    std::vector<ReferenceLimitRow> rows;
    CollectReferenceLimitRows(rows,false);
    const size_t n=rows.size();
    if (n==0) return;
    // Each response has only two torque inputs. Reuse their zeroed load storage
    // across axes instead of allocating and clearing a complete tree per axis.
    std::vector<ArticulationWrench> load(mBodies.size());
    // Reference limits() solves torque RATES per joint (at most 3 axes).
    // Cross-joint entries are not needed; Velocities integrates dt once.
    for (size_t first=0;first<n;)
    {
        size_t end=first+1; while (end<n && rows[end].child==rows[first].child) ++end;
        size_t active[3],m=0;
        for (size_t i=first;i<end;++i) if (rows[i].softActive) active[m++]=i;
        if (m!=0)
        {
            VxlMuscle::Vector responses[3];
            for (size_t i=0;i<m;++i)
            {
                const auto &r=rows[active[i]];
                load[r.parent].torque=ToVector(-r.axis);
                load[r.child].torque=ToVector(r.axis);
                const auto motion=tree.Solve(load);
                responses[i]=ArticDetail::Sub(motion[r.child].angular,motion[r.parent].angular);
                load[r.parent].torque={}; load[r.child].torque={};
            }
            Response matrix{};
            VxlMuscle::Vector rhs{},solution{};
            const auto project=[](Vec3Arg u,const VxlMuscle::Vector &v,size_t order) {
                const float x=u.GetX()*v[0],y=u.GetY()*v[1];
                if (order==0) return std::fma(u.GetZ(),v[2],std::fma(u.GetX(),v[0],y));
                if (order==1) return std::fma(u.GetX(),v[0],std::fma(u.GetZ(),v[2],y));
                return std::fma(u.GetY(),v[1],std::fma(u.GetZ(),v[2],x));
            };
            for (size_t i=0;i<m;++i)
            {
                const auto &r=rows[active[i]];
                rhs[i]=r.acceleration;
                for (size_t c=0;c<m;++c)
                {
                    const auto &v=responses[c];
                    // Reference row dot orders: 1=yzx, 2=yxz/yzx,
                    // 3=xzy/yzx/yxz. Matrix is column-organized.
                    const size_t order=m==1 ? 1 : m==2 ? (i==0 ? 0:1) : (i==0 ? 2:i==1 ? 1:0);
                    matrix[c][i]=project(r.axis,v,order);
                }
            }
            const auto reciprocal=[](float d) {
                return d!=0.f ? 1.f/d:std::numeric_limits<float>::max();
            };
            if (m==1)
                solution[0]=mJoints[rows[first].child].kind==ArticulationJoint::Kind::Hinge
                    ? -((reciprocal(matrix[0][0])*4.f)*rhs[0])
                    : reciprocal(matrix[0][0])*rhs[0];
            else if (m==2)
            {
                const float r=reciprocal(std::fma(matrix[1][1],matrix[0][0],-matrix[1][0]*matrix[0][1]));
                solution[0]=std::fma(matrix[1][1],rhs[0],-rhs[1]*matrix[1][0])*r;
                solution[1]=std::fma(rhs[1],matrix[0][0],-matrix[0][1]*rhs[0])*r;
            }
            else
            {
                // limits() passes its three equation rows directly to solve3.
                std::swap(matrix[0][1],matrix[1][0]);
                std::swap(matrix[0][2],matrix[2][0]);
                std::swap(matrix[1][2],matrix[2][1]);
                SolveRankedResponse(matrix,rhs,mDriveParameters.responseAbsoluteFloor,
                    mDriveParameters.responseRelativeTolerance,solution);
            }
            VxlMuscle::Vector torque{};
            for (size_t i=0;i<m;++i)
            {
                RequireFinite(solution[i]);
                const auto axis=ToVector(rows[active[i]].axis);
                for (size_t c=0;c<3;++c)
                    torque[c]=i==0 ? axis[c]*solution[i]:std::fma(axis[c],solution[i],torque[c]);
            }
            ArticDetail::Finite(torque);
            const auto &r=rows[first];
            rates[r.child].torque=Add(rates[r.child].torque,torque);
            rates[r.parent].torque=ArticDetail::Sub(rates[r.parent].torque,torque);
        }
        first=end;
    }
}

void MuscleTreeConstraint::PrepareReferenceHardLimits(bool append)
{
    using namespace VxlMuscle;
    std::vector<ReferenceLimitRow> rows;
    if (append)
    {
        // CCD changes touched, not the original row geometry. Only newly
        // touched hinges can add a row; do not rebuild ball rows or old lambdas.
        for (size_t k:mOrder)
            if (k!=mRoot && mTouched[k] && mJoints[k].kind==ArticulationJoint::Kind::Hinge
                && std::none_of(mLimitVelocityRows.begin(),mLimitVelocityRows.end(),
                    [&](const LimitVelocityRow &old) { return old.child==k; }))
                CollectReferenceJointRows(k,rows,true,true);
        if (rows.empty()) return;
    }
    else CollectReferenceLimitRows(rows,true);
    std::vector<ArticulationLink> links;
    std::vector<ArticulationJoint> joints;
    auto drives=mDrives; Snapshot(links,joints,drives,append);
    MuscleArticulation tree(links,joints,mOrder,mArticulation);
    std::vector<LimitVelocityRow> velocityRows;
    std::vector<LimitPositionRow> positionRows;
    velocityRows.reserve(rows.size()); positionRows.reserve(rows.size());
    std::vector<ArticulationWrench> load(rows.empty() ? 0:mBodies.size());
    for (const auto &r:rows)
    {
        load[r.parent].torque=ToVector(-r.axis); load[r.child].torque=ToVector(r.axis);
        const auto motion=tree.Solve(load);
        load[r.parent].torque={}; load[r.child].torque={};
        std::vector<ArticulationVelocity> response(mBodies.size());
        for (size_t k=0;k<mBodies.size();++k)
            response[k]={Add(motion[k].originLinear,Cross(motion[k].angular,
                links[k].position)),motion[k].angular};
        const Vec3 angularResponse=ToVec3(response[r.child].angular)
            -ToVec3(response[r.parent].angular);
        // limit_rows(): sdot(u, artic.answer(k,u), "yzx") * c.
        const float inverseMass=std::fma(r.axis.GetX(),angularResponse.GetX(),
            std::fma(r.axis.GetZ(),angularResponse.GetZ(),r.axis.GetY()*angularResponse.GetY()))*r.scale;
        if (!(inverseMass>0) || !std::isfinite(inverseMass))
            throw std::invalid_argument("Invalid articulated limit response");
        // G11 consumes impulse deltas; native rows consume full velocities.
        const float freeSpeed=ReferenceHeldDot(mLimitFreeAngular[r.child],r.axis)
            -ReferenceHeldDot(mLimitFreeAngular[r.parent],r.axis);
        const float margin=.03f-r.over;
        const float target=std::fma(-margin>=0.f ? 0.f:margin,1.f/mDeltaTime,-(r.speed*r.scale));
        const float allowance=target+freeSpeed;
        RequireFinite(allowance); RequireFinite(r.over);
        velocityRows.push_back({r.parent,r.child,r.axis,r.scale,
            allowance,inverseMass,0,std::move(response)});
        positionRows.push_back({r.over-.03f,0});
    }
    // Both consumers receive the same pose, direction, response and ordering.
    if (append)
    {
        for (auto &row:velocityRows) mLimitVelocityRows.push_back(std::move(row));
        mLimitPositionRows.insert(mLimitPositionRows.end(),positionRows.begin(),positionRows.end());
    }
    else
    {
        mLimitVelocityRows.swap(velocityRows);
        mLimitPositionRows.swap(positionRows);
    }
}

bool MuscleTreeConstraint::SolveSharedLimitVelocities() noexcept
{
    if (mPostStage==3) return false;
    if (mPostStage!=2 || !mBeforeMotionValid)
    { MarkStepFailed(Status::InvalidInput); return false; }
    bool changed=false;
    try
    {
        for (auto &row:mLimitVelocityRows)
        {
            // G11 projects each endpoint before subtraction; projecting a
            // rounded relative spin changes cancellation at a stale boundary.
            const float speed=ReferenceHeldDot(Resolve(row.child)->GetAngularVelocity(),row.axis)
                -ReferenceHeldDot(Resolve(row.parent)->GetAngularVelocity(),row.axis);
            const float next=std::max(0.f,row.lambda+(speed-row.allowance)/row.inverseMass);
            const float delta=next-row.lambda;
            if (!std::isfinite(delta)) throw std::invalid_argument("Invalid limit impulse");
            if (delta==0) continue;
            for (size_t k=0;k<mBodies.size();++k)
            {
                VxlMuscle::ArticDetail::Finite(VxlMuscle::Add(ToVector(Resolve(k)->GetLinearVelocity()),
                    VxlMuscle::Scale(row.response[k].linear,-delta)));
                VxlMuscle::ArticDetail::Finite(VxlMuscle::Add(ToVector(Resolve(k)->GetAngularVelocity()),
                    VxlMuscle::Scale(row.response[k].angular,-delta)));
            }
            for (size_t k=0;k<mBodies.size();++k)
            {
                auto *mp=Resolve(k)->GetMotionProperties();
                mp->AddLinearVelocityStep(ToVec3(row.response[k].linear)*-delta);
                mp->AddAngularVelocityStep(ToVec3(row.response[k].angular)*-delta);
            }
            row.lambda=next;
            changed=true;
        }
    }
    catch (...) { MarkStepFailed(); return false; }
    return changed;
}

void MuscleTreeConstraint::FinishVelocitySolve()
{
    if (!mPostIntegrationDrive || mPostStage==3) return;
    if (mPostStage!=2 || !mBeforeMotionValid || mDeferredVelocity.size()!=mBodies.size())
    { MarkStepFailed(Status::InvalidInput); return; }
    try
    {
        if (!mHeldInput.empty())
        {
            CommitHeldGeometry(true);
            const size_t oldRows=mLimitVelocityRows.size();
            PrepareReferenceHardLimits(true);
            if (mLimitVelocityRows.size()!=oldRows)
            {
                CalculateSolverSteps steps(mSystem.GetPhysicsSettings());
                steps(this);
                for (size_t k=0;k<mBodies.size();++k) steps(Resolve(k)->GetMotionProperties());
                steps.Finalize();
                for (uint i=0;i<steps.GetNumVelocitySteps();++i) if (!SolveSharedLimitVelocities()) break;
                if (mPostStage==3) return;
            }
        }
        const float damp=mRules==Rules::Rdr2 ? 1.f:std::fma(-mGlobalDamping,mDeltaTime,1.f);
        if (!(mDeltaTime>0) || !std::isfinite(damp) || damp<0 || !BodiesValid(true))
            throw std::invalid_argument("Invalid articulated velocity finish");
        // Native solver increments may exceed the public velocity setters'
        // configured caps. Validate first, then cap once at this tree boundary.
        for (size_t k=0;k<mBodies.size();++k)
        {
            const auto *mp=Resolve(k)->GetMotionProperties();
            VxlMuscle::ArticDetail::Finite(VxlMuscle::Add(ToVector(mp->GetLinearVelocity()),mDeferredVelocity[k].linear));
            VxlMuscle::ArticDetail::Finite(VxlMuscle::Add(ToVector(mp->GetAngularVelocity()),mDeferredVelocity[k].angular));
            VxlMuscle::RequireNonNegative(mp->GetMaxLinearVelocity());
            VxlMuscle::RequireNonNegative(mp->GetMaxAngularVelocity());
        }
        for (size_t k=0;k<mBodies.size();++k)
        {
            auto *mp=Resolve(k)->GetMotionProperties();
            Vec3 v=mp->GetLinearVelocity()+ToVec3(mDeferredVelocity[k].linear);
            Vec3 w=mp->GetAngularVelocity()+ToVec3(mDeferredVelocity[k].angular);
            const float linearCap=std::min(mp->GetMaxLinearVelocity(),mLinearCap);
            const float angularCap=std::min(mp->GetMaxAngularVelocity(),mAngularCap);
            v=ReferenceCap(v,linearCap);
            w=ReferenceCap(w,angularCap);
            mp->SetLinearVelocity(v*damp);
            mp->SetAngularVelocity(w*damp);
            mDeferredVelocity[k]={};
        }
        // middle(): root is the common origin, so v - w x x is v here.
        mRootOriginLinear=Resolve(mRoot)->GetLinearVelocity();
        mHistoryOrigin=Resolve(mRoot)->GetCenterOfMassPosition();
        mOriginHistoryValid=true;
        mPostStage=4;
    }
    catch (...) { MarkStepFailed(); }
}

void MuscleTreeConstraint::PreparePositionSolve()
{
    if (!mPostIntegrationDrive || mPostStage==3) return;
    if (mPostStage!=4 || !mBeforeMotionValid)
    { MarkStepFailed(Status::InvalidInput); return; }
    try
    {
        const float damp=mRules==Rules::Rdr2 ? 1.f:std::fma(-mGlobalDamping,mDeltaTime,1.f);
        if (!(mDeltaTime>0) || !std::isfinite(mDeltaTime) || !std::isfinite(damp) || damp<0)
            throw std::invalid_argument("Invalid position damping/timestep");
        mPositionRootStart=Resolve(mRoot)->GetCenterOfMassPosition();
        // Velocity and push rows were prepared together before warm start.
        // Neither solver-updated spins nor later integration may select new axes
        // or refactor the response here.
        if (mLimitPositionRows.size()!=mLimitVelocityRows.size())
            throw std::invalid_argument("Mismatched prepared limit rows");
        // Keep the solve pose fixed. Native contact rows and joint limits add
        // into the same displacement vectors; cap/damp only at publication.
        mPostStage=5;
    }
    catch (...) { MarkStepFailed(); }
}

bool MuscleTreeConstraint::CanAccumulatePositionPush(size_t index,Vec3Arg linear,Vec3Arg angular) const noexcept
{
    if (mPostStage!=5 || index>=mBodies.size()) return false;
    const Vec3 p=mLimitPositionPush[index]+linear,r=mLimitRotationPush[index]+angular;
    return std::isfinite(p.GetX()) && std::isfinite(p.GetY()) && std::isfinite(p.GetZ())
        && std::isfinite(r.GetX()) && std::isfinite(r.GetY()) && std::isfinite(r.GetZ());
}

void MuscleTreeConstraint::AccumulatePositionPush(size_t index,Vec3Arg linear,Vec3Arg angular) noexcept
{
    JPH_ASSERT(CanAccumulatePositionPush(index,linear,angular));
    mLimitPositionPush[index]+=linear;
    mLimitRotationPush[index]+=angular;
}

void MuscleTreeConstraint::FinishPositionSolve()
{
    if (!mPostIntegrationDrive || mPostStage==3) return;
    if (mPostStage!=5 || !mBeforeMotionValid)
    { MarkStepFailed(Status::InvalidInput); return; }
    try
    {
        const float damp=mRules==Rules::Rdr2 ? 1.f:std::fma(-mGlobalDamping,mDeltaTime,1.f);
        if (!(mDeltaTime>0) || !std::isfinite(mDeltaTime) || !std::isfinite(damp) || damp<0)
            throw std::invalid_argument("Invalid position publication timestep/damping");
        for (size_t k=0;k<mBodies.size();++k)
        {
            auto &staged=mStagedPosition[k];
            staged.body=Resolve(k);
            if (!staged.body) throw std::invalid_argument("Missing position publication body");
            // Row/getter/replay caches keep the fixed-pose displacements. Only
            // this local velocity enters rigid::integrate's kv50 branch.
            const Vec3 push=(ReferenceCap(mLimitPositionPush[k]/mDeltaTime,
                mPositionCap/mDeltaTime)*damp)*mDeltaTime;
            const Vec3 turn=ReferenceCap(mLimitRotationPush[k]/mDeltaTime,
                mRotationCap/mDeltaTime)*damp;
            VxlMuscle::ArticDetail::Finite(ToVector(push));
            VxlMuscle::ArticDetail::Finite(ToVector(turn));
            staged.rotation=ReferenceIntegratedRotation(staged.body->GetRotation(),
                turn,mDeltaTime,1.e-6f); // no-game kv50
            staged.position=staged.body->GetCenterOfMassPosition()+push;
            staged.linearDelta=staged.angularDelta=Vec3::sZero();
        }
        // Rejoin scratch poses without touching bodies or generating another push.
        RejoinStagedTree();
        auto &root=mStagedPosition[mRoot];
        const Vec3 shift=Vec3(root.position-mPositionRootStart);
        RejoinStagedVelocities(root.body->GetAngularVelocity().Cross(shift));
        ValidateStagedPosition();
        // end(): recentre changes origin-linear history with the saved root
        // spin, not the push rotation. Other links are resampled next begin().
        // Match the exact COM reconstruction performed by the body setter.
        // Scratch COM may differ after shape-origin subtraction/addition.
        const RVec3 publishedOrigin=root.origin+root.rotation*root.body->GetShape()->GetCenterOfMass();
        const Vec3 rootHistory=mRootOriginLinear+root.body->GetAngularVelocity().Cross(
            Vec3(publishedOrigin-mHistoryOrigin));
        VxlMuscle::ArticDetail::Finite(ToVector(rootHistory));
        // The island exclusively owns these bodies. No allocation, rejoin or
        // fallible numerical calculation remains between these body writes.
        for (const auto &staged:mStagedPosition)
        {
            staged.body->SetPositionAndRotationInternal(staged.origin,staged.rotation,false);
            auto *mp=staged.body->GetMotionProperties();
            mp->AddAngularVelocityStep(staged.angularDelta);
            mp->AddLinearVelocityStep(staged.linearDelta);
        }
        // Keep the exact published COM so roundoff cannot masquerade as an
        // external pose edit at the next begin(). All arithmetic was validated.
        mRootOriginLinear=rootHistory;
        mHistoryOrigin=publishedOrigin;
        mPostStage=6;
    }
    catch (...) { MarkStepFailed(); }
}

void MuscleTreeConstraint::FinishSleepAndMoveEarly(bool asleep)
{
    if (!mPostIntegrationDrive || mPostStage==3 || mRules!=Rules::Rdr2) return;
    mEarlyValid=false;
    if (asleep) { mOriginHistoryValid=false; return; }
    if (mPostStage!=6 || !mBeforeMotionValid || !mOriginHistoryValid)
    { MarkStepFailed(Status::InvalidInput); return; }
    try
    {
        // ragdoll::move_early: save collision geometry, moved(current v,w),
        // rejoin, then recentre history. Same island owns every write here.
        const RVec3 origin=Resolve(mRoot)->GetCenterOfMassPosition();
        for (size_t k=0;k<mBodies.size();++k)
        {
            Body *body=Resolve(k);
            if (!body) throw std::invalid_argument("Missing early-motion body");
            const Vec3 v=body->GetLinearVelocity(),w=body->GetAngularVelocity();
            mEarlySweep[k]={body->GetCenterOfMassPosition(),body->GetRotation(),v,w};
            auto &staged=mStagedPosition[k]; staged.body=body;
            const Vec3 local=Vec3(body->GetCenterOfMassPosition()-origin);
            staged.position=origin+Vec3(std::fma(v.GetX(),mDeltaTime,local.GetX()),
                std::fma(v.GetY(),mDeltaTime,local.GetY()),std::fma(v.GetZ(),mDeltaTime,local.GetZ()));
            staged.rotation=ReferenceIntegratedRotation(body->GetRotation(),w,mDeltaTime,1.e-6f);
            staged.linearDelta=staged.angularDelta=Vec3::sZero();
        }
        RejoinStagedTree();
        RejoinStagedVelocities(Vec3::sZero());
        ValidateStagedPosition();
        const auto &root=mStagedPosition[mRoot];
        const RVec3 published=root.origin+root.rotation*root.body->GetShape()->GetCenterOfMass();
        const Vec3 history=mRootOriginLinear+root.body->GetAngularVelocity().Cross(
            Vec3(published-mHistoryOrigin));
        VxlMuscle::ArticDetail::Finite(ToVector(history));
        for (const auto &staged:mStagedPosition)
        {
            staged.body->SetPositionAndRotationInternal(staged.origin,staged.rotation,false);
            auto *mp=staged.body->GetMotionProperties();
            mp->AddLinearVelocityStep(staged.linearDelta);
            mp->AddAngularVelocityStep(staged.angularDelta);
        }
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *body=Resolve(k);
            mEarlyState[k]={body->GetCenterOfMassPosition(),body->GetRotation(),
                body->GetLinearVelocity(),body->GetAngularVelocity()};
        }
        mRootOriginLinear=history; mHistoryOrigin=published;
        mEarlyValid=true;
    }
    catch (...) { MarkStepFailed(); }
}

bool MuscleTreeConstraint::FinishSleepingStep() noexcept
{
    if (!mPostIntegrationDrive || mPostStage==3) return false;
    if (mPostStage!=0 || !mFinishPending || !mConsumed || !mBeforeMotionValid
        || mExternalRates.size()!=mBodies.size())
    { MarkStepFailed(Status::InvalidInput); return false; }
    try
    {
        // Exclusive post-Update boundary. Validate ALL targets and sums before
        // returning captured application loads to any sleeping body. IsActive()
        // alone cannot validate targets: it also returns false for missing bodies.
        if (!BodiesValid(false)) { MarkStepFailed(Status::InvalidBodies); return false; }
        auto external=mExternalRates;
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *body=Resolve(k);
            if (body->IsActive()) { MarkStepFailed(Status::InvalidInput); return false; }
            external[k].torque=VxlMuscle::ArticDetail::Sub(external[k].torque,VxlMuscle::Cross(
                ToVector(Vec3(mBeforeMotion[k].position-mBeforeMotion[mRoot].position)),external[k].force));
            const auto *mp=body->GetMotionProperties();
            VxlMuscle::ArticDetail::Finite(VxlMuscle::Add(
                ToVector(mp->GetAccumulatedForce()),external[k].force));
            VxlMuscle::ArticDetail::Finite(VxlMuscle::Add(
                ToVector(mp->GetAccumulatedTorque()),external[k].torque));
        }
        // No collision or explicit wake occurred. Do not consume loads or queued
        // impulses without integration, and do not mark the submitted frame applied.
        for (size_t k=0;k<mBodies.size();++k)
        {
            Body *body=Resolve(k);
            body->AddForce(ToVec3(external[k].force));
            body->AddTorque(ToVec3(external[k].torque));
            if (mRules==Rules::Gta4)
            {
                mEarlyState[k].position=body->GetCenterOfMassPosition();
                mEarlyState[k].rotation=body->GetRotation();
            }
        }
        {
            std::lock_guard<std::mutex> lock(mHeldInputMutex);
            mHeldInputOpen=false;
            mHeldInput.clear(); mHeldPairs.clear();
        }
        // No contacts() ran: retain held without aging it, but keep the pose
        // fingerprint armed across consecutive sleeping steps and the next wake.
        mHeldPoseValid=mRules==Rules::Gta4;
        mFinishPending=false;
        mBeforeMotionValid=false;
        mOriginHistoryValid=false;
        mEarlyValid=mUsingEarly=false;
        return true;
    }
    catch (...) { MarkStepFailed(); return false; }
}

bool MuscleTreeConstraint::FinishSharedStep() noexcept
{
    if (!mPostIntegrationDrive || mPostStage==3) return false;
    if (mPostStage!=6 || !mConsumed || mFinishPending || !mBeforeMotionValid)
    { MarkStepFailed(Status::InvalidInput); return false; }
    // All body writes completed before island bounds/sleep publication.
    // Only non-throwing state retirement remains; never manufacture stage 3
    // while retaining a live before buffer or position/velocity rows.
    mLimitVelocityRows.clear();
    mLimitPositionRows.clear();
    mBeforeMotionValid=false;
    if (mRules==Rules::Gta4)
    {
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *body=Resolve(k);
            mEarlyState[k].position=body->GetCenterOfMassPosition();
            mEarlyState[k].rotation=body->GetRotation();
        }
        mHeldPoseValid=true;
    }
    const Body *root=Resolve(mRoot);
    mHistoryRotation=root->GetRotation();
    mHistoryLinear=root->GetLinearVelocity();
    mHistoryAngular=root->GetAngularVelocity();
    if (!root->IsActive()) { mOriginHistoryValid=false; mEarlyValid=false; }
    mUsingEarly=false;
    mPostStage=0;
    mAppliedVersion=mVersion;
    mStatus=Status::Applied;
    return true;
}

bool MuscleTreeConstraint::ApplyJointResponse(const std::vector<VxlMuscle::ArticulationVelocity> &response,
    float velocityImpulse,float positionImpulse) noexcept
{
    if (mFinishPending || mPostStage!=0) return false;
    try
    {
        if (response.size()!=mBodies.size() || !std::isfinite(velocityImpulse) || !std::isfinite(positionImpulse)) return false;
        BodyLockMultiWrite lock(mSystem.GetBodyLockInterface(),mBodies.data(),int(mBodies.size()));
        if (!BodiesValid(false)) return false;
        for (size_t k=0;k<mBodies.size();++k)
        {
            const Body *body=Resolve(k);
            VxlMuscle::ArticDetail::Finite(ToVector(body->GetLinearVelocity()+ToVec3(response[k].linear)*velocityImpulse));
            VxlMuscle::ArticDetail::Finite(ToVector(body->GetAngularVelocity()+ToVec3(response[k].angular)*velocityImpulse));
            VxlMuscle::ArticDetail::Finite(ToVector(ToVec3(response[k].linear)*positionImpulse));
            VxlMuscle::ArticDetail::Finite(ToVector(ToVec3(response[k].angular)*positionImpulse));
        }
        // This public response may move the origin or change root velocity.
        // Drop history before the first write, including a partial failure.
        mOriginHistoryValid=false;
        mEarlyValid=mUsingEarly=false;
        if (positionImpulse!=0) ClearHeldGeometry();
        for (size_t k=0;k<mBodies.size();++k)
        {
            Body *body=Resolve(k); auto *mp=body->GetMotionProperties();
            mp->AddLinearVelocityStep(ToVec3(response[k].linear)*velocityImpulse);
            mp->AddAngularVelocityStep(ToVec3(response[k].angular)*velocityImpulse);
            if (positionImpulse!=0)
            {
                Vec3 dp=ToVec3(response[k].linear)*positionImpulse;
                Vec3 dr=ToVec3(response[k].angular)*positionImpulse;
                if (dp.Length()>17.f) dp*=17.f/dp.Length();
                if (dr.Length()>1.3962634f) dr*=1.3962634f/dr.Length();
                body->AddPositionStep(dp); body->AddRotationStep(dr);
                // Add*Step updates body bounds; publish the new AABB to broadphase too.
                mSystem.GetBodyInterfaceNoLock().SetPositionAndRotation(body->GetID(),body->GetPosition(),body->GetRotation(),EActivation::DontActivate);
            }
        }
        return true;
    }
    catch (...) { mStatus=Status::NumericalFailure; return false; }
}

void MuscleTreeConstraint::BuildIslands(uint32 index,IslandBuilder &builder,BodyManager &manager)
{
    if (!BodiesValid(false))
    {
        if (mPostIntegrationDrive) MarkStepFailed(Status::InvalidBodies);
        else mStatus=Status::InvalidBodies;
        return;
    }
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
bool MuscleTreeConstraint::SolveSharedLimitPositions()
{
    using namespace VxlMuscle;
    bool changed=false;
    for (size_t i=0;i<mLimitPositionRows.size();++i)
    {
        auto &push=mLimitPositionRows[i];
        const auto &row=mLimitVelocityRows[i];
        const float accumulated=row.axis.Dot(mLimitRotationPush[row.child]-mLimitRotationPush[row.parent]);
        const float next=std::max(0.f,push.lambda+(push.error+accumulated)/row.inverseMass);
        const float delta=next-push.lambda;
        if (!std::isfinite(delta)) throw std::invalid_argument("Invalid position limit impulse");
        if (delta==0) continue;
        // Clamp the total, scatter only its signed change: another row may
        // satisfy this limit, in which case its previous push is withdrawn.
        for (size_t k=0;k<mBodies.size();++k)
        {
            ArticDetail::Finite(ToVector(mLimitPositionPush[k]-ToVec3(row.response[k].linear)*delta));
            ArticDetail::Finite(ToVector(mLimitRotationPush[k]-ToVec3(row.response[k].angular)*delta));
        }
        for (size_t k=0;k<mBodies.size();++k)
        {
            mLimitPositionPush[k]-=ToVec3(row.response[k].linear)*delta;
            mLimitRotationPush[k]-=ToVec3(row.response[k].angular)*delta;
        }
        push.lambda=next;
        changed=true;
    }
    return changed;
}

bool MuscleTreeConstraint::SolvePositionConstraint(float, float)
{
    if (!mPostIntegrationDrive || mPostStage==3) return false;
    if (mPostStage!=5 || !mBeforeMotionValid)
    { MarkStepFailed(Status::InvalidInput); return false; }
    try { return SolveSharedLimitPositions(); }
    catch (...) { MarkStepFailed(); return false; }
}

void MuscleTreeConstraint::StagePreContactPose()
{
    if (!mPostIntegrationDrive || !mFinishPending || mPostStage!=0
        || !mBeforeMotionValid || mBeforeMotion.size()!=mBodies.size()
        || mStagedPosition.size()!=mBodies.size() || mReferenceJoints.size()!=mBodies.size()
        || !(mDeltaTime>0) || !std::isfinite(mDeltaTime) || !BodiesValid(false))
        throw std::invalid_argument("Invalid pre-contact pose stage");
    // This is deliberately scratch-only. Do not call from the generic late
    // PrepareVelocitySolve hook: contacts may already reference the old pose.
    const RVec3 origin=mBeforeMotion[mRoot].position;
    for (size_t k=0;k<mBodies.size();++k)
    {
        if (k!=mRoot && !mReferenceJoints[k].configured)
            throw std::invalid_argument("Missing pre-contact reference connector");
        auto &staged=mStagedPosition[k];
        staged.body=Resolve(k);
        const auto &before=mBeforeMotion[k];
        VxlMuscle::ArticDetail::Finite(ToVector(before.linear));
        VxlMuscle::ArticDetail::Finite(ToVector(before.angular));
        // Reference rigid::integrate is a float FMA in tree-local coordinates.
        // Keep the world origin separate rather than rounding a large world COM.
        const Vec3 local=Vec3(before.position-origin);
        const Vec3 moved(std::fma(before.linear.GetX(),mDeltaTime,local.GetX()),
            std::fma(before.linear.GetY(),mDeltaTime,local.GetY()),
            std::fma(before.linear.GetZ(),mDeltaTime,local.GetZ()));
        VxlMuscle::ArticDetail::Finite(ToVector(moved));
        staged.position=origin+moved;
        staged.rotation=ReferenceIntegratedRotation(before.rotation,
            before.angular,mDeltaTime,1.e-6f); // no-game kv50
        staged.linearDelta=staged.angularDelta=Vec3::sZero();
    }
    RejoinStagedTree();
    // moved changes pose only. Unlike a position push, it does not add an
    // origin-preserving linear correction to the root's current COM velocity.
    RejoinStagedVelocities(Vec3::sZero());
    ValidateStagedPosition();
}

void MuscleTreeConstraint::RejoinStagedVelocities(Vec3Arg rootLinearDelta)
{
    mStagedPosition[mRoot].linearDelta=rootLinearDelta;
    // Parent-first order propagates the prospective velocity, not the old body
    // velocity, through every dependent link. Ball-joint angular velocity stays
    // unchanged; hinge relative angular velocity is projected onto its axis.
    for (size_t k:mOrder)
    {
        if (k==mRoot) continue;
        const auto &parent=mStagedPosition[mJoints[k].parent];
        auto &child=mStagedPosition[k];
        const Vec3 parentW=parent.body->GetAngularVelocity()+parent.angularDelta;
        if (mJoints[k].kind==VxlMuscle::ArticulationJoint::Kind::Hinge)
        {
            const Vec3 axis=parent.rotation*ToVec3(mDrives[k].parentLocalFrame[2]);
            const Vec3 w=parentW+axis*(child.body->GetAngularVelocity()+child.angularDelta-parentW).Dot(axis);
            child.angularDelta=w-child.body->GetAngularVelocity();
        }
        const auto &joint=mReferenceJoints[k];
        const Vec3 v=(parent.body->GetLinearVelocity()+parent.linearDelta)
            +parentW.Cross(parent.rotation*joint.parentAnchor)
            -(child.body->GetAngularVelocity()+child.angularDelta).Cross(child.rotation*joint.childAnchor);
        child.linearDelta=v-child.body->GetLinearVelocity();
    }
}

void MuscleTreeConstraint::ValidateStagedPosition()
{
    // Validate all links and precompute every shape origin before publication.
    // Retain COM coordinates: validation is repeatable and cannot convert twice.
    for (auto &staged:mStagedPosition)
    {
        if (!staged.body || !staged.rotation.IsNormalized())
            throw std::invalid_argument("Invalid joined position body/rotation");
        if (!std::isfinite(staged.position.GetX()) || !std::isfinite(staged.position.GetY())
            || !std::isfinite(staged.position.GetZ()))
            throw std::invalid_argument("Invalid joined position COM");
        staged.origin=staged.position-staged.rotation*staged.body->GetShape()->GetCenterOfMass();
        if (!std::isfinite(staged.origin.GetX()) || !std::isfinite(staged.origin.GetY())
            || !std::isfinite(staged.origin.GetZ()))
            throw std::invalid_argument("Invalid joined position origin");
        VxlMuscle::ArticDetail::Finite(ToVector(staged.linearDelta));
        VxlMuscle::ArticDetail::Finite(ToVector(staged.angularDelta));
        VxlMuscle::ArticDetail::Finite(ToVector(staged.body->GetLinearVelocity()+staged.linearDelta));
        VxlMuscle::ArticDetail::Finite(ToVector(staged.body->GetAngularVelocity()+staged.angularDelta));
        const RVec3 com=staged.origin+staged.rotation*staged.body->GetShape()->GetCenterOfMass();
        if (!std::isfinite(com.GetX()) || !std::isfinite(com.GetY()) || !std::isfinite(com.GetZ()))
            throw std::invalid_argument("Invalid joined position reconstructed COM");
    }
}

void MuscleTreeConstraint::RejoinStagedTree()
{
    for (size_t k:mOrder)
    {
        if (k==mRoot) continue;
        const auto &parent=mStagedPosition[mJoints[k].parent];
        auto &child=mStagedPosition[k];
        const auto &joint=mReferenceJoints[k];
        Quat q=child.rotation;
        if (mJoints[k].kind==VxlMuscle::ArticulationJoint::Kind::Hinge)
        {
            const Vec3 pa=parent.rotation*ToVec3(mDrives[k].parentLocalFrame[2]);
            const Vec3 ca=q*ToVec3(mDrives[k].childLocalFrame[2]);
            q=ReferenceArcBody(ca,pa,q,mDriveParameters.swingSingularFloor);
        }
        // rigid::join assigns the dependent COM exactly; do not introduce an
        // epsilon or publish intermediate bounds while joining the tree.
        child.position=parent.position+parent.rotation*joint.parentAnchor-q*joint.childAnchor;
        child.rotation=q;
    }
}

void MuscleTreeConstraint::NotifyShapeChanged(const BodyID &id,Vec3Arg delta)
{
    using namespace VxlMuscle;
    if (GetBodyIndex(id)==mBodies.size()) return;
    mOriginHistoryValid=false;
    mEarlyValid=mUsingEarly=false;
    ClearHeldGeometry();
    // Before/load/row caches describe the old COM frame and cannot survive a
    // shape change during a prepared or partially published shared frame.
    if (mFinishPending || mPostStage!=0) MarkStepFailed(Status::InvalidInput);
    ++mTopologyRevision; // Body-local anchors are configuration, not replay state.
    for (size_t k=0;k<mBodies.size();++k)
    {
        if (mBodies[k]==id)
            mJoints[k].childAnchor=ArticDetail::Sub(mJoints[k].childAnchor,ToVector(delta));
        if (k==mRoot || mReferenceJoints.size()!=mBodies.size()) continue;
        auto &j=mReferenceJoints[k];
        if (mBodies[k]==id) j.childAnchor-=delta;
        if (mBodies[mJoints[k].parent]==id) j.parentAnchor-=delta;
    }
    // Body-local frame orientations do not change when COM translates.
}

void MuscleTreeConstraint::SaveState(StateRecorder &s) const
{
    Constraint::SaveState(s);
    // Runtime replay format, independent of the public C ABI version.
    // v25: include held listener/filter configuration identity.
    // v24: GTA4 earlyState owns setup-pose geometry through CCD finish.
    // Older snapshots cannot supply this state and are rejected.
    // Scratch buffers and transient owner pointers are never serialized.
    s.Write(uint32(0x4d54524c));
    s.Write(mVersion); s.Write(mAppliedVersion); s.Write(mDeltaTime); s.Write(mConsumed); s.Write(mStatus);
    s.Write(mPostIntegrationDrive); s.Write(mFinishPending); s.Write(mGlobalDamping); s.Write(mPostStage);
    s.Write(mPositionRootStart); s.Write(mLinearCap); s.Write(mAngularCap);
    s.Write(mPositionCap); s.Write(mRotationCap);
    s.Write(mBeforeMotionValid);
    s.Write(mOriginHistoryValid); s.Write(mRootOriginLinear); s.Write(mHistoryOrigin);
    s.Write(mHistoryRotation); s.Write(mHistoryLinear); s.Write(mHistoryAngular);
    s.Write(mRules); s.Write(mDragSpeedSquaredFloor); s.Write(mDragConstant); s.Write(mDragLinear);
    s.Write(mEarlyValid); s.Write(mUsingEarly);
    for (const auto *samples:{&mEarlySweep,&mEarlyState})
        for (const auto &v:*samples)
        { s.Write(v.position); s.Write(v.rotation); s.Write(v.linear); s.Write(v.angular); }
    for (const auto &v:mBeforeMotion)
    { s.Write(v.position); s.Write(v.rotation); s.Write(v.linear); s.Write(v.angular); }
    for (const auto &j:mJoints) { s.Write(j.blend); s.Write(j.budgetBlend); s.Write(j.mode); }
    for (const auto &d:mDrives) WriteDrive(s,d);
    const bool hasReference=mReferenceJoints.size()==mBodies.size();
    s.Write(hasReference);
    if (hasReference) for (const auto &j:mReferenceJoints)
    {
        s.Write(j.parentAnchor); s.Write(j.childAnchor); s.Write(j.ballLimits);
        s.Write(j.lower); s.Write(j.upper); s.Write(j.configured);
    }
    for (const auto &v:mLimitPositionPush) s.Write(v);
    for (const auto &v:mLimitRotationPush) s.Write(v);
    s.Write(uint32(mLimitVelocityRows.size()));
    for (const auto &row:mLimitVelocityRows)
    {
        s.Write(uint32(row.parent)); s.Write(uint32(row.child)); s.Write(row.axis);
        s.Write(row.scale); s.Write(row.allowance); s.Write(row.inverseMass); s.Write(row.lambda);
        for (const auto &v:row.response) { s.Write(v.linear); s.Write(v.angular); }
    }
    s.Write(uint32(mLimitPositionRows.size()));
    for (const auto &row:mLimitPositionRows) { s.Write(row.error); s.Write(row.lambda); }
    for (Vec3 v:mLimitBaseAngular) s.Write(v);
    for (Vec3 v:mLimitFreeAngular) s.Write(v);
    for (const auto &v:mPendingImpulses) { s.Write(v.force); s.Write(v.torque); }
    for (const auto &v:mDeferredVelocity) { s.Write(v.linear); s.Write(v.angular); }
    for (const auto &v:mExternalRates) { s.Write(v.force); s.Write(v.torque); }
    for (const auto &v:mResult.jointTorque) s.Write(v);
    for (float v:mResult.hingeSpeed) s.Write(v);
    for (const auto &v:mResult.delta) { s.Write(v.linear); s.Write(v.angular); }
    const auto point=[&](const HeldPoint &p) {
        s.Write(p.local); s.Write(p.ground); s.Write(p.normal); s.Write(p.gap); s.Write(p.age);
    };
    s.Write(uint32(mHeld.size()));
    for (const auto &h:mHeld)
    {
        s.Write(h.own); s.Write(h.other); s.Write(h.ownPart); s.Write(h.otherPart);
        s.Write(h.ownRevision); s.Write(h.otherRevision);
        s.Write(uint32(h.points.size()));
        for (const auto &p:h.points) point(p);
    }
    s.Write(uint32(mHeldInput.size()));
    for (const auto &c:mHeldInput)
    {
        s.Write(c.own); s.Write(c.other); s.Write(c.ownPart); s.Write(c.otherPart); point(c.point); s.Write(c.sensor); s.Write(c.rejection);
    }
    s.Write(uint32(mHeldPairs.size()));
    for (const auto &pair:mHeldPairs) { s.Write(pair.first); s.Write(pair.second); }
    for (uint8 touched:mTouched) s.Write(touched);
    s.Write(mHeldPoseValid);
    s.Write(mHeldListenerIdentity); s.Write(mHeldFilterIdentity);
    s.Write(mHeldCollisionConfigurationRevision);
}
void MuscleTreeConstraint::RestoreState(StateRecorder &s)
{
    // Replay is an exclusive, between-Update operation. Neither successful nor
    // rejected restores may retain transient ownership from the previous step.
    ReleaseVelocityOwnership();
    try
    {
    Constraint::RestoreState(s);
    uint32 format=0;
    s.Read(format);
    if (format!=0x4d54524c || static_cast<const StreamIn &>(s).IsFailed())
        throw std::invalid_argument("Unsupported muscle tree replay format");
    // Fixed topology and body IDs are configuration, not replay state.
    auto drives=mDrives; auto result=mResult; auto joints=mJoints; auto external=mExternalRates;
    uint64 version=mVersion,applied=mAppliedVersion;
    float dt=mDeltaTime; bool consumed=mConsumed; Status status=mStatus;
    s.Read(version); s.Read(applied); s.Read(dt); s.Read(consumed); s.Read(status);
    bool post=false,pending=false; float globalDamping=0;
    uint32 postStage=0;
    s.Read(post); s.Read(pending); s.Read(globalDamping); s.Read(postStage);
    RVec3 positionRootStart=RVec3::sZero(); s.Read(positionRootStart);
    float linearCap=0,angularCap=0; s.Read(linearCap); s.Read(angularCap);
    float positionCap=0,rotationCap=0; s.Read(positionCap); s.Read(rotationCap);
    bool beforeValid=false; s.Read(beforeValid);
    bool historyValid=false; Vec3 rootOriginLinear=Vec3::sZero();
    RVec3 historyOrigin=RVec3::sZero(); Quat historyRotation=Quat::sIdentity();
    Vec3 historyLinear=Vec3::sZero(),historyAngular=Vec3::sZero();
    s.Read(historyValid); s.Read(rootOriginLinear); s.Read(historyOrigin);
    s.Read(historyRotation); s.Read(historyLinear); s.Read(historyAngular);
    Rules rules=Rules::Gta4; float dragFloor=0,dragConstant=0,dragLinear=0;
    s.Read(rules); s.Read(dragFloor); s.Read(dragConstant); s.Read(dragLinear);
    bool earlyValid=false,usingEarly=false; s.Read(earlyValid); s.Read(usingEarly);
    auto earlySweep=mEarlySweep,earlyState=mEarlyState;
    for (auto *samples:{&earlySweep,&earlyState})
        for (auto &v:*samples)
        { s.Read(v.position); s.Read(v.rotation); s.Read(v.linear); s.Read(v.angular); }
    auto before=mBeforeMotion;
    for (auto &v:before)
    { s.Read(v.position); s.Read(v.rotation); s.Read(v.linear); s.Read(v.angular); }
    for (auto &j:joints) { s.Read(j.blend); s.Read(j.budgetBlend); s.Read(j.mode); }
    for (auto &d:drives) ReadDrive(s,d);
    auto positionPush=mLimitPositionPush,rotationPush=mLimitRotationPush;
    auto pendingImpulses=mPendingImpulses;
    auto deferred=mDeferredVelocity;
    bool hasReference=false; s.Read(hasReference);
    auto reference=mReferenceJoints;
    if (hasReference)
    {
        reference.resize(mBodies.size());
        for (auto &j:reference)
        {
            s.Read(j.parentAnchor); s.Read(j.childAnchor); s.Read(j.ballLimits);
            s.Read(j.lower); s.Read(j.upper); s.Read(j.configured);
        }
    }
    else reference.clear();
    for (auto &v:positionPush) s.Read(v);
    for (auto &v:rotationPush) s.Read(v);
    uint32 rowCount=0; s.Read(rowCount);
    if (rowCount>3*mBodies.size())
        throw std::invalid_argument("Invalid replay limit row count");
    std::vector<LimitVelocityRow> limitRows(rowCount);
    for (auto &row:limitRows)
    {
        uint32 parent=0,child=0; s.Read(parent); s.Read(child);
        row.parent=parent; row.child=child; s.Read(row.axis);
        s.Read(row.scale); s.Read(row.allowance); s.Read(row.inverseMass); s.Read(row.lambda);
        row.response.resize(mBodies.size());
        for (auto &v:row.response) { s.Read(v.linear); s.Read(v.angular); }
    }
    uint32 positionRowCount=0; s.Read(positionRowCount);
    if (positionRowCount>3*mBodies.size())
        throw std::invalid_argument("Invalid replay position row count");
    std::vector<LimitPositionRow> positionRows(positionRowCount);
    for (auto &row:positionRows) { s.Read(row.error); s.Read(row.lambda); }
    auto limitBaseAngular=mLimitBaseAngular;
    for (Vec3 &v:limitBaseAngular) s.Read(v);
    auto limitFreeAngular=mLimitFreeAngular;
    for (Vec3 &v:limitFreeAngular) { s.Read(v); VxlMuscle::ArticDetail::Finite(ToVector(v)); }
    for (auto &v:pendingImpulses) { s.Read(v.force); s.Read(v.torque); }
    for (auto &v:deferred) { s.Read(v.linear); s.Read(v.angular); }
    for (auto &v:external) { s.Read(v.force); s.Read(v.torque); }
    for (auto &v:result.jointTorque) s.Read(v);
    for (float &v:result.hingeSpeed) s.Read(v);
    for (auto &v:result.delta) { s.Read(v.linear); s.Read(v.angular); }
    const auto readPoint=[&](HeldPoint &p) {
        s.Read(p.local); s.Read(p.ground); s.Read(p.normal); s.Read(p.gap); s.Read(p.age);
        VxlMuscle::ArticDetail::Finite(ToVector(p.local));
        VxlMuscle::ArticDetail::Finite(ToVector(p.ground));
        VxlMuscle::RequireFinite(p.gap);
        if (!p.normal.IsNormalized(1.e-4f)) throw std::invalid_argument("Invalid held normal");
    };
    const auto requireHeldBodies=[&](BodyID own,BodyID other) {
        const auto &locks=mSystem.GetBodyLockInterfaceNoLock();
        const Body *a=locks.TryGetBody(own),*b=locks.TryGetBody(other);
        if (!a || !b || !a->IsRigidBody() || !b->IsRigidBody()
            || !a->IsInBroadPhase() || !b->IsInBroadPhase())
            throw std::invalid_argument("Stale held body in replay");
    };
    const auto readIdentity=[&](auto &h) {
        s.Read(h.own); s.Read(h.other); s.Read(h.ownPart); s.Read(h.otherPart);
        if (h.own.IsInvalid() || h.other.IsInvalid() || h.own==h.other
            || GetBodyIndex(h.own)>=mBodies.size()
            || (GetBodyIndex(h.other)<mBodies.size() && h.other<h.own))
            throw std::invalid_argument("Invalid held identity");
        requireHeldBodies(h.own,h.other);
    };
    const auto requireHeldRead=[&]() {
        if (static_cast<const StreamIn &>(s).IsFailed())
            throw std::invalid_argument("Truncated held replay state");
    };
    const auto heldKey=[](const auto &h) {
        return std::make_tuple(h.own.GetIndexAndSequenceNumber(),h.other.GetIndexAndSequenceNumber(),
            h.ownPart,h.otherPart);
    };
    // Held history can exceed one step's native manifold capacity. Never use
    // in-flight queue capacity as a history limit, nor allocate from a raw count.
    // Append only complete validated records, so memory grows with actual input.
    uint32 heldCount=0; s.Read(heldCount); requireHeldRead();
    std::vector<HeldManifold> held;
    for (uint32 i=0;i<heldCount;++i)
    {
        HeldManifold h;
        readIdentity(h); s.Read(h.ownRevision); s.Read(h.otherRevision);
        uint32 count=0; s.Read(count); requireHeldRead();
        const Body *a=mSystem.GetBodyLockInterfaceNoLock().TryGetBody(h.own);
        const Body *b=mSystem.GetBodyLockInterfaceNoLock().TryGetBody(h.other);
        if (h.ownRevision!=a->GetHeldGeometryRevision() || h.otherRevision!=b->GetHeldGeometryRevision()
            || a->IsSensor() || b->IsSensor()
            || !a->GetCollisionGroup().CanCollide(b->GetCollisionGroup())
            || !mSystem.GetObjectLayerPairFilter().ShouldCollide(a->GetObjectLayer(),b->GetObjectLayer())
            || !mSystem.GetObjectVsBroadPhaseLayerFilter().ShouldCollide(a->GetObjectLayer(),b->GetBroadPhaseLayer())
            || !ValidHeldPart(*a,h.ownPart) || !ValidHeldPart(*b,h.otherPart))
            throw std::invalid_argument("Stale held body or subshape in replay");
        if (count==0 || count>6) throw std::invalid_argument("Invalid held point count");
        h.points.resize(count);
        for (auto &p:h.points)
        {
            readPoint(p);
            if (p.gap>=.04f) throw std::invalid_argument("Separated held point in replay");
        }
        requireHeldRead();
        if (!held.empty() && !(heldKey(held.back())<heldKey(h)))
            throw std::invalid_argument("Unsorted or duplicate held replay identity");
        held.push_back(std::move(h));
    }
    uint32 inputCount=0; s.Read(inputCount); requireHeldRead();
    std::vector<HeldCandidate> heldInput;
    for (uint32 i=0;i<inputCount;++i)
    {
        HeldCandidate c;
        readIdentity(c); readPoint(c.point); s.Read(c.sensor); s.Read(c.rejection); requireHeldRead();
        if (c.point.age!=0 || c.rejection>2 || (c.rejection!=0 && !c.sensor))
            throw std::invalid_argument("Invalid held candidate in replay");
        // Rejections can identify a compound prefix, not a complete leaf path.
        if (c.rejection==0 && !c.sensor
            && (!ValidHeldPart(*mSystem.GetBodyLockInterfaceNoLock().TryGetBody(c.own),c.ownPart)
                || !ValidHeldPart(*mSystem.GetBodyLockInterfaceNoLock().TryGetBody(c.other),c.otherPart)))
            throw std::invalid_argument("Stale held candidate subshape in replay");
        heldInput.push_back(c);
    }
    uint32 pairCount=0; s.Read(pairCount); requireHeldRead();
    std::vector<std::pair<BodyID,BodyID>> heldPairs;
    for (uint32 i=0;i<pairCount;++i)
    {
        std::pair<BodyID,BodyID> pair;
        s.Read(pair.first); s.Read(pair.second); requireHeldRead();
        if (pair.first.IsInvalid() || pair.second.IsInvalid() || !(pair.first<pair.second)
            || (GetBodyIndex(pair.first)>=mBodies.size() && GetBodyIndex(pair.second)>=mBodies.size()))
            throw std::invalid_argument("Invalid held pair identity");
        requireHeldBodies(pair.first,pair.second);
        heldPairs.push_back(pair);
    }
    auto touched=mTouched;
    for (auto &v:touched) { s.Read(v); if (v>1) throw std::invalid_argument("Invalid touched flag"); }
    bool heldPoseValid=false; s.Read(heldPoseValid);
    uint64 heldListenerIdentity=0,heldFilterIdentity=0;
    s.Read(heldListenerIdentity); s.Read(heldFilterIdentity);
    uint64 heldConfigurationRevision=0; s.Read(heldConfigurationRevision);
    requireHeldRead();
    if ((!held.empty() || !heldInput.empty() || !heldPairs.empty())
        && (heldListenerIdentity!=uint64(reinterpret_cast<uintptr_t>(mSystem.GetContactListener()))
            || heldFilterIdentity!=uint64(reinterpret_cast<uintptr_t>(mSystem.GetSimShapeFilter()))
            || heldConfigurationRevision!=mSystem.GetHeldCollisionConfigurationRevision()))
        throw std::invalid_argument("Held replay collision configuration mismatch");
    if (heldPoseValid && rules!=Rules::Gta4) throw std::invalid_argument("Invalid held pose Rules");
        if (static_cast<const StreamIn &>(s).IsFailed() || s.IsEOF() || applied>version || uint32(status)>uint32(Status::NumericalFailure))
            throw std::invalid_argument("Invalid muscle replay state");
        VxlMuscle::RequireNonNegative(dt);
        VxlMuscle::RequireNonNegative(globalDamping);
        VxlMuscle::RequireNonNegative(dragFloor);
        VxlMuscle::RequireNonNegative(dragConstant); VxlMuscle::RequireNonNegative(dragLinear);
        if (uint32(rules)>uint32(Rules::Rdr2) || rules!=mRules
            || dragFloor!=mDragSpeedSquaredFloor || dragConstant!=mDragConstant || dragLinear!=mDragLinear)
            throw std::invalid_argument("Replay Rules configuration mismatch");
        if ((earlyValid || usingEarly) && (rules!=Rules::Rdr2 || !post || postStage==3 || !(dt>0))
            || (earlyValid && (!historyValid || pending || (postStage!=0 && postStage!=6)))
            || (usingEarly && !beforeValid))
            throw std::invalid_argument("Invalid replay early-motion lifecycle");
        VxlMuscle::RequireNonNegative(linearCap); VxlMuscle::RequireNonNegative(angularCap);
        VxlMuscle::RequireNonNegative(positionCap); VxlMuscle::RequireNonNegative(rotationCap);
        if (!std::isfinite(positionRootStart.GetX()) || !std::isfinite(positionRootStart.GetY())
            || !std::isfinite(positionRootStart.GetZ()))
            throw std::invalid_argument("Invalid replay position root origin");
        VxlMuscle::ArticDetail::Finite(ToVector(rootOriginLinear));
        VxlMuscle::ArticDetail::Finite(ToVector(historyLinear));
        VxlMuscle::ArticDetail::Finite(ToVector(historyAngular));
        if (!std::isfinite(historyOrigin.GetX()) || !std::isfinite(historyOrigin.GetY())
            || !std::isfinite(historyOrigin.GetZ()) || !historyRotation.IsNormalized()
            || (historyValid && (!post || postStage==3))
            || (postStage>=4 && !historyValid))
            throw std::invalid_argument("Invalid replay origin history");
        if (postStage>6 || (postStage!=0 && (!post || pending || !consumed))
            || post!=mPostIntegrationDrive || (pending && (!post || !consumed)))
            throw std::invalid_argument("Invalid delayed muscle replay state");
        // Valid before data belongs to one prepared/in-flight shared step only.
        // Failed stage 3 has discarded it; idle sleeping/completed steps have too.
        const bool needsBefore=pending || postStage==1 || postStage==2
            || postStage==4 || postStage==5 || postStage==6;
        if (beforeValid!=needsBefore || (beforeValid && (!post || !consumed || !(dt>0))))
            throw std::invalid_argument("Invalid replay before-motion lifecycle");
        const bool heldInputOpen=post && rules==Rules::Gta4 && (pending || postStage==1);
        const bool heldEnabled=post && rules==Rules::Gta4 && postStage!=3;
        const bool heldContinuous=heldEnabled && postStage==2;
        if (((!heldInputOpen && !heldContinuous) && !heldInput.empty())
            || (!heldInputOpen && !heldPairs.empty())
            || (!heldEnabled && (!held.empty() || heldPoseValid))
            || (heldPoseValid && (pending || postStage!=0))
            || (!held.empty() && postStage==0 && !pending && !heldPoseValid))
            throw std::invalid_argument("Invalid replay held lifecycle");
        // Discovery clears touched; setup derives it from accepted held, not
        // pair existence or solver lambda. Sleeping idle may retain history
        // without touched because contacts() did not run during that step.
        std::vector<uint8> expectedTouched(touched.size(),0);
        if (heldEnabled && !heldInputOpen)
            for (const auto &h:held)
            {
                expectedTouched[GetBodyIndex(h.own)]=1;
                const size_t other=GetBodyIndex(h.other);
                if (other<expectedTouched.size()) expectedTouched[other]=1;
            }
        const bool sleepingTouched=postStage==0 && !pending && heldEnabled
            && std::all_of(touched.begin(),touched.end(),[](uint8 v) { return v==0; });
        if (!sleepingTouched && touched!=expectedTouched)
            throw std::invalid_argument("Replay touched/held mismatch");
        for (const auto *samples:{&before,&earlySweep,&earlyState})
        for (const auto &v:*samples)
        {
            if (!std::isfinite(v.position.GetX()) || !std::isfinite(v.position.GetY())
                || !std::isfinite(v.position.GetZ()) || !v.rotation.IsNormalized())
                throw std::invalid_argument("Invalid replay before-motion pose");
            VxlMuscle::ArticDetail::Finite(ToVector(v.linear));
            VxlMuscle::ArticDetail::Finite(ToVector(v.angular));
        }
        if (!consumed && dt==0) throw std::invalid_argument("Invalid pending muscle timestep");
        ValidateDrives(drives,joints,mDriveParameters);
        if (postStage!=2 && postStage!=4 && postStage!=5 && postStage!=6 && !limitRows.empty())
            throw std::invalid_argument("Limit rows outside solve stage");
        for (const auto &row:limitRows)
        {
            if (row.child>=joints.size() || row.child==mRoot || row.parent!=joints[row.child].parent
                || !row.axis.IsNormalized(1.e-4f) || !(row.scale>0) || !std::isfinite(row.scale)
                || !(row.inverseMass>0) || !std::isfinite(row.inverseMass))
                throw std::invalid_argument("Invalid replay limit response");
            VxlMuscle::RequireFinite(row.allowance); VxlMuscle::RequireNonNegative(row.lambda);
            for (const auto &v:row.response)
            { VxlMuscle::ArticDetail::Finite(v.linear); VxlMuscle::ArticDetail::Finite(v.angular); }
        }
        if (positionRows.size()!=limitRows.size())
            throw std::invalid_argument("Mismatched replay limit rows");
        for (const auto &row:positionRows)
        {
            VxlMuscle::RequireFinite(row.error); VxlMuscle::RequireNonNegative(row.lambda);
            if (postStage<5 && row.lambda!=0)
                throw std::invalid_argument("Position impulse before position solve");
        }
        for (Vec3 v:limitBaseAngular) VxlMuscle::ArticDetail::Finite(ToVector(v));
        for (const auto &v:result.jointTorque) VxlMuscle::ArticDetail::Finite(v);
        for (size_t k=0;k<result.hingeSpeed.size();++k)
            if (!std::isnan(result.hingeSpeed[k]))
            {
                VxlMuscle::RequireFinite(result.hingeSpeed[k]);
                if (joints[k].kind!=VxlMuscle::ArticulationJoint::Kind::Hinge
                    || k>=mDriveParameters.authoredDriveCount)
                    throw std::invalid_argument("Invalid replay hinge sample");
            }
        for (const auto &v:result.delta) { VxlMuscle::ArticDetail::Finite(v.linear); VxlMuscle::ArticDetail::Finite(v.angular); }
        for (const auto &v:external) { VxlMuscle::ArticDetail::Finite(v.force); VxlMuscle::ArticDetail::Finite(v.torque); }
        if (hasReference!=(mReferenceJoints.size()==mBodies.size()))
            throw std::invalid_argument("Reference connector replay topology mismatch");
        for (size_t k=0;k<reference.size();++k)
        {
            const auto &j=reference[k];
            VxlMuscle::ArticDetail::Finite(ToVector(j.parentAnchor));
            VxlMuscle::ArticDetail::Finite(ToVector(j.childAnchor));
            VxlMuscle::ArticDetail::Finite(ToVector(j.ballLimits));
            VxlMuscle::RequireFinite(j.lower); VxlMuscle::RequireFinite(j.upper);
            if (j.lower>j.upper || j.ballLimits.GetX()<0 || j.ballLimits.GetY()<0 || j.ballLimits.GetZ()<0
                || j.configured!=mReferenceJoints[k].configured)
                throw std::invalid_argument("Invalid reference connector replay configuration");
            if (j.configured && (drives[k].parentLocalFrame!=mDrives[k].parentLocalFrame
                || drives[k].childLocalFrame!=mDrives[k].childLocalFrame))
                throw std::invalid_argument("Reference connector replay frame mismatch");
        }
        // Geometry restored above must also update the articulation's pivot.
        // Otherwise replay rejoins with one anchor and solves with another.
        for (size_t k=0;k<reference.size();++k)
            if (reference[k].configured) joints[k].childAnchor=ToVector(reference[k].childAnchor);
        for (const auto &v:positionPush) VxlMuscle::ArticDetail::Finite(ToVector(v));
        for (const auto &v:rotationPush) VxlMuscle::ArticDetail::Finite(ToVector(v));
        for (const auto &v:pendingImpulses) { VxlMuscle::ArticDetail::Finite(v.force); VxlMuscle::ArticDetail::Finite(v.torque); }
        for (const auto &v:deferred)
        {
            VxlMuscle::ArticDetail::Finite(v.linear); VxlMuscle::ArticDetail::Finite(v.angular);
            if (postStage!=1 && postStage!=2 && (v.linear!=VxlMuscle::Vector{} || v.angular!=VxlMuscle::Vector{}))
                throw std::invalid_argument("Deferred response outside velocity stage");
        }
        mHeld.swap(held); mHeldInput.swap(heldInput); mTouched.swap(touched);
        mHeldPairs.swap(heldPairs); mHeldPoseValid=heldPoseValid;
        mHeldListenerIdentity=heldListenerIdentity; mHeldFilterIdentity=heldFilterIdentity;
        mHeldCollisionConfigurationRevision=heldConfigurationRevision;
        mHeldInputOpen=heldInputOpen;
        mHeldScratch.clear();
        mLimitVelocityRows.swap(limitRows);
        mLimitPositionRows.swap(positionRows);
        mLimitBaseAngular.swap(limitBaseAngular);
        mLimitFreeAngular.swap(limitFreeAngular);
        mPendingImpulses.swap(pendingImpulses);
        mDeferredVelocity.swap(deferred);
        std::copy(before.begin(),before.end(),mBeforeMotion.begin()); mBeforeMotionValid=beforeValid;
        std::copy(earlySweep.begin(),earlySweep.end(),mEarlySweep.begin());
        std::copy(earlyState.begin(),earlyState.end(),mEarlyState.begin());
        mEarlyValid=earlyValid; mUsingEarly=usingEarly;
        mRules=rules; mDragSpeedSquaredFloor=dragFloor;
        mDragConstant=dragConstant; mDragLinear=dragLinear;
        mLimitPositionPush.swap(positionPush); mLimitRotationPush.swap(rotationPush);
        mReferenceJoints.swap(reference);
        mExternalRates.swap(external);
        mDrives.swap(drives); mJoints.swap(joints); mResult=std::move(result);
        mVersion=version; mAppliedVersion=applied; mDeltaTime=dt; mConsumed=consumed; mStatus=status;
        mFinishPending=pending; mGlobalDamping=globalDamping; mPostStage=postStage;
        mOriginHistoryValid=historyValid; mRootOriginLinear=rootOriginLinear;
        mHistoryOrigin=historyOrigin; mHistoryRotation=historyRotation;
        mHistoryLinear=historyLinear; mHistoryAngular=historyAngular;
        mPositionRootStart=positionRootStart; mLinearCap=linearCap; mAngularCap=angularCap;
        mPositionCap=positionCap; mRotationCap=rotationCap;
    }
    catch (...)
    {
        SetEnabled(false);
        MarkStepFailed(Status::InvalidInput);
        // ConstraintManager has no per-constraint return value to inspect.
        // Propagate rejection instead of reporting a successful partial restore.
        throw;
    }
}
JPH_NAMESPACE_END
