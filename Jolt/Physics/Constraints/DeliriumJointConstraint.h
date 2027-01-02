// Reference-stage connector: isolated two-body path and shared tree binding.
#pragma once
#include <Jolt/Physics/Constraints/TwoBodyConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/ConstraintPart/PointConstraintPart.h>
#include <Jolt/Physics/Constraints/MuscleTreeConstraint.h>
#include <Jolt/Physics/Body/MotionProperties.h>

JPH_NAMESPACE_BEGIN

// Isolated two-body mode retains its mirror implementation below. Bound shared
// mode bypasses those native attachment rows and delegates to MuscleTreeConstraint.
// Contact solving remains owned by Jolt. The shared execution chain is still
// being aligned; binding alone does not imply production readiness.
class DeliriumJointConstraint final : public TwoBodyConstraint
{
public:
    JPH_OVERRIDE_NEW_DELETE
    // Character-tree binding: attachment retains geometry/settings only once
    // bound. The shared tree owns rejoin, limits, drives and global damping.
    // No per-joint evaluator, damping or FinishStep runs in bound mode.
    DeliriumJointConstraint(Body &parent, Body &child, const TwoBodyConstraintSettings &settings,
        TwoBodyConstraint &attachment)
        : TwoBodyConstraint(parent, child, settings), mAttachment(&attachment),
          mDamping(0), mLower(0), mUpper(0),
          mBall(attachment.GetSubType()==EConstraintSubType::SwingTwist), mSharedTreeConnector(true) { }

    DeliriumJointConstraint(Body &parent, Body &child, const HingeConstraintSettings &settings,
        MuscleTreeConstraint &evaluator, float globalDamping)
        : TwoBodyConstraint(parent, child, settings), mEvaluator(&evaluator), mDamping(globalDamping),
          mLower(settings.mLimitsMin), mUpper(settings.mLimitsMax)
    {
        auto attachment=settings;
        attachment.SetEmbedded();
        attachment.mLimitsMin=-JPH_PI; attachment.mLimitsMax=JPH_PI;
        mAttachment=new HingeConstraint(parent,child,attachment);
    }
    DeliriumJointConstraint(Body &parent, Body &child, const PointConstraintSettings &settings,
        MuscleTreeConstraint &evaluator, float globalDamping)
        : TwoBodyConstraint(parent,child,settings),mEvaluator(&evaluator),mDamping(globalDamping),
          mLower(0),mUpper(0),mBall(true)
    {
        // Reference point connection: no native PointConstraint is created.
        mParentAnchor=settings.mSpace==EConstraintSpace::WorldSpace ? Vec3(parent.GetInverseCenterOfMassTransform()*settings.mPoint1) : Vec3(settings.mPoint1);
        mChildAnchor=settings.mSpace==EConstraintSpace::WorldSpace ? Vec3(child.GetInverseCenterOfMassTransform()*settings.mPoint2) : Vec3(settings.mPoint2);
    }
    EConstraintSubType GetSubType() const override { return EConstraintSubType::User2; }
    void NotifyShapeChanged(const BodyID &id, Vec3Arg delta) override
    {
        if (mAttachment != nullptr) mAttachment->NotifyShapeChanged(id,delta);
        if (id==mBody1->GetID()) mParentAnchor-=delta;
        if (id==mBody2->GetID()) mChildAnchor-=delta;
        if (mEvaluator != nullptr) mEvaluator->NotifyShapeChanged(id,delta);
    }
    void ResetWarmStart() override { if (mAttachment != nullptr) mAttachment->ResetWarmStart(); }
    void SetupVelocityConstraint(float dt) override
    {
        mDt=dt; mEvaluated=false; mApplied=false;
        if (mSharedTreeConnector) return; // shared reference executor owns joint rows
        if (mAttachment != nullptr) mAttachment->SetupVelocityConstraint(dt);
        if (mBall && mEvaluator != nullptr) {
            mAnchorVelocity.Deactivate();
            mAnchorVelocity.CalculateConstraintProperties(*mBody1,Mat44::sRotation(mBody1->GetRotation()),mParentAnchor,
                *mBody2,Mat44::sRotation(mBody2->GetRotation()),mChildAnchor);
        }
    }
    void WarmStartVelocityConstraint(float ratio) override
    {
        // Velocity reads are safe here, unlike SetupVelocityConstraint (ApplyGravity).
        if (mSharedTreeConnector) return;
        EvaluateOnce(); if (mAttachment != nullptr) mAttachment->WarmStartVelocityConstraint(ratio);
    }
    bool SolveVelocityConstraint(float dt) override
    {
        if (mSharedTreeConnector) return false;
        EvaluateOnce();
        if (mBall) {
            // Preserve the free articulated step until another constraint changes velocity.
            if (!mCoupled) mCoupled=mBody1->GetLinearVelocity()!=mInitialV[0] || mBody2->GetLinearVelocity()!=mInitialV[1]
                || mBody1->GetAngularVelocity()!=mInitialW[0] || mBody2->GetAngularVelocity()!=mInitialW[1];
            return mCoupled && mAnchorVelocity.SolveVelocityConstraint(*mBody1,*mBody2);
        }
        return mAttachment != nullptr && mAttachment->SolveVelocityConstraint(dt);
    }
    bool SolvePositionConstraint(float dt, float baumgarte) override
    {
        if (mSharedTreeConnector) return false;
        if (mBall && mCoupled) {
            mAnchorVelocity.CalculateConstraintProperties(*mBody1,Mat44::sRotation(mBody1->GetRotation()),mParentAnchor,
                *mBody2,Mat44::sRotation(mBody2->GetRotation()),mChildAnchor);
            return mAnchorVelocity.SolvePositionConstraint(*mBody1,*mBody2,baumgarte);
        }
        return mAttachment != nullptr && mAttachment->SolvePositionConstraint(dt,baumgarte);
    }
    // Experimental single-substep entry: call immediately after Update, outside
    // the physics job graph under exclusive ownership. Position jobs prohibit
    // velocity access; do not bypass that invariant with a BodyAccess grant.
    void FinishStep()
    {
        if (mEvaluator == nullptr) return; // shared tree consumes once globally
        if (mEvaluated && !mApplied)
        {
            const float damp=std::fma(-mDamping,mDt,1.0f);
            Body *bodies[]={mBody1,mBody2};
            if (mBall) {
                RejoinPoint();
                std::vector<VxlMuscle::ArticulationWrench> rates(2);
                rates[1].torque=mResult.jointTorque[1];
                for (int i=0;i<3;++i) rates[0].torque[i]=-rates[1].torque[i];
                const auto velocities=mEvaluator->EvaluateVelocities(mDt,rates);
                for (size_t k=0;k<2;++k) {
                    const auto &v=velocities[k];
                    bodies[k]->GetMotionProperties()->SetLinearVelocity(Vec3(v.linear[0],v.linear[1],v.linear[2]));
                    bodies[k]->GetMotionProperties()->SetAngularVelocity(Vec3(v.angular[0],v.angular[1],v.angular[2]));
                }
            }
            for (size_t k=0;!mBall && k<2;++k)
            {
                auto *mp=bodies[k]->GetMotionProperties();
                const auto &d=mResult.delta[k];
                mp->SetLinearVelocity(bodies[k]->GetLinearVelocity()+Vec3(d.linear[0],d.linear[1],d.linear[2]));
                mp->SetAngularVelocity(bodies[k]->GetAngularVelocity()+Vec3(d.angular[0],d.angular[1],d.angular[2]));
            }
            if (!mBall) ApplyHingeLimit(damp);
            else ApplyBallLimits(damp);
            for (Body *body:bodies)
            {
                auto *mp=body->GetMotionProperties();
                Vec3 w=body->GetAngularVelocity();
                const float cap=3.0f*(2.0f*JPH_PI);
                if (w.LengthSq()>cap*cap) w*=cap/w.Length();
                mp->SetAngularVelocity(w*damp);
                mp->SetLinearVelocity(body->GetLinearVelocity()*damp);
            }
            mApplied=true;
        }
    }
    Mat44 GetConstraintToBody1Matrix() const override { return mAttachment != nullptr ? mAttachment->GetConstraintToBody1Matrix() : Mat44::sTranslation(mParentAnchor); }
    Mat44 GetConstraintToBody2Matrix() const override { return mAttachment != nullptr ? mAttachment->GetConstraintToBody2Matrix() : Mat44::sTranslation(mChildAnchor); }
    Ref<ConstraintSettings> GetConstraintSettings() const override { return nullptr; }
    const VxlMuscle::ArticulationDriveResult &GetLastResult() const { return mResult; }
    bool IsSharedTreeConnector() const { return mSharedTreeConnector && mAttachment != nullptr; }
    BodyID GetBody1ID() const { return mBody1->GetID(); }
    BodyID GetBody2ID() const { return mBody2->GetID(); }
    bool IsBallConnector() const { return mAttachment != nullptr && mAttachment->GetSubType() == EConstraintSubType::SwingTwist; }
    void SetSharedReferenceLimits(float lower, float upper, Vec3Arg ballLimits)
    {
        mLower=lower; mUpper=upper; mBallLimits=ballLimits;
    }
    bool BindSharedTree(MuscleTreeConstraint &tree, size_t parentIndex, size_t childIndex, bool ball)
    {
        if (mSharedEvaluator!=nullptr || mAttachment==nullptr || ball!=mBall
            || !tree.MatchesJoint(parentIndex,childIndex,ball)
            || tree.GetBodyIndex(mBody1->GetID())!=parentIndex
            || tree.GetBodyIndex(mBody2->GetID())!=childIndex) return false;
        const Mat44 pm=mAttachment->GetConstraintToBody1Matrix();
        const Mat44 cm=mAttachment->GetConstraintToBody2Matrix();
        // Reference columns are (lean, twist x lean, twist).
        // Jolt ball columns are (twist, plane x twist, plane), while
        // hinge columns are (hinge, normal, hinge x normal).
        const auto reference_frame=[&](const Mat44 &m) -> VxlMuscle::Frame {
            const auto v=[](Vec3Arg a) -> VxlMuscle::Vector { return {a.GetX(),a.GetY(),a.GetZ()}; };
            return mBall ? VxlMuscle::Frame{v(m.GetAxisZ()),v(-m.GetAxisY()),v(m.GetAxisX())}
                : VxlMuscle::Frame{v(m.GetAxisY()),v(m.GetAxisZ()),v(m.GetAxisX())};
        };
        auto pf=reference_frame(pm),cf=reference_frame(cm);
        if (mBall)
        {
            // Shift child frame, not the cone axes: twist becomes angle-mid.
            const float mid=.5f*mLower+.5f*mUpper;
            const float cs=std::cos(mid),sn=std::sin(mid);
            const auto x=cf[0],y=cf[1];
            for (size_t a=0;a<3;++a)
            { cf[0][a]=cs*x[a]-sn*y[a]; cf[1][a]=sn*x[a]+cs*y[a]; }
        }
        if (!tree.ConfigureReferenceJoint(parentIndex,childIndex,pm.GetTranslation(),cm.GetTranslation(),
            pf,cf,mLower,mUpper,mBallLimits)) return false;
        mSharedEvaluator=&tree; mTreeParentIndex=parentIndex; mTreeChildIndex=childIndex;
        return true;
    }
    bool IsBoundTo(const MuscleTreeConstraint *tree) const { return mSharedEvaluator==tree; }
    const MuscleTreeConstraint *GetBoundSharedTree() const { return mSharedEvaluator.GetPtr(); }
    void UnbindSharedTree()
    {
        if (mSharedEvaluator!=nullptr) mSharedEvaluator->ClearReferenceJoint(mTreeChildIndex);
        mSharedEvaluator=nullptr;
    }
#ifdef JPH_DEBUG_RENDERER
    void DrawConstraint(DebugRenderer *renderer) const override { if (mAttachment != nullptr) mAttachment->DrawConstraint(renderer); }
#endif
private:
    void EvaluateOnce()
    {
        if (mEvaluator == nullptr) return; // shared character-tree executor
        if (!mEvaluated)
        {
            mCoupled=false;
            mInitialV[0]=mBody1->GetLinearVelocity(); mInitialV[1]=mBody2->GetLinearVelocity();
            mInitialW[0]=mBody1->GetAngularVelocity(); mInitialW[1]=mBody2->GetAngularVelocity();
            mOldRelative=mInitialW[1]-mInitialW[0];
            mResult=mEvaluator->Evaluate(mDt); mEvaluated=true;
        }
    }
    void RejoinPoint()
    {
        // rigid.rs::join: integrate both rotations in Jolt, then reconstruct
        // child translation and velocity from parent and angular DOFs.
        // Must run at an exclusive, broadphase-safe integration stage in production.
        const Vec3 rp=mBody1->GetRotation()*mParentAnchor, rc=mBody2->GetRotation()*mChildAnchor;
        const RVec3 child=mBody1->GetCenterOfMassPosition()+rp-rc;
        mBody2->AddPositionStep(Vec3(child-mBody2->GetCenterOfMassPosition()));
        mBody2->GetMotionProperties()->SetLinearVelocity(mBody1->GetLinearVelocity()+mBody1->GetAngularVelocity().Cross(rp)-mBody2->GetAngularVelocity().Cross(rc));
    }
    void ApplyBallLimits(float damp)
    {
        // Fixed mirror-test identity frames/limits. All impulse responses come
        // from the current articulated mass matrix, including eccentric anchors.
        using namespace VxlMuscle;
        auto frame=[](QuatArg q) -> Frame {
            const Vec3 x=q*Vec3::sAxisX(), y=q*Vec3::sAxisY(), z=q*Vec3::sAxisZ();
            return {{{x.GetX(),x.GetY(),x.GetZ()},{y.GetX(),y.GetY(),y.GetZ()},{z.GetX(),z.GetY(),z.GetZ()}}};
        };
        const auto st=DecomposeSwing(frame(mBody1->GetRotation()),frame(mBody2->GetRotation()),1.e-8f);
        struct Row {Vec3 axis; float over, scale, acceleration;};
        Row rows[3]; int count=0;
        auto vec=[](const VxlMuscle::Vector &v) {return Vec3(v[0],v[1],v[2]);};
        const float margin=.03f, gain=4.f;
        const float l0=std::max(0.f,mBallLimits.GetX()-margin), l1=std::max(0.f,mBallLimits.GetY()-margin);
        const float ellipse=st.theta*st.theta*(st.cs*st.cs/(l0*l0)+st.sn*st.sn/(l1*l1));
        if (ellipse>=1.f) {
            const Vec3 s=vec(st.s), across=vec(st.across);
            const float over=st.theta-st.theta/std::sqrt(ellipse), speed=mOldRelative.Dot(s);
            const float f=std::fma(std::min(0.f,speed),mDt,over);
            rows[count++]={s,over,1.f,(f>0 || speed>0) ? -gain*f : 0.f};
            const float crossSpeed=mOldRelative.Dot(across);
            rows[count++]={crossSpeed<0 ? -across : across,0,1.f,(f>0 || speed>0) ? -std::abs(crossSpeed) : 0.f};
        }
        const float twist=std::max(0.f,mBallLimits.GetZ()-margin);
        if (std::abs(st.twist)>=twist) {
            const float side=st.twist>=0 ? 1.f : -1.f;
            const Vec3 axis=vec(st.bis)*side;
            const float over=std::abs(st.twist)-twist, speed=mOldRelative.Dot(axis)*st.k;
            const float f=std::fma(std::min(0.f,speed),mDt,std::max(0.f,over));
            rows[count++]={axis,over,st.k,(f>0 || speed>=0) ? -gain*f/st.k : 0.f};
        }
        if (count==0) return;
        Vec3 dp=Vec3::sZero(), dc=Vec3::sZero();
        Vec3 linearPushP=Vec3::sZero(), linearPushC=Vec3::sZero();
        std::vector<ArticulationVelocity> responseRows[3];
        Vec3 rpRows[3], rcRows[3];
        for (int i=0;i<count;++i) {
            std::vector<ArticulationWrench> load(2);
            const auto u=rows[i].axis;
            load[0].torque={-u.GetX(),-u.GetY(),-u.GetZ()};
            load[1].torque={u.GetX(),u.GetY(),u.GetZ()};
            responseRows[i]=mEvaluator->EvaluateImpulse(load);
            rpRows[i]=-vec(responseRows[i][0].angular); rcRows[i]=vec(responseRows[i][1].angular);
        }
        // Active soft limits share a response matrix.
        float soft[3]={};
        int active[3],nActive=0;
        for (int i=0;i<count;++i) if (rows[i].acceleration!=0 || (i==1 && rows[0].acceleration!=0 && rows[i].over==0)) active[nActive++]=i;
        float matrix[3][4]={};
        for (int a=0;a<nActive;++a) {
            int i=active[a];
            for (int b=0;b<nActive;++b) {
                int j=active[b];matrix[a][b]=rows[i].axis.Dot(rpRows[j]+rcRows[j]);
            }
            matrix[a][nActive]=rows[i].acceleration*mDt;
        }
        for (int i=0;i<nActive;++i) {
            float pivot=matrix[i][i];
            if (!(pivot>0)) continue;
            for (int j=i;j<=nActive;++j) matrix[i][j]/=pivot;
            for (int k=0;k<nActive;++k) if (k!=i) {
                float factor=matrix[k][i];
                for (int j=i;j<=nActive;++j) matrix[k][j]-=factor*matrix[i][j];
            }
        }
        for (int a=0;a<nActive;++a) {
            int i=active[a]; soft[i]=matrix[a][nActive];
        }
        Vec3 limitDeltaP=Vec3::sZero(), limitDeltaC=Vec3::sZero();
        float accumulated[3]={};
        Vec3 vp=Vec3::sZero(),vc=Vec3::sZero();
        for (int sweep=0;sweep<8;++sweep) {
            for (int i=0;i<count;++i) {
            const auto &r=rows[i];
            const Vec3 rp=rpRows[i], rc=rcRows[i];
            const float response=r.axis.Dot(rp+rc)*r.scale;
            if (!(response>0)) continue;
            const float target=mOldRelative.Dot(r.axis)*r.scale-std::max(0.f,margin-r.over)/mDt;
            const float next=std::max(0.f,accumulated[i]+((limitDeltaC-limitDeltaP).Dot(r.axis)+target)/response);
            const float change=next-accumulated[i]; accumulated[i]=next;
            limitDeltaP+=rp*change; limitDeltaC-=rc*change;
            vp-=vec(responseRows[i][0].linear)*change;
            vc-=vec(responseRows[i][1].linear)*change;
            }
        }
        mBody1->GetMotionProperties()->SetLinearVelocity(mBody1->GetLinearVelocity()+vp);
        mBody2->GetMotionProperties()->SetLinearVelocity(mBody2->GetLinearVelocity()+vc);
        mBody1->GetMotionProperties()->AddAngularVelocityStep(limitDeltaP);
        mBody2->GetMotionProperties()->AddAngularVelocityStep(limitDeltaC);
        for (int i=0;i<count;++i) {
            const auto &r=rows[i];
            const Vec3 rp=rpRows[i], rc=rcRows[i];
            const float response=r.axis.Dot(rp+rc);
            if (!(response>0) || !(r.scale>0)) continue;
            const float total=soft[i];
            mBody1->GetMotionProperties()->SetLinearVelocity(mBody1->GetLinearVelocity()+vec(responseRows[i][0].linear)*total);
            mBody2->GetMotionProperties()->SetLinearVelocity(mBody2->GetLinearVelocity()+vec(responseRows[i][1].linear)*total);
            mBody1->GetMotionProperties()->AddAngularVelocityStep(-rp*total);
            mBody2->GetMotionProperties()->AddAngularVelocityStep(rc*total);
        }
        // Position rows have their own zero-base accumulated solve (not the
        // velocity impulses). Reference impulses_g uses the same row order.
        float pushAccumulated[3]={};
        for (int sweep=0;sweep<8;++sweep) {
            for (int i=0;i<count;++i) {
            const auto &r=rows[i];
            const Vec3 rp=rpRows[i], rc=rcRows[i];
            const float response=r.axis.Dot(rp+rc)*r.scale;
            if (!(response>0)) continue;
            const float next=std::max(0.f,pushAccumulated[i]+((dc-dp).Dot(r.axis)+r.over-margin)/response);
            const float change=next-pushAccumulated[i]; pushAccumulated[i]=next;
            dp+=rp*change; dc-=rc*change;
            linearPushP-=vec(responseRows[i][0].linear)*change;
            linearPushC-=vec(responseRows[i][1].linear)*change;
            }
        }
        const float cap=1.3962634f;
        if (dp.Length()>cap) dp*=cap/dp.Length();
        if (dc.Length()>cap) dc*=cap/dc.Length();
        mBody1->AddRotationStep(dp*damp); mBody2->AddRotationStep(dc*damp);
        if (linearPushP.Length()>17.f) linearPushP*=17.f/linearPushP.Length();
        if (linearPushC.Length()>17.f) linearPushC*=17.f/linearPushC.Length();
        mBody1->AddPositionStep(linearPushP*damp); mBody2->AddPositionStep(linearPushC*damp);
        // Reference end re-expresses root velocity after positional motion and
        // rejoins child translation/velocity at the pushed orientation.
        mBody1->GetMotionProperties()->SetLinearVelocity(mBody1->GetLinearVelocity()+mBody1->GetAngularVelocity().Cross(linearPushP*damp));
        RejoinPoint();
    }
    void ApplyHingeLimit(float damp)
    {
        // ragdoll.rs: hinge_limits, limits, limit_rows and end. This first
        // implementation covers the two-body coaxial hinge, not a coupled tree.
        const float margin=.03f, gain=4.0f;
        float lo=mLower+margin, hi=mUpper-margin;
        if (lo>hi) lo=hi=(mLower+mUpper)*.5f;
        const auto *hinge=static_cast<const HingeConstraint *>(mAttachment.GetPtr());
        const float a=hinge->GetCurrentAngle();
        if (a>lo && a<hi) return;
        const Vec3 axis=mBody2->GetRotation()*hinge->GetLocalSpaceHingeAxis2();
        const Vec3 rp=mBody1->GetInverseInertia()*axis;
        const Vec3 rc=mBody2->GetInverseInertia()*axis;
        const float response=axis.Dot(rp+rc);
        if (!(response>0)) return;
        const float over=a>=hi ? a-hi : a-lo;
        const float speed=mOldRelative.Dot(axis);
        float f=over;
        if (speed*over<0)
        {
            const float sd=speed*mDt;
            f=sd+over;
            if (sd*f>=0) f=0;
        }
        const float torque=-gain*f/response;
        const float side=a>=hi ? 1.0f : -1.0f;
        const float penetration=side*over;
        const float outward=speed*side;
        const float target=outward-std::max(0.0f,margin-penetration)/mDt;
        const float impulse=-side*std::max(0.0f,target)/response;
        const float total=torque*mDt+impulse;
        mBody1->GetMotionProperties()->AddAngularVelocityStep(-rp*total);
        mBody2->GetMotionProperties()->AddAngularVelocityStep(rc*total);
        // Independent unilateral position push, capped per part before damping.
        const float push=-side*std::max(0.0f,penetration-margin)/response;
        Vec3 dp=-rp*push, dc=rc*push;
        const float cap=1.3962634f;
        if (dp.Length()>cap) dp*=cap/dp.Length();
        if (dc.Length()>cap) dc*=cap/dc.Length();
        mBody1->AddRotationStep(dp*damp);
        mBody2->AddRotationStep(dc*damp);
    }
    Vec3 mInitialV[2],mInitialW[2];
    bool mCoupled=false;
    PointConstraintPart mAnchorVelocity;
    Ref<TwoBodyConstraint> mAttachment;
    Ref<MuscleTreeConstraint> mEvaluator;
    Ref<MuscleTreeConstraint> mSharedEvaluator;
    size_t mTreeParentIndex=0, mTreeChildIndex=0;
    VxlMuscle::ArticulationDriveResult mResult;
    Vec3 mOldRelative=Vec3::sZero();
    Vec3 mParentAnchor=Vec3::sZero(), mChildAnchor=Vec3::sZero();
    Vec3 mBallLimits=Vec3::sReplicate(2.f); // current fixed mirror-test limits only
    float mDt=0, mDamping, mLower, mUpper;
    bool mEvaluated=false, mApplied=false, mBall=false, mSharedTreeConnector=false;
};
JPH_NAMESPACE_END
