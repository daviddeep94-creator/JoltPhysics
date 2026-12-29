// Independently expressed spatial-inertia mathematics for the muscle tree.
// Row matrices below are NOT the column-organized Frame/Response API.
// No Jolt body access, integration, contacts, or solver side effects.
#pragma once
#include "MuscleDriveMath.h"
#include <vector>
#include <cstdint>

namespace VxlMuscle
{
namespace ArticDetail
{
using Rows = std::array<Vector, 3>;
inline Rows Identity() { return {{{1,0,0}, {0,1,0}, {0,0,1}}}; }
inline Vector Neg(const Vector &v) { return Scale(v, -1); }
inline Vector Sub(const Vector &a, const Vector &b) { return Add(a, Neg(b)); }
inline Vector Column(const Rows &m, int c) { return {m[0][c], m[1][c], m[2][c]}; }
inline Rows Transpose(const Rows &m) { return {Column(m,0), Column(m,1), Column(m,2)}; }
inline Vector MV(const Rows &m, const Vector &v) { return {Dot(m[0],v), Dot(m[1],v), Dot(m[2],v)}; }
inline Vector VM(const Vector &v, const Rows &m)
{
    return MulAdd(m[2], v[2], MulAdd(m[1], v[1], Scale(m[0], v[0])));
}
inline Rows MM(const Rows &a, const Rows &b) { return {VM(a[0],b), VM(a[1],b), VM(a[2],b)}; }
inline Rows Plus(const Rows &a, const Rows &b) { return {Add(a[0],b[0]),Add(a[1],b[1]),Add(a[2],b[2])}; }
inline Rows Negative(const Rows &a) { return {Neg(a[0]),Neg(a[1]),Neg(a[2])}; }
inline Rows Minus(const Rows &a, const Rows &b) { return Plus(a,Negative(b)); }
inline Rows Outer(const Vector &a, const Vector &b) { return {Scale(b,a[0]),Scale(b,a[1]),Scale(b,a[2])}; }
inline Rows CrossRows(const Vector &p)
{
    const Rows e = Identity();
    return {Cross(e[0],p), Cross(e[1],p), Cross(e[2],p)};
}
struct Pair { Vector angular{}, linear{}; };
inline Pair Plus(const Pair &a, const Pair &b) { return {Add(a.angular,b.angular), Add(a.linear,b.linear)}; }
inline Pair Minus(const Pair &a, const Pair &b) { return {Sub(a.angular,b.angular), Sub(a.linear,b.linear)}; }
inline void Finite(const Vector &v) { for (float x : v) RequireFinite(x); }
inline void Finite(const Pair &v) { Finite(v.angular); Finite(v.linear); }

// A/B/D are blocks in translational-first spatial inertia. In an inverse
// the A block maps torque to angular motion, D maps force to linear motion.
struct Sym
{
    Rows a{}, b{}, d{};
    Pair Answer(const Vector &force, const Vector &torque) const
    {
        return {Add(VM(force,b),MV(a,torque)), Add(MV(b,torque),MV(d,force))};
    }
};
inline Sym Plus(const Sym &a, const Sym &b) { return {Plus(a.a,b.a),Plus(a.b,b.b),Plus(a.d,b.d)}; }
inline Sym Minus(const Sym &a, const Sym &b) { return {Minus(a.a,b.a),Minus(a.b,b.b),Minus(a.d,b.d)}; }
inline void Finite(const Sym &s)
{
    for (const Rows *m : {&s.a,&s.b,&s.d}) for (const auto &r : *m) Finite(r);
}
inline Rows SymmetricInverse(const Rows &m, float singularReciprocal)
{
    const float a=m[0][0], b=m[1][0], c=m[1][1], d=m[2][0], e=m[2][1], f=m[2][2];
    const float c00=std::fma(c,f,-e*e), c01=std::fma(d,e,-b*f), c02=std::fma(b,e,-d*c);
    const float c11=std::fma(a,f,-d*d), c12=std::fma(b,d,-a*e), c22=std::fma(a,c,-b*b);
    const float det=std::fma(d,c02,std::fma(a,c00,b*c01));
    const float inv=det==0 ? singularReciprocal : 1.0f/det;
    return {{{inv*c00,inv*c01,inv*c02},{inv*c01,inv*c11,inv*c12},{inv*c02,inv*c12,inv*c22}}};
}
inline Rows LDLInverse(const Rows &m, float traceFloor)
{
    const float eps=((m[1][1]+m[2][2])+m[0][0])*traceFloor;
    const float d0=std::max(eps,m[0][0]), i0=1.0f/d0;
    const float l10=m[1][0]*i0, l20=m[2][0]*i0;
    const float d1=std::max(eps,std::fma(-m[1][0],l10,m[1][1]));
    const float c21=std::fma(-m[1][0],l20,m[2][1]);
    const float c22=std::fma(-m[2][0],l20,m[2][2]);
    const float i1=1.0f/d1, l21=i1*c21;
    const float i2=1.0f/std::max(eps,std::fma(-l21,c21,c22));
    const float f9=std::fma(l21,l10,-l20), f12=f9*i2, o12=-i2*l21;
    const float o11=std::fma(-o12,l21,i1), o01=-f12*l21-i1*l10;
    const float o00=std::fma(f12,f9,(i1*l10)*l10)+i0;
    return {{{o00,o01,f12},{o01,o11,o12},{f12,o12,i2}}};
}
inline Sym Invert(const Sym &m, float singularReciprocal, float traceFloor)
{
    const Rows di=SymmetricInverse(m.d,singularReciprocal);
    const Rows w=MM(Transpose(m.b),di);
    const Rows si=LDLInverse(Minus(m.a,MM(w,m.b)),traceFloor);
    const Rows yb=MM(si,w);
    return {MM(di,Plus(MM(m.b,yb),Identity())),Negative(yb),si};
}
struct SideBall { Rows a{}, t{}, dm{}, g{}, h{}; };
struct SideHinge { Vector v0{},v1{}; float c=0,dd=0; };
inline SideBall AcrossBall(const Sym &i, const Vector &p, float s,
    bool hasArm, float &arm, float singularReciprocal, float armDivisor)
{
    const Rows c=CrossRows(p), nc=Negative(c);
    SideBall out;
    out.a=i.a; out.t=Plus(MM(nc,i.a),i.b);
    out.dm=Plus(Minus(MM(out.t,c),MM(c,Transpose(i.b))),i.d);
    if (s==1)
    {
        if (!hasArm) arm=std::numeric_limits<float>::max();
        return out;
    }
    if (!hasArm) arm=(((out.dm[2][2]+out.dm[1][1])+out.dm[0][0])/(1-s)*s)/armDivisor;
    Rows reg=out.dm;
    for (int k=0;k<3;++k) reg[k][k]+=arm;
    const Rows inv=SymmetricInverse(reg,singularReciprocal);
    out.h=MM(inv,out.dm); out.g=MM(inv,out.t);
    return out;
}
inline Sym PassBall(const SideBall &side, const Vector &p, float s,
    uint32_t mode, uint32_t specialMode)
{
    const Rows a=Minus(side.a,MM(Transpose(side.t),side.g));
    if (s==0 && mode!=1 && mode!=specialMode)
    {
        const Rows c=CrossRows(p), b=MM(c,a);
        return {a,b,Negative(MM(b,c))};
    }
    const Rows k=CrossRows(Neg(p));
    const Rows z=Minus(side.t,MM(side.dm,side.g));
    const Rows b=Plus(MM(Negative(k),a),z);
    const Rows d=Plus(Minus(MM(b,k),MM(k,Transpose(z))),Minus(side.dm,MM(side.dm,side.h)));
    return {a,b,d};
}
inline float Reciprocal(float v)
{
    float r=1.0f/v;
    return std::fma(r,std::fma(-r,v,1.0f),r);
}
inline SideHinge AcrossHinge(const Sym &i, const Vector &axis, const Vector &n,
    float s, bool hasChild, float childDD)
{
    SideHinge out;
    out.v0=Add(VM(axis,i.b),MV(i.a,n));
    out.v1=Add(MV(i.b,n),MV(i.d,axis));
    out.dd=Dot(out.v1,axis)+Dot(out.v0,n);
    out.c=(1-s)*(hasChild ? Reciprocal(std::fma(1-s,out.dd,s*childDD))
        : out.dd==0 ? std::numeric_limits<float>::max() : Reciprocal(out.dd));
    return out;
}
inline Sym PassHinge(const SideHinge &side, const Sym &i)
{
    const Vector u=Scale(side.v0,side.c), w=Scale(side.v1,side.c);
    return Minus(i,Sym{Outer(side.v0,u),Outer(side.v1,u),Outer(side.v1,w)});
}
inline Pair ProjectBall(const SideBall &side, const Vector &p, const Pair &x)
{
    const Vector tau=Sub(x.linear,Cross(p,x.angular));
    const Vector angular=Sub(x.angular,Add(MV(side.g,tau),MV(side.h,x.angular)));
    return {angular,Add(tau,Cross(p,angular))};
}
inline Pair ProjectHinge(const SideHinge &side, const Vector &axis, const Vector &n, const Pair &x)
{
    const float correction=-(Dot(x.linear,side.v0)+Dot(x.angular,side.v1))*side.c;
    return {MulAdd(axis,correction,x.angular),MulAdd(n,correction,x.linear)};
}
inline Pair Momentum(const Sym &i, const Pair &motion)
{
    return {Add(VM(motion.angular,i.b),MV(i.a,motion.linear)),
        Add(MV(i.b,motion.linear),MV(i.d,motion.angular))};
}
inline Pair BiasBall(const SideBall &side, const Vector &p, const Pair &x)
{
    const Vector tau=Sub(x.linear,Cross(p,x.angular));
    const Vector u=Sub(tau,VM(tau,side.h));
    const Vector angular=Sub(x.angular,VM(tau,side.g));
    return {angular,Add(u,Cross(p,angular))};
}
inline Pair BiasHinge(const SideHinge &side, const Vector &axis, const Vector &n, const Pair &x)
{
    const float correction=-(Dot(x.linear,axis)+Dot(x.angular,n))*side.c;
    return {MulAdd(side.v0,correction,x.angular),MulAdd(side.v1,correction,x.linear)};
}
} // namespace ArticDetail

struct ArticulationParameters
{
    float singularReciprocal; // reference slot 3, not an implicit fallback
    float ldlTraceFloor;      // reference slot 4
    float ballArmDivisor;     // reference slot 5
    uint32_t specialBallMode; // reference mode value (slot 0 in source)
};
struct ArticulationLink
{
    // World rotation ROWS, unlike Frame; COM relative to a common tree origin.
    std::array<Vector,3> rotationRows;
    Vector position;
    float mass;
    Vector principalInertia;
};
struct ArticulationJoint
{
    enum class Kind { Root, Ball, Hinge };
    Kind kind;
    size_t parent;
    Vector childAnchor; // child COM-local coordinates
    Vector worldAxis;  // unit axis for a hinge only
    float blend;       // tree coupling stiff: min(rawBlend, kv19) when cap is present
    float budgetBlend; // raw joint blend for torque budget denominator
    uint32_t mode;
};
struct ArticulationWrench { Vector force{}, torque{}; };
struct ArticulationMotion { Vector angular{}, originLinear{}; };
struct ArticulationVelocity { Vector linear{}, angular{}; };
struct ArticulationDrive
{
    bool enabled;
    Frame parentLocalFrame,childLocalFrame; // columns in COM-local coordinates
    Vector target;
    float strength,damping,swingBaseBudget,twistBaseBudget,cap;
    bool unlimitedTwist;
};
struct ArticulationDriveParameters
{
    float crossingThreshold,budgetDenominatorFloor,hingeResponseFloor;
    float responseAbsoluteFloor,responseRelativeTolerance,swingSingularFloor;
    bool useRdr2Lazy; // not yet implemented: explicitly rejected
};
struct ArticulationDriveResult
{
    std::vector<Vector> jointTorque;
    std::vector<ArticulationVelocity> delta; // COM velocity increments, not velocities
};

class MuscleArticulation
{
    using Rows=ArticDetail::Rows;
    using Sym=ArticDetail::Sym;
    using Pair=ArticDetail::Pair;
    struct Cache
    {
        Vector pivot{}, axis{}, n{};
        ArticDetail::SideBall ballChild{},ballRest{};
        ArticDetail::SideHinge hingeChild{},hingeRest{};
    };
    std::vector<ArticulationJoint> mJoints;
    std::vector<size_t> mOrder;
    std::vector<Sym> mInverse, mLink, mChildInertia, mRestInertia;
    std::vector<Vector> mPosition;
    std::vector<Rows> mRotation;
    std::vector<Cache> mCache;
    std::vector<float> mArm;
    Pair Project(size_t k, const Pair &x, bool rest) const
    {
        const auto &c=mCache[k];
        if (mJoints[k].kind==ArticulationJoint::Kind::Ball)
            return ArticDetail::ProjectBall(rest?c.ballRest:c.ballChild,c.pivot,x);
        return ArticDetail::ProjectHinge(rest?c.hingeRest:c.hingeChild,c.axis,c.n,x);
    }
public:
    MuscleArticulation(const std::vector<ArticulationLink> &links,
        const std::vector<ArticulationJoint> &joints, const std::vector<size_t> &order,
        const ArticulationParameters &parameters)
        : mJoints(joints),mOrder(order),mInverse(links.size()),mLink(links.size()),
          mChildInertia(links.size()),mRestInertia(links.size()),mPosition(links.size()),mRotation(links.size()),
          mCache(links.size()),mArm(links.size())
    {
        using namespace ArticDetail;
        RequireNonNegative(parameters.singularReciprocal);
        RequireNonNegative(parameters.ldlTraceFloor);
        RequireFinite(parameters.ballArmDivisor);
        if (parameters.ballArmDivisor<=0 || links.empty() || joints.size()!=links.size() || order.size()!=links.size())
            throw std::invalid_argument("Invalid muscle tree dimensions or parameters");
        const size_t n=links.size();
        std::vector<bool> seen(n,false);
        size_t roots=0;
        for (size_t k:order)
        {
            if (k>=n || seen[k]) throw std::invalid_argument("Muscle tree order must be a permutation");
            const auto &j=joints[k];
            if (j.kind==ArticulationJoint::Kind::Root) ++roots;
            else
            {
                if (j.kind!=ArticulationJoint::Kind::Ball && j.kind!=ArticulationJoint::Kind::Hinge)
                    throw std::invalid_argument("Invalid muscle joint kind");
                if (j.parent>=n || !seen[j.parent]) throw std::invalid_argument("Muscle tree parent must precede child");
                RequireFinite(j.blend); RequireFinite(j.budgetBlend); Finite(j.childAnchor);
                if (j.blend<0 || j.blend>1 || j.budgetBlend<0 || j.budgetBlend>1)
                    throw std::invalid_argument("Muscle tree blend must be in [0,1]");
                if (j.kind==ArticulationJoint::Kind::Hinge)
                {
                    Finite(j.worldAxis);
                    if (std::abs(Dot(j.worldAxis,j.worldAxis)-1)> .001f)
                        throw std::invalid_argument("Muscle hinge axis must be normalized");
                }
            }
            seen[k]=true;
        }
        if (roots!=1) throw std::invalid_argument("Muscle tree requires exactly one root");
        std::vector<Sym> art(n),passed(n);
        const Rows e=Identity();
        for (size_t k=0;k<n;++k)
        {
            const auto &l=links[k];
            ValidateFrame(Transpose(l.rotationRows)); Finite(l.position);
            RequireFinite(l.mass);
            if (l.mass<=0) throw std::invalid_argument("Muscle links require positive finite mass");
            for (float v:l.principalInertia)
                if (!std::isfinite(v) || v<=0) throw std::invalid_argument("Muscle links require positive principal inertia");
            Sym &out=art[k];
            for (int r=0;r<3;++r)
            {
                out.a[r]=Scale(e[r],l.mass);
                out.b[r]=Cross(e[r],Scale(l.position,l.mass));
            }
            Rows weighted=l.rotationRows;
            for (auto &r:weighted) for (int c=0;c<3;++c) r[c]*=l.principalInertia[c];
            const Rows worldInertia=MM(weighted,Transpose(l.rotationRows));
            for (int r=0;r<3;++r)
                out.d[r]=Sub(worldInertia[r],VM(Cross(e[r],l.position),out.b));
            Finite(out); mLink[k]=out; mPosition[k]=l.position; mRotation[k]=l.rotationRows;
        }
        for (auto it=order.rbegin();it!=order.rend();++it)
        {
            const size_t k=*it; const auto &j=joints[k];
            if (j.kind==ArticulationJoint::Kind::Root) continue;
            mChildInertia[k]=art[k];
            auto &c=mCache[k];
            c.pivot=Add(MV(links[k].rotationRows,j.childAnchor),links[k].position);
            if (j.kind==ArticulationJoint::Kind::Ball)
            {
                c.ballChild=AcrossBall(art[k],c.pivot,j.blend,false,mArm[k],parameters.singularReciprocal,parameters.ballArmDivisor);
                passed[k]=PassBall(c.ballChild,c.pivot,j.blend,j.mode,parameters.specialBallMode);
            }
            else
            {
                c.axis=j.worldAxis; c.n=Cross(c.pivot,c.axis);
                c.hingeChild=AcrossHinge(art[k],c.axis,c.n,j.blend,false,0);
                mArm[k]=j.blend==1 ? std::numeric_limits<float>::max() : (j.blend*c.hingeChild.dd)/(1-j.blend);
                passed[k]=PassHinge(c.hingeChild,art[k]);
            }
            Finite(passed[k]); RequireFinite(mArm[k]);
            art[j.parent]=Plus(art[j.parent],passed[k]);
        }
        for (size_t k:order)
        {
            const auto &j=joints[k];
            if (j.kind==ArticulationJoint::Kind::Root) continue;
            const Sym rest=Minus(art[j.parent],passed[k]);
            mRestInertia[k]=rest;
            auto &c=mCache[k]; Sym out;
            if (j.kind==ArticulationJoint::Kind::Ball)
            {
                c.ballRest=AcrossBall(rest,c.pivot,j.blend,true,mArm[k],parameters.singularReciprocal,parameters.ballArmDivisor);
                out=PassBall(c.ballRest,c.pivot,j.blend,j.mode,parameters.specialBallMode);
            }
            else
            {
                c.hingeRest=AcrossHinge(rest,c.axis,c.n,j.blend,true,c.hingeChild.dd);
                out=PassHinge(c.hingeRest,rest);
            }
            art[k]=Plus(art[k],out);
        }
        for (size_t k=0;k<n;++k)
        {
            mInverse[k]=Invert(art[k],parameters.singularReciprocal,parameters.ldlTraceFloor);
            Finite(mInverse[k]);
        }
    }
    size_t Size() const { return mJoints.size(); }
    float Arm(size_t k) const { return mArm.at(k); }
    std::vector<ArticulationMotion> Solve(const std::vector<ArticulationWrench> &input) const
    {
        using namespace ArticDetail;
        if (input.size()!=Size()) throw std::invalid_argument("Muscle wrench count mismatch");
        std::vector<Pair> d(Size()),up(Size());
        for (size_t k=0;k<Size();++k)
        {
            Finite(input[k].force); Finite(input[k].torque);
            d[k]=mInverse[k].Answer(input[k].force,input[k].torque);
        }
        for (auto it=mOrder.rbegin();it!=mOrder.rend();++it)
        {
            const size_t k=*it; const auto &j=mJoints[k];
            if (j.kind==ArticulationJoint::Kind::Root) continue;
            if (d[k].angular==Vector{} && d[k].linear==Vector{}) continue;
            up[k]=Project(k,d[k],true);
            d[j.parent]=Plus(d[j.parent],up[k]);
        }
        for (size_t k:mOrder)
        {
            const auto &j=mJoints[k];
            if (j.kind==ArticulationJoint::Kind::Root) continue;
            d[k]=Plus(d[k],Project(k,Minus(d[j.parent],up[k]),false));
        }
        std::vector<ArticulationMotion> result(Size());
        for (size_t k=0;k<Size();++k)
        {
            Finite(d[k]); result[k]={d[k].angular,d[k].linear};
        }
        return result;
    }
    // Spatial force bias for origin-referenced twists, matching the two tree sweeps.
    std::vector<ArticulationWrench> Bias(const std::vector<ArticulationMotion> &velocity) const
    {
        using namespace ArticDetail;
        if (velocity.size()!=Size()) throw std::invalid_argument("Muscle velocity count mismatch");
        std::vector<Pair> v(Size()),f(Size()),up(Size());
        for (size_t k=0;k<Size();++k)
        {
            v[k]={velocity[k].angular,velocity[k].originLinear}; Finite(v[k]);
            const Pair h=Momentum(mLink[k],v[k]);
            f[k]={Cross(v[k].angular,h.angular),
                Add(Cross(v[k].angular,h.linear),Cross(v[k].linear,h.angular))};
        }
        const auto relative=[&](size_t k,size_t p) -> Pair {
            return {Cross(v[p].angular,v[k].angular),
                Add(Cross(v[p].angular,v[k].linear),Cross(v[p].linear,v[k].angular))};
        };
        for (auto it=mOrder.rbegin();it!=mOrder.rend();++it)
        {
            const size_t k=*it; const auto &j=mJoints[k];
            if (j.kind==ArticulationJoint::Kind::Root) continue;
            const auto &c=mCache[k];
            const Pair x=Plus(Momentum(mChildInertia[k],relative(k,j.parent)),f[k]);
            up[k]=j.kind==ArticulationJoint::Kind::Ball ? BiasBall(c.ballChild,c.pivot,x)
                : BiasHinge(c.hingeChild,c.axis,c.n,x);
            f[j.parent]=Plus(f[j.parent],up[k]);
        }
        for (size_t k:mOrder)
        {
            const auto &j=mJoints[k];
            if (j.kind==ArticulationJoint::Kind::Root) continue;
            const auto &c=mCache[k];
            const Pair x=Minus(Minus(f[j.parent],Momentum(mRestInertia[k],relative(k,j.parent))),up[k]);
            f[k]=Plus(f[k],j.kind==ArticulationJoint::Kind::Ball ? BiasBall(c.ballRest,c.pivot,x)
                : BiasHinge(c.hingeRest,c.axis,c.n,x));
        }
        std::vector<ArticulationWrench> result(Size());
        for (size_t k=0;k<Size();++k)
        {
            Finite(f[k]); result[k]={f[k].angular,f[k].linear};
        }
        return result;
    }
    // Rates are forces and torques about the COMMON origin. Impulses use the
    // same convention. COM-applied force needs torque += position cross force.
    // forceOnly preserves the reference flag: skip bias and ignore impulses.
    std::vector<ArticulationVelocity> Velocities(size_t root,
        const std::vector<ArticulationVelocity> &velocity,
        const std::vector<ArticulationWrench> &rates,
        const std::vector<ArticulationWrench> &impulses, float dt, bool forceOnly) const
    {
        using namespace ArticDetail;
        RequireFinite(dt);
        if (dt<=0 || root>=Size() || mJoints[root].kind!=ArticulationJoint::Kind::Root ||
            velocity.size()!=Size() || rates.size()!=Size() || impulses.size()!=Size())
            throw std::invalid_argument("Invalid muscle velocity update inputs");
        for (const auto &v:velocity) { Finite(v.linear); Finite(v.angular); }
        std::vector<ArticulationMotion> local(Size());
        std::vector<ArticulationWrench> load(Size());
        for (size_t k=0;k<Size();++k)
        {
            local[k]={velocity[k].angular,
                Sub(Sub(velocity[k].linear,velocity[root].linear),Cross(velocity[k].angular,mPosition[k]))};
            Finite(rates[k].force); Finite(rates[k].torque);
            Finite(impulses[k].force); Finite(impulses[k].torque);
            load[k]={MulAdd(rates[k].force,dt,forceOnly?Vector{}:impulses[k].force),
                MulAdd(rates[k].torque,dt,forceOnly?Vector{}:impulses[k].torque)};
        }
        if (!forceOnly)
        {
            const auto bias=Bias(local);
            for (size_t k=0;k<Size();++k)
            {
                const Pair own=mInverse[k].Answer(bias[k].force,bias[k].torque);
                local[k].angular=MulAdd(own.angular,-dt,local[k].angular);
                local[k].originLinear=MulAdd(own.linear,-dt,local[k].originLinear);
            }
        }
        const auto delta=Solve(load);
        std::vector<ArticulationVelocity> result(Size());
        for (size_t k=0;k<Size();++k)
        {
            const Vector w=Add(local[k].angular,delta[k].angular);
            const Vector l=Add(local[k].originLinear,delta[k].originLinear);
            result[k]={Add(velocity[root].linear,Add(l,Cross(w,mPosition[k]))),w};
            Finite(result[k].linear); Finite(result[k].angular);
        }
        return result;
    }
    ArticulationDriveResult EvaluateDrives(const std::vector<ArticulationDrive> &drives,
        const std::vector<Vector> &worldSpin, float dt, const ArticulationDriveParameters &p) const
    {
        using namespace ArticDetail;
        if (p.useRdr2Lazy) throw std::invalid_argument("Rdr2 Lazy muscle path is not implemented");
        if (drives.size()!=Size() || worldSpin.size()!=Size())
            throw std::invalid_argument("Muscle drive count mismatch");
        RequireFinite(dt);
        if (dt<=0) throw std::invalid_argument("Muscle timestep must be positive");
        RequireNonNegative(p.crossingThreshold); RequireNonNegative(p.hingeResponseFloor);
        RequireNonNegative(p.responseAbsoluteFloor); RequireNonNegative(p.responseRelativeTolerance);
        RequireFinite(p.budgetDenominatorFloor); RequireFinite(p.swingSingularFloor);
        if (p.budgetDenominatorFloor<=0 || p.swingSingularFloor<=0)
            throw std::invalid_argument("Invalid muscle drive thresholds");
        for (const auto &w:worldSpin) Finite(w);
        ArticulationDriveResult result;
        result.jointTorque.resize(Size()); result.delta.resize(Size());
        std::vector<ArticulationWrench> load(Size());
        const Frame basis=Identity();
        const auto worldFrame=[&](size_t k,const Frame &local) -> Frame {
            ValidateFrame(local);
            return {MV(mRotation[k],local[0]),MV(mRotation[k],local[1]),MV(mRotation[k],local[2])};
        };
        for (size_t k:mOrder)
        {
            const auto &drive=drives[k]; const auto &j=mJoints[k];
            if (!drive.enabled) continue;
            if (j.kind==ArticulationJoint::Kind::Root)
                throw std::invalid_argument("Root cannot have a parent-paired muscle drive");
            Finite(drive.target); RequireNonNegative(drive.strength); RequireNonNegative(drive.damping);
            const float swingBudget=TorqueBudget(drive.swingBaseBudget,j.budgetBlend,p.budgetDenominatorFloor,drive.cap);
            const float twistBudget=TorqueBudget(drive.twistBaseBudget,j.budgetBlend,p.budgetDenominatorFloor,drive.cap);
            const Frame parent=worldFrame(j.parent,drive.parentLocalFrame),child=worldFrame(k,drive.childLocalFrame);
            const Vector spin=Sub(worldSpin[k],worldSpin[j.parent]);
            Vector torque{};
            if (j.kind==ArticulationJoint::Kind::Hinge)
            {
                if (Dot(child[2],j.worldAxis)<.999f)
                    throw std::invalid_argument("Muscle frame and articulation hinge axes disagree");
                const float at=HingeAngle(parent,child),speed=Dot(spin,child[2]);
                const float acceleration=HeldAcceleration(drive.strength,drive.damping,at,drive.target[0],speed,dt,p.crossingThreshold);
                const float response=Dot(child[2],Answer(k,child[2]));
                // Reference compares k > floor; negative roundoff produces zero.
                if (response>p.hingeResponseFloor)
                    torque=Scale(child[2],std::clamp(acceleration/response,-swingBudget,swingBudget));
            }
            else
            {
                const auto swing=DecomposeSwing(parent,child,p.swingSingularFloor);
                const Vector at=swing.Angles(),speed=swing.Speeds(spin);
                Vector acceleration{};
                for (int c=0;c<3;++c)
                {
                    float error=drive.target[c]-at[c];
                    if (c==2 && drive.unlimitedTwist)
                    {
                        const float pi=3.14159265358979323846f,tau=2*pi;
                        if (error>pi) error-=tau; else if (error< -pi) error+=tau;
                    }
                    // Keep original target in the crossing test even for wrapped error.
                    acceleration[c]=CheckedFloat(double(error)*drive.strength-double(speed[c])*drive.damping);
                    const double next=(double(acceleration[c])*dt+speed[c])*dt+at[c];
                    if (std::abs(acceleration[c])>p.crossingThreshold &&
                        (next-drive.target[c])*(double(at[c])-drive.target[c])<0)
                        acceleration[c]=0;
                }
                Response columns{Answer(k,basis[0]),Answer(k,basis[1]),Answer(k,basis[2])};
                SolveRankedResponse(columns,swing.WorldAcceleration(acceleration),
                    p.responseAbsoluteFloor,p.responseRelativeTolerance,torque);
                torque=swing.LimitTorque(torque,swingBudget,twistBudget);
            }
            Finite(torque); result.jointTorque[k]=torque;
            load[k].torque=Add(load[k].torque,torque);
            load[j.parent].torque=Sub(load[j.parent].torque,torque);
        }
        for (auto &w:load) w.torque=Scale(w.torque,dt);
        const auto motion=Solve(load);
        for (size_t k=0;k<Size();++k)
        {
            result.delta[k]={Add(motion[k].originLinear,Cross(motion[k].angular,mPosition[k])),motion[k].angular};
            Finite(result.delta[k].linear); Finite(result.delta[k].angular);
        }
        return result;
    }
    Vector Answer(size_t k, const Vector &torque) const
    {
        using namespace ArticDetail;
        const auto &j=mJoints.at(k); Finite(torque);
        const Pair child=mInverse[k].Answer({},torque);
        if (j.kind==ArticulationJoint::Kind::Root) return child.angular;
        const Pair parent=mInverse[j.parent].Answer({},Neg(torque));
        const Pair childOut=Plus(child,Project(k,parent,false));
        const Pair parentOut=Plus(parent,Project(k,child,true));
        const Vector result=Sub(childOut.angular,parentOut.angular);
        Finite(result); return result;
    }
};
} // namespace VxlMuscle
