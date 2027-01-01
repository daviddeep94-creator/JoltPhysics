// Standalone numerical tests, deliberately independent of Unity and the Jolt DLL.
#include "../../Jolt/Physics/Constraints/MuscleArticulation.h"
#include <iostream>

using namespace VxlMuscle;
static int checks = 0;
static void Check(bool ok)
{
    ++checks;
    if (!ok) throw std::runtime_error("Muscle numerical check failed");
}
static bool Near(float a, float b) { return std::abs(a - b) <= 1.0e-5f * std::max(1.0f, std::abs(b)); }
template<class F> static void Invalid(F f)
{
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument &) { rejected = true; }
    Check(rejected);
}

// Independent double-precision COM-space KKT oracle for hard endpoint DOFs.
// Does not call ArticDetail inertia, sweep, projection, or inverse routines.
static std::vector<double> DenseEndpoint(const std::vector<ArticulationLink> &links,
    const std::vector<ArticulationJoint> &joints, const std::vector<ArticulationWrench> &load)
{
    const size_t n=links.size(), dofs=6*n;
    std::vector<std::vector<double>> constraints;
    for (size_t k=0;k<n;++k)
    {
        const auto &j=joints[k];
        if (j.kind==ArticulationJoint::Kind::Root) continue;
        Check(j.blend==0 || j.blend==1);
        Vector pivot=links[k].position;
        for (int r=0;r<3;++r) for (int c=0;c<3;++c)
            pivot[r]+=links[k].rotationRows[r][c]*j.childAnchor[c];
        const size_t p=j.parent;
        Vector childArm{},parentArm{};
        for (int c=0;c<3;++c) { childArm[c]=pivot[c]-links[k].position[c]; parentArm[c]=pivot[c]-links[p].position[c]; }
        const auto crossComponent=[](const Vector &arm,int r,int c) -> double {
            if (r==c) return 0;
            if (r==0) return c==1?arm[2]:-arm[1];
            if (r==1) return c==2?arm[0]:-arm[2];
            return c==0?arm[1]:-arm[0];
        };
        for (int r=0;r<3;++r)
        {
            std::vector<double> row(dofs);
            row[6*k+r]=1; row[6*p+r]=-1;
            for (int c=0;c<3;++c)
            { row[6*k+3+c]=crossComponent(childArm,r,c); row[6*p+3+c]=-crossComponent(parentArm,r,c); }
            constraints.push_back(row);
        }
        if (j.blend==1 || j.kind==ArticulationJoint::Kind::Hinge)
        {
            // Tests use principal world hinge axes, so orthogonal coordinates
            // are selected directly, independently of Artic projection.
            for (int r=0;r<3;++r)
            {
                if (j.blend==0 && std::abs(j.worldAxis[r])>.5f) continue;
                std::vector<double> row(dofs);
                row[6*k+3+r]=1; row[6*p+3+r]=-1;
                constraints.push_back(row);
            }
        }
    }
    const size_t size=dofs+constraints.size();
    std::vector<std::vector<double>> a(size,std::vector<double>(size+1));
    for (size_t k=0;k<n;++k)
    {
        const auto &l=links[k];
        for (int r=0;r<3;++r)
        {
            a[6*k+r][6*k+r]=l.mass;
            a[6*k+r][size]=load[k].force[r];
            const int j=(r+1)%3,h=(r+2)%3;
            a[6*k+3+r][size]=load[k].torque[r]-(double(l.position[j])*load[k].force[h]-double(l.position[h])*load[k].force[j]);
            for (int c=0;c<3;++c) for (int q=0;q<3;++q)
                a[6*k+3+r][6*k+3+c]+=double(l.rotationRows[r][q])*l.principalInertia[q]*l.rotationRows[c][q];
        }
    }
    for (size_t r=0;r<constraints.size();++r) for (size_t c=0;c<dofs;++c)
        a[dofs+r][c]=a[c][dofs+r]=constraints[r][c];
    for (size_t c=0;c<size;++c)
    {
        size_t pivot=c;
        for (size_t r=c+1;r<size;++r) if (std::abs(a[r][c])>std::abs(a[pivot][c])) pivot=r;
        if (std::abs(a[pivot][c])<1.e-12) throw std::runtime_error("Singular dense endpoint oracle");
        std::swap(a[pivot],a[c]);
        const double divisor=a[c][c];
        for (size_t j=c;j<=size;++j) a[c][j]/=divisor;
        for (size_t r=0;r<size;++r) if (r!=c)
        {
            const double factor=a[r][c];
            for (size_t j=c;j<=size;++j) a[r][j]-=factor*a[c][j];
        }
    }
    std::vector<double> result(dofs);
    for (size_t k=0;k<dofs;++k) result[k]=a[k][size];
    return result;
}

// Double-precision Rodrigues oracle, independent of production frame helpers.
static Vector OracleRotate(const Vector &v, const Vector &axis, double angle)
{
    double length=0;
    for (float x:axis) length+=double(x)*x;
    length=std::sqrt(length);
    double a[3];
    for (int i=0;i<3;++i) a[i]=axis[i]/length;
    const double c=std::cos(angle),s=std::sin(angle);
    const double along=a[0]*v[0]+a[1]*v[1]+a[2]*v[2];
    Vector out{};
    for (int i=0;i<3;++i)
    {
        const int j=(i+1)%3,k=(i+2)%3;
        out[i]=float(c*v[i]+s*(a[j]*v[k]-a[k]*v[j])+(1-c)*along*a[i]);
    }
    return out;
}
static Frame OracleRotateFrame(const Frame &f, const Vector &axis, double angle)
{
    Frame out{};
    for (int i=0;i<3;++i) out[i]=OracleRotate(f[i],axis,angle);
    return out;
}
static void CheckComposedFrames()
{
    const Frame identity={{{1,0,0},{0,1,0},{0,0,1}}};
    for (int n=-12;n<=12;++n)
    {
        const Vector globalAxis={.3f+float(n)*.01f,-.7f,.4f};
        const double globalAngle=.37+double(n)*.12;
        const Frame parent=OracleRotateFrame(identity,globalAxis,globalAngle);
        const float hingeAngle=float(n)*.19f;
        const Frame hinge=OracleRotateFrame(identity,{0,0,1},hingeAngle);
        const Frame worldHinge=OracleRotateFrame(hinge,globalAxis,globalAngle);
        Check(Near(HingeAngle(parent,worldHinge),hingeAngle));
        // Swing about Y/-X followed by twist: both lean coordinates nonzero.
        const float lean=.16f+float(n)*.06f, phi=.2f+float(n)*.04f;
        const Vector swingAxis={-std::sin(phi),std::cos(phi),0};
        const float twist=.11f*float(n);
        const Frame local=OracleRotateFrame(
            OracleRotateFrame(identity,{0,0,1},twist),swingAxis,lean);
        const Frame child=OracleRotateFrame(local,globalAxis,globalAngle);
        const auto a=DecomposeSwing(identity,local,1.e-8f);
        const auto b=DecomposeSwing(parent,child,1.e-8f);
        const auto aa=a.Angles(),ba=b.Angles();
        const Vector expected={lean*std::cos(phi),lean*std::sin(phi),twist};
        for (int i=0;i<3;++i)
        { Check(Near(aa[i],expected[i])); Check(Near(ba[i],expected[i])); }
        const Vector spin={.3f,-.2f,.7f},acceleration={-.4f,.6f,.1f};
        const Vector worldSpin=OracleRotate(spin,globalAxis,globalAngle);
        const auto speeds=a.Speeds(spin),worldSpeeds=b.Speeds(worldSpin);
        const auto wa=b.WorldAcceleration(acceleration);
        const auto expectedWa=OracleRotate(a.WorldAcceleration(acceleration),globalAxis,globalAngle);
        const auto limited=b.LimitTorque(worldSpin,.2f,.15f);
        const auto expectedLimited=OracleRotate(a.LimitTorque(spin,.2f,.15f),globalAxis,globalAngle);
        for (int i=0;i<3;++i)
        {
            Check(Near(speeds[i],worldSpeeds[i]));
            Check(Near(wa[i],expectedWa[i]));
            Check(Near(limited[i],expectedLimited[i]));
        }
        // Exact antiparallel axes remain on the reference small-cross branch.
        const Frame anti={{{1,0,0},{0,-1,0},{0,0,-1}}};
        const auto opposite=DecomposeSwing(parent,
            OracleRotateFrame(anti,globalAxis,globalAngle),1.e-8f);
        Check(opposite.theta==0 && opposite.k==1);
    }
    // Around the current managed quaternion u-floor, native swing3 still
    // resolves nonzero twist. A future consumer must not reuse that shortcut.
    for (double factor:{.999,1.001})
    {
        const double lean=3.14159265358979323846-2*std::asin(std::sqrt(1.e-8*factor));
        const Frame child=OracleRotateFrame(
            OracleRotateFrame(identity,{0,0,1},.73),{1,0,0},lean);
        const auto a=DecomposeSwing(identity,child,1.e-8f).Angles();
        Check(Near(a[0],0)); Check(Near(a[1],-float(lean)));
        Check(Near(a[2],.73f));
    }
    // Synthetic floor, not recovered kv71. Do not silently convert small
    // rotations or antiparallel axes to quaternion shortest-arc semantics.
    for (float factor:{.5f,.999f,1.001f,2.f})
    {
        const float angle=1.e-4f*factor;
        const Frame tiny=OracleRotateFrame(identity,{1,0,0},angle);
        const auto measured=DecomposeSwing(identity,tiny,1.e-8f);
        Check(factor<1 ? measured.theta==0 : Near(measured.theta,angle));
        const Frame almostPi=OracleRotateFrame(identity,{1,0,0},3.14159265358979323846-double(angle));
        const auto opposite=DecomposeSwing(identity,almostPi,1.e-8f);
        Check(factor<1 ? opposite.theta==0 : Near(opposite.theta,float(3.14159265358979323846-double(angle))));
    }
}

int main()
{
    try
    {
        CheckComposedFrames();
        // All coefficients are explicit synthetic test inputs, not recovered kv.
        Check(Near(CouplingBlend(100, 20, 2, .02f, 0, 0), 2.0f / 3.0f));
        Check(Near(CouplingBlend(0, 0, 0, .02f, 1, 5), .1f));
        Check(CouplingBlend(0, 0, 0, .02f, 0, 0) == 0);
        Check(CouplingBlend(1, 0, 1, .02f, 0, 100) == 1);
        Check(Near(HeldAcceleration(100, 20, 0, 1, 0, .02f, 0), 100));
        Check(HeldAcceleration(10000, 0, 0, 1, 0, .02f, 0) == 0);
        Check(HeldAcceleration(10000, 0, 0, -1, 0, .02f, 0) == 0);
        Check(Near(HeldAcceleration(0, 20, 0, 1, .5f, .02f, 0), -10));
        Check(Near(TorqueBudget(10, .5f, .01f), 20));
        Check(Near(TorqueBudget(10, 1, .1f), 100));
        Check(Near(TorqueBudget(10, .5f, .01f, 12), 12));
        Check(TorqueBudget(10, .5f, .01f, 0) == 0);
        Check(Near(HingeTorque(10, 2, 100, 0), 5));
        Check(HingeTorque(-10, 2, 3, 0) == -3);
        Check(HingeTorque(10, 0, 100, 0) == 0);

        const Response response = {{{2, 1, 0}, {1, 3, 1}, {0, 1, 2}}};
        for (int n = -10; n <= 10; ++n)
        {
            const Vector expected = {float(n), float(n + 2), float(3 - n)};
            Vector acc = {}, result = {};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) acc[r] += response[c][r] * expected[c];
            Check(SolveResponse(response, acc, 1.e-6f, result));
            for (int k = 0; k < 3; ++k) Check(Near(result[k], expected[k]));
        }
        // Non-symmetric columns detect accidental row/column transposition.
        const Response nonsymmetric = {{{2, 0, 1}, {1, 3, 0}, {0, 1, 4}}};
        const Response rankTwo = {{{1, 0, 1}, {0, 2, 0}, {1, 0, 1}}};
        const Response rankOne = {{{1, 2, 3}, {2, 4, 6}, {3, 6, 9}}};
        Vector ranked = {};
        Check(SolveRankedResponse(nonsymmetric, {4, 9, 13}, 1.e-8f, 1.e-5f, ranked) == ResponseRank::Three);
        for (int i = 0; i < 3; ++i) Check(Near(ranked[i], float(i + 1)));
        Check(SolveRankedResponse(rankTwo, {2, 4, 4}, 1.e-8f, 1.e-5f, ranked) == ResponseRank::Two);
        Check(Near(ranked[0], 1.5f) && Near(ranked[1], 2) && Near(ranked[2], 1.5f));
        Check(SolveRankedResponse(rankOne, {14, 28, 42}, 1.e-8f, 1.e-5f, ranked) == ResponseRank::One);
        for (int i = 0; i < 3; ++i) Check(Near(ranked[i], float(i + 1)));
        Check(SolveRankedResponse(Response{}, {1, 2, 3}, 1.e-8f, 1.e-5f, ranked) == ResponseRank::Zero);
        Check(ranked == Vector{});
        Check(SolveRankedResponse(Response{}, {1, 2, 3}, 0, 0, ranked) == ResponseRank::Zero);
        for (int n = -10; n <= 10; ++n)
        {
            Vector expected = {float(n), float(n + 2), float(3 - n)};
            Vector acc = {};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) acc[r] += nonsymmetric[c][r] * expected[c];
            Check(SolveRankedResponse(nonsymmetric, acc, 1.e-8f, 1.e-5f, ranked) == ResponseRank::Three);
            for (int i = 0; i < 3; ++i) Check(Near(ranked[i], expected[i]));
        }
        const Frame identity = {{{1,0,0}, {0,1,0}, {0,0,1}}};
        for (int n = -10; n <= 10; ++n)
        {
            const float angle = float(n) * .12f;
            const float c = std::cos(angle), s = std::sin(angle);
            const Frame rz = {{{c,s,0}, {-s,c,0}, {0,0,1}}};
            Check(Near(HingeAngle(identity, rz), angle));
            const auto twist = DecomposeSwing(identity, rz, 1.e-8f);
            Check(Near(twist.theta, 0)); Check(Near(twist.twist, angle));
            const Frame rx = {{{1,0,0}, {0,c,s}, {0,-s,c}}};
            const auto swing = DecomposeSwing(identity, rx, 1.e-8f);
            Check(Near(swing.theta, std::abs(angle)));
            Check(Near(swing.twist, 0));
            const Vector spin = {.3f, -.2f, .7f};
            const Vector restored = swing.WorldAcceleration(swing.Speeds(spin));
            const Vector limited = swing.LimitTorque(spin, 10, 10);
            const Vector disabled = swing.LimitTorque(spin, 0, 0);
            for (int i = 0; i < 3; ++i)
            {
                Check(Near(restored[i], spin[i]));
                Check(Near(limited[i], spin[i])); Check(disabled[i] == 0);
            }
        }
        // Preserve reference's exactly antiparallel small-cross branch:
        // theta is zero here, not an invented pi-angle fallback.
        const Frame antiparallel = {{{1,0,0}, {0,-1,0}, {0,0,-1}}};
        const auto anti = DecomposeSwing(identity, antiparallel, 1.e-8f);
        Check(anti.theta == 0 && anti.k == 1);
        Invalid([&] { DecomposeSwing(identity, identity, 0); });
        Frame badFrame = identity; badFrame[0][0] = 2;
        Invalid([&] { DecomposeSwing(identity, badFrame, 1.e-8f); });
        Vector unchanged = {7, 8, 9};
        Check(!SolveResponse(Response{}, {1, 2, 3}, 1.e-6f, unchanged));
        Check(unchanged == Vector({7, 8, 9}));
        const Response pivoting = {{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}};
        Check(SolveResponse(pivoting, {2, 3, 4}, 1.e-6f, unchanged));
        Check(unchanged == Vector({3, 2, 4}));
        for (float bad : {-std::numeric_limits<float>::denorm_min(), -1.0f,
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        {
            Invalid([&] { CouplingBlend(bad, 0, 0, .02f, 0, 0); });
            Invalid([&] { HeldAcceleration(0, bad, 0, 0, 0, .02f, 0); });
            Invalid([&] { TorqueBudget(bad, 0, .1f); });
        }
        Invalid([] { CouplingBlend(1, 1, 1, 0, 0, 0); });
        Invalid([] { TorqueBudget(1, 1.1f, .1f); });
        Invalid([] { TorqueBudget(1, 0, 0); });
        // Synthetic coefficients, explicitly NOT recovered reference kv values.
        const ArticulationParameters ap{0,1.e-7f,3,3};
        using Kind=ArticulationJoint::Kind;
        const ArticulationJoint root{Kind::Root,0,{},{},0,0,0};
        const ArticulationLink single{identity,{},2,{2,3,4}};
        {
            MuscleArticulation tree({single},{root},{0},ap);
            const auto motion=tree.Solve({{{2,4,6},{2,6,12}}});
            for (int i=0;i<3;++i)
            {
                Check(Near(motion[0].angular[i],float(i+1)));
                Check(Near(motion[0].originLinear[i],float(i+1)));
            }
            Invalid([&] { tree.Solve({}); });
        }
        for (Kind kind:{Kind::Ball,Kind::Hinge})
        for (float blend:{0.f,.25f,.8f,1.f})
        {
            ArticulationJoint joint{kind,0,{}, {0,0,1},blend,blend,0};
            MuscleArticulation tree({single,single},{root,joint},{0,1},ap);
            const Vector t{.3f,-.4f,.7f};
            std::vector<ArticulationWrench> load(2);
            load[0].torque=Scale(t,-1); load[1].torque=t;
            const auto motion=tree.Solve(load);
            const auto answer=tree.Answer(1,t);
            for (int i=0;i<3;++i)
            {
                Check(Near(answer[i],motion[1].angular[i]-motion[0].angular[i]));
                if (blend==1) Check(Near(answer[i],0));
                if (blend==0) Check(Near(answer[i],kind==Kind::Ball || i==2 ? 2*t[i]/single.principalInertia[i] : 0));
            }
        }
        // Mixed ball/hinge branching tree, COM offsets and rotated anisotropic inertia.
        std::vector<ArticulationLink> links(5,single);
        links[1].position={0,1,0}; links[2].position={1,0,0};
        links[3].position={0,2,0}; links[4].position={1,0,1};
        const float rc=std::cos(.4f),rs=std::sin(.4f);
        links[2].rotationRows={{{rc,-rs,0},{rs,rc,0},{0,0,1}}};
        std::vector<ArticulationJoint> joints{
            root,{Kind::Ball,0,{0,-.5f,0},{},.25f,.25f,0},
            {Kind::Hinge,0,{-.5f,0,0},{0,0,1},.4f,.4f,0},
            {Kind::Ball,1,{0,-.5f,0},{},0,0,1},
            {Kind::Hinge,2,{0,0,-.5f},{0,1,0},.7f,.7f,0}};
        const std::vector<size_t> order{0,2,4,1,3};
        MuscleArticulation branch(links,joints,order,ap);
        for (size_t k=1;k<links.size();++k)
        for (const Vector &t:identity)
        {
            std::vector<ArticulationWrench> load(links.size());
            load[k].torque=t; load[joints[k].parent].torque=Scale(t,-1);
            const auto motion=branch.Solve(load);
            const auto answer=branch.Answer(k,t);
            for (int c=0;c<3;++c)
                Check(Near(answer[c],motion[k].angular[c]-motion[joints[k].parent].angular[c]));
        }
        {
            auto offset=single; offset.position={.5f,-.3f,.8f};
            MuscleArticulation tree({offset},{root},{0},ap);
            const Vector force{2,4,-2}, torque{1,-2,3};
            const auto answer=tree.Solve({{force,torque}})[0];
            const Vector comTorque=ArticDetail::Sub(torque,Cross(offset.position,force));
            Vector expectedW;
            for (int i=0;i<3;++i) expectedW[i]=comTorque[i]/offset.principalInertia[i];
            const auto expectedL=ArticDetail::Sub(Scale(force,1/offset.mass),Cross(expectedW,offset.position));
            for (int i=0;i<3;++i)
            {
                Check(Near(answer.angular[i],expectedW[i]));
                Check(Near(answer.originLinear[i],expectedL[i]));
            }
        }
        {
            MuscleArticulation tree({single},{root},{0},ap);
            const Vector w{1,2,3}, linear{4,5,6};
            const auto result=tree.Velocities(0,{{linear,w}},{{}},{{}},.01f,false)[0];
            const Vector iw{2,6,12};
            const Vector gyro=Cross(w,iw);
            for (int i=0;i<3;++i)
            {
                Check(Near(result.angular[i],w[i]-.01f*gyro[i]/single.principalInertia[i]));
                Check(Near(result.linear[i],linear[i]));
            }
            const auto forceOnly=tree.Velocities(0,{{linear,w}},{{}},{{{1,2,3},{4,5,6}}},.01f,true)[0];
            for (int i=0;i<3;++i)
            {
                Check(Near(forceOnly.angular[i],w[i])); Check(Near(forceOnly.linear[i],linear[i]));
            }
        }
        // Origin-coordinate reciprocal work and conservation under internal torque.
        std::vector<ArticulationWrench> loadsA(5),loadsB(5);
        loadsA[3].torque={.2f,.3f,-.4f}; loadsA[1].torque=Scale(loadsA[3].torque,-1);
        loadsB[4].force={.4f,-.7f,.2f}; loadsB[2].torque={-.1f,.8f,.5f};
        const auto motionA=branch.Solve(loadsA),motionB=branch.Solve(loadsB);
        float ab=0,ba=0;
        Vector totalP{},totalL{};
        for (size_t k=0;k<links.size();++k)
        {
            ab+=Dot(loadsA[k].force,motionB[k].originLinear)+Dot(loadsA[k].torque,motionB[k].angular);
            ba+=Dot(loadsB[k].force,motionA[k].originLinear)+Dot(loadsB[k].torque,motionA[k].angular);
            const auto &link=links[k];
            const Vector comV=Add(motionA[k].originLinear,Cross(motionA[k].angular,link.position));
            const Vector momentum=Scale(comV,link.mass);
            totalP=Add(totalP,momentum);
            Vector bodyW=ArticDetail::VM(motionA[k].angular,link.rotationRows);
            for (int i=0;i<3;++i) bodyW[i]*=link.principalInertia[i];
            totalL=Add(totalL,Add(ArticDetail::MV(link.rotationRows,bodyW),Cross(link.position,momentum)));
            if (k)
            {
                const Vector pivot=Add(ArticDetail::MV(link.rotationRows,joints[k].childAnchor),link.position);
                const auto &cm=motionA[k], &pm=motionA[joints[k].parent];
                const Vector cv=Add(cm.originLinear,Cross(cm.angular,pivot));
                const Vector pv=Add(pm.originLinear,Cross(pm.angular,pivot));
                for (int i=0;i<3;++i) Check(Near(cv[i],pv[i]));
            }
        }
        Check(Near(ab,ba));
        for (int i=0;i<3;++i) { Check(Near(totalP[i],0)); Check(Near(totalL[i],0)); }
        Invalid([&] { branch.Bias({}); });
        Invalid([&] { branch.Velocities(1,std::vector<ArticulationVelocity>(5),loadsA,loadsA,.01f,false); });
        Invalid([&] { MuscleArticulation bad(links,joints,{0,1,1,2,4},ap); });
        Invalid([&] { MuscleArticulation bad(links,joints,{1,0,2,3,4},ap); });
        auto invalidJoints=joints; invalidJoints[1].blend=-.1f;
        Invalid([&] { MuscleArticulation bad(links,invalidJoints,order,ap); });
        invalidJoints=joints; invalidJoints[1].budgetBlend=1.1f;
        Invalid([&] { MuscleArticulation bad(links,invalidJoints,order,ap); });
        auto invalidLinks=links; invalidLinks[0].mass=0;
        Invalid([&] { MuscleArticulation bad(invalidLinks,joints,order,ap); });
        for (float blend:{0.f,1.f})
        {
            std::vector<ArticulationLink> manyLinks(21,single);
            std::vector<ArticulationJoint> manyJoints(21,root);
            std::vector<size_t> manyOrder;
            std::vector<ArticulationWrench> manyLoads(21);
            for (size_t k=0;k<21;++k)
            {
                manyOrder.push_back(k);
                manyLinks[k].position={float(k%3)*.13f,float(k)*.07f,float(k%5)*-.08f};
                manyLinks[k].mass=1.f+float(k%4)*.2f;
                manyLinks[k].principalInertia={.7f+float(k)*.03f,1.1f,1.3f};
                const float c=std::cos(float(k)*.03f),s=std::sin(float(k)*.03f);
                manyLinks[k].rotationRows={{{c,-s,0},{s,c,0},{0,0,1}}};
                if (k) manyJoints[k]={k%2?Kind::Ball:Kind::Hinge,(k-1)/2,{.02f,-.05f,.03f},k%4?Vector{0,0,1}:Vector{0,1,0},blend,blend,0};
                manyLoads[k]={{.01f*float(k),-.2f,.1f},{.1f,-.02f*float(k),.3f}};
            }
            MuscleArticulation many(manyLinks,manyJoints,manyOrder,ap);
            const auto actual=many.Solve(manyLoads);
            const auto oracle=DenseEndpoint(manyLinks,manyJoints,manyLoads);
            for (size_t k=0;k<21;++k)
            {
                const Vector com=Add(actual[k].originLinear,Cross(actual[k].angular,manyLinks[k].position));
                for (int c=0;c<3;++c)
                {
                    Check(Near(com[c],float(oracle[6*k+c])));
                    Check(Near(actual[k].angular[c],float(oracle[6*k+3+c])));
                }
            }
        }
        const ArticulationDriveParameters dp{0,.01f,1.e-8f,1.e-8f,1.e-5f,1.e-8f,false,2};
        const ArticulationDrive active{true,identity,identity,{.1f,0,0},100,20,100,100,1000,false};
        for (Kind kind:{Kind::Ball,Kind::Hinge})
        {
            const ArticulationJoint j{kind,0,{}, {0,0,1},0,0,0};
            MuscleArticulation tree({single,single},{root,j},{0,1},ap);
            std::vector<ArticulationDrive> drives(2); drives[1]=active;
            std::vector<Vector> spin(2);
            const auto result=tree.EvaluateDrives(drives,spin,.01f,dp);
            // Reference target[0] at identity maps to +world-Y, not world-X.
            const int axis=kind==Kind::Ball?1:2;
            Check(Near(result.jointTorque[1][axis],kind==Kind::Ball?15:20));
            Check(Near(result.delta[1].angular[axis],.05f));
            Check(Near(result.delta[0].angular[axis],-.05f));
            drives[1].target[0]=-.1f;
            const auto reverse=tree.EvaluateDrives(drives,spin,.01f,dp);
            Check(Near(reverse.jointTorque[1][axis],-result.jointTorque[1][axis]));
            drives[1].strength=0; drives[1].damping=20;
            spin[1][axis]=.2f;
            const auto damping=tree.EvaluateDrives(drives,spin,.01f,dp);
            Check(damping.jointTorque[1][axis]<0);
            drives[1].cap=1;
            const auto capped=tree.EvaluateDrives(drives,spin,.01f,dp);
            Check(Near(capped.jointTorque[1][axis],-1));
            drives[1].cap=0;
            const auto zero=tree.EvaluateDrives(drives,spin,.01f,dp);
            for (const auto &v:zero.delta) for (int c=0;c<3;++c)
                Check(v.linear[c]==0 && v.angular[c]==0);
            auto lazy=dp; lazy.useRdr2Lazy=true;
            Invalid([&] { tree.EvaluateDrives(drives,spin,.01f,lazy); });
            drives[0]=active;
            Invalid([&] { tree.EvaluateDrives(drives,spin,.01f,dp); });
        }
        {
            // Tree coupling and budget denominator are independent inputs.
            const ArticulationJoint tightJoint{Kind::Hinge,0,{}, {0,0,1},.5f,0.f,0};
            const ArticulationJoint wideJoint{Kind::Hinge,0,{}, {0,0,1},.5f,.9f,0};
            MuscleArticulation tightTree({single,single},{root,tightJoint},{0,1},ap);
            MuscleArticulation wideTree({single,single},{root,wideJoint},{0,1},ap);
            std::vector<ArticulationDrive> drives(2);
            drives[1]=ArticulationDrive{true,identity,identity,{.1f,0,0},1000,20,100,100,1000,false};
            std::vector<Vector> spin(2);
            const auto tight=tightTree.EvaluateDrives(drives,spin,.01f,dp);
            const auto wide=wideTree.EvaluateDrives(drives,spin,.01f,dp);
            Check(Near(tight.jointTorque[1][2],100));
            Check(wide.jointTorque[1][2]>100);
        }
        std::cout << "PASS " << checks << " standalone muscle numerical checks\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "FAIL after " << checks << " checks: " << error.what() << '\n';
        return 1;
    }
}
