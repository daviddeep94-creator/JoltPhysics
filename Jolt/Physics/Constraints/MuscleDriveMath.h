// Independently implemented muscle-drive numerical helpers.
// No body access, solver side effects, hidden parameter defaults or motor calibration.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace VxlMuscle
{
using Vector = std::array<float, 3>;
// Columns of angular acceleration per unit world-space torque, NOT inertia.
using Response = std::array<Vector, 3>;

inline void RequireFinite(float value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument("Muscle value must be finite");
}

inline void RequireNonNegative(float value)
{
    RequireFinite(value);
    if (value < 0.0f)
        throw std::invalid_argument("Muscle value must be non-negative");
}

inline float CheckedFloat(double value)
{
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw std::overflow_error("Muscle result is not representable");
    const float result = static_cast<float>(value);
    if (value != 0.0 && result == 0.0f)
        throw std::underflow_error("Muscle result underflow");
    return result;
}

// Authored one-sided spring, independent of bounded muscle gains and budgets.
// Direction is already sign-normalized by the effector publisher.
struct SoftLimit
{
    float stiffness=0, damping=0, angle=0, dir=0;
    bool velocityScaled=false, enabled=false;
    void Validate() const
    {
        for (float v : {stiffness,damping,angle,dir}) RequireFinite(v);
        if (dir!=-1.f && dir!=0.f && dir!=1.f)
            throw std::invalid_argument("Soft limit direction must be -1, 0 or 1");
    }
    float Acceleration(float at,float speed) const
    {
        const float error=at-angle;
        if (!enabled || error*dir<=0.f) return 0.f;
        const float scale=velocityScaled ? 1.f+std::max(speed*dir,0.f):1.f;
        return -(stiffness*error+2.f*damping*std::sqrt(std::max(stiffness,0.f))*speed)*scale;
    }
};

// Reference soft limits promote FLOAT articulation columns to double before
// inverse/multiply. No ranked solve, pivot tolerance or bounded torque clamp.
inline Vector SolveSoftLimitResponse(const Response &columns,const Vector &acceleration)
{
    using DVector=std::array<double,3>;
    const auto cross=[](const DVector &a,const DVector &b) -> DVector {
        return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
    };
    const auto dot=[](const DVector &a,const DVector &b) {
        return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
    };
    DVector c[3];
    for (int k=0;k<3;++k)
        for (int r=0;r<3;++r) c[k][r]=columns[k][r];
    const DVector a=cross(c[1],c[2]),b=cross(c[2],c[0]),d=cross(c[0],c[1]);
    const double determinant=dot(c[0],a);
    if (determinant==0.0 || !std::isfinite(determinant))
        throw std::runtime_error("Singular soft limit response");
    const double inv=1.0/determinant;
    const DVector rows[3]={a,b,d};
    Vector result;
    for (int k=0;k<3;++k)
    {
        const double value=((rows[k][0]*inv)*acceleration[0]+(rows[k][1]*inv)*acceleration[1])
            +(rows[k][2]*inv)*acceleration[2];
        result[k]=static_cast<float>(value);
        RequireFinite(result[k]);
    }
    return result;
}

// Coefficients correspond to reference slots 65 and 35; callers supply them.
inline float CouplingBlend(float strength, float damping, float muscleStiffness,
    float dt, float dampingWeight, float minimumRate)
{
    for (float v : {strength, damping, muscleStiffness, dampingWeight, minimumRate})
        RequireNonNegative(v);
    RequireFinite(dt);
    if (dt <= 0.0f)
        throw std::invalid_argument("Muscle timestep must be positive");
    const float x = std::fma(damping,dampingWeight,strength) * muscleStiffness * dt * .5f;
    RequireFinite(x);
    return std::clamp(std::max(minimumRate * dt, x / (x + 1.f)), 0.f, 1.f);
}

// Ordinary (non-Rdr2-Lazy) branch: suppress an acceleration that crosses target.
// The threshold is supplied explicitly (reference slot 50).
inline float HeldAcceleration(float strength, float damping, float at, float target,
    float speed, float dt, float crossingThreshold)
{
    RequireNonNegative(strength);
    RequireNonNegative(damping);
    RequireNonNegative(crossingThreshold);
    for (float v : {at, target, speed, dt}) RequireFinite(v);
    if (dt <= 0.0f)
        throw std::invalid_argument("Muscle timestep must be positive");
    const float acc = (target - at) * strength + (0.f - speed) * damping;
    RequireFinite(acc);
    const float next = std::fma(std::fma(acc, dt, speed), dt, at);
    if (std::abs(acc) > crossingThreshold && !((next - target) * (at - target) >= 0.f))
        return 0.0f;
    return acc;
}

// Base budget already includes upstream k*most. No second multiplication here.
// Denominator floor corresponds to reference slot 135. A zero cap disables output.
inline float TorqueBudget(float base, float blend, float denominatorFloor,
    float cap = std::numeric_limits<float>::max())
{
    RequireNonNegative(base);
    RequireNonNegative(cap);
    RequireFinite(blend);
    RequireFinite(denominatorFloor);
    if (blend < 0.0f || blend > 1.0f || denominatorFloor <= 0.0f)
        throw std::invalid_argument("Invalid muscle budget configuration");
    const float result=std::min(cap,base/std::max(1.f-blend,denominatorFloor));
    RequireFinite(result);
    return result;
}

inline float HingeTorque(float acceleration, float axisResponse, float budget, float responseFloor)
{
    RequireFinite(acceleration);
    RequireNonNegative(axisResponse);
    RequireNonNegative(budget);
    RequireNonNegative(responseFloor);
    if (axisResponse <= responseFloor)
        return 0.0f;
    return CheckedFloat(std::clamp(double(acceleration) / axisResponse, -double(budget), double(budget)));
}

// Generic 3x3 inverse response ONLY. Caller supplies Artic response and the
// reference swing-coordinate acceleration. This is not a quaternion PD motor.
// Explicit failure: never substitute a diagonal matrix or an arbitrary torque.
inline bool SolveResponse(const Response &columns, const Vector &acceleration,
    float relativePivotFloor, Vector &outTorque)
{
    RequireNonNegative(relativePivotFloor);
    double a[3][4];
    double scale = 0.0;
    for (int r = 0; r < 3; ++r)
    {
        RequireFinite(acceleration[r]);
        for (int c = 0; c < 3; ++c)
        {
            RequireFinite(columns[c][r]);
            a[r][c] = columns[c][r];
            scale = std::max(scale, std::abs(a[r][c]));
        }
        a[r][3] = acceleration[r];
    }
    if (scale == 0.0) return false;
    for (int c = 0; c < 3; ++c)
    {
        int pivot = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::abs(a[r][c]) > std::abs(a[pivot][c])) pivot = r;
        if (std::abs(a[pivot][c]) <= scale * relativePivotFloor) return false;
        if (pivot != c)
            for (int k = c; k < 4; ++k) std::swap(a[pivot][k], a[c][k]);
        const double divisor = a[c][c];
        for (int k = c; k < 4; ++k) a[c][k] /= divisor;
        for (int r = 0; r < 3; ++r)
        {
            if (r == c) continue;
            const double factor = a[r][c];
            for (int k = c; k < 4; ++k) a[r][k] -= factor * a[c][k];
        }
    }
    const Vector result = {CheckedFloat(a[0][3]), CheckedFloat(a[1][3]), CheckedFloat(a[2][3])};
    outTorque = result;
    return true;
}
// Fixed reference estimate.rs::vrefp, including signed zero/subnormal handling.
inline float ReferenceReciprocalEstimate(float x)
{
    static constexpr uint32_t table[32][2] = {
        {0x7FF800,0x3E1},{0x783800,0x3A7},{0x70EA00,0x371},{0x6A0800,0x340},
        {0x638800,0x313},{0x5D6200,0x2EA},{0x579000,0x2C4},{0x520800,0x2A0},
        {0x4CC800,0x27F},{0x47CA00,0x261},{0x430800,0x245},{0x3E8000,0x22A},
        {0x3A2C00,0x212},{0x360800,0x1FB},{0x321400,0x1E5},{0x2E4A00,0x1D1},
        {0x2AA800,0x1BE},{0x272C00,0x1AC},{0x23D600,0x19B},{0x209E00,0x18B},
        {0x1D8800,0x17C},{0x1A9000,0x16E},{0x17AE00,0x15B},{0x14F800,0x15B},
        {0x124400,0x143},{0x0FBE00,0x143},{0x0D3800,0x12D},{0x0ADE00,0x12D},
        {0x088400,0x11A},{0x065000,0x11A},{0x041C00,0x108},{0x020C00,0x106}
    };
    uint32_t bits;
    std::memcpy(&bits,&x,sizeof(bits));
    const uint32_t sign=bits&0x80000000u, exponent=(bits>>23)&0xffu;
    const uint32_t mantissa=bits&0x7fffffu;
    uint32_t result;
    if (exponent==0xffu) result=mantissa ? bits|0x400000u:sign;
    else if (exponent==0) result=sign|0x7f800000u;
    else if (exponent>=253) result=sign;
    else
    {
        const auto &entry=table[mantissa>>18];
        result=sign|((253-exponent)<<23)|(entry[0]-entry[1]*((mantissa>>9)&0x1ffu));
    }
    float value;
    std::memcpy(&value,&result,sizeof(value));
    return value;
}
// Reference branch structure for a column-organized response. Thresholds are
// explicit inputs (slots 251 / 575); no guessed runtime constants are embedded.
enum class ResponseRank { Zero, One, Two, Three };

inline ResponseRank SolveRankedResponse(const Response &a, const Vector &b,
    float absoluteFloor, float relativeTolerance, Vector &outTorque)
{
    RequireNonNegative(absoluteFloor);
    RequireNonNegative(relativeTolerance);
    float big = 0.0f;
    int row = 0, col = 0;
    for (int r = 0; r < 3; ++r)
    {
        RequireFinite(b[r]);
        for (int c = 0; c < 3; ++c)
        {
            RequireFinite(a[r][c]);
            if (std::abs(a[r][c]) > big)
            {
                big = std::abs(a[r][c]); row = r; col = c;
            }
        }
    }
    if (big == 0.0f || big < absoluteFloor)
    {
        outTorque = {}; return ResponseRank::Zero;
    }
    const auto cross = [](const Vector &u, const Vector &v) -> Vector {
        return {std::fma(u[1], v[2], -u[2] * v[1]),
            std::fma(-u[0], v[2], v[0] * u[2]),
            std::fma(u[0], v[1], -v[0] * u[1])};
    };
    const auto dot = [](const Vector &u, const Vector &v) {
        return std::fma(u[0], v[0], std::fma(u[1], v[1], u[2] * v[2]));
    };
    const Vector c2 = {
        std::fma(-a[0][1],a[2][2],a[0][2]*a[2][1]),
        std::fma(a[0][0],a[2][2],-a[0][2]*a[2][0]),
        std::fma(-a[0][0],a[2][1],a[0][1]*a[2][0])};
    const Response cof = {cross(a[1], a[2]), c2, cross(a[0], a[1])};
    Vector rowmax = {};
    float top = 0.0f;
    for (int r = 0; r < 3; ++r)
    {
        for (float v : cof[r]) rowmax[r] = std::max(rowmax[r], std::abs(v));
        top = std::max(top, rowmax[r]);
    }
    const float det = std::fma(cof[0][1], a[0][1],
        std::fma(a[0][0], cof[0][0], cof[0][2] * a[0][2]));
    const float tol = big * relativeTolerance;
    const float tol2 = tol * tol;
    const float threshold = std::max(tol2 * tol, top * tol);
    Vector result = {};
    ResponseRank rank;
    if (std::abs(det) > threshold && rowmax[(row + 1) % 3] > tol2
        && rowmax[(row + 2) % 3] > tol2)
    {
        float reciprocal = ReferenceReciprocalEstimate(det);
        reciprocal = std::fma(reciprocal, std::fma(-reciprocal, det, 1.0f), reciprocal);
        for (int i = 0; i < 3; ++i)
        {
            const Vector &c=cof[i];
            const float projected=static_cast<float>(
                (double(c[0])*double(b[0])+double(c[2])*double(b[2]))
                +double(c[1])*double(b[1]));
            result[i] = projected * reciprocal;
        }
        rank = ResponseRank::Three;
    }
    else if (top > tol2)
    {
        int at = 0;
        while (rowmax[at] != top) ++at;
        const Vector &normal = cof[at];
        int dominant = 0;
        while (std::abs(normal[dominant]) != top) ++dominant;
        const float normalScale = dot(normal, b) / dot(normal, normal);
        Vector projected;
        for (int i = 0; i < 3; ++i)
            projected[i] = -std::fma(normal[i], normalScale, -b[i]);
        const int p = (at + 1) % 3, q = (at + 2) % 3;
        const int j = (dominant + 1) % 3, k = (dominant + 2) % 3;
        const float inverseMinor = 1.0f / std::fma(a[q][k], a[p][j], -a[q][j] * a[p][k]);
        result[p] = std::fma(a[q][k], projected[j], -a[q][j] * projected[k]) * inverseMinor;
        result[q] = -std::fma(a[p][k], projected[j], -a[p][j] * projected[k]) * inverseMinor;
        const Vector cj = {a[0][j], a[1][j], a[2][j]};
        const Vector ck = {a[0][k], a[1][k], a[2][k]};
        const Vector nullAxis = {
            -std::fma(ck[1],cj[2],-ck[2]*cj[1]),
            -std::fma(ck[2],cj[0],-ck[0]*cj[2]),
            -std::fma(ck[0],cj[1],-ck[1]*cj[0])};
        const float nullScale = dot(result, nullAxis) / dot(nullAxis, nullAxis);
        for (int i = 0; i < 3; ++i)
            result[i] = -std::fma(nullAxis[i], nullScale, -result[i]);
        rank = ResponseRank::Two;
    }
    else
    {
        const Vector &ro = a[row];
        const float numerator = std::fma(ro[1], b[1], std::fma(b[0], ro[0], ro[2] * b[2]));
        const float denominator = std::fma(ro[1], ro[1], std::fma(ro[2], ro[2], ro[0] * ro[0]));
        const float lambda = numerator / denominator;
        const Vector cc = {a[0][col], a[1][col], a[2][col]};
        const float mu = (ro[col] * lambda) /
            std::fma(cc[0], cc[0], std::fma(cc[2], cc[2], cc[1] * cc[1]));
        for (int i = 0; i < 3; ++i) result[i] = cc[i] * mu;
        rank = ResponseRank::One;
    }
    // Do not publish partially computed or non-finite output.
    for (float v : result) RequireFinite(v);
    outTorque = result;
    return rank;
}
// World-space orthonormal joint frames, stored as X/Y/Z columns.
using Frame = std::array<Vector, 3>;
inline float Dot(const Vector &a, const Vector &b)
{
    return std::fma(a[0], b[0], std::fma(a[1], b[1], a[2] * b[2]));
}
inline Vector Cross(const Vector &a, const Vector &b)
{
    return {std::fma(a[1], b[2], -a[2] * b[1]),
        std::fma(a[2], b[0], -a[0] * b[2]),
        std::fma(a[0], b[1], -a[1] * b[0])};
}
inline Vector Scale(const Vector &a, float s) { return {a[0]*s, a[1]*s, a[2]*s}; }
inline Vector Add(const Vector &a, const Vector &b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
inline Vector MulAdd(const Vector &a, float s, const Vector &b)
{
    return {std::fma(a[0], s, b[0]), std::fma(a[1], s, b[1]), std::fma(a[2], s, b[2])};
}
inline void ValidateFrame(const Frame &f)
{
    for (const auto &v : f) for (float x : v) RequireFinite(x);
    // Validation tolerance is a contract check, not a simulation coefficient.
    for (int i = 0; i < 3; ++i)
        if (std::abs(Dot(f[i], f[i]) - 1.0f) > .001f ||
            std::abs(Dot(f[i], f[(i+1)%3])) > .001f)
            throw std::invalid_argument("Muscle joint frame must be orthonormal");
    if (Dot(Cross(f[0], f[1]), f[2]) < .999f)
        throw std::invalid_argument("Muscle joint frame must be right handed");
}
inline float HingeAngle(const Frame &parent, const Frame &child)
{
    ValidateFrame(parent); ValidateFrame(child);
    const float x = Dot(parent[0], child[0]);
    const float y = Dot(Cross(child[2], parent[0]), child[0]);
    return x == 0 && y == 0 ? 0.0f : std::atan2(y, x);
}
struct SwingCoordinates
{
    Vector s, bis, across;
    float theta, k, twist, cs, sn;
    Vector Angles() const { return {theta * cs, theta * sn, twist}; }
    Vector Speeds(const Vector &relativeWorldSpin) const
    {
        const float q = Dot(relativeWorldSpin, across) / k;
        const float ls = Dot(relativeWorldSpin, s);
        return {std::fma(ls, cs, q * sn), std::fma(ls, sn, -q * cs), Dot(relativeWorldSpin, bis) * k};
    }
    Vector WorldAcceleration(const Vector &a) const
    {
        const float sw = std::fma(a[0], cs, a[1] * sn);
        const float qw = std::fma(a[0], sn, -a[1] * cs) * k;
        return MulAdd(bis, a[2] / k, MulAdd(across, qw, Scale(s, sw)));
    }
    Vector LimitTorque(const Vector &torque, float swingBudget, float twistBudget) const
    {
        RequireNonNegative(swingBudget); RequireNonNegative(twistBudget);
        const auto project=[&](const Vector &axis) {
            return std::fma(torque[0],axis[0],std::fma(torque[2],axis[2],torque[1]*axis[1]));
        };
        const float ts = project(s), ta = project(across);
        const float t0 = std::clamp(std::fma(ts, cs, ta * sn), -swingBudget, swingBudget);
        const float t1 = std::clamp(std::fma(ts, sn, -ta * cs), -swingBudget, swingBudget);
        const float t2 = std::clamp(project(bis), -twistBudget, twistBudget);
        return MulAdd(bis, t2, MulAdd(across, std::fma(t0, sn, -t1 * cs), Scale(s, std::fma(t0, cs, t1 * sn))));
    }
};
// Same geometric branches as swing3. Standard-library atan2/sin/cos and sqrt
// are used here; reference estimate/mathrt rounding is NOT reproduced.
inline SwingCoordinates DecomposeSwing(const Frame &parent, const Frame &child, float singularFloor)
{
    ValidateFrame(parent); ValidateFrame(child);
    RequireFinite(singularFloor);
    if (singularFloor <= 0) throw std::invalid_argument("Swing singular floor must be positive");
    const Vector &pz = parent[2], &t = child[2];
    Vector axis = Cross(pz, t);
    const float n2 = Dot(axis, axis);
    SwingCoordinates out{};
    if (n2 < singularFloor)
    {
        axis = !(pz[0] > .5f || pz[0] < -.5f || pz[1] > .5f || pz[1] < -.5f)
            ? Vector{0, pz[2], -pz[1]} : Vector{pz[1], -pz[0], 0};
        out.s = Scale(axis, 1.0f / std::sqrt(Dot(axis, axis)));
        out.bis = pz; out.across = Cross(out.s, pz); out.k = 1;
        out.twist = std::atan2(Dot(child[0], parent[1]), Dot(child[0], parent[0]));
    }
    else
    {
        const float length = std::sqrt(n2);
        out.s = Scale(axis, 1.0f / length);
        out.theta = std::atan2(length, Dot(pz, t));
        const Vector sum = Add(pz, t);
        const float h = std::sqrt(Dot(sum, sum));
        if (std::abs(h) < singularFloor)
        {
            out.bis = pz; out.across = Cross(out.s, pz); out.k = 1;
        }
        else
        {
            out.k = 2.0f / h;
            out.bis = Scale(sum, out.k * .5f);
            out.across = Cross(out.s, out.bis);
            Vector u = child[0];
            const float ub = Dot(out.bis, u), uq = Dot(out.across, u);
            const float cs = float(std::cos(double(out.theta))), sn = float(std::sin(double(out.theta)));
            u = MulAdd(out.bis, std::fma(sn, uq, cs * ub) - ub, u);
            u = MulAdd(out.across, std::fma(cs, uq, -sn * ub) - uq, u);
            const float x = Dot(u, parent[0]), y = Dot(u, parent[1]);
            out.twist = x == 0 && y == 0 ? 0.0f : std::atan2(y, x);
        }
    }
    out.cs = Dot(out.s, parent[1]);
    out.sn = -Dot(out.s, parent[0]);
    return out;
}
} // namespace VxlMuscle
