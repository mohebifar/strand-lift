// Local Cosserat reference. One warp per strand. Adjacent position and rotation
// blocks have opposite colors. All coordinates in metres in the moving head frame.
using Q4 = float4;
__device__ Q4 qadd4(Q4 a, Q4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
__device__ Q4 qscale4(Q4 a, float k) { return {a.x * k, a.y * k, a.z * k, a.w * k}; }
__device__ F xyz4(Q4 a) { return {a.x, a.y, a.z}; }
__device__ Q4 quat4(F x, float w) { return {x.x, x.y, x.z, w}; }
__device__ float qdot4(Q4 a, Q4 b) { return dot(xyz4(a), xyz4(b)) + a.w * b.w; }
__device__ Q4 prod4(Q4 a, Q4 b) {
    F p = xyz4(a), q = xyz4(b);
    return quat4(q * a.w + p * b.w + cross(p, q), a.w * b.w - dot(p, q));
}
__device__ F rotate4(Q4 a, F x) {
    F v = xyz4(a);
    return x + cross(v, x * a.w + cross(v, x)) * 2.f;
}
__device__ Q4 closest4(Q4 q, Q4 n, float weight) {
    return qscale4(n, qdot4(q, n) < 0 ? -weight : weight);
}
// Rotation maps the rest director to the current one. In this gauge adjacent
// rotation differences penalize changes from the rest relative orientations.
// Maximize alpha dot(u,R(q)d) + dot(b,q) on the unit quaternion sphere.
// Split b between the two eigenplanes of q -> -u*q*d, then solve for sin(theta).
__device__ Q4 rotmin4(F d, F u, Q4 b, Q4 old, float ks) {
    float lu = sqrtf(dot(u, u)), ld = sqrtf(dot(d, d));
    if (lu < 1e-10f || ld < 1e-10f)
        return old;
    Q4 neg = prod4(prod4(quat4(u * (1.f / lu), 0), b), quat4(d * (1.f / ld), 0));
    Q4 bp = qscale4(qadd4(b, qscale4(neg, -1)), .5f), bm = qscale4(qadd4(b, neg), .5f);
    float pp = sqrtf(qdot4(bp, bp)), mm = sqrtf(qdot4(bm, bm));
    if (pp < 1e-14f)
        return old;
    float a = 4.f * ks * ld * lu;
    float s = fminf(.999999f, mm * rsqrtf(pp * pp + mm * mm));
#pragma unroll
    for (int it = 0; it < 6; it++) {
        float inv = rsqrtf(fmaxf(1e-7f, 1 - s * s));
        s = clamp1(s - ((pp * inv + a) * s - mm) / (pp * inv * inv * inv + a));
    }
    Q4 q =
        qadd4(qscale4(bp, sqrtf(fmaxf(0.f, 1 - s * s)) / pp), qscale4(bm, s / fmaxf(mm, 1e-20f)));
    return qscale4(q, rsqrtf(qdot4(q, q) + 1e-30f));
}
extern "C" __global__ void rod04(int n, const F *rest, F *positions, F *velocity, Q4 *qmem,
                                 const unsigned *grid, const float *matrix, const float4 *pressure,
                                 const float4 *drag, int iterations, float kb) {
    constexpr float ks = 100.f, density = .01f, margin = .005f, kc = 1000.f;
    constexpr bool integrated = true;
    int id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, k = threadIdx.x & 31;
    if (id >= n)
        return;
    int w = threadIdx.x >> 5;
    __shared__ F dx0[4][32], err0[4][32];
    __shared__ Q4 q0[4][32];
    F *dx = dx0[w], *err = err0[w];
    Q4 *q = q0[w];
    int j = 25 * id + min(k, 24);
    F x = positions[j], d = {}, edge = {}, y = {}, normal = {};
    float gap = .0125f, wl = 0, wr = 0, massh = 0;
    float l0 = k > 0 && k <= 24 ? len07(rest[j] - rest[j - 1]) : 0;
    float l1 = k < 24 ? len07(rest[j + 1] - rest[j]) : 0;
    float left = integrated ? ks / fmaxf(l0, 1e-9f) : ks,
          right = integrated ? ks / fmaxf(l1, 1e-9f) : ks;
    if (k < 24) {
        d = rest[j + 1] - rest[j];
        edge = positions[j + 1] - x;
        q[k] = qmem[24 * id + k];
        if (k > 0)
            wl = 8 * kb / (l0 + l1);
        if (k < 23)
            wr = 8 * kb / (l1 + len07(rest[j + 2] - rest[j + 1]));
    }
    dx[k] = {};
    if (k >= 2 && k < 25) {
        F v = velocity[j];
        F a = {inertia(matrix, x, v), inertia(matrix + 7, x, v), inertia(matrix + 14, x, v)};
        a = a + volume07(x, v * 600.f, pressure, drag);
        y = v * .9958420018f + a * (1.f / 360000.f);
        dx[k] = y;
        massh = .5f * (l0 + l1) * density * 360000.f;
        Hit h = sample13(x, grid, grid, 0.f);
        gap = h.gap;
        normal = unit(h.normal);
    }
    __syncwarp();
#pragma unroll 1
    for (int it = 0; it < iterations; it++) {
        if (k < 24)
            err[k] = edge - rotate4(q[k], d);
        __syncwarp();
#pragma unroll
        for (int color = 0; color < 2; color++) {
            if (k >= 2 && k < 25 && (k & 1) == color) {
                F rhs = y * massh + (dx[k - 1] - err[k - 1]) * left;
                if (k < 24)
                    rhs = rhs + (dx[k + 1] + err[k]) * right;
                float diag = massh + left + (k < 24 ? right : 0);
                F delta = rhs * (1.f / diag);
                // Exact minimizer for a cubic barrier on the frozen tangent plane.
                float depth = margin - gap - dot(normal, delta);
                if (depth > 0 && kc > 0) {
                    float residual = 2 * depth / (1 + sqrtf(1 + 12 * kc * depth / diag));
                    delta = delta + normal * (depth - residual);
                }
                dx[k] = dx[k] + (delta - dx[k]) * 1.3f;
            }
            __syncwarp();
        }
#pragma unroll
        for (int color = 0; color < 2; color++) {
            if (k >= 1 && k < 24 && (k & 1) == color) {
                Q4 z = q[k], b = closest4(z, q[k - 1], wl);
                if (k < 23)
                    b = qadd4(b, closest4(z, q[k + 1], wr));
                Q4 opt = rotmin4(d, edge + dx[k + 1] - dx[k], b, z, right);
                Q4 qnew = qadd4(qscale4(z, -.3f), closest4(z, opt, 1.3f));
                q[k] = qscale4(qnew, rsqrtf(qdot4(qnew, qnew)));
            }
            __syncwarp();
        }
    }
    if (k < 24)
        qmem[24 * id + k] = q[k];
    if (k >= 2 && k < 25) {
        positions[j] = x + dx[k];
        velocity[j] = dx[k];
    }
}

extern "C" __global__ void scatter(int count, const F *x, const F *velocity, int4 *raw) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count || j % 25 < 2)
        return;
    float3 u = cell(toV(x[j]));
    int a = __float2int_rn(u.x), b = __float2int_rn(u.y), c = __float2int_rn(u.z);
    if (!inside(a, b, c))
        return;
    int4 &v = raw[a + NX * b + XY * c];
    F y = velocity[j] * 600000.f;
    atomicAdd(&v.x, __float2int_rn(y.x));
    atomicAdd(&v.y, __float2int_rn(y.y));
    atomicAdd(&v.z, __float2int_rn(y.z));
    atomicAdd(&v.w, 1);
}
extern "C" __global__ void planes(int count, const F *x, const unsigned *grid, float4 *out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count)
        return;
    Hit h = sample13(x[j], grid, grid, 0.f);
    out[j] = make_float4(h.normal.x, h.normal.y, h.normal.z, h.gap * 1000.f);
}
