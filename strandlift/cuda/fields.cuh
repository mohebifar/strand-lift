// Dense volume coupling and moving triangle distance grid.
struct V {
    double x, y, z;
    __device__ V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    __device__ V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    __device__ V operator*(double b) const { return {x * b, y * b, z * b}; }
    __device__ double sq() const { return x * x + y * y + z * z; }
};

#ifndef GRID_Y
#define GRID_Y 56
#endif
constexpr int NX = 80, NY = GRID_Y, NZ = 64, XY = NX * NY, CELLS = XY * NZ;
#ifndef GRID_ORIGIN_Z
#define GRID_ORIGIN_Z 32
#endif
__device__ float3 cell(V q) {
    return make_float3(float(q.x) * 48 + 40, float(q.y) * 48 + NY / 2,
                       float(q.z) * 48 + GRID_ORIGIN_Z);
}
__device__ bool inside(int x, int y, int z) {
    return x >= 2 && x < NX - 2 && y >= 2 && y < NY - 2 && z >= 2 && z < NZ - 2;
}

__device__ float4 blur(float4 a, float4 b, float4 c) {
    return make_float4(.25f * (a.x + c.x) + .5f * b.x, .25f * (a.y + c.y) + .5f * b.y,
                       .25f * (a.z + c.z) + .5f * b.z, .25f * (a.w + c.w) + .5f * b.w);
}
__device__ float4 unpack(int4 a) { return make_float4(a.x * .001f, a.y * .001f, a.z * .001f, a.w); }
extern "C" __global__ void smoothX(const int4 *in, float4 *out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= CELLS)
        return;
    out[t] = (t % NX > 0 && t % NX < NX - 1)
                 ? blur(unpack(in[t - 1]), unpack(in[t]), unpack(in[t + 1]))
                 : float4{};
}
extern "C" __global__ void smooth(const float4 *in, float4 *out, int stride) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= CELLS)
        return;
    int j = (t / stride) % (stride == NX ? NY : NZ);
    out[t] = (j > 0 && j < (stride == NX ? NY : NZ) - 1)
                 ? blur(in[t - stride], in[t], in[t + stride])
                 : float4{};
}
__device__ float excess(float w, float target) { return fmaxf(0.f, w - target); }
extern "C" __global__ void forces(const float4 *in, float4 *pressure, float4 *drag, float target,
                                  float strength, float rate) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= CELLS)
        return;
    float4 a = in[t];
    float4 f = {}, g = {};
    if (a.w > 0 && t >= XY && t < CELLS - XY) {
        float k = 24.f * strength / fmaxf(target, a.w);
        f.x = k * (excess(in[t - 1].w, target) - excess(in[t + 1].w, target));
        f.y = k * (excess(in[t - NX].w, target) - excess(in[t + NX].w, target));
        f.z = k * (excess(in[t - XY].w, target) - excess(in[t + XY].w, target));
        float r = rate / fmaxf(a.w, .25f * target);
        g = make_float4(a.x * r, a.y * r, a.z * r, a.w * r);
    }
    pressure[t] = f;
    drag[t] = g;
}

constexpr int SX = 77, SY = 64, SZ = 84, SXY = SX * SY;
using F = float3;
__device__ F operator+(F a, F b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ F operator-(F a, F b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ F operator*(F a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ F fl(V q) { return {float(q.x), float(q.y), float(q.z)}; }
__device__ float dot(F a, F b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ F cross(F a, F b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ F unit(F v) { return v * rsqrtf(dot(v, v) + 1.e-22f); }
__device__ float clamp1(float x) { return fminf(1.f, fmaxf(0.f, x)); }
__device__ F coord(F p) { return p * 160.f + F{38.40000f, 32.00000f, 48.00000f}; }
__device__ float seg(F r, F ab) {
    F d = r - ab * clamp1(dot(r, ab) / (dot(ab, ab) + 1.e-20f));
    return dot(d, d);
}
extern "C" __global__ void skinDistance(int n, const int3 *tri, const F *pos, unsigned *grid) {
    int w = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    if (w >= n)
        return;
    int3 t = tri[w];
    F a = coord(pos[t.x]), b = coord(pos[t.y]), c = coord(pos[t.z]);
    F ab = b - a, bc = c - b, ca = a - c, norm = unit(cross(ab, c - a));
    if (dot(norm, norm) < .9f)
        return;
#define RANGE(axis, D)                                                                             \
    int axis##0 = max(0, __float2int_ru(fminf(a.axis, fminf(b.axis, c.axis)) - 2.0000f)),          \
        axis##n = min(D - 1, __float2int_rd(fmaxf(a.axis, fmaxf(b.axis, c.axis)) + 2.0000f)) -     \
                  axis##0 + 1;
    RANGE(x, SX)
    RANGE(y, SY) RANGE(z, SZ)
#undef RANGE
        if (xn <= 0 || yn <= 0 || zn <= 0) return;
    for (int i = threadIdx.x & 31; i < xn * yn * zn; i += 32) {
        int x = i % xn + x0, y = (i / xn) % yn + y0, z = i / (xn * yn) + z0;
        F q = {float(x), float(y), float(z)};
        F r = q - a, s = q - b, v = q - c;
        float h = dot(norm, r);
        bool outside = dot(cross(ab, r), norm) < 0 || dot(cross(bc, s), norm) < 0 ||
                       dot(cross(ca, v), norm) < 0;
        float sq = outside ? fminf(seg(r, ab), fminf(seg(s, bc), seg(v, ca))) : h * h;
        if (sq <= 4.000000f)
            atomicMin(grid + x + SX * y + SXY * z, (__float_as_uint(sq) & ~1u) | unsigned(h < 0));
    }
}
extern "C" __global__ void compressSkin(const unsigned *grid, short *dest) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= SX * SZ)
        return;
    int start = t % SX + t / SX * SXY;
    int prev = 12500;
    for (int y = 0; y < SY; y++) {
        int j = start + y * SX;
        unsigned v = grid[j];
        if (v != 0xffffffffu)
            prev =
                (v & 1 ? -1 : 1) * __float2int_rn(6250.000000f * sqrtf(__uint_as_float(v & ~1u)));
        dest[j] = v == 0xffffffffu ? (prev < 0 ? -12500 : 12500) : prev;
    }
    bool neg = false;
    for (int y = SY - 1; y >= 0; y--) {
        int j = start + y * SX;
        if (grid[j] != 0xffffffffu)
            neg = dest[j] < 0;
        else if (!neg)
            dest[j] = 12500;
    }
}
struct Hit {
    F normal;
    float gap;
};

__device__ float inertia(const float *m, F p, F v) {
    return m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3] * v.x + m[4] * v.y + m[5] * v.z + m[6];
}

#define ALL07 0xffffffffu
__device__ F lane07(F a, int j) {
    return {__shfl_sync(ALL07, a.x, j), __shfl_sync(ALL07, a.y, j), __shfl_sync(ALL07, a.z, j)};
}

__device__ float len07(F a) { return sqrtf(dot(a, a)); }
__device__ F bounded07(F x, float cap) { return x * fminf(1.f, cap * rsqrtf(dot(x, x) + 1e-20f)); }
// Solve the linearized length multipliers with warp cyclic reduction. k is the
// endpoint of link k, including its upstream neighbor at k-1. Two pins.
__device__ F length07(F p, float ell, int k, float mass, float compliance) {
    F e = p - lane07(p, k - 1);
    F u = unit(e);
    bool free = k >= 2 && k <= 24;
    F left = lane07(u, k - 1), right = lane07(u, k + 1);
    float lm = __shfl_up_sync(ALL07, mass, 1);
    float a = k > 2 && free ? -lm * dot(left, u) : 0, b = free ? mass + lm + compliance : 1,
          c = k < 24 && free ? -mass * dot(right, u) : 0;
    float rhs = free ? ell - len07(e) : 0;
#pragma unroll
    for (int h = 1; h < 24; h *= 2) {
        float aa = __shfl_up_sync(ALL07, a, h), ab = __shfl_up_sync(ALL07, b, h);
        float ac = __shfl_up_sync(ALL07, c, h), ar = __shfl_up_sync(ALL07, rhs, h);
        float ca = __shfl_down_sync(ALL07, a, h), cb = __shfl_down_sync(ALL07, b, h);
        float cc = __shfl_down_sync(ALL07, c, h), cr = __shfl_down_sync(ALL07, rhs, h);
        float x = -a / ab, y = -c / cb;
        b += x * ac + y * ca;
        rhs += x * ar + y * cr;
        a = x * aa;
        c = y * cc;
    }
    F v = u * (rhs / b);
    F corr = (v - lane07(v, k + 1)) * mass;
    return free ? p + corr : p;
}
__device__ F normalize07(F p, float ell, int k) {
    F u = unit(p - lane07(p, k - 1)) * (k >= 2 && k <= 24 ? ell : 0);
#pragma unroll
    for (int h = 1; h < 24; h *= 2) {
        F a = lane07(u, k - h);
        if (k >= h)
            u = u + a;
    }
    F pin = lane07(p, 1);
    return k >= 2 && k <= 24 ? pin + u : p;
}
__device__ F volume07(F x, F velocity, const float4 *pressure, const float4 *drag) {
    float3 u = cell(V{x.x, x.y, x.z});
    int i = __float2int_rd(u.x), j = __float2int_rd(u.y), k = __float2int_rd(u.z);
    F acc = {};
    if (i >= 0 && j >= 0 && k >= 0 && i < NX - 1 && j < NY - 1 && k < NZ - 1) {
        float a = u.x - i, b = u.y - j, c = u.z - k;
#pragma unroll
        for (int l = 0; l < 8; l++) {
            int t = i + (l & 1) + (j + ((l >> 1) & 1)) * NX + (k + (l >> 2)) * XY;
            float w = (l & 1 ? a : 1 - a) * (l & 2 ? b : 1 - b) * (l & 4 ? c : 1 - c);
            float4 s = pressure[t], d = drag[t];
            acc = acc + (F{s.x + d.x, s.y + d.y, s.z + d.z} - velocity * d.w) * w;
        }
    }
    return bounded07(acc, 18.f);
}

__device__ V toV(F a) { return {a.x, a.y, a.z}; }

__device__ unsigned encode13(F v, short d) {
    return (unsigned(__float2int_rn(d * (1023.f / 12500))) << 21) |
           (unsigned(__float2int_rn(v.x * 63) + 64) << 14) |
           (unsigned(__float2int_rn(v.y * 63) + 64) << 7) | unsigned(__float2int_rn(v.z * 63) + 64);
}
__device__ float4 decode13(unsigned a) {
    return make_float4((int(a >> 14 & 127) - 64) * (1.f / 63),
                       (int(a >> 7 & 127) - 64) * (1.f / 63), (int(a & 127) - 64) * (1.f / 63),
                       (int(a) >> 21) * (12500.f / 1023));
}
// Central differences at lattice nodes. Only adjacent source frames are resident in this format.
extern "C" __global__ void normals13(const short *a, unsigned *dest) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= SX * SY * SZ)
        return;
    if (j < SXY || j >= SXY * (SZ - 1) || j % SX == 0 || j % SX == SX - 1 || (j / SX) % SY == 0 ||
        (j / SX) % SY == SY - 1) {
        dest[j] = encode13(F{0, 0, 1}, a[j]);
        return;
    }
    int src = j;
    // A rest tip of the extended groom can start inside a shoulder, beyond the
    // measured band. Extend a nearby outward direction across the flat interior.
    if (a[j] == -12500) {
        int x = j % SX, y = (j / SX) % SY, z = j / SXY;
        for (int h = 1; h <= 56; h++) {
            int best = -12500;
#define TEST_RAY(ok, di)                                                                           \
    if ((ok) && a[j + (di)] > best) {                                                              \
        src = j + (di);                                                                            \
        best = a[src];                                                                             \
    }
            TEST_RAY(x > h, -h)
            TEST_RAY(x + h < SX - 1, h) TEST_RAY(y > h, -h * SX) TEST_RAY(y + h < SY - 1, h * SX)
                TEST_RAY(z > h, -h * SXY) TEST_RAY(z + h < SZ - 1, h * SXY)
#undef TEST_RAY
                    if (best > -10500) break;
        }
    }
    F n = unit(F{float(a[src + 1] - a[src - 1]), float(a[src + SX] - a[src - SX]),
                 float(a[src + SXY] - a[src - SXY])});
    dest[j] = encode13(n, a[j]);
}

__device__ Hit sample13(F p, const unsigned *a, const unsigned *b, float t) {
    F u = coord(p);
    int x = __float2int_rd(u.x), y = __float2int_rd(u.y), z = __float2int_rd(u.z);
    if (x < 0 || y < 0 || z < 0 || x >= SX - 1 || y >= SY - 1 || z >= SZ - 1)
        return {{}, .0125f};
    float d = 0;
    F grad = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int k = x + (j & 1) + (y + ((j >> 1) & 1)) * SX + (z + (j >> 2)) * SXY;
        float4 r = decode13(a[k]), s = t == 0.f ? r : decode13(b[k]);
        float val = r.w + t * (s.w - r.w);
        float wx = j & 1 ? u.x - x : 1 - (u.x - x), wy = j & 2 ? u.y - y : 1 - (u.y - y),
              wz = j & 4 ? u.z - z : 1 - (u.z - z);
        d += val * wx * wy * wz;
        grad = grad + (F{r.x, r.y, r.z} * (1 - t) + F{s.x, s.y, s.z} * t) * (wx * wy * wz);
    }
    return {unit(grad), d * 1.e-6f};
}
