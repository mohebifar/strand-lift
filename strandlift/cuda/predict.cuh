using H13 = unsigned short;
__device__ float len14(H13 ell) { return float(ell) * .0000005f; }
struct Vec13 {
    H13 x, y, z;
};
struct Rot13 {
    H13 x, y, z, w;
};
__device__ float unpack13(H13 a) {
    float b;
    asm("cvt.f32.f16 %0,%1;" : "=f"(b) : "h"(a));
    return b;
}
__device__ H13 pack13(float a) {
    H13 b;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(b) : "f"(a));
    return b;
}
__device__ Vec13 pack13(F a) { return {pack13(a.x), pack13(a.y), pack13(a.z)}; }
__device__ F unpack13(Vec13 a) { return {unpack13(a.x), unpack13(a.y), unpack13(a.z)}; }

__device__ float absfold14(float a, float b) { return copysignf(1.f - fabsf(a), b); }

// FP16 tensor-core inference, no allocator, library workspace or CPU readback.
// Each warp produces 32 x 32 results. W is row-major [out,in], so B = W^T.
__device__ unsigned pair13(float x, float y, bool act) {
    H13 a = pack13(x), b = pack13(y);
    if (act) {
        x = unpack13(a);
        y = unpack13(b);
        a = pack13(x / (1.f + expf(-x)));
        b = pack13(y / (1.f + expf(-y)));
    }
    return unsigned(a) | (unsigned(b) << 16);
}
template <int depth, int n, bool act>
__device__ __forceinline__ void affine(const unsigned *x, const unsigned *w, const H13 *bias,
                                       unsigned *y, int m) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31, g = lane >> 2, r = (lane & 3);
    int nb = (n + 31) / 32;
    int i = warp / nb * 32, j = warp % nb * 32;
    if (i >= m)
        return;
    float z[2][4][4] = {};
#pragma unroll
    for (int k = 0; k < depth / 2; k += 8) {
        unsigned a[2][4], b[4][2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int row = i + 16 * u + g;
            int h = row * (depth / 2) + k + r;
            a[u][0] = row < m ? x[h] : 0;
            a[u][1] = row + 8 < m ? x[h + 4 * depth] : 0;
            a[u][2] = row < m ? x[h + 4] : 0;
            a[u][3] = row + 8 < m ? x[h + 4 * depth + 4] : 0;
        }
#pragma unroll
        for (int v = 0; v < 4; v++) {
            int col = j + v * 8 + g;
            int h = col * (depth / 2) + k + r;
            b[v][0] = col < n ? w[h] : 0;
            b[v][1] = col < n ? w[h + 4] : 0;
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
#pragma unroll
            for (int v = 0; v < 4; v++) {
                float *q = z[u][v];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(q[0]), "+f"(q[1]), "+f"(q[2]), "+f"(q[3])
                    : "r"(a[u][0]), "r"(a[u][1]), "r"(a[u][2]), "r"(a[u][3]), "r"(b[v][0]),
                      "r"(b[v][1]));
            }
        }
    }
#pragma unroll
    for (int v = 0; v < 4; v++) {
        int col = j + v * 8 + r * 2;
        if (col >= n)
            continue;
        float b0 = unpack13(bias[col]), b1 = unpack13(bias[col + 1]);
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int row = i + 16 * u + g;
            float *q = z[u][v];
            if (row < m)
                y[(row * n + col) / 2] = pair13(q[0] + b0, q[1] + b1, act);
            if (row + 8 < m)
                y[((row + 8) * n + col) / 2] = pair13(q[2] + b0, q[3] + b1, act);
        }
    }
}

#define LAYER(name, d, n, a)                                                                       \
    extern "C" __global__ void name(const unsigned *x, const unsigned *w, const H13 *b,            \
                                    unsigned *y, int m) {                                          \
        affine<d, n, a>(x, w, b, y, m);                                                            \
    }
LAYER(input_layer, 176, 64, true)
LAYER(hidden_layer, 64, 64, true)
LAYER(output_layer, 64, 48, false)

__device__ H13 pack8(F v) {
    float a = 1.f / (fabsf(v.x) + fabsf(v.y) + fabsf(v.z) + 1.e-30f);
    float x = v.x * a, y = v.y * a;
    if (v.z < 0.f) {
        float b = x;
        x = absfold14(y, x);
        y = absfold14(b, y);
    }
    return __float2int_rn(x * 127.f + 127.f) | (__float2int_rn(y * 127.f + 127.f) << 8);
}
__device__ F read17(unsigned);
using Code17 = H13;
#define packDir17 pack8
#define unpackDir17 read17
// Eight mobile knots per strand. Four strands share one warp.
// Persistent geometry includes all 23 original edges for curved reconstruction.
struct Knot17 {
    Code17 *x;
    Vec13 *rest, *eq, *vel;
    H13 *hidden;
    V *pin;
    unsigned *detail, *old, *skin;
    float4 *pressure, *drag;
    int *stats;
    int n;
};
__device__ F read17(unsigned w) {
    float x = (int(w & 255) - 127) * (1.f / 127), y = (int((w >> 8) & 255) - 127) * (1.f / 127);
    float z = 1 - fabsf(x) - fabsf(y);
    if (z < 0) {
        float t = x;
        x = absfold14(y, x);
        y = absfold14(t, y);
    }
    return unit(F{x, y, z});
}
__device__ F sum17(F a, int k) {
#pragma unroll
    for (int h = 1; h < 8; h *= 2) {
        F u = lane07(a, (threadIdx.x & 31) - h);
        if (k >= h)
            a = a + u;
    }
    return a;
}
__device__ F pos17(Knot17 *s, int j, int k, F r) {
    return fl(s->pin[2 * (j / 8) + 1]) + sum17(unpackDir17(s->x[j]) * len07(r), k);
}
extern "C" __global__ void deposit17(Knot17 *s, int4 *raw) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, k = j % 8;
    if (j >= 8 * s->n)
        return;
    F p = pos17(s, j, k, unpack13(s->rest[j]));
    F v = unpack13(s->vel[j]) * 30000.f;
    float3 u = cell(toV(p));
    int x = __float2int_rn(u.x), y = __float2int_rn(u.y), z = __float2int_rn(u.z);
    if (!inside(x, y, z)) {
        atomicAdd(s->stats, 1);
        return;
    }
    int4 &a = raw[x + y * NX + z * XY];
    int w = k ? 3 : 2;
    atomicAdd(&a.x, __float2int_rn(v.x * w));
    atomicAdd(&a.y, __float2int_rn(v.y * w));
    atomicAdd(&a.z, __float2int_rn(v.z * w));
    atomicAdd(&a.w, w);
}
extern "C" __global__ void feature17(Knot17 *s, int first, int count, H13 *input, const float *m,
                                     int odd) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = t % 8, j = first * 8 + t, id = j / 8;
    if (id >= first + count)
        return;
    H13 *dst = input + 176 * (t / 8);
    for (int h = k; h < 20; h += 8)
        dst[156 + h] = s->hidden[id * 20 + h];
    F d = unpack13(s->rest[j]), r = fl(s->pin[2 * id + 1]) + sum17(d, k), x = pos17(s, j, k, d);
    F eq = unpack13(s->eq[j]), v = unpack13(s->vel[j]);
    Vec13 *u = (Vec13 *)dst;
    u[k] = pack13(r * (1000.f / 150));
    u[k + 8] = pack13(eq * (1000.f / 60));
    u[k + 16] = pack13((x - r - eq) * (1000.f / 60));
    u[k + 24] = pack13(v * (1000.f / 15));
    F a = {inertia(m, r, {}), inertia(m + 7, r, {}), inertia(m + 14, r, {})};
    if (k == 7) {
        for (int z = 120; z < 124; z++)
            dst[z] = 0;
    }
    a.z += 9.81f;
    u[k + 32] = pack13(F{fminf(4, fmaxf(-4, a.x / 28)), fminf(4, fmaxf(-4, a.y / 28)),
                         fminf(4, fmaxf(-4, a.z / 28))});
    const unsigned *grid = odd ? s->old : s->skin;
    Hit h = sample13(x, grid, grid, 0.f);
    float f = h.gap * 80;
    ((Rot13 *)(dst + 124))[k] = {pack13(h.normal.x * (1 - f)), pack13(h.normal.y * (1 - f)),
                                 pack13(h.normal.z * (1 - f)), pack13(f)};
}
// Cyclic reduction on independent eight-link chains. The first chord starts at a fixed pin.
__device__ F project17(F p, F base, float ell, int k) {
    int lane = threadIdx.x & 31;
    F last = lane07(p, lane - 1);
    F e = p - (k ? last : base), u = unit(e);
    F left = lane07(u, lane - 1), right = lane07(u, lane + 1);
    float a = k ? -dot(left, u) : 0, b = k ? 2.f : 1.f, c = k < 7 ? -dot(right, u) : 0;
    float rhs = ell - len07(e);
#pragma unroll
    for (int h = 1; h < 8; h *= 2) {
        float aa = __shfl_up_sync(ALL07, a, h, 8), ab = __shfl_up_sync(ALL07, b, h, 8);
        float ac = __shfl_up_sync(ALL07, c, h, 8), ar = __shfl_up_sync(ALL07, rhs, h, 8);
        float ca = __shfl_down_sync(ALL07, a, h, 8), cb = __shfl_down_sync(ALL07, b, h, 8);
        float cc = __shfl_down_sync(ALL07, c, h, 8), cr = __shfl_down_sync(ALL07, rhs, h, 8);
        float x = -a / ab, y = -c / cb;
        b += x * ac + y * ca;
        rhs += x * ar + y * cr;
        a = x * aa;
        c = y * cc;
    }
    F v = u * (rhs / b), next = lane07(v, lane + 1);
    return p + v - (k < 7 ? next : F{});
}
__device__ F link17(F p, F base, int k) {
    F prev = lane07(p, (threadIdx.x & 31) - 1);
    return unit(p - (k ? prev : base));
}

extern "C" __global__ void gather17(Knot17 *s, int n, const int *ids, V *out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = t % 32, i = t / 32;
    if (i >= n)
        return;
    int id = ids ? ids[i] : i, edge = 23 * id + k - 2, slot = 8 * id + max(0, min(7, (k - 1) / 3));
    F u = {};
    if (k >= 2 && k < 25) {
        unsigned code = s->detail[edge];
        F a = unit(unpack13(s->rest[slot])), b = unpackDir17(s->x[slot]);
        F v = cross(a, b), raw = read17(code);
        float c = dot(a, b);
        // Rotate each fine edge through the shortest arc of its parent chord.
        F y = c > -.9999f ? raw + cross(v, raw) + cross(v, cross(v, raw)) * (1.f / (1.f + c))
                          : raw - a * (2.f * dot(a, raw));
        u = unit(y) * len14(code >> 16);
    }
    for (int h = 1; h < 24; h *= 2) {
        F a = lane07(u, k - h);
        if (k >= h)
            u = u + a;
    }
    if (k < 25)
        out[i * 25 + k] = k < 2 ? s->pin[2 * id + k] : toV(fl(s->pin[2 * id + 1]) + u);
}

struct Guard25 {
    float px, py, pz, nx, ny, nz, scale, inv;
};

struct Face26 {
    float cy, cz, rx, ry, rz;
};
struct Tune26 {
    Face26 face;
    float impulse, blend, cap, active, gate, rot;
};
__device__ float gate26(const float *m, float threshold) {
    if (threshold <= 0)
        return 1.f;
    float v = 0;
#pragma unroll
    for (int j = 0; j < 3; j++) {
#pragma unroll
        for (int k = 0; k < 3; k++)
            v += m[7 * j + k] * m[7 * j + k];
    }
    return fminf(1.f, fmaxf(0.f, (sqrtf(v) - threshold) / 24.f));
}
__device__ Hit face26(F q, Hit h, Face26 g) {
    if (q.y < -.024f && q.z > -.095f && q.z < .165f && fabsf(q.x) < .096f) {
        F v = {q.x / g.rx, (q.y - g.cy) / g.ry, (q.z - g.cz) / g.rz};
        float len = sqrtf(dot(v, v));
        F n = {v.x / g.rx, v.y / g.ry, v.z / g.rz};
        float inv = rsqrtf(fmaxf(1.e-8f, dot(n, n)));
        float gap = (len - 1.f) * len * inv;
        if (gap < h.gap && gap < .006f) {
            h.normal = n * inv;
            h.gap = gap;
        }
    }
    return h;
}
__device__ F drive26(F delta, F x, F v, F offset, const float *m, Tune26 u) {
    F w = v * .1f;
    F a = {inertia(m, x, w), inertia(m + 7, x, w), inertia(m + 14, x, w) + 9.81f};
    F kick = bounded07(a, u.cap) * (1.f / 900.f);
    F estimate = v * .86f - offset * .038f + kick;
    F spin = {m[3] * w.x + m[4] * w.y + m[5] * w.z, m[10] * w.x + m[11] * w.y + m[12] * w.z,
              m[17] * w.x + m[18] * w.y + m[19] * w.z};
    return delta + (estimate - delta) * u.blend + kick * u.impulse +
           bounded07(spin, 30.f) * (u.rot / 900.f);
}

extern "C" __global__ void finish26(Knot17 *s, int first, int count, const H13 *output,
                                    const float *m, int odd, float clearance, float load,
                                    float gain, float carry, Tune26 u) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = t % 8, j = first * 8 + t, id = j / 8;
    if (id >= first + count)
        return;
    F base = fl(s->pin[2 * id + 1]), d = unpack13(s->rest[j]);
    F r = base + sum17(d, k), x = pos17(s, j, k, d), v = unpack13(s->vel[j]);
    float ell = len07(d);
    F offset = x - r - unpack13(s->eq[j]), delta;
    float alpha = gate26(m, u.gate);
    if (u.gate > 0.f) {
        carry = .85f + alpha * (carry - .85f);
        gain = 1.f + alpha * (gain - 1.f);
        load = .42f + alpha * (load - .42f);
        u.rot *= alpha;
    }
    if (output) {
        const H13 *o = output + t / 8 * 48;
        for (int h = k; h < 20; h += 8)
            s->hidden[id * 20 + h] = pack13(fmaxf(-10.f, fminf(10.f, unpack13(o[24 + h]))));
        delta = v * carry + (unpack13(((Vec13 *)o)[k]) * .008f - offset * .04f) * gain;
    } else {
        F a = {inertia(m, r, {}), inertia(m + 7, r, {}), inertia(m + 14, r, {}) + 9.81f};
        delta = v * .84f - offset * .05f + bounded07(a, 35.f) * (.6f / 900);
    }
    delta = drive26(delta, x, v, offset, m, u);
    delta = bounded07(delta, sqrtf(dot(v, v) + .055f * .055f));
    F p = x + delta + volume07(x, v * 30.f, s->pressure, s->drag) * (load / 900.f);
    const unsigned *grid = odd ? s->skin : s->old;
    Hit hit = sample13(p, grid, grid, 0);
    if (u.active > 0 && k >= 1)
        hit = face26(p, hit, u.face);
    if (hit.gap < clearance)
        p = p + hit.normal * (.72f * fminf(.009f, clearance - hit.gap));
#pragma unroll
    for (int rep = 0; rep < 2; rep++)
        p = project17(p, base, ell, k);
    F link = link17(p, base, k);
    p = base + sum17(link * ell, k);
#pragma unroll 1
    for (int rep = 0; rep < 5; rep++) {
        Hit h = sample13(p, grid, grid, 0);
        if (u.active > 0 && k >= 1)
            h = face26(p, h, u.face);
        bool bad = h.gap < .00265f;
        unsigned mask = __ballot_sync(__activemask(), bad);
        if (!mask)
            break;
        if (bad)
            p = p + h.normal * fminf(.010f, .00320f - h.gap);
        p = project17(p, base, ell, k);
        link = link17(p, base, k);
        p = base + sum17(link * ell, k);
    }
    s->vel[j] = pack13(p - x);
    s->x[j] = packDir17(link);
}

__device__ F protected26(Knot17 *s, F q, int k, int edge, Guard25 e, Face26 f) {
    bool free = k >= 2 && k <= 24;
    float ell = free ? len14(s->detail[edge] >> 16) : 0.f;
    bool top = lane07(q, 1).z > .078f * e.scale;
    bool eligible = free && k >= 7 && top;
    int count = 7;
#pragma unroll 1
    for (int it = 0; it < count; it++) {
        Hit h = sample13(q, s->skin, s->skin, 0.f);
        if (f.rx > 0 && free && k >= 4)
            h = face26(q, h, f);
        float gap = free ? h.gap : 1.f;
        F push = h.normal * fminf(.010f, .00435f - gap);
        if (eligible) {
            bool pos = q.x >= 0.f;
            float a = pos ? e.px : e.nx;
            float x = fabsf(q.x), z = q.z - (pos ? e.pz : e.nz), y = q.y - (pos ? e.py : e.ny);
            if (x > a - .034f * e.scale && x < a + .018f * e.scale && fabsf(y) < .044f * e.scale &&
                fabsf(z) < .061f * e.scale) {
                y -= .19f * z;
                float d = x - a - .10f * z + (9.f * z * z + 23.f * y * y) * e.inv;
                if (d < gap) {
                    gap = d;
                    push = F{copysignf(fminf(.004f, .00435f - d), q.x), 0.f, 0.f};
                }
            }
        }
        if (!it) {
            unsigned deep = __ballot_sync(ALL07, gap < -.001f);
            unsigned inside = __ballot_sync(ALL07, gap < 0.f);
            count = deep ? 7 : (inside ? 3 : 1);
        }
        bool move = gap < .0038f;
        if (!__ballot_sync(ALL07, move))
            break;
        if (move)
            q = q + push;
        q = length07(q, ell, k, free ? 1.f : 0.f, 0.f);
        q = normalize07(q, ell, k);
    }
    return q;
}

extern "C" __global__ void view26(Knot17 *s, int n, const int *ids, V *out, Guard25 guard,
                                  Face26 f) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = t % 32, i = t / 32;
    if (i >= n)
        return;
    int id = ids ? ids[i] : i, edge = 23 * id + k - 2, slot = 8 * id + max(0, min(7, (k - 1) / 3));
    F u = {};
    if (k >= 2 && k < 25) {
        unsigned code = s->detail[edge];
        F a = unit(unpack13(s->rest[slot])), b = unpackDir17(s->x[slot]);
        F v = cross(a, b), raw = read17(code);
        float c = dot(a, b);
        // Rotate each fine edge through the shortest arc of its parent chord.
        F y = c > -.9999f ? raw + cross(v, raw) + cross(v, cross(v, raw)) * (1.f / (1.f + c))
                          : raw - a * (2.f * dot(a, raw));
        u = unit(y) * len14(code >> 16);
    }
    for (int h = 1; h < 24; h *= 2) {
        F a = lane07(u, k - h);
        if (k >= h)
            u = u + a;
    }

    F q = protected26(s, fl(s->pin[2 * id + 1]) + u, k, edge, guard, f);
    if (k < 25)
        out[i * 25 + k] = k < 2 ? s->pin[2 * id + k] : toV(q);
}
