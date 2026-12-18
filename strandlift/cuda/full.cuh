// Full-chain alternative. One warp per strand.
using Speed13 = Vec13;
struct State13 {
    H13 *x, *rest;
    Vec13 *eq;
    Vec13 *v, *initial;
    H13 *ell;
    int *group, *map, *offset;
    int *mean;
    Speed13 *speed;
    Vec13 *long_eq;
    H13 *hidden;
    V *pins;
    float4 *pressure, *drag;
    unsigned *skin0, *skin1;
    int *stats;
    int n, ns;
    int frame;
    float mat[21], avg[21];
};
static_assert(sizeof(State13) <= 448, "material header overlaps state");
__device__ const float *prop18(const State13 *s) {
    return (const float *)(((const char *)s) + 448);
}
extern "C" __global__ void drive13(State13 *s, const float *avg) {
    int j = threadIdx.x;
    if (!j)
        s->frame = 0;
    if (j < 21) {
        s->avg[j] = avg[j];
    }
}
__device__ F pos14(const State13 *s, const H13 *code, int id, int k) {
    int edge = id * 23 + k - 2;
    F u = k >= 2 && k < 25 ? read17(code[edge]) * len14(s->ell[edge]) : F{};
#pragma unroll
    for (int h = 1; h < 24; h *= 2) {
        F a = lane07(u, k - h);
        if (k >= h)
            u = u + a;
    }
    return fl(s->pins[2 * id + int(k > 0)]) + u;
}
extern "C" __global__ void gather13(const State13 *s, const int *ids, int n, V *dest) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, j = t / 32, k = t % 32;
    if (j >= n)
        return;
    int id = s->map[ids ? ids[j] : j];
    F x = pos14(s, s->x, id, k);
    if (k < 25)
        dest[25 * j + k] = k < 2 ? s->pins[2 * id + k] : toV(x);
}
// Interpolate site velocity before depositing at all movable points.
__device__ F lift15(F, int);
extern "C" __global__ void deposit13(State13 *s, int4 *raw) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, id = t / 32, k = t % 32;
    if (id >= s->n)
        return;
    F pos = pos14(s, s->x, id, k);

    bool knot = id >= s->ns && k >= 3 && k <= 24 && k % 3 == 0;
    F lv = knot ? unpack13(s->speed[(id - s->ns) * 8 + k / 3 - 1]) : F{};
    lv = lift15(lv, k);
    if (k < 2 || k >= 25)
        return;
    int edge = id * 23 + k - 2;
    float3 u = cell(toV(pos));
    int x = __float2int_rn(u.x), y = __float2int_rn(u.y), z = __float2int_rn(u.z);
    if (!inside(x, y, z)) {
        atomicAdd(s->stats, 1);
        return;
    }
    int4 &a = raw[x + y * NX + z * XY];
    F v = id < s->ns ? unpack13(s->v[edge]) * 300.f : lv * 30.f;
    atomicAdd(&a.x, __float2int_rn(v.x * 1000.f));
    atomicAdd(&a.y, __float2int_rn(v.y * 1000.f));
    atomicAdd(&a.z, __float2int_rn(v.z * 1000.f));
    atomicAdd(&a.w, 1);
}
__device__ F repair13(const State13 *s, F p, int k, float ell, bool dyn, const unsigned *gb,
                      int *stats) {
#pragma unroll 1
    for (int it = 0; it < 5; it++) {
        Hit h = sample13(p, gb, gb, 0.f);
        bool inside = dyn && h.gap < prop18(s)[5];
        unsigned mask = __ballot_sync(ALL07, inside);
        if (!mask)
            break;
        if (!k && !it)
            atomicAdd(stats + 2, 1);
        if (!k)
            atomicAdd(stats + 3, __popc(mask));
        if (inside)
            p = p + h.normal * fminf(.010f, prop18(s)[5] + .00055f - h.gap);
        p = length07(p, ell, k, dyn ? 1.f : 0.f, 0.f);
        p = normalize07(p, ell, k);
    }
    return p;
}
__device__ F lift15(F v, int k) {
    int hi = min(24, ((k + 2) / 3) * 3), lo = hi == 3 ? 1 : hi - 3;
    F a = lane07(v, lo), b = lane07(v, hi);
    return k >= 2 && k <= 24 ? a + (b - a) * ((k - lo) / float(hi - lo)) : F{};
}
extern "C" __global__ void feature15(State13 *s, int first, int count, H13 *input) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, j = t / 32, k = t % 32, id = first + j;
    if (j >= count)
        return;
    int strand = id - s->ns;
    H13 *dst = input + 176 * j;
    if (k < 20)
        dst[156 + k] = s->hidden[s->ns * 28 + strand * 20 + k];
    F r = pos14(s, s->rest, id, k), x = pos14(s, s->x, id, k);
    if (k == 0 || k > 24 || k % 3)
        return;
    int l = k / 3 - 1, edge = 8 * strand + l;
    F eq = unpack13(s->long_eq[edge]), v = unpack13(s->speed[edge]);
    Vec13 *u = (Vec13 *)dst;
    u[l] = pack13(r * (1000.f / 150));
    u[l + 8] = pack13(eq * (1000.f / 60));
    u[l + 16] = pack13((x - r - eq) * (1000.f / 60));
    u[l + 24] = pack13(v * (1000.f / 15));
    const float *m = s->avg;
    F a = {inertia(m, r, {}), inertia(m + 7, r, {}), inertia(m + 14, r, {})};
    if (k == 24) {
        const float *P = prop18(s);
        for (int z = 0; z < 4; z++)
            dst[120 + z] = pack13(P[z]);
    }
    a.z += 9.81f;
    u[l + 32] = pack13(F{fminf(4, fmaxf(-4, a.x / 28)), fminf(4, fmaxf(-4, a.y / 28)),
                         fminf(4, fmaxf(-4, a.z / 28))});
    const unsigned *grid = s->frame & 1 ? s->skin0 : s->skin1;
    Hit h = sample13(x, grid, grid, 0.f);
    float d = h.gap * 80;
    ((Rot13 *)(dst + 124))[l] = {pack13(h.normal.x * (1 - d)), pack13(h.normal.y * (1 - d)),
                                 pack13(h.normal.z * (1 - d)), pack13(d)};
}
extern "C" __global__ void finish15(State13 *s, int first, int count, const H13 *output, float load,
                                    float gain, float clearance) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, j = t / 32, k = t % 32, id = first + j;
    if (j >= count)
        return;
    int strand = id - s->ns, edge = id * 23 + k - 2;
    const H13 *o = output ? output + j * 48 : nullptr;
    if (output && k < 20)
        s->hidden[s->ns * 28 + strand * 20 + k] =
            pack13(fmaxf(-10.f, fminf(10.f, unpack13(o[24 + k]))));
    bool dyn = k >= 2 && k <= 24, knot = dyn && k % 3 == 0;
    int l = k / 3 - 1, slot = 8 * strand + l;
    const unsigned *gb = s->skin0;
    F x = pos14(s, s->x, id, k), r = pos14(s, s->rest, id, k);
    float ell = dyn ? len14(s->ell[edge]) : 0.f;
    F v = {}, delta = {};
    if (knot) {
        v = unpack13(s->speed[slot]);
        F offset = x - r - unpack13(s->long_eq[slot]);

        if (output)
            delta = v * prop18(s)[4] + (unpack13(((Vec13 *)o)[l]) * .008f - offset * .04f) * gain;
        else {
            const float *m = s->avg;
            F a = {inertia(m, r, {}), inertia(m + 7, r, {}), inertia(m + 14, r, {}) + 9.81f};
            delta = v * .84f - offset * .05f + bounded07(a, 35.f) * (.6f / 900);
        }
        delta = bounded07(delta, sqrtf(dot(v, v) + .055f * .055f));
    }
    v = lift15(v, k);
    delta = lift15(delta, k);
    F field = dyn ? volume07(x, v * 30.f, s->pressure, s->drag) : F{};
    F p = x;
    p = x + delta + field * (load / 900.f);
    Hit h = sample13(p, gb, gb, 0);
    if (dyn && h.gap < clearance)
        p = p + h.normal * (.72f * fminf(.009f, clearance - h.gap));
    for (int it = 0; it < 2; it++)
        p = length07(p, ell, k, dyn ? 1.f : 0.f, 0.f);
    p = normalize07(p, ell, k);
    p = repair13(s, p, k, ell, dyn, gb, s->stats);
    F link = p - lane07(p, k - 1);
    if (knot)
        s->speed[slot] = pack13(p - x);
    if (dyn)
        s->x[edge] = pack8(link);
}
