// Ours: v0.6.6's gdn_prefill.cu chain (src/tensorfold/cuda/kernels) for a prompt chunk, beta bf16 (Qwen3.5) or fp32.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace tf_gdn_prefill {

constexpr int DK = 128;
constexpr int DV = 128;

__device__ __forceinline__ float4 widen(uint2 w) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

__device__ __forceinline__ float4 widen(float4 w) { return w; }

__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename QK, typename B, int THREADS, int ROWS, int STEPS>
struct Prefetch {
    using Raw = typename std::conditional<std::is_same<QK, float>::value, float4, uint2>::type;
    static constexpr int KQ = STEPS * (DK / 4) / THREADS, VV = STEPS * ROWS / 8 / THREADS;
    static_assert(KQ * THREADS == STEPS * (DK / 4) && VV * THREADS * 8 == STEPS * ROWS, "whole slots a thread");
    Raw kr[KQ], qr[KQ];
    uint4 vr[VV];
    float gr, br;

    __device__ __forceinline__ void fetch(const QK* q, const QK* k, const __nv_bfloat16* v, const float* g,
                                          const B* beta, int t0, int W, int hk, int hv, int head, int key_head,
                                          int col0) {
#pragma unroll
        for (int it = 0; it < KQ; ++it) {
            const int i = threadIdx.x + it * THREADS, st = i / (DK / 4), c = i % (DK / 4);
            const size_t at = (static_cast<size_t>(min(t0 + st, W - 1)) * hk + key_head) * DK + 4 * c;
            kr[it] = *reinterpret_cast<const Raw*>(k + at);
            qr[it] = *reinterpret_cast<const Raw*>(q + at);
        }
#pragma unroll
        for (int it = 0; it < VV; ++it) {
            const int i = threadIdx.x + it * THREADS, st = i / (ROWS / 8), c = i % (ROWS / 8);
            vr[it] = *reinterpret_cast<const uint4*>(v + (static_cast<size_t>(min(t0 + st, W - 1)) * hv + head) * DV
                                                     + col0 + 8 * c);
        }
        if (threadIdx.x < STEPS) {
            const size_t at = static_cast<size_t>(min(t0 + static_cast<int>(threadIdx.x), W - 1)) * hv + head;
            gr = g[at];
            br = to_float(beta[at]);
        }
    }

    __device__ __forceinline__ void store(float4 (*ks)[DK / 4], float4 (*qs)[DK / 4], float* gs, float* bs,
                                          __nv_bfloat16 (*vs)[ROWS]) const {
#pragma unroll
        for (int it = 0; it < KQ; ++it) {
            const int i = threadIdx.x + it * THREADS;
            ks[i / (DK / 4)][i % (DK / 4)] = widen(kr[it]);
            qs[i / (DK / 4)][i % (DK / 4)] = widen(qr[it]);
        }
#pragma unroll
        for (int it = 0; it < VV; ++it) {
            const int i = threadIdx.x + it * THREADS;
            *reinterpret_cast<uint4*>(&vs[i / (ROWS / 8)][8 * (i % (ROWS / 8))]) = vr[it];
        }
        if (threadIdx.x < STEPS) {
            gs[threadIdx.x] = gr;
            bs[threadIdx.x] = br;
        }
    }
};

template <typename QK, typename B, int ROWS, int STEPS>
__device__ __forceinline__ void chain_kernel_mode(
        const QK* __restrict__ q, const QK* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const B* __restrict__ beta, const void* state,
        void* last, __nv_bfloat16* __restrict__ y, int W, int hk, int hv, int gdn_mode) {
    __shared__ float4 ks[STEPS][DK / 4], qs[STEPS][DK / 4];
    __shared__ float gs[STEPS], bs[STEPS];
    __shared__ __align__(16) __nv_bfloat16 vs[STEPS][ROWS];
    const int head = blockIdx.x, row = blockIdx.y * ROWS + (threadIdx.x >> 1), half = threadIdx.x & 1;
    const int key_head = head / (hv / hk);
    float s[64];
    const size_t row_idx = static_cast<size_t>(head) * DV + row;
    const unsigned char* sbase = static_cast<const unsigned char*>(state);
    if (gdn_mode == 0) {
        const float* s0 = reinterpret_cast<const float*>(sbase) + row_idx * DK;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float4 t = *reinterpret_cast<const float4*>(s0 + 8 * j + 4 * half);
            s[4 * j] = t.x; s[4 * j + 1] = t.y; s[4 * j + 2] = t.z; s[4 * j + 3] = t.w;
        }
    } else if (gdn_mode == 1) {
        const int16_t* q0 = reinterpret_cast<const int16_t*>(sbase) + row_idx * DK;
        const float sc = reinterpret_cast<const float*>(sbase + static_cast<size_t>(hv) * DV * DK * sizeof(int16_t))[row_idx];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int2 qv = *reinterpret_cast<const int2*>(q0 + 8 * j + 4 * half);
            const int16_t* qp = reinterpret_cast<const int16_t*>(&qv);
            s[4 * j] = (float)qp[0] * sc; s[4 * j + 1] = (float)qp[1] * sc;
            s[4 * j + 2] = (float)qp[2] * sc; s[4 * j + 3] = (float)qp[3] * sc;
        }
    } else {
        const unsigned char* q0 = sbase + row_idx * DK;
        const float* sc_base = reinterpret_cast<const float*>(sbase + static_cast<size_t>(hv) * DV * DK) + row_idx * 4;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float sc = sc_base[b];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int j = b * 4 + jj;
                const uint32_t qv = *reinterpret_cast<const uint32_t*>(q0 + 8 * j + 4 * half);
                s[4 * j]     = (float)(int8_t)(qv & 0xFFu) * sc;
                s[4 * j + 1] = (float)(int8_t)((qv >> 8) & 0xFFu) * sc;
                s[4 * j + 2] = (float)(int8_t)((qv >> 16) & 0xFFu) * sc;
                s[4 * j + 3] = (float)(int8_t)((qv >> 24) & 0xFFu) * sc;
            }
        }
    }
    Prefetch<QK, B, 2 * ROWS, ROWS, STEPS> pf;                // each stage's loads in flight during the one before
    pf.fetch(q, k, v, g, beta, 0, W, hk, hv, head, key_head, blockIdx.y * ROWS);
    for (int t0 = 0; t0 < W; t0 += STEPS) {
        const int n = min(STEPS, W - t0);
        if constexpr (2 * ROWS == 32) __syncwarp(); else __syncthreads();
        pf.store(ks, qs, gs, bs, vs);
        if constexpr (2 * ROWS == 32) __syncwarp(); else __syncthreads();
        if (t0 + STEPS < W) pf.fetch(q, k, v, g, beta, t0 + STEPS, W, hk, hv, head, key_head, blockIdx.y * ROWS);
        for (int tt = 0; tt < n; ++tt) {
            const float gt = gs[tt], bt = bs[tt];
            const size_t vat = (static_cast<size_t>(t0 + tt) * hv + head) * DV + row;
            const float vt = __bfloat162float(vs[tt][threadIdx.x >> 1]);
            float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 kk = ks[tt][2 * j + half];
                s[4 * j] = s[4 * j] * gt;
                s[4 * j + 1] = s[4 * j + 1] * gt;
                s[4 * j + 2] = s[4 * j + 2] * gt;
                s[4 * j + 3] = s[4 * j + 3] * gt;
                m[0] = __fmaf_rn(s[4 * j], kk.x, m[0]);
                m[1] = __fmaf_rn(s[4 * j + 1], kk.y, m[1]);
                m[2] = __fmaf_rn(s[4 * j + 2], kk.z, m[2]);
                m[3] = __fmaf_rn(s[4 * j + 3], kk.w, m[3]);
            }
            float mem = (m[0] + m[1]) + (m[2] + m[3]);
            mem = mem + __shfl_xor_sync(0xffffffffu, mem, 1);
            const float delta = (vt - mem) * bt;
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 kk = ks[tt][2 * j + half], qq = qs[tt][2 * j + half];
                s[4 * j] = __fmaf_rn(kk.x, delta, s[4 * j]);
                s[4 * j + 1] = __fmaf_rn(kk.y, delta, s[4 * j + 1]);
                s[4 * j + 2] = __fmaf_rn(kk.z, delta, s[4 * j + 2]);
                s[4 * j + 3] = __fmaf_rn(kk.w, delta, s[4 * j + 3]);
                o[0] = __fmaf_rn(s[4 * j], qq.x, o[0]);
                o[1] = __fmaf_rn(s[4 * j + 1], qq.y, o[1]);
                o[2] = __fmaf_rn(s[4 * j + 2], qq.z, o[2]);
                o[3] = __fmaf_rn(s[4 * j + 3], qq.w, o[3]);
            }
            float out = (o[0] + o[1]) + (o[2] + o[3]);
            out = out + __shfl_xor_sync(0xffffffffu, out, 1);
            if (half == 0) y[vat] = __float2bfloat16_rn(out);
        }
    }
    unsigned char* lbase = static_cast<unsigned char*>(last);
    if (gdn_mode == 0) {
        float* s1 = reinterpret_cast<float*>(lbase) + row_idx * DK;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            *reinterpret_cast<float4*>(s1 + 8 * j + 4 * half) = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
    } else if (gdn_mode == 1) {
        bool bad = false;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            bad = bad || !isfinite(s[i]);
            amax = fmaxf(amax, fabsf(s[i]));
        }
        const int row_bad = static_cast<int>(bad) | __shfl_xor_sync(0xffffffffu, static_cast<int>(bad), 1);
        int16_t* q1 = reinterpret_cast<int16_t*>(lbase) + row_idx * DK;
        if (row_bad != 0) {
            const int16_t q[4] = {1, 1, 1, 1};
#pragma unroll
            for (int j = 0; j < 16; ++j)
                *reinterpret_cast<int2*>(q1 + 8 * j + 4 * half) = *reinterpret_cast<const int2*>(q);
            if (half == 0) reinterpret_cast<float*>(lbase + static_cast<size_t>(hv) * DV * DK * sizeof(int16_t))[row_idx] = __int_as_float(0x7fc00000);
        } else {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float sc = amax * (1.0f / 32767.0f);
            const float inv = amax > 1e-30f ? (32767.0f / amax) : 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int16_t q[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) q[c] = (int16_t)__float2int_rn(fminf(fmaxf(s[4 * j + c] * inv, -32767.0f), 32767.0f));
                *reinterpret_cast<int2*>(q1 + 8 * j + 4 * half) = *reinterpret_cast<const int2*>(q);
            }
            if (half == 0) reinterpret_cast<float*>(lbase + static_cast<size_t>(hv) * DV * DK * sizeof(int16_t))[row_idx] = sc;
        }
    } else {
        unsigned char* q1 = lbase + row_idx * DK;
        float* sc_base = reinterpret_cast<float*>(lbase + static_cast<size_t>(hv) * DV * DK) + row_idx * 4;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            bool bad = false;
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                bad = bad || !isfinite(s[b * 16 + i]);
                amax = fmaxf(amax, fabsf(s[b * 16 + i]));
            }
            const int blk_bad = static_cast<int>(bad) | __shfl_xor_sync(0xffffffffu, static_cast<int>(bad), 1);
            if (blk_bad != 0) {
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = b * 4 + jj;
                    *reinterpret_cast<uint32_t*>(q1 + 8 * j + 4 * half) = 0x01010101u;
                }
                if (half == 0) sc_base[b] = __int_as_float(0x7fc00000);
            } else {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                const float sc = amax * (1.0f / 127.0f);
                const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = b * 4 + jj;
                    uint32_t packed = 0u;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int qi = __float2int_rn(fminf(fmaxf(s[4 * j + c] * inv, -127.0f), 127.0f));
                        packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * c);
                    }
                    *reinterpret_cast<uint32_t*>(q1 + 8 * j + 4 * half) = packed;
                }
                if (half == 0) sc_base[b] = sc;
            }
        }
    }
}

template <typename QK, typename B, int ROWS, int STEPS>
__global__ void __launch_bounds__(2 * ROWS) chain_kernel(
        const QK* __restrict__ q, const QK* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const B* __restrict__ beta, const float* state,
        float* last, __nv_bfloat16* __restrict__ y, int W, int hk, int hv) {
    __shared__ float4 ks[STEPS][DK / 4], qs[STEPS][DK / 4];
    __shared__ float gs[STEPS], bs[STEPS];
    __shared__ __align__(16) __nv_bfloat16 vs[STEPS][ROWS];
    const int head = blockIdx.x, row = blockIdx.y * ROWS + (threadIdx.x >> 1), half = threadIdx.x & 1;
    const int key_head = head / (hv / hk);
    float s[64];
    const float* s0 = state + (static_cast<size_t>(head) * DV + row) * DK;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float4 t = *reinterpret_cast<const float4*>(s0 + 8 * j + 4 * half);
        s[4 * j] = t.x; s[4 * j + 1] = t.y; s[4 * j + 2] = t.z; s[4 * j + 3] = t.w;
    }
    Prefetch<QK, B, 2 * ROWS, ROWS, STEPS> pf;                // each stage's loads in flight during the one before
    pf.fetch(q, k, v, g, beta, 0, W, hk, hv, head, key_head, blockIdx.y * ROWS);
    for (int t0 = 0; t0 < W; t0 += STEPS) {
        const int n = min(STEPS, W - t0);
        __syncthreads();
        pf.store(ks, qs, gs, bs, vs);
        __syncthreads();
        if (t0 + STEPS < W) pf.fetch(q, k, v, g, beta, t0 + STEPS, W, hk, hv, head, key_head, blockIdx.y * ROWS);
        for (int tt = 0; tt < n; ++tt) {
            const float gt = gs[tt], bt = bs[tt];
            const size_t vat = (static_cast<size_t>(t0 + tt) * hv + head) * DV + row;
            const float vt = __bfloat162float(vs[tt][threadIdx.x >> 1]);
            float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 kk = ks[tt][2 * j + half];
                s[4 * j] = s[4 * j] * gt;
                s[4 * j + 1] = s[4 * j + 1] * gt;
                s[4 * j + 2] = s[4 * j + 2] * gt;
                s[4 * j + 3] = s[4 * j + 3] * gt;
                m[0] = __fmaf_rn(s[4 * j], kk.x, m[0]);
                m[1] = __fmaf_rn(s[4 * j + 1], kk.y, m[1]);
                m[2] = __fmaf_rn(s[4 * j + 2], kk.z, m[2]);
                m[3] = __fmaf_rn(s[4 * j + 3], kk.w, m[3]);
            }
            float mem = (m[0] + m[1]) + (m[2] + m[3]);
            mem = mem + __shfl_xor_sync(0xffffffffu, mem, 1);
            const float delta = (vt - mem) * bt;
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 kk = ks[tt][2 * j + half], qq = qs[tt][2 * j + half];
                s[4 * j] = __fmaf_rn(kk.x, delta, s[4 * j]);
                s[4 * j + 1] = __fmaf_rn(kk.y, delta, s[4 * j + 1]);
                s[4 * j + 2] = __fmaf_rn(kk.z, delta, s[4 * j + 2]);
                s[4 * j + 3] = __fmaf_rn(kk.w, delta, s[4 * j + 3]);
                o[0] = __fmaf_rn(s[4 * j], qq.x, o[0]);
                o[1] = __fmaf_rn(s[4 * j + 1], qq.y, o[1]);
                o[2] = __fmaf_rn(s[4 * j + 2], qq.z, o[2]);
                o[3] = __fmaf_rn(s[4 * j + 3], qq.w, o[3]);
            }
            float out = (o[0] + o[1]) + (o[2] + o[3]);
            out = out + __shfl_xor_sync(0xffffffffu, out, 1);
            if (half == 0) y[vat] = __float2bfloat16_rn(out);
        }
    }
    float* s1 = last + (static_cast<size_t>(head) * DV + row) * DK;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        *reinterpret_cast<float4*>(s1 + 8 * j + 4 * half) = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2],
                                                                        s[4 * j + 3]);
}

} // namespace tf_gdn_prefill

// Qwen3.5's prompt chunks: bf16 keys and strengths, 64 value rows a block (48 heads take 96 blocks).
template __global__ void tf_gdn_prefill::chain_kernel<__nv_bfloat16, __nv_bfloat16, 64, 32>(const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const float*, float*, __nv_bfloat16* __restrict__, int, int, int);

// Zero-spill 64-row x 32-step GDN prefill chain with fp32/q15/q8 state storage.
extern "C" __global__ void __launch_bounds__(128) tf_gdn_prefill_chain64(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const __nv_bfloat16* __restrict__ beta, const void* state,
        void* last, __nv_bfloat16* __restrict__ y, int W, int hk, int hv, int gdn_mode) {
    tf_gdn_prefill::chain_kernel_mode<__nv_bfloat16, __nv_bfloat16, 64, 32>(q, k, v, g, beta, state, last, y, W, hk, hv, gdn_mode);
}
