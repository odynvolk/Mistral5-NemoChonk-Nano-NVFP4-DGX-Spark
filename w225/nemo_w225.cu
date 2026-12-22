// 2.25-bit routed-expert decode for 1..8 tokens. Uses the MIT-licensed kernels from
// github.com/andginja/spark.cu (Copyright (c) 2026 Andre Ginja, b4737c7).
#include "kernels_mxfp4_w25.cuh"
using namespace chonk::kernels;

// Sum each token's weighted expert outputs, rounded to BF16. The model's own latent norm runs afterwards.
template <int MAX_M>
__global__ void reduce_small(const float* w2, const int32_t* n, const uint8_t* mask, __nv_bfloat16* out, int K, int T) {
    const int t = blockIdx.x;
    const int U = *n;
    for (int d = threadIdx.x; d < K; d += blockDim.x) {
        float acc = 0.0f;
        for (int u = 0; u < U; ++u)
            if (mask[u] & (1u << t)) acc += w2[static_cast<size_t>(u * MAX_M + t) * K + d];
        out[static_cast<size_t>(t) * K + d] = __float2bfloat16_rn(acc);
    }
}

__global__ void reduce_slots(const float* w2, const int32_t* ids, __nv_bfloat16* out, int K) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < K; d += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < 10; ++r)
            if (ids[t * 10 + r] >= 0) acc += w2[static_cast<size_t>(t * 10 + r) * K + d];
        out[static_cast<size_t>(t) * K + d] = __float2bfloat16_rn(acc);
    }
}

// Scratch layout in bytes; every block is 256-byte aligned.
enum { O_X = 0, O_H = O_X + 16 * 768 * 2, O_W2 = O_H + 160 * 4096 * 2, O_N = O_W2 + 250 * 768 * 4,
       O_EXP = O_N + 256, O_MASK = O_EXP + 768, O_SLOT = O_MASK + 256, O_RW = O_SLOT + 1024,
       O_CNT = O_RW + 1024, O_TOKS = O_CNT + 768, O_USLOT = O_TOKS + 10240, O_URW = O_USLOT + 10240,
       O_END = O_URW + 10240 };

extern "C" long nemo_w225_scratch_bytes() { return O_END; }

template <int M>
static void small(const uint8_t* const* w1, const __half* const* s1, const uint8_t* const* w2, const __half* const* s2,
                  const int32_t* ids, const float* rw, __nv_bfloat16* out, char* s, int T, cudaStream_t q) {
    auto n = (int32_t*)(s + O_N); auto exp = (int32_t*)(s + O_EXP); auto mask = (uint8_t*)(s + O_MASK);
    auto slot = (int32_t*)(s + O_SLOT); auto urw = (float*)(s + O_RW);
    auto x = (__half*)(s + O_X); auto h = (__half*)(s + O_H); auto tmp = (float*)(s + O_W2);
    build_moe_dedup_kernel<M><<<1, 32, 0, q>>>(ids, rw, n, exp, mask, slot, urw, T);
    moe_q2nl_w1_dedup_h2_kernel<4, 2, 128, M, true, false><<<384, 128, 0, q>>>(w1, nullptr, s1, n, exp, mask, slot, x, h, 4096, 768);
    moe_q2nl_w2_dedup_h2_kernel<2, 128, M, false><<<288, 128, 0, q>>>(w2, nullptr, s2, n, exp, mask, slot, urw, h, tmp, 768, 4096);
    reduce_small<M><<<T, 256, 0, q>>>(tmp, n, mask, out, 768, T);
}

extern "C" int nemo_w225_run(const void* w1p, const void* s1p, const void* w2p, const void* s2p, const void* xin,
                             const void* idsp, const void* rwp, void* outp, void* scratch, int T, void* stream) {
    if (T < 1 || T > 16) return -1;
    auto q = (cudaStream_t)stream; auto s = (char*)scratch;
    auto w1 = (const uint8_t* const*)w1p; auto s1 = (const __half* const*)s1p;
    auto w2 = (const uint8_t* const*)w2p; auto s2 = (const __half* const*)s2p;
    auto ids = (const int32_t*)idsp; auto rw = (const float*)rwp; auto out = (__nv_bfloat16*)outp;
    wht64_bf16_to_half_kernel<<<(T * 12 + 3) / 4, 128, 0, q>>>((const __nv_bfloat16*)xin, (__half*)(s + O_X), T, 768);
    if (T <= 4) small<4>(w1, s1, w2, s2, ids, rw, out, s, T, q);
    else if (T == 5) small<5>(w1, s1, w2, s2, ids, rw, out, s, T, q);
    else {
        auto n = (int32_t*)(s + O_N); auto exp = (int32_t*)(s + O_EXP); auto cnt = (int32_t*)(s + O_CNT);
        auto toks = (int32_t*)(s + O_TOKS); auto slots = (int32_t*)(s + O_USLOT); auto urw = (float*)(s + O_URW);
        auto tmp = (float*)(s + O_W2);
        build_moe_dedup_m16_kernel<<<1, 32, 0, q>>>(ids, rw, n, exp, cnt, toks, slots, urw, T);
        launch_moe_wht64_m16_split(w1, nullptr, s1, w2, nullptr, s2, n, exp, cnt, toks, slots, urw,
                                   (__half*)(s + O_X), (__half*)(s + O_H), tmp, T, 4096, 768, false, q);
        reduce_slots<<<T, 256, 0, q>>>(tmp, ids, out, 768);
    }
    return (int)cudaGetLastError();
}
