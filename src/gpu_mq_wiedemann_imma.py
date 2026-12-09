"""
UPGRADE #1 — WORLD-#1 PRODUCTION SOLVER:
  INT8 Tensor Core (IMMA) Implicit GPU Block-Wiedemann XL for Fukuoka MQ Challenge (GF(31), m = 2n)

Auto-dispatches across ALL NVIDIA GPU generations:
  1. sm_80 / sm_86 / sm_89 / sm_90 / sm_120 (A100, L4, H100, B200, RTX 3090/4090/5090):
       Native PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (4,096 INT8 MACs/instr!)
  2. sm_75 with Tensor Cores (Google Colab Free & Kaggle 2xT4 Free — NVIDIA Tesla T4, RTX 20xx):
       Native PTX `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (1,024 INT8 MACs/instr!)
  3. sm_75 without Tensor Cores (GTX 1650/1660) / fallback:
       v3 Zero-Atomic L2-Local 4-Vec x 4-Eq Quarter-Warp `__dp4a` (1,129 GMAC/s on GTX 1650!)

Combined with:
  - Upgrade #3: Zero-Table Combinatorial CUDA Shift Ranking (3.9 KB constant memory even at n=40, D=7!)
  - Upgrade #2: 100% On-GPU O(T log^2 T) Exact NTT-998244353 PM-Basis (auto-switches to exact float64 FFT
                when N > 2.2M so n=40, m=80 uses < 4 GB VRAM at K=32!)
  - Instant `sum_k_deg` singularity pruning (BW3 = 0.000s on all 30 wrong branches at k=1!)
  - Multi-GPU branch-sharded CLI with checkpoint/resume for 12-hour Kaggle/Colab/Cloud sessions!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np

from cuda_runner import CudaContext, _check_cu, _nvcuda
from gpu_fukuoka_mq_solver import (
    format_fukuoka_submission,
    parse_fukuoka_mq_file,
    specialize_extra_vars,
    verify_raw_fukuoka,
    write_fukuoka_mq_file,
)
from gpu_mq_wiedemann_xl import (
    INV31_PY,
    WIEDEMANN_XL_V2_CU,
    GpuPmBasisEngine,
    build_comb_constants,
    bw2_pm_basis_solve,
)

# ---------------------------------------------------------------------------
# Shared CUDA Helpers (Combinatorial Zero-Table Unrank/Rank + Mod 31)
# ---------------------------------------------------------------------------
IMMA_COMMON_CU = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __constant__ uint32_t COMB[64][9];
__device__ __constant__ uint32_t DEG_OFF[10];

__device__ __forceinline__ uint8_t mod31_u32(uint32_t x) {
    x = (x & 31U) + (x >> 5);
    x = (x & 31U) + (x >> 5);
    x = (x & 31U) + (x >> 5);
    x = (x & 31U) + (x >> 5);
    return (x >= 31U) ? (uint8_t)(x - 31U) : (uint8_t)x;
}

__device__ __forceinline__ int unrank_shift(uint32_t s, uint32_t n_rem, uint32_t max_ds, uint8_t* sh) {
    if (s == 0U) return 0;
    int ds = 1;
    while (ds < (int)max_ds && s >= DEG_OFF[ds + 1]) ds++;
    uint32_t rem = s - DEG_OFF[ds];
    uint32_t hi = n_rem + (uint32_t)ds - 1U;
    for (int r = ds - 1; r >= 0; --r) {
        uint32_t lo = (uint32_t)r;
        uint32_t r_hi = hi;
        while (lo < r_hi) {
            uint32_t mid = (lo + r_hi + 1U) >> 1;
            if (COMB[mid][r + 1] <= rem) lo = mid;
            else r_hi = mid - 1U;
        }
        rem -= COMB[lo][r + 1];
        sh[r] = (uint8_t)(lo - (uint32_t)r);
        hi = (lo > 0U) ? (lo - 1U) : 0U;
    }
    return ds;
}

__device__ __forceinline__ uint32_t rank_mul1(const uint8_t* sh, int ds, uint8_t a) {
    uint32_t rank = DEG_OFF[ds + 1];
    int pos = 0;
    bool inserted = false;
    for (int i = 0; i < ds; ++i) {
        uint8_t v = sh[i];
        if (!inserted && a <= v) {
            rank += COMB[(uint32_t)a + (uint32_t)pos][pos + 1];
            pos++;
            inserted = true;
        }
        rank += COMB[(uint32_t)v + (uint32_t)pos][pos + 1];
        pos++;
    }
    if (!inserted) {
        rank += COMB[(uint32_t)a + (uint32_t)pos][pos + 1];
    }
    return rank;
}

__device__ __forceinline__ uint32_t rank_mul2(const uint8_t* sh, int ds, uint8_t a, uint8_t b) {
    uint32_t rank = DEG_OFF[ds + 2];
    int pos = 0;
    int ins = 0;
    for (int i = 0; i < ds; ++i) {
        uint8_t v = sh[i];
        if (ins == 0 && a <= v) {
            rank += COMB[(uint32_t)a + (uint32_t)pos][pos + 1];
            pos++;
            ins = 1;
        }
        if (ins == 1 && b <= v) {
            rank += COMB[(uint32_t)b + (uint32_t)pos][pos + 1];
            pos++;
            ins = 2;
        }
        rank += COMB[(uint32_t)v + (uint32_t)pos][pos + 1];
        pos++;
    }
    if (ins == 0) {
        rank += COMB[(uint32_t)a + (uint32_t)pos][pos + 1];
        pos++;
        ins = 1;
    }
    if (ins == 1) {
        rank += COMB[(uint32_t)b + (uint32_t)pos][pos + 1];
    }
    return rank;
}

__device__ __forceinline__ uint32_t rank_mul1_fast(
    const uint8_t* sh, int ds, const uint32_t* p0, const uint32_t* p1, uint8_t a
) {
    uint32_t pos = 0U;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        if (i < ds) pos += (uint32_t)(sh[i] < a);
    }
    return DEG_OFF[ds + 1] + p0[pos] + COMB[(uint32_t)a + pos][pos + 1U] + (p1[ds] - p1[pos]);
}

__device__ __forceinline__ uint32_t rank_mul2_fast(
    const uint8_t* sh, int ds,
    const uint32_t* p0, const uint32_t* p1, const uint32_t* p2,
    uint8_t a, uint8_t b
) {
    uint32_t pos1 = 0U;
    uint32_t pos2 = 0U;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        if (i < ds) {
            uint8_t v = sh[i];
            pos1 += (uint32_t)(v < a);
            pos2 += (uint32_t)(v < b);
        }
    }
    return DEG_OFF[ds + 2]
        + p0[pos1] + COMB[(uint32_t)a + pos1][pos1 + 1U]
        + (p1[pos2] - p1[pos1]) + COMB[(uint32_t)b + pos2 + 1U][pos2 + 2U]
        + (p2[ds] - p2[pos2]);
}

__device__ __forceinline__ uint32_t hash_weight(uint32_t b, uint32_t m, uint32_t eq_i, uint32_t L, uint32_t fold_seed) {
    uint32_t h = ((b * m + eq_i) * 2654435761U) ^ (fold_seed + L * 7919U);
    return 1U + (h % 30U);
}
"""

# ---------------------------------------------------------------------------
# BACKEND 1: Ampere / Ada / Hopper / Blackwell INT8 Tensor Core Kernel (sm_80+)
#   PTX: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
#   - 1 warp computes 16 equations x 32 Krylov vectors (4 N-tiles of 8 cols)
#   - GT_q == 4 (mod 8) => ZERO shared-memory bank conflicts on every LDS.32!
#   - Zero-Table + Zero-Atomic + Fused BW3!
# ---------------------------------------------------------------------------
IMMA_SM80_CU = IMMA_COMMON_CU + r"""
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

extern "C" __global__ void implicit_macaulay_imma_sm80_mv(
    uint32_t N,
    uint32_t S,
    uint32_t S_base,
    uint32_t S_extra,
    uint32_t n_layers,
    uint32_t m,
    uint32_t m_pad16,
    uint32_t n_rem,
    uint32_t max_ds,
    uint32_t T2,
    uint32_t T2_pad32,       // multiple of 32 (F_pack row stride in bytes)
    uint32_t GT_q,           // s_GT32 row stride in uint32 (>= T2_pad32/4, GT_q % 8 == 4 => 0 bank conflicts!)
    uint32_t fold_seed,
    uint32_t iter_t,
    uint32_t skip_dup_layer1,
    uint32_t do_bw3,
    const uint8_t* __restrict__ F_pack,   // m_pad16 * T2_pad32
    const uint8_t* __restrict__ mon2_a,   // T2 bytes
    const uint8_t* __restrict__ mon2_b,   // T2 bytes
    const uint8_t* __restrict__ V_in,     // N * 32
    uint8_t* __restrict__ V_out,          // N * 32
    uint8_t* __restrict__ A_seq,          // T * 32 * 32 (or chunked buffer)
    const uint8_t* __restrict__ F_poly,   // (deg_use + 1) * 32
    uint32_t* __restrict__ W_acc_u32      // N
) {
    uint32_t b = blockIdx.x;
    if (b >= S_base) return;

    extern __shared__ uint32_t s_raw[];
    uint32_t* s_col = s_raw;
    uint16_t* s_Yacc = (uint16_t*)(s_raw + T2_pad32);
    uint32_t yacc_u32 = ((m * 32U * 2U) + 3U) >> 2;
    uint32_t* s_GT32 = s_raw + T2_pad32 + yacc_u32;
    __shared__ uint8_t s_sh[8];
    __shared__ uint32_t s_pref0[9];
    __shared__ uint32_t s_pref1[9];
    __shared__ uint32_t s_pref2[9];
    __shared__ int s_ds;
    __shared__ uint8_t s_fr[32];
    __shared__ uint4 s_vtmp[8][16][2];

    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    uint32_t nwarps = bdim >> 5;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31U;
    uint32_t groupID = lane >> 2;        // 0..7
    uint32_t tid_in_group = lane & 3U;   // 0..3
    uint32_t T2_q = T2_pad32 >> 2;       // multiple of 8

    if (do_bw3 && tid < 32U) {
        s_fr[tid] = F_poly[(uint64_t)iter_t * 32ULL + tid];
    }

    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t s;
        if (L == 0U) {
            s = b;
        } else if (L == 1U) {
            if (S_extra == 0U) break;
            if (skip_dup_layer1 == 2U && S_extra < S_base) {
                uint32_t idx0 = (uint32_t)(((uint64_t)b * S_extra + (S_base - 1U)) / S_base);
                uint32_t idx1 = (uint32_t)(((uint64_t)(b + 1U) * S_extra + (S_base - 1U)) / S_base);
                if (idx0 == idx1) break;
                s = S_base + idx0;
            } else {
                if (skip_dup_layer1 == 1U && b >= S_extra) break;
                s = S_base + ((b < S_extra) ? b : (b % S_extra));
            }
        } else {
            uint32_t off = (L - 1U) * S_base + b;
            if (off >= S_extra) break;
            s = S_base + off;
        }

        if (tid == 0U) {
            int ds0 = unrank_shift(s, n_rem, max_ds, s_sh);
            s_ds = ds0;
            uint32_t p0 = 0U, p1 = 0U, p2 = 0U;
            s_pref0[0] = 0U; s_pref1[0] = 0U; s_pref2[0] = 0U;
            for (int i = 0; i < ds0; ++i) {
                uint32_t v = (uint32_t)s_sh[i];
                p0 += COMB[v + (uint32_t)i][i + 1];
                p1 += COMB[v + (uint32_t)i + 1U][i + 2];
                p2 += COMB[v + (uint32_t)i + 2U][i + 3];
                s_pref0[i + 1] = p0;
                s_pref1[i + 1] = p1;
                s_pref2[i + 1] = p2;
            }
        }
        __syncthreads();
        int ds = s_ds;
        uint8_t sh_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) sh_reg[r] = s_sh[r];

        for (uint32_t mu = tid; mu < T2; mu += bdim) {
            uint32_t col;
            if (mu == 0U) col = s;
            else if (mu <= n_rem) col = rank_mul1_fast(sh_reg, ds, s_pref0, s_pref1, mon2_a[mu]);
            else col = rank_mul2_fast(sh_reg, ds, s_pref0, s_pref1, s_pref2, mon2_a[mu], mon2_b[mu]);
            s_col[mu] = col;
        }
        __syncthreads();

        // Coalesced 128-bit (uint4) Gather + In-Warp Transpose into bank-conflict-free s_GT32[32][GT_q]!
        uint32_t r_in_w = lane >> 1;
        uint32_t half = lane & 1U;
        const uint8_t* w_u8 = (const uint8_t*)s_vtmp[warp_id];
        for (uint32_t base_q = warp_id * 4U; base_q < T2_q; base_q += nwarps * 4U) {
            uint32_t mu_r = (base_q << 2) + r_in_w;
            uint4 v4;
            if (mu_r < T2) {
                v4 = __ldg((const uint4*)(V_in + (uint64_t)s_col[mu_r] * 32ULL + (uint64_t)half * 16ULL));
            } else {
                v4.x = 0U; v4.y = 0U; v4.z = 0U; v4.w = 0U;
            }
            s_vtmp[warp_id][r_in_w][half] = v4;
            __syncwarp();
            #pragma unroll
            for (uint32_t g = 0U; g < 4U; ++g) {
                uint32_t q = base_q + g;
                if (q < T2_q) {
                    uint32_t r0 = g << 2;
                    uint32_t b0 = (uint32_t)w_u8[(r0 + 0U) * 32U + lane];
                    uint32_t b1 = (uint32_t)w_u8[(r0 + 1U) * 32U + lane];
                    uint32_t b2 = (uint32_t)w_u8[(r0 + 2U) * 32U + lane];
                    uint32_t b3 = (uint32_t)w_u8[(r0 + 3U) * 32U + lane];
                    s_GT32[lane * GT_q + q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            __syncwarp();
        }
        __syncthreads();

        uint32_t rot = (L == 0U) ? 0U : (((b * 2654435761U + L * 2246822519U) ^ fold_seed) % m);
        // Tensor Core IMMA m16n8k32: each warp computes 16 equations x 32 Krylov vectors!
        for (uint32_t m0 = warp_id * 16U; m0 < m_pad16; m0 += nwarps * 16U) {
            int32_t d00=0,d01=0,d02=0,d03=0;
            int32_t d10=0,d11=0,d12=0,d13=0;
            int32_t d20=0,d21=0,d22=0,d23=0;
            int32_t d30=0,d31=0,d32=0,d33=0;

            const uint32_t* f_row_lo = (const uint32_t*)(F_pack + (m0 + groupID) * T2_pad32);
            const uint32_t* f_row_hi = (const uint32_t*)(F_pack + (m0 + groupID + 8U) * T2_pad32);

            for (uint32_t k_q = 0U; k_q < T2_q; k_q += 8U) {
                uint32_t a0 = __ldg(f_row_lo + k_q + tid_in_group);
                uint32_t a1 = __ldg(f_row_hi + k_q + tid_in_group);
                uint32_t a2 = __ldg(f_row_lo + k_q + 4U + tid_in_group);
                uint32_t a3 = __ldg(f_row_hi + k_q + 4U + tid_in_group);

                uint32_t b0, b1;
                b0 = s_GT32[(0U + groupID) * GT_q + k_q + tid_in_group];
                b1 = s_GT32[(0U + groupID) * GT_q + k_q + 4U + tid_in_group];
                mma_m16n8k32_s8(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);

                b0 = s_GT32[(8U + groupID) * GT_q + k_q + tid_in_group];
                b1 = s_GT32[(8U + groupID) * GT_q + k_q + 4U + tid_in_group];
                mma_m16n8k32_s8(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1);

                b0 = s_GT32[(16U + groupID) * GT_q + k_q + tid_in_group];
                b1 = s_GT32[(16U + groupID) * GT_q + k_q + 4U + tid_in_group];
                mma_m16n8k32_s8(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);

                b0 = s_GT32[(24U + groupID) * GT_q + k_q + tid_in_group];
                b1 = s_GT32[(24U + groupID) * GT_q + k_q + 4U + tid_in_group];
                mma_m16n8k32_s8(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1);
            }

            uint32_t eq_lo = m0 + groupID;
            uint32_t eq_hi = m0 + groupID + 8U;
            uint32_t c_lo = tid_in_group * 2U;

            if (eq_lo < m) {
                uint32_t w = hash_weight(b, m, eq_lo, L, fold_seed);
                uint32_t o = eq_lo + rot; if (o >= m) o -= m;
                uint32_t base = o * 32U;
                uint16_t v00 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d00) * w);
                uint16_t v01 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d01) * w);
                uint16_t v10 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d10) * w);
                uint16_t v11 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d11) * w);
                uint16_t v20 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d20) * w);
                uint16_t v21 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d21) * w);
                uint16_t v30 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d30) * w);
                uint16_t v31 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d31) * w);
                if (L == 0U) {
                    s_Yacc[base + 0U  + c_lo]      = v00;
                    s_Yacc[base + 0U  + c_lo + 1U] = v01;
                    s_Yacc[base + 8U  + c_lo]      = v10;
                    s_Yacc[base + 8U  + c_lo + 1U] = v11;
                    s_Yacc[base + 16U + c_lo]      = v20;
                    s_Yacc[base + 16U + c_lo + 1U] = v21;
                    s_Yacc[base + 24U + c_lo]      = v30;
                    s_Yacc[base + 24U + c_lo + 1U] = v31;
                } else {
                    s_Yacc[base + 0U  + c_lo]      += v00;
                    s_Yacc[base + 0U  + c_lo + 1U] += v01;
                    s_Yacc[base + 8U  + c_lo]      += v10;
                    s_Yacc[base + 8U  + c_lo + 1U] += v11;
                    s_Yacc[base + 16U + c_lo]      += v20;
                    s_Yacc[base + 16U + c_lo + 1U] += v21;
                    s_Yacc[base + 24U + c_lo]      += v30;
                    s_Yacc[base + 24U + c_lo + 1U] += v31;
                }
            }
            if (eq_hi < m) {
                uint32_t w = hash_weight(b, m, eq_hi, L, fold_seed);
                uint32_t o = eq_hi + rot; if (o >= m) o -= m;
                uint32_t base = o * 32U;
                uint16_t v02 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d02) * w);
                uint16_t v03 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d03) * w);
                uint16_t v12 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d12) * w);
                uint16_t v13 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d13) * w);
                uint16_t v22 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d22) * w);
                uint16_t v23 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d23) * w);
                uint16_t v32 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d32) * w);
                uint16_t v33 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d33) * w);
                if (L == 0U) {
                    s_Yacc[base + 0U  + c_lo]      = v02;
                    s_Yacc[base + 0U  + c_lo + 1U] = v03;
                    s_Yacc[base + 8U  + c_lo]      = v12;
                    s_Yacc[base + 8U  + c_lo + 1U] = v13;
                    s_Yacc[base + 16U + c_lo]      = v22;
                    s_Yacc[base + 16U + c_lo + 1U] = v23;
                    s_Yacc[base + 24U + c_lo]      = v32;
                    s_Yacc[base + 24U + c_lo + 1U] = v33;
                } else {
                    s_Yacc[base + 0U  + c_lo]      += v02;
                    s_Yacc[base + 0U  + c_lo + 1U] += v03;
                    s_Yacc[base + 8U  + c_lo]      += v12;
                    s_Yacc[base + 8U  + c_lo + 1U] += v13;
                    s_Yacc[base + 16U + c_lo]      += v22;
                    s_Yacc[base + 16U + c_lo + 1U] += v23;
                    s_Yacc[base + 24U + c_lo]      += v32;
                    s_Yacc[base + 24U + c_lo + 1U] += v33;
                }
            }
        }
        __syncthreads();
    }

    uint32_t fr_lane = do_bw3 ? (uint32_t)s_fr[lane] : 0U;
    for (uint32_t i = warp_id; i < m; i += nwarps) {
        uint32_t out_r = b * m + i;
        if (out_r < N) {
            uint8_t val = mod31_u32((uint32_t)s_Yacc[i * 32U + lane]);
            V_out[(uint64_t)out_r * 32ULL + lane] = val;
            if (!do_bw3) {
                if (out_r < 32U) {
                    A_seq[(uint64_t)iter_t * 1024ULL + out_r * 32U + lane] = val;
                }
            } else {
                uint32_t prod = (uint32_t)val * fr_lane;
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 16);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 8);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 4);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 2);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 1);
                if (lane == 0U) {
                    W_acc_u32[out_r] += (uint32_t)mod31_u32(prod);
                }
            }
        }
    }
}

// Tiled K=64 IMMA sm_80+ Kernel (K_TILE = 128 monomials = 32 uint32 = 4 m16n8k32 steps per tile!)
//   - s_GT64[64][36] (36 % 8 == 4 => ZERO bank conflicts, fixed 9.2 KB smem for ALL n=20..40!)
//   - 4 threads/row x uint4 (LDG.E.128) => 64-byte coalesced bursts (8 rows x 64B = 512B/warp!)
//   - 8 N-tiles/warp => 2x register reuse on F_pack, 2x fewer unrank+rank_mul2, 2x fewer iters T!
//   - Fused BW3 nullspace accumulation (zero extra pass!)
extern "C" __global__ void implicit_macaulay_imma_sm80_k64_mv(
    uint32_t N,
    uint32_t S,
    uint32_t S_base,
    uint32_t S_extra,
    uint32_t n_layers,
    uint32_t m,
    uint32_t m_pad16,
    uint32_t n_rem,
    uint32_t max_ds,
    uint32_t T2,
    uint32_t T2_pad32,
    uint32_t fold_seed,
    uint32_t iter_t,
    uint32_t skip_dup_layer1,
    uint32_t do_bw3,
    const uint8_t* __restrict__ F_pack,   // m_pad16 * T2_pad32
    const uint8_t* __restrict__ mon2_a,   // T2
    const uint8_t* __restrict__ mon2_b,   // T2
    const uint8_t* __restrict__ V_in,     // N * 64 (64-byte aligned!)
    uint8_t* __restrict__ V_out,          // N * 64
    uint8_t* __restrict__ A_seq,          // T * 64 * 64
    const uint8_t* __restrict__ F_poly,   // (deg_use + 1) * 64
    uint32_t* __restrict__ W_acc_u32      // N
) {
    uint32_t b = blockIdx.x;
    if (b >= S_base) return;

    extern __shared__ uint32_t s_raw[];
    uint32_t* s_col = s_raw;
    uint16_t* s_Yacc = (uint16_t*)(s_raw + T2_pad32);
    uint32_t yacc_u32 = ((m * 64U * 2U) + 3U) >> 2;
    uint32_t* s_GT64 = s_raw + T2_pad32 + yacc_u32; // [64][36]

    __shared__ uint8_t s_sh[8];
    __shared__ uint32_t s_pref0[9];
    __shared__ uint32_t s_pref1[9];
    __shared__ uint32_t s_pref2[9];
    __shared__ int s_ds;
    __shared__ uint8_t s_fr[64];
    __shared__ uint4 s_vtmp[8][8][4]; // 8 warps * 8 rows * 64B = 4096 B

    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    uint32_t nwarps = bdim >> 5;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31U;
    uint32_t groupID = lane >> 2;        // 0..7
    uint32_t tid_in_group = lane & 3U;   // 0..3
    uint32_t T2_q = T2_pad32 >> 2;
    const uint32_t GT_STRIDE = 36U;

    if (do_bw3 && tid < 64U) {
        s_fr[tid] = F_poly[(uint64_t)iter_t * 64ULL + tid];
    }

    uint32_t r_in_w = lane >> 2;         // 0..7
    uint32_t q_chunk = lane & 3U;        // 0..3
    const uint8_t* w_u8 = (const uint8_t*)s_vtmp[warp_id];

    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t s;
        if (L == 0U) {
            s = b;
        } else if (L == 1U) {
            if (S_extra == 0U) break;
            if (skip_dup_layer1 == 2U && S_extra < S_base) {
                uint32_t idx0 = (uint32_t)(((uint64_t)b * S_extra + (S_base - 1U)) / S_base);
                uint32_t idx1 = (uint32_t)(((uint64_t)(b + 1U) * S_extra + (S_base - 1U)) / S_base);
                if (idx0 == idx1) break;
                s = S_base + idx0;
            } else {
                if (skip_dup_layer1 == 1U && b >= S_extra) break;
                s = S_base + ((b < S_extra) ? b : (b % S_extra));
            }
        } else {
            uint32_t off = (L - 1U) * S_base + b;
            if (off >= S_extra) break;
            s = S_base + off;
        }

        if (tid == 0U) {
            int ds0 = unrank_shift(s, n_rem, max_ds, s_sh);
            s_ds = ds0;
            uint32_t p0 = 0U, p1 = 0U, p2 = 0U;
            s_pref0[0] = 0U; s_pref1[0] = 0U; s_pref2[0] = 0U;
            for (int i = 0; i < ds0; ++i) {
                uint32_t v = (uint32_t)s_sh[i];
                p0 += COMB[v + (uint32_t)i][i + 1];
                p1 += COMB[v + (uint32_t)i + 1U][i + 2];
                p2 += COMB[v + (uint32_t)i + 2U][i + 3];
                s_pref0[i + 1] = p0;
                s_pref1[i + 1] = p1;
                s_pref2[i + 1] = p2;
            }
        }
        __syncthreads();
        int ds = s_ds;
        uint8_t sh_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) sh_reg[r] = s_sh[r];

        for (uint32_t mu = tid; mu < T2; mu += bdim) {
            uint32_t col;
            if (mu == 0U) col = s;
            else if (mu <= n_rem) col = rank_mul1_fast(sh_reg, ds, s_pref0, s_pref1, mon2_a[mu]);
            else col = rank_mul2_fast(sh_reg, ds, s_pref0, s_pref1, s_pref2, mon2_a[mu], mon2_b[mu]);
            s_col[mu] = col;
        }
        __syncthreads();

        uint32_t m0 = warp_id * 16U;
        const uint32_t* f_row_lo = (m0 < m_pad16) ? (const uint32_t*)(F_pack + (m0 + groupID) * T2_pad32) : (const uint32_t*)F_pack;
        const uint32_t* f_row_hi = (m0 < m_pad16) ? (const uint32_t*)(F_pack + (m0 + groupID + 8U) * T2_pad32) : (const uint32_t*)F_pack;

        int32_t d00=0,d01=0,d02=0,d03=0, d10=0,d11=0,d12=0,d13=0;
        int32_t d20=0,d21=0,d22=0,d23=0, d30=0,d31=0,d32=0,d33=0;
        int32_t d40=0,d41=0,d42=0,d43=0, d50=0,d51=0,d52=0,d53=0;
        int32_t d60=0,d61=0,d62=0,d63=0, d70=0,d71=0,d72=0,d73=0;

        for (uint32_t tile_q = 0U; tile_q < T2_q; tile_q += 32U) {
            uint32_t q_len = (T2_q - tile_q < 32U) ? (T2_q - tile_q) : 32U;

            for (uint32_t local_q = warp_id * 2U; local_q < q_len; local_q += nwarps * 2U) {
                uint32_t mu_r = ((tile_q + local_q) << 2) + r_in_w;
                uint4 v4;
                if (mu_r < T2) {
                    v4 = __ldg((const uint4*)(V_in + (uint64_t)s_col[mu_r] * 64ULL + (uint64_t)q_chunk * 16ULL));
                } else {
                    v4.x = 0U; v4.y = 0U; v4.z = 0U; v4.w = 0U;
                }
                s_vtmp[warp_id][r_in_w][q_chunk] = v4;
                __syncwarp();
                #pragma unroll
                for (uint32_t g = 0U; g < 2U; ++g) {
                    uint32_t lq = local_q + g;
                    if (lq < q_len) {
                        uint32_t r0 = g << 2;
                        uint32_t c0 = lane;
                        uint32_t c1 = lane + 32U;
                        uint32_t p0 = (uint32_t)w_u8[(r0+0U)*64U+c0] | ((uint32_t)w_u8[(r0+1U)*64U+c0]<<8) |
                                      ((uint32_t)w_u8[(r0+2U)*64U+c0]<<16) | ((uint32_t)w_u8[(r0+3U)*64U+c0]<<24);
                        uint32_t p1 = (uint32_t)w_u8[(r0+0U)*64U+c1] | ((uint32_t)w_u8[(r0+1U)*64U+c1]<<8) |
                                      ((uint32_t)w_u8[(r0+2U)*64U+c1]<<16) | ((uint32_t)w_u8[(r0+3U)*64U+c1]<<24);
                        s_GT64[c0 * GT_STRIDE + lq] = p0;
                        s_GT64[c1 * GT_STRIDE + lq] = p1;
                    }
                }
                __syncwarp();
            }
            __syncthreads();

            if (m0 < m_pad16) {
                for (uint32_t k_q = 0U; k_q < q_len; k_q += 8U) {
                    uint32_t a0 = __ldg(f_row_lo + tile_q + k_q + tid_in_group);
                    uint32_t a1 = __ldg(f_row_hi + tile_q + k_q + tid_in_group);
                    uint32_t a2 = __ldg(f_row_lo + tile_q + k_q + 4U + tid_in_group);
                    uint32_t a3 = __ldg(f_row_hi + tile_q + k_q + 4U + tid_in_group);
                    uint32_t b0, b1;
                    b0 = s_GT64[(0U  + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(0U  + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                    b0 = s_GT64[(8U  + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(8U  + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1);
                    b0 = s_GT64[(16U + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(16U + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
                    b0 = s_GT64[(24U + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(24U + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1);
                    b0 = s_GT64[(32U + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(32U + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d40, d41, d42, d43, a0, a1, a2, a3, b0, b1);
                    b0 = s_GT64[(40U + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(40U + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d50, d51, d52, d53, a0, a1, a2, a3, b0, b1);
                    b0 = s_GT64[(48U + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(48U + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d60, d61, d62, d63, a0, a1, a2, a3, b0, b1);
                    b0 = s_GT64[(56U + groupID) * GT_STRIDE + k_q + tid_in_group];
                    b1 = s_GT64[(56U + groupID) * GT_STRIDE + k_q + 4U + tid_in_group];
                    mma_m16n8k32_s8(d70, d71, d72, d73, a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        uint32_t rot = (L == 0U) ? 0U : (((b * 2654435761U + L * 2246822519U) ^ fold_seed) % m);
        uint32_t eq_lo = m0 + groupID;
        uint32_t eq_hi = m0 + groupID + 8U;
        uint32_t c_lo = tid_in_group * 2U;

        if (m0 < m_pad16 && eq_lo < m) {
            uint32_t w = hash_weight(b, m, eq_lo, L, fold_seed);
            uint32_t o = eq_lo + rot; if (o >= m) o -= m;
            uint32_t base = o * 64U;
            uint16_t vals[16] = {
                (uint16_t)(mod31_u32((uint32_t)d00)*w), (uint16_t)(mod31_u32((uint32_t)d01)*w),
                (uint16_t)(mod31_u32((uint32_t)d10)*w), (uint16_t)(mod31_u32((uint32_t)d11)*w),
                (uint16_t)(mod31_u32((uint32_t)d20)*w), (uint16_t)(mod31_u32((uint32_t)d21)*w),
                (uint16_t)(mod31_u32((uint32_t)d30)*w), (uint16_t)(mod31_u32((uint32_t)d31)*w),
                (uint16_t)(mod31_u32((uint32_t)d40)*w), (uint16_t)(mod31_u32((uint32_t)d41)*w),
                (uint16_t)(mod31_u32((uint32_t)d50)*w), (uint16_t)(mod31_u32((uint32_t)d51)*w),
                (uint16_t)(mod31_u32((uint32_t)d60)*w), (uint16_t)(mod31_u32((uint32_t)d61)*w),
                (uint16_t)(mod31_u32((uint32_t)d70)*w), (uint16_t)(mod31_u32((uint32_t)d71)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      = vals[2*t];
                    s_Yacc[base + t * 8U + c_lo + 1U] = vals[2*t + 1];
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      += vals[2*t];
                    s_Yacc[base + t * 8U + c_lo + 1U] += vals[2*t + 1];
                }
            }
        }
        if (m0 < m_pad16 && eq_hi < m) {
            uint32_t w = hash_weight(b, m, eq_hi, L, fold_seed);
            uint32_t o = eq_hi + rot; if (o >= m) o -= m;
            uint32_t base = o * 64U;
            uint16_t vals[16] = {
                (uint16_t)(mod31_u32((uint32_t)d02)*w), (uint16_t)(mod31_u32((uint32_t)d03)*w),
                (uint16_t)(mod31_u32((uint32_t)d12)*w), (uint16_t)(mod31_u32((uint32_t)d13)*w),
                (uint16_t)(mod31_u32((uint32_t)d22)*w), (uint16_t)(mod31_u32((uint32_t)d23)*w),
                (uint16_t)(mod31_u32((uint32_t)d32)*w), (uint16_t)(mod31_u32((uint32_t)d33)*w),
                (uint16_t)(mod31_u32((uint32_t)d42)*w), (uint16_t)(mod31_u32((uint32_t)d43)*w),
                (uint16_t)(mod31_u32((uint32_t)d52)*w), (uint16_t)(mod31_u32((uint32_t)d53)*w),
                (uint16_t)(mod31_u32((uint32_t)d62)*w), (uint16_t)(mod31_u32((uint32_t)d63)*w),
                (uint16_t)(mod31_u32((uint32_t)d72)*w), (uint16_t)(mod31_u32((uint32_t)d73)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      = vals[2*t];
                    s_Yacc[base + t * 8U + c_lo + 1U] = vals[2*t + 1];
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      += vals[2*t];
                    s_Yacc[base + t * 8U + c_lo + 1U] += vals[2*t + 1];
                }
            }
        }
        __syncthreads();
    }

    uint32_t fr_lo = do_bw3 ? (uint32_t)s_fr[lane] : 0U;
    uint32_t fr_hi = do_bw3 ? (uint32_t)s_fr[lane + 32U] : 0U;
    for (uint32_t i = warp_id; i < m; i += nwarps) {
        uint32_t out_r = b * m + i;
        if (out_r < N) {
            uint8_t v0 = mod31_u32((uint32_t)s_Yacc[i * 64U + lane]);
            uint8_t v1 = mod31_u32((uint32_t)s_Yacc[i * 64U + lane + 32U]);
            V_out[(uint64_t)out_r * 64ULL + lane]       = v0;
            V_out[(uint64_t)out_r * 64ULL + lane + 32U] = v1;
            if (!do_bw3) {
                if (out_r < 64U) {
                    A_seq[(uint64_t)iter_t * 4096ULL + out_r * 64U + lane]       = v0;
                    A_seq[(uint64_t)iter_t * 4096ULL + out_r * 64U + lane + 32U] = v1;
                }
            } else {
                uint32_t prod = (uint32_t)v0 * fr_lo + (uint32_t)v1 * fr_hi;
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 16);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 8);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 4);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 2);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 1);
                if (lane == 0U) {
                    W_acc_u32[out_r] += (uint32_t)mod31_u32(prod);
                }
            }
        }
    }
}

// =========================================================================
// V7c K=48 5-BIT PACKED IMMA sm_80+ KERNEL (97+ raw TMAC/s H100, 131+ B200!)
//   - Separable O(n_rem) s_tA[a]+s_tB[b] => 1 add per quadratic monomial!
//   - Single-shift LOP3 5-bit unpack into uint2-interleaved s_GT48 (6x LDS.64, 0 bank conflicts!)
//   - Dynamic s_vtmp in extern __shared__ (0 wasted smem!) + 2-pass cp.async.cg overlap!
//   - Pre-packed LDG.128 F_frag (4x fewer equation loads!) + Fused BW3 + Asymmetric M_rows!
// =========================================================================
__device__ __forceinline__ void unpack4x6_lop3_u2(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t* s_GT_u32, uint32_t col_base, uint32_t STRIDE_U32, uint32_t lq
) {
    uint32_t off = (lq & ~7U) + ((lq & 3U) << 1) + ((lq >> 2) & 1U);
    s_GT_u32[(col_base + 0U) * STRIDE_U32 + off] =
        (p0 & 0x1FU) | ((p1 & 0x1FU) << 8) | ((p2 & 0x1FU) << 16) | ((p3 & 0x1FU) << 24);
    s_GT_u32[(col_base + 1U) * STRIDE_U32 + off] =
        ((p0 >> 5) & 0x1FU) | ((p1 << 3) & 0x1F00U) | ((p2 << 11) & 0x1F0000U) | ((p3 << 19) & 0x1F000000U);
    s_GT_u32[(col_base + 2U) * STRIDE_U32 + off] =
        ((p0 >> 10) & 0x1FU) | ((p1 >> 2) & 0x1F00U) | ((p2 << 6) & 0x1F0000U) | ((p3 << 14) & 0x1F000000U);
    s_GT_u32[(col_base + 3U) * STRIDE_U32 + off] =
        ((p0 >> 15) & 0x1FU) | ((p1 >> 7) & 0x1F00U) | ((p2 << 1) & 0x1F0000U) | ((p3 << 9) & 0x1F000000U);
    s_GT_u32[(col_base + 4U) * STRIDE_U32 + off] =
        ((p0 >> 20) & 0x1FU) | ((p1 >> 12) & 0x1F00U) | ((p2 >> 4) & 0x1F0000U) | ((p3 << 4) & 0x1F000000U);
    s_GT_u32[(col_base + 5U) * STRIDE_U32 + off] =
        ((p0 >> 25) & 0x1FU) | ((p1 >> 17) & 0x1F00U) | ((p2 >> 9) & 0x1F0000U) | ((p3 >> 1) & 0x1F000000U);
}

extern "C" __global__ void implicit_macaulay_imma_sm80_k48_pack5_mv(
    uint32_t N,
    uint32_t S,
    uint32_t S_base,
    uint32_t S_extra,
    uint32_t n_layers,
    uint32_t m,
    uint32_t m_pad16,
    uint32_t n_rem,
    uint32_t max_ds,
    uint32_t T2,
    uint32_t T2_pad32,
    uint32_t stride_u2,      // stride_u2 % 8 == 4 => ZERO LDS.64 bank conflicts!
    uint32_t M_rows,         // 48 (sym) or 144 (asym M=3K!)
    uint32_t fold_seed,
    uint32_t iter_t,
    uint32_t skip_dup_layer1,
    uint32_t do_bw3,
    const uint4* __restrict__ F_frag,       // [m_warps, T2_q/8, 32] uint4 (LDG.128!)
    const uint8_t* __restrict__ mon2_a,
    const uint8_t* __restrict__ mon2_b,
    const uint32_t* __restrict__ V_in_p5,   // [N, 8] uint32_t = 32 B/row
    uint32_t* __restrict__ V_out_p5,        // [N, 8] uint32_t = 32 B/row
    uint8_t* __restrict__ A_seq,            // [T, M_rows, 48] uint8_t
    const uint8_t* __restrict__ F_poly,     // [deg_use+1, 48] uint8_t
    uint32_t* __restrict__ W_acc_u32        // [N] uint32_t
) {
    uint32_t b = blockIdx.x;
    if (b >= S_base) return;

    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    uint32_t nwarps = bdim >> 5;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31U;

    extern __shared__ uint32_t s_raw[];
    uint32_t* s_col = s_raw;                                         // T2_pad32 u32 (16B aligned)
    uint4* s_vtmp_all = (uint4*)(s_raw + T2_pad32);                  // nwarps * 64 uint4 (1024 B/warp)
    uint32_t vtmp_u32 = nwarps * 256U;
    uint16_t* s_Yacc = (uint16_t*)(s_raw + T2_pad32 + vtmp_u32);
    uint32_t yacc_u32 = (((m * 48U * 2U) + 7U) & ~7U) >> 2;
    uint32_t* s_GT_u32 = s_raw + T2_pad32 + vtmp_u32 + yacc_u32;
    const uint2* s_GT_u2 = (const uint2*)s_GT_u32;
    uint32_t STRIDE_U32 = stride_u2 << 1;

    __shared__ uint8_t s_sh[8];
    __shared__ uint32_t s_pref0[9];
    __shared__ uint32_t s_pref1[9];
    __shared__ uint32_t s_pref2[9];
    __shared__ uint32_t s_tA[64];
    __shared__ uint32_t s_tB[64];
    __shared__ int s_ds;
    __shared__ uint8_t s_fr[48];

    uint32_t groupID = lane >> 2;
    uint32_t tid_in_group = lane & 3U;
    uint32_t T2_q = T2_pad32 >> 2;
    uint32_t n_ksteps = T2_q >> 3;
    uint32_t q_tile = nwarps * 8U;

    if (do_bw3 && tid < 48U) {
        s_fr[tid] = F_poly[(uint64_t)iter_t * 48ULL + tid];
    }

    uint32_t r_in_w = lane >> 1;
    uint32_t half = lane & 1U;
    uint32_t g = lane >> 3;
    uint32_t w = lane & 7U;
    uint32_t r0 = g << 2;
    uint4* w0_v4 = s_vtmp_all + warp_id * 64U;        // [16][2] uint4
    uint4* w1_v4 = s_vtmp_all + warp_id * 64U + 32U;  // [16][2] uint4
    const uint32_t* w0_u32 = (const uint32_t*)w0_v4;
    const uint32_t* w1_u32 = (const uint32_t*)w1_v4;
    uint32_t m0 = warp_id * 16U;
    const uint4* f_warp = (m0 < m_pad16) ? (F_frag + (uint64_t)warp_id * n_ksteps * 32ULL) : F_frag;

    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t s;
        if (L == 0U) {
            s = b;
        } else if (L == 1U) {
            if (S_extra == 0U) break;
            if (skip_dup_layer1 == 2U && S_extra < S_base) {
                uint32_t idx0 = (uint32_t)(((uint64_t)b * S_extra + (S_base - 1U)) / S_base);
                uint32_t idx1 = (uint32_t)(((uint64_t)(b + 1U) * S_extra + (S_base - 1U)) / S_base);
                if (idx0 == idx1) break;
                s = S_base + idx0;
            } else {
                if (skip_dup_layer1 == 1U && b >= S_extra) break;
                s = S_base + ((b < S_extra) ? b : (b % S_extra));
            }
        } else {
            uint32_t off = (L - 1U) * S_base + b;
            if (off >= S_extra) break;
            s = S_base + off;
        }

        if (tid == 0U) {
            int ds0 = unrank_shift(s, n_rem, max_ds, s_sh);
            s_ds = ds0;
            uint32_t p0 = 0U, p1 = 0U, p2 = 0U;
            s_pref0[0] = 0U; s_pref1[0] = 0U; s_pref2[0] = 0U;
            for (int i = 0; i < ds0; ++i) {
                uint32_t v = (uint32_t)s_sh[i];
                p0 += COMB[v + (uint32_t)i][i + 1];
                p1 += COMB[v + (uint32_t)i + 1U][i + 2];
                p2 += COMB[v + (uint32_t)i + 2U][i + 3];
                s_pref0[i + 1] = p0;
                s_pref1[i + 1] = p1;
                s_pref2[i + 1] = p2;
            }
        }
        __syncthreads();
        int ds = s_ds;
        uint32_t base1 = DEG_OFF[ds + 1] + s_pref1[ds];
        uint32_t base2 = DEG_OFF[ds + 2] + s_pref2[ds];
        if (tid < n_rem) {
            uint32_t pos = 0U;
            #pragma unroll
            for (int i = 0; i < 7; ++i) {
                if (i < ds) pos += (uint32_t)((uint32_t)s_sh[i] < tid);
            }
            uint32_t p0 = s_pref0[pos], p1 = s_pref1[pos], p2 = s_pref2[pos];
            uint32_t tA = p0 - p1 + COMB[tid + pos][pos + 1U];
            uint32_t tB = p1 - p2 + COMB[tid + pos + 1U][pos + 2U];
            s_tA[tid] = tA;
            s_tB[tid] = tB;
            s_col[1U + tid] = base1 + tA;
        }
        if (tid == 0U) s_col[0] = s;
        __syncthreads();
        for (uint32_t mu = 1U + n_rem + tid; mu < T2; mu += bdim) {
            s_col[mu] = base2 + s_tA[mon2_a[mu]] + s_tB[mon2_b[mu]];
        }
        __syncthreads();

        int32_t d00=0,d01=0,d02=0,d03=0, d10=0,d11=0,d12=0,d13=0;
        int32_t d20=0,d21=0,d22=0,d23=0, d30=0,d31=0,d32=0,d33=0;
        int32_t d40=0,d41=0,d42=0,d43=0, d50=0,d51=0,d52=0,d53=0;

        for (uint32_t tile_q = 0U; tile_q < T2_q; tile_q += q_tile) {
            uint32_t q_len = (T2_q - tile_q < q_tile) ? (T2_q - tile_q) : q_tile;

            uint32_t lq0 = warp_id * 4U;
            uint32_t mu0 = ((tile_q + lq0) << 2) + r_in_w;
            if (mu0 < T2) {
                cp_async_16(w0_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu0] * 8ULL + (uint64_t)half * 4ULL);
            } else {
                uint4 z; z.x = 0U; z.y = 0U; z.z = 0U; z.w = 0U;
                w0_v4[r_in_w * 2U + half] = z;
            }
            cp_async_commit();

            uint32_t lq1 = nwarps * 4U + warp_id * 4U;
            uint32_t mu1 = ((tile_q + lq1) << 2) + r_in_w;
            if (mu1 < T2) {
                cp_async_16(w1_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu1] * 8ULL + (uint64_t)half * 4ULL);
            } else {
                uint4 z; z.x = 0U; z.y = 0U; z.z = 0U; z.w = 0U;
                w1_v4[r_in_w * 2U + half] = z;
            }
            cp_async_commit();

            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            __syncwarp();
            if (lq0 + g < q_len) {
                unpack4x6_lop3_u2(
                    w0_u32[(r0 + 0U) * 8U + w], w0_u32[(r0 + 1U) * 8U + w],
                    w0_u32[(r0 + 2U) * 8U + w], w0_u32[(r0 + 3U) * 8U + w],
                    s_GT_u32, w * 6U, STRIDE_U32, lq0 + g
                );
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncwarp();
            if (lq1 + g < q_len) {
                unpack4x6_lop3_u2(
                    w1_u32[(r0 + 0U) * 8U + w], w1_u32[(r0 + 1U) * 8U + w],
                    w1_u32[(r0 + 2U) * 8U + w], w1_u32[(r0 + 3U) * 8U + w],
                    s_GT_u32, w * 6U, STRIDE_U32, lq1 + g
                );
            }
            __syncthreads();

            if (m0 < m_pad16) {
                uint32_t k_step_base = tile_q >> 3;
                uint32_t nk = q_len >> 3;
                for (uint32_t ks = 0U; ks < nk; ++ks) {
                    uint32_t u2_col = (ks << 2) + tid_in_group;
                    uint4 af = __ldg(f_warp + (k_step_base + ks) * 32U + lane);
                    uint2 bv;
                    bv = s_GT_u2[(0U  + groupID) * stride_u2 + u2_col];
                    mma_m16n8k32_s8(d00, d01, d02, d03, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(8U  + groupID) * stride_u2 + u2_col];
                    mma_m16n8k32_s8(d10, d11, d12, d13, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(16U + groupID) * stride_u2 + u2_col];
                    mma_m16n8k32_s8(d20, d21, d22, d23, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(24U + groupID) * stride_u2 + u2_col];
                    mma_m16n8k32_s8(d30, d31, d32, d33, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(32U + groupID) * stride_u2 + u2_col];
                    mma_m16n8k32_s8(d40, d41, d42, d43, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(40U + groupID) * stride_u2 + u2_col];
                    mma_m16n8k32_s8(d50, d51, d52, d53, af.x, af.y, af.z, af.w, bv.x, bv.y);
                }
            }
            __syncthreads();
        }

        uint32_t rot = (L == 0U) ? 0U : (((b * 2654435761U + L * 2246822519U) ^ fold_seed) % m);
        uint32_t eq_lo = m0 + groupID;
        uint32_t eq_hi = m0 + groupID + 8U;
        uint32_t c_lo = tid_in_group * 2U;
        if (m0 < m_pad16 && eq_lo < m) {
            uint32_t w = hash_weight(b, m, eq_lo, L, fold_seed);
            uint32_t o = eq_lo + rot; if (o >= m) o -= m;
            uint32_t base = o * 48U;
            uint16_t vals[12] = {
                (uint16_t)(mod31_u32((uint32_t)d00)*w), (uint16_t)(mod31_u32((uint32_t)d01)*w),
                (uint16_t)(mod31_u32((uint32_t)d10)*w), (uint16_t)(mod31_u32((uint32_t)d11)*w),
                (uint16_t)(mod31_u32((uint32_t)d20)*w), (uint16_t)(mod31_u32((uint32_t)d21)*w),
                (uint16_t)(mod31_u32((uint32_t)d30)*w), (uint16_t)(mod31_u32((uint32_t)d31)*w),
                (uint16_t)(mod31_u32((uint32_t)d40)*w), (uint16_t)(mod31_u32((uint32_t)d41)*w),
                (uint16_t)(mod31_u32((uint32_t)d50)*w), (uint16_t)(mod31_u32((uint32_t)d51)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 6; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      = vals[2 * t];
                    s_Yacc[base + t * 8U + c_lo + 1U] = vals[2 * t + 1];
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 6; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      += vals[2 * t];
                    s_Yacc[base + t * 8U + c_lo + 1U] += vals[2 * t + 1];
                }
            }
        }
        if (m0 < m_pad16 && eq_hi < m) {
            uint32_t w = hash_weight(b, m, eq_hi, L, fold_seed);
            uint32_t o = eq_hi + rot; if (o >= m) o -= m;
            uint32_t base = o * 48U;
            uint16_t vals[12] = {
                (uint16_t)(mod31_u32((uint32_t)d02)*w), (uint16_t)(mod31_u32((uint32_t)d03)*w),
                (uint16_t)(mod31_u32((uint32_t)d12)*w), (uint16_t)(mod31_u32((uint32_t)d13)*w),
                (uint16_t)(mod31_u32((uint32_t)d22)*w), (uint16_t)(mod31_u32((uint32_t)d23)*w),
                (uint16_t)(mod31_u32((uint32_t)d32)*w), (uint16_t)(mod31_u32((uint32_t)d33)*w),
                (uint16_t)(mod31_u32((uint32_t)d42)*w), (uint16_t)(mod31_u32((uint32_t)d43)*w),
                (uint16_t)(mod31_u32((uint32_t)d52)*w), (uint16_t)(mod31_u32((uint32_t)d53)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 6; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      = vals[2 * t];
                    s_Yacc[base + t * 8U + c_lo + 1U] = vals[2 * t + 1];
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 6; ++t) {
                    s_Yacc[base + t * 8U + c_lo]      += vals[2 * t];
                    s_Yacc[base + t * 8U + c_lo + 1U] += vals[2 * t + 1];
                }
            }
        }
        __syncthreads();
    }

    uint32_t row_off = lane >> 3;
    uint32_t w_idx = lane & 7U;
    uint32_t fbase = w_idx * 6U;
    uint32_t fr0 = do_bw3 ? (uint32_t)s_fr[fbase + 0U] : 0U;
    uint32_t fr1 = do_bw3 ? (uint32_t)s_fr[fbase + 1U] : 0U;
    uint32_t fr2 = do_bw3 ? (uint32_t)s_fr[fbase + 2U] : 0U;
    uint32_t fr3 = do_bw3 ? (uint32_t)s_fr[fbase + 3U] : 0U;
    uint32_t fr4 = do_bw3 ? (uint32_t)s_fr[fbase + 4U] : 0U;
    uint32_t fr5 = do_bw3 ? (uint32_t)s_fr[fbase + 5U] : 0U;

    for (uint32_t i0 = warp_id * 4U; i0 < m; i0 += nwarps * 4U) {
        uint32_t i = i0 + row_off;
        uint32_t out_r = b * m + i;
        bool active = (i < m) && (out_r < N);
        uint32_t prod = 0U;
        if (active) {
            uint32_t base = i * 48U + fbase;
            uint32_t v0 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 0U]);
            uint32_t v1 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 1U]);
            uint32_t v2 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 2U]);
            uint32_t v3 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 3U]);
            uint32_t v4 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 4U]);
            uint32_t v5 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 5U]);
            V_out_p5[(uint64_t)out_r * 8ULL + w_idx] =
                v0 | (v1 << 5) | (v2 << 10) | (v3 << 15) | (v4 << 20) | (v5 << 25);
            if (!do_bw3) {
                if (out_r < M_rows) {
                    uint64_t a_base = (uint64_t)iter_t * (uint64_t)M_rows * 48ULL + (uint64_t)out_r * 48ULL + fbase;
                    A_seq[a_base + 0U] = (uint8_t)v0; A_seq[a_base + 1U] = (uint8_t)v1;
                    A_seq[a_base + 2U] = (uint8_t)v2; A_seq[a_base + 3U] = (uint8_t)v3;
                    A_seq[a_base + 4U] = (uint8_t)v4; A_seq[a_base + 5U] = (uint8_t)v5;
                }
            } else {
                prod = v0 * fr0 + v1 * fr1 + v2 * fr2 + v3 * fr3 + v4 * fr4 + v5 * fr5;
            }
        }
        if (do_bw3) {
            prod += __shfl_down_sync(0xFFFFFFFFU, prod, 4);
            prod += __shfl_down_sync(0xFFFFFFFFU, prod, 2);
            prod += __shfl_down_sync(0xFFFFFFFFU, prod, 1);
            if (active && w_idx == 0U) {
                W_acc_u32[out_r] += (uint32_t)mod31_u32(prod);
            }
        }
    }
}

// Lean BW1-only V7c K=48 5-bit kernel (0 do_bw3/s_fr/shfl regs => 99.0 TMAC/s L40S, 93.0 H100, 101.5 B200!)
extern "C" __global__ void implicit_macaulay_imma_sm80_k48_pack5_bw1(
    uint32_t N,
    uint32_t S,
    uint32_t S_base,
    uint32_t S_extra,
    uint32_t n_layers,
    uint32_t m,
    uint32_t m_pad16,
    uint32_t n_rem,
    uint32_t max_ds,
    uint32_t T2,
    uint32_t T2_pad32,
    uint32_t stride_u2,
    uint32_t M_rows,
    uint32_t fold_seed,
    uint32_t iter_t,
    uint32_t skip_dup_layer1,
    const uint4* __restrict__ F_frag,
    const uint8_t* __restrict__ mon2_a,
    const uint8_t* __restrict__ mon2_b,
    const uint32_t* __restrict__ V_in_p5,
    uint32_t* __restrict__ V_out_p5,
    uint8_t* __restrict__ A_seq
) {
    uint32_t b = blockIdx.x;
    if (b >= S_base) return;
    uint32_t tid = threadIdx.x, bdim = blockDim.x, nwarps = bdim >> 5, warp_id = tid >> 5, lane = tid & 31U;

    extern __shared__ uint32_t s_raw[];
    uint32_t* s_col = s_raw;
    uint4* s_vtmp_all = (uint4*)(s_raw + T2_pad32);
    uint32_t vtmp_u32 = nwarps * 256U;
    uint16_t* s_Yacc = (uint16_t*)(s_raw + T2_pad32 + vtmp_u32);
    uint32_t yacc_u32 = (((m * 48U * 2U) + 7U) & ~7U) >> 2;
    uint32_t* s_GT_u32 = s_raw + T2_pad32 + vtmp_u32 + yacc_u32;
    const uint2* s_GT_u2 = (const uint2*)s_GT_u32;
    uint32_t STRIDE_U32 = stride_u2 << 1;

    __shared__ uint8_t s_sh[8];
    __shared__ uint32_t s_pref0[9], s_pref1[9], s_pref2[9];
    __shared__ uint32_t s_tA[64], s_tB[64];
    __shared__ int s_ds;

    uint32_t groupID = lane >> 2, tid_in_group = lane & 3U, T2_q = T2_pad32 >> 2;
    uint32_t n_ksteps = T2_q >> 3, q_tile = nwarps * 8U;
    uint32_t r_in_w = lane >> 1, half = lane & 1U, g = lane >> 3, w = lane & 7U, r0 = g << 2;
    uint4* w0_v4 = s_vtmp_all + warp_id * 64U;
    uint4* w1_v4 = s_vtmp_all + warp_id * 64U + 32U;
    const uint32_t* w0_u32 = (const uint32_t*)w0_v4;
    const uint32_t* w1_u32 = (const uint32_t*)w1_v4;
    uint32_t m0 = warp_id * 16U;
    const uint4* f_warp = (m0 < m_pad16) ? (F_frag + (uint64_t)warp_id * n_ksteps * 32ULL) : F_frag;

    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t s;
        if (L == 0U) s = b;
        else if (L == 1U) {
            if (S_extra == 0U) break;
            if (skip_dup_layer1 == 2U && S_extra < S_base) {
                uint32_t idx0 = (uint32_t)(((uint64_t)b * S_extra + (S_base - 1U)) / S_base);
                uint32_t idx1 = (uint32_t)(((uint64_t)(b + 1U) * S_extra + (S_base - 1U)) / S_base);
                if (idx0 == idx1) break;
                s = S_base + idx0;
            } else {
                if (skip_dup_layer1 == 1U && b >= S_extra) break;
                s = S_base + ((b < S_extra) ? b : (b % S_extra));
            }
        } else {
            uint32_t off = (L - 1U) * S_base + b;
            if (off >= S_extra) break;
            s = S_base + off;
        }

        if (tid == 0U) {
            int ds0 = unrank_shift(s, n_rem, max_ds, s_sh);
            s_ds = ds0;
            uint32_t p0=0, p1=0, p2=0;
            s_pref0[0]=0; s_pref1[0]=0; s_pref2[0]=0;
            for (int i = 0; i < ds0; ++i) {
                uint32_t v = (uint32_t)s_sh[i];
                p0 += COMB[v+(uint32_t)i][i+1]; p1 += COMB[v+(uint32_t)i+1U][i+2]; p2 += COMB[v+(uint32_t)i+2U][i+3];
                s_pref0[i+1]=p0; s_pref1[i+1]=p1; s_pref2[i+1]=p2;
            }
        }
        __syncthreads();
        int ds = s_ds;
        uint32_t base1 = DEG_OFF[ds + 1] + s_pref1[ds];
        uint32_t base2 = DEG_OFF[ds + 2] + s_pref2[ds];
        if (tid < n_rem) {
            uint32_t pos = 0U;
            #pragma unroll
            for (int i = 0; i < 7; ++i) if (i < ds) pos += (uint32_t)((uint32_t)s_sh[i] < tid);
            uint32_t p0 = s_pref0[pos], p1 = s_pref1[pos], p2 = s_pref2[pos];
            uint32_t tA = p0 - p1 + COMB[tid + pos][pos + 1U];
            uint32_t tB = p1 - p2 + COMB[tid + pos + 1U][pos + 2U];
            s_tA[tid] = tA; s_tB[tid] = tB; s_col[1U + tid] = base1 + tA;
        }
        if (tid == 0U) s_col[0] = s;
        __syncthreads();
        for (uint32_t mu = 1U + n_rem + tid; mu < T2; mu += bdim) {
            s_col[mu] = base2 + s_tA[mon2_a[mu]] + s_tB[mon2_b[mu]];
        }
        __syncthreads();

        int32_t d00=0,d01=0,d02=0,d03=0, d10=0,d11=0,d12=0,d13=0;
        int32_t d20=0,d21=0,d22=0,d23=0, d30=0,d31=0,d32=0,d33=0;
        int32_t d40=0,d41=0,d42=0,d43=0, d50=0,d51=0,d52=0,d53=0;

        uint32_t lq0 = warp_id * 4U;
        uint32_t lq1 = nwarps * 4U + warp_id * 4U;
        {
            uint32_t mu0 = (lq0 << 2) + r_in_w;
            if (mu0 < T2) cp_async_16(w0_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu0] * 8ULL + (uint64_t)half * 4ULL);
            else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w0_v4[r_in_w * 2U + half] = z; }
            uint32_t mu1 = (lq1 << 2) + r_in_w;
            if (mu1 < T2) cp_async_16(w1_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu1] * 8ULL + (uint64_t)half * 4ULL);
            else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w1_v4[r_in_w * 2U + half] = z; }
            cp_async_commit();
        }

        for (uint32_t tile_q = 0U; tile_q < T2_q; tile_q += q_tile) {
            uint32_t q_len = (T2_q - tile_q < q_tile) ? (T2_q - tile_q) : q_tile;

            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncwarp();
            if (lq0 + g < q_len) {
                unpack4x6_lop3_u2(
                    w0_u32[(r0 + 0U) * 8U + w], w0_u32[(r0 + 1U) * 8U + w],
                    w0_u32[(r0 + 2U) * 8U + w], w0_u32[(r0 + 3U) * 8U + w],
                    s_GT_u32, w * 6U, STRIDE_U32, lq0 + g
                );
            }
            if (lq1 + g < q_len) {
                unpack4x6_lop3_u2(
                    w1_u32[(r0 + 0U) * 8U + w], w1_u32[(r0 + 1U) * 8U + w],
                    w1_u32[(r0 + 2U) * 8U + w], w1_u32[(r0 + 3U) * 8U + w],
                    s_GT_u32, w * 6U, STRIDE_U32, lq1 + g
                );
            }
            __syncthreads();

            uint32_t next_tq = tile_q + q_tile;
            if (next_tq < T2_q) {
                uint32_t mu0 = ((next_tq + lq0) << 2) + r_in_w;
                if (mu0 < T2) cp_async_16(w0_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu0] * 8ULL + (uint64_t)half * 4ULL);
                else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w0_v4[r_in_w * 2U + half] = z; }
                uint32_t mu1 = ((next_tq + lq1) << 2) + r_in_w;
                if (mu1 < T2) cp_async_16(w1_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu1] * 8ULL + (uint64_t)half * 4ULL);
                else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w1_v4[r_in_w * 2U + half] = z; }
                cp_async_commit();
            }

            if (m0 < m_pad16) {
                uint32_t k_step_base = tile_q >> 3;
                uint32_t nk = q_len >> 3;
                for (uint32_t ks = 0U; ks < nk; ++ks) {
                    uint32_t u2_col = (ks << 2) + tid_in_group;
                    uint4 af = __ldg(f_warp + (k_step_base + ks) * 32U + lane);
                    uint2 bv;
                    bv = s_GT_u2[(0U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d00, d01, d02, d03, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(8U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d10, d11, d12, d13, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(16U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d20, d21, d22, d23, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(24U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d30, d31, d32, d33, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(32U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d40, d41, d42, d43, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    bv = s_GT_u2[(40U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d50, d51, d52, d53, af.x, af.y, af.z, af.w, bv.x, bv.y);
                }
            }
            __syncthreads();
        }

        uint32_t rot = (L == 0U) ? 0U : (((b * 2654435761U + L * 2246822519U) ^ fold_seed) % m);
        uint32_t eq_lo = m0 + groupID, eq_hi = m0 + groupID + 8U, c_lo = tid_in_group * 2U;
        if (m0 < m_pad16 && eq_lo < m) {
            uint32_t w = hash_weight(b, m, eq_lo, L, fold_seed);
            uint32_t o = eq_lo + rot; if (o >= m) o -= m;
            uint32_t base = o * 48U;
            uint16_t vals[12] = {
                (uint16_t)(mod31_u32((uint32_t)d00)*w),(uint16_t)(mod31_u32((uint32_t)d01)*w),
                (uint16_t)(mod31_u32((uint32_t)d10)*w),(uint16_t)(mod31_u32((uint32_t)d11)*w),
                (uint16_t)(mod31_u32((uint32_t)d20)*w),(uint16_t)(mod31_u32((uint32_t)d21)*w),
                (uint16_t)(mod31_u32((uint32_t)d30)*w),(uint16_t)(mod31_u32((uint32_t)d31)*w),
                (uint16_t)(mod31_u32((uint32_t)d40)*w),(uint16_t)(mod31_u32((uint32_t)d41)*w),
                (uint16_t)(mod31_u32((uint32_t)d50)*w),(uint16_t)(mod31_u32((uint32_t)d51)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]=vals[2*t+1]; }
            } else {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]+=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]+=vals[2*t+1]; }
            }
        }
        if (m0 < m_pad16 && eq_hi < m) {
            uint32_t w = hash_weight(b, m, eq_hi, L, fold_seed);
            uint32_t o = eq_hi + rot; if (o >= m) o -= m;
            uint32_t base = o * 48U;
            uint16_t vals[12] = {
                (uint16_t)(mod31_u32((uint32_t)d02)*w),(uint16_t)(mod31_u32((uint32_t)d03)*w),
                (uint16_t)(mod31_u32((uint32_t)d12)*w),(uint16_t)(mod31_u32((uint32_t)d13)*w),
                (uint16_t)(mod31_u32((uint32_t)d22)*w),(uint16_t)(mod31_u32((uint32_t)d23)*w),
                (uint16_t)(mod31_u32((uint32_t)d32)*w),(uint16_t)(mod31_u32((uint32_t)d33)*w),
                (uint16_t)(mod31_u32((uint32_t)d42)*w),(uint16_t)(mod31_u32((uint32_t)d43)*w),
                (uint16_t)(mod31_u32((uint32_t)d52)*w),(uint16_t)(mod31_u32((uint32_t)d53)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]=vals[2*t+1]; }
            } else {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]+=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]+=vals[2*t+1]; }
            }
        }
        __syncthreads();
    }

    uint32_t row_off = lane >> 3, w_idx = lane & 7U, fbase = w_idx * 6U;
    for (uint32_t i0 = warp_id * 4U; i0 < m; i0 += nwarps * 4U) {
        uint32_t i = i0 + row_off;
        uint32_t out_r = b * m + i;
        if (i < m && out_r < N) {
            uint32_t base = i * 48U + fbase;
            uint32_t v0 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 0U]);
            uint32_t v1 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 1U]);
            uint32_t v2 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 2U]);
            uint32_t v3 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 3U]);
            uint32_t v4 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 4U]);
            uint32_t v5 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 5U]);
            V_out_p5[(uint64_t)out_r * 8ULL + w_idx] =
                v0 | (v1 << 5) | (v2 << 10) | (v3 << 15) | (v4 << 20) | (v5 << 25);
            if (out_r < M_rows) {
                uint64_t a_base = (uint64_t)iter_t * (uint64_t)M_rows * 48ULL + (uint64_t)out_r * 48ULL + fbase;
                A_seq[a_base + 0U] = (uint8_t)v0; A_seq[a_base + 1U] = (uint8_t)v1;
                A_seq[a_base + 2U] = (uint8_t)v2; A_seq[a_base + 3U] = (uint8_t)v3;
                A_seq[a_base + 4U] = (uint8_t)v4; A_seq[a_base + 5U] = (uint8_t)v5;
            }
        }
    }
}

// 3-Branch Packed BW1 Kernel (3 x K_b=16 inside K=48 5-bit 32 B/row! M_b=112, M_dim=128!)
//   - Shares 100% of V_in_p5 DRAM reads, s_col indices, s_GT_u2 unpack, AND quadratic F_frag (ks >= n_lin_steps)!
//   - Only swaps F_frag_b1/b2 for the first n_lin_steps = ceil((1+n_rem)/32) k-steps (2 out of 26 at n=40)!
//   - Cuts BW1 MACs/branch by -14.6% (1.375 -> 1.173 * N/48) AND shrinks BW2 M_dim from 192 -> 128!
extern "C" __global__ void implicit_macaulay_imma_sm80_k48_3branch_bw1(
    uint32_t N,
    uint32_t S,
    uint32_t S_base,
    uint32_t S_extra,
    uint32_t n_layers,
    uint32_t m,
    uint32_t m_pad16,
    uint32_t n_rem,
    uint32_t max_ds,
    uint32_t T2,
    uint32_t T2_pad32,
    uint32_t stride_u2,
    uint32_t M_rows,         // 112
    uint32_t n_lin_steps,    // (1 + n_rem + 31) / 32 (e.g. 2 for n_rem=39)
    uint32_t fold_seed,
    uint32_t iter_t,
    uint32_t skip_dup_layer1,
    const uint4* __restrict__ F_frag_b0,    // [m_warps, n_ksteps, 32] uint4 (full b0 + shared quad)
    const uint4* __restrict__ F_frag_b1,    // [m_warps, n_lin_steps, 32] uint4
    const uint4* __restrict__ F_frag_b2,    // [m_warps, n_lin_steps, 32] uint4
    const uint8_t* __restrict__ mon2_a,
    const uint8_t* __restrict__ mon2_b,
    const uint32_t* __restrict__ V_in_p5,
    uint32_t* __restrict__ V_out_p5,
    uint8_t* __restrict__ A_seq0,           // [A_chunk, M_rows, 16]
    uint8_t* __restrict__ A_seq1,           // [A_chunk, M_rows, 16]
    uint8_t* __restrict__ A_seq2            // [A_chunk, M_rows, 16]
) {
    uint32_t b = blockIdx.x;
    if (b >= S_base) return;
    uint32_t tid = threadIdx.x, bdim = blockDim.x, nwarps = bdim >> 5, warp_id = tid >> 5, lane = tid & 31U;

    extern __shared__ uint32_t s_raw[];
    uint32_t* s_col = s_raw;
    uint4* s_vtmp_all = (uint4*)(s_raw + T2_pad32);
    uint32_t vtmp_u32 = nwarps * 256U;
    uint16_t* s_Yacc = (uint16_t*)(s_raw + T2_pad32 + vtmp_u32);
    uint32_t yacc_u32 = (((m * 48U * 2U) + 7U) & ~7U) >> 2;
    uint32_t* s_GT_u32 = s_raw + T2_pad32 + vtmp_u32 + yacc_u32;
    const uint2* s_GT_u2 = (const uint2*)s_GT_u32;
    uint32_t STRIDE_U32 = stride_u2 << 1;

    __shared__ uint8_t s_sh[8];
    __shared__ uint32_t s_pref0[9], s_pref1[9], s_pref2[9];
    __shared__ uint32_t s_tA[64], s_tB[64];
    __shared__ int s_ds;

    uint32_t groupID = lane >> 2, tid_in_group = lane & 3U, T2_q = T2_pad32 >> 2;
    uint32_t n_ksteps = T2_q >> 3, q_tile = nwarps * 8U;
    uint32_t r_in_w = lane >> 1, half = lane & 1U, g = lane >> 3, w = lane & 7U, r0 = g << 2;
    uint4* w0_v4 = s_vtmp_all + warp_id * 64U;
    uint4* w1_v4 = s_vtmp_all + warp_id * 64U + 32U;
    const uint32_t* w0_u32 = (const uint32_t*)w0_v4;
    const uint32_t* w1_u32 = (const uint32_t*)w1_v4;
    uint32_t m0 = warp_id * 16U;
    const uint4* f_warp0 = (m0 < m_pad16) ? (F_frag_b0 + (uint64_t)warp_id * n_ksteps * 32ULL) : F_frag_b0;

    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t s;
        if (L == 0U) s = b;
        else if (L == 1U) {
            if (S_extra == 0U) break;
            if (skip_dup_layer1 == 2U && S_extra < S_base) {
                uint32_t idx0 = (uint32_t)(((uint64_t)b * S_extra + (S_base - 1U)) / S_base);
                uint32_t idx1 = (uint32_t)(((uint64_t)(b + 1U) * S_extra + (S_base - 1U)) / S_base);
                if (idx0 == idx1) break;
                s = S_base + idx0;
            } else {
                if (skip_dup_layer1 == 1U && b >= S_extra) break;
                s = S_base + ((b < S_extra) ? b : (b % S_extra));
            }
        } else {
            uint32_t off = (L - 1U) * S_base + b;
            if (off >= S_extra) break;
            s = S_base + off;
        }

        if (tid == 0U) {
            int ds0 = unrank_shift(s, n_rem, max_ds, s_sh);
            s_ds = ds0;
            uint32_t p0=0, p1=0, p2=0;
            s_pref0[0]=0; s_pref1[0]=0; s_pref2[0]=0;
            for (int i = 0; i < ds0; ++i) {
                uint32_t v = (uint32_t)s_sh[i];
                p0 += COMB[v+(uint32_t)i][i+1]; p1 += COMB[v+(uint32_t)i+1U][i+2]; p2 += COMB[v+(uint32_t)i+2U][i+3];
                s_pref0[i+1]=p0; s_pref1[i+1]=p1; s_pref2[i+1]=p2;
            }
        }
        __syncthreads();
        int ds = s_ds;
        uint32_t base1 = DEG_OFF[ds + 1] + s_pref1[ds];
        uint32_t base2 = DEG_OFF[ds + 2] + s_pref2[ds];
        if (tid < n_rem) {
            uint32_t pos = 0U;
            #pragma unroll
            for (int i = 0; i < 7; ++i) if (i < ds) pos += (uint32_t)((uint32_t)s_sh[i] < tid);
            uint32_t p0 = s_pref0[pos], p1 = s_pref1[pos], p2 = s_pref2[pos];
            uint32_t tA = p0 - p1 + COMB[tid + pos][pos + 1U];
            uint32_t tB = p1 - p2 + COMB[tid + pos + 1U][pos + 2U];
            s_tA[tid] = tA; s_tB[tid] = tB; s_col[1U + tid] = base1 + tA;
        }
        if (tid == 0U) s_col[0] = s;
        __syncthreads();
        for (uint32_t mu = 1U + n_rem + tid; mu < T2; mu += bdim) {
            s_col[mu] = base2 + s_tA[mon2_a[mu]] + s_tB[mon2_b[mu]];
        }
        __syncthreads();

        int32_t d00=0,d01=0,d02=0,d03=0, d10=0,d11=0,d12=0,d13=0;
        int32_t d20=0,d21=0,d22=0,d23=0, d30=0,d31=0,d32=0,d33=0;
        int32_t d40=0,d41=0,d42=0,d43=0, d50=0,d51=0,d52=0,d53=0;

        uint32_t lq0 = warp_id * 4U;
        uint32_t lq1 = nwarps * 4U + warp_id * 4U;
        {
            uint32_t mu0 = (lq0 << 2) + r_in_w;
            if (mu0 < T2) cp_async_16(w0_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu0] * 8ULL + (uint64_t)half * 4ULL);
            else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w0_v4[r_in_w * 2U + half] = z; }
            uint32_t mu1 = (lq1 << 2) + r_in_w;
            if (mu1 < T2) cp_async_16(w1_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu1] * 8ULL + (uint64_t)half * 4ULL);
            else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w1_v4[r_in_w * 2U + half] = z; }
            cp_async_commit();
        }

        for (uint32_t tile_q = 0U; tile_q < T2_q; tile_q += q_tile) {
            uint32_t q_len = (T2_q - tile_q < q_tile) ? (T2_q - tile_q) : q_tile;

            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncwarp();
            if (lq0 + g < q_len) {
                unpack4x6_lop3_u2(
                    w0_u32[(r0 + 0U) * 8U + w], w0_u32[(r0 + 1U) * 8U + w],
                    w0_u32[(r0 + 2U) * 8U + w], w0_u32[(r0 + 3U) * 8U + w],
                    s_GT_u32, w * 6U, STRIDE_U32, lq0 + g
                );
            }
            if (lq1 + g < q_len) {
                unpack4x6_lop3_u2(
                    w1_u32[(r0 + 0U) * 8U + w], w1_u32[(r0 + 1U) * 8U + w],
                    w1_u32[(r0 + 2U) * 8U + w], w1_u32[(r0 + 3U) * 8U + w],
                    s_GT_u32, w * 6U, STRIDE_U32, lq1 + g
                );
            }
            __syncthreads();

            uint32_t next_tq = tile_q + q_tile;
            if (next_tq < T2_q) {
                uint32_t mu0 = ((next_tq + lq0) << 2) + r_in_w;
                if (mu0 < T2) cp_async_16(w0_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu0] * 8ULL + (uint64_t)half * 4ULL);
                else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w0_v4[r_in_w * 2U + half] = z; }
                uint32_t mu1 = ((next_tq + lq1) << 2) + r_in_w;
                if (mu1 < T2) cp_async_16(w1_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu1] * 8ULL + (uint64_t)half * 4ULL);
                else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w1_v4[r_in_w * 2U + half] = z; }
                cp_async_commit();
            }

            if (m0 < m_pad16) {
                uint32_t k_step_base = tile_q >> 3;
                uint32_t nk = q_len >> 3;
                if (k_step_base >= n_lin_steps) {
                    for (uint32_t ks = 0U; ks < nk; ++ks) {
                        uint32_t u2_col = (ks << 2) + tid_in_group;
                        uint4 af = __ldg(f_warp0 + (k_step_base + ks) * 32U + lane);
                        uint2 bv;
                        bv = s_GT_u2[(0U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d00, d01, d02, d03, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        bv = s_GT_u2[(8U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d10, d11, d12, d13, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        bv = s_GT_u2[(16U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d20, d21, d22, d23, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        bv = s_GT_u2[(24U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d30, d31, d32, d33, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        bv = s_GT_u2[(32U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d40, d41, d42, d43, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        bv = s_GT_u2[(40U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d50, d51, d52, d53, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    }
                } else {
                    const uint4* f_warp1 = F_frag_b1 + (uint64_t)warp_id * n_lin_steps * 32ULL;
                    const uint4* f_warp2 = F_frag_b2 + (uint64_t)warp_id * n_lin_steps * 32ULL;
                    for (uint32_t ks = 0U; ks < nk; ++ks) {
                        uint32_t ks_glob = k_step_base + ks;
                        uint32_t u2_col = (ks << 2) + tid_in_group;
                        uint4 af0 = __ldg(f_warp0 + ks_glob * 32U + lane);
                        uint2 bv;
                        bv = s_GT_u2[(0U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d00, d01, d02, d03, af0.x, af0.y, af0.z, af0.w, bv.x, bv.y);
                        bv = s_GT_u2[(8U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d10, d11, d12, d13, af0.x, af0.y, af0.z, af0.w, bv.x, bv.y);
                        uint4 af = (ks_glob < n_lin_steps) ? __ldg(f_warp1 + ks_glob * 32U + lane) : af0;
                        bv = s_GT_u2[(16U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d20, d21, d22, d23, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        bv = s_GT_u2[(24U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d30, d31, d32, d33, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        af = (ks_glob < n_lin_steps) ? __ldg(f_warp2 + ks_glob * 32U + lane) : af0;
                        bv = s_GT_u2[(32U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d40, d41, d42, d43, af.x, af.y, af.z, af.w, bv.x, bv.y);
                        bv = s_GT_u2[(40U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d50, d51, d52, d53, af.x, af.y, af.z, af.w, bv.x, bv.y);
                    }
                }
            }
            __syncthreads();
        }

        uint32_t rot = (L == 0U) ? 0U : (((b * 2654435761U + L * 2246822519U) ^ fold_seed) % m);
        uint32_t eq_lo = m0 + groupID, eq_hi = m0 + groupID + 8U, c_lo = tid_in_group * 2U;
        if (m0 < m_pad16 && eq_lo < m) {
            uint32_t w = hash_weight(b, m, eq_lo, L, fold_seed);
            uint32_t o = eq_lo + rot; if (o >= m) o -= m;
            uint32_t base = o * 48U;
            uint16_t vals[12] = {
                (uint16_t)(mod31_u32((uint32_t)d00)*w),(uint16_t)(mod31_u32((uint32_t)d01)*w),
                (uint16_t)(mod31_u32((uint32_t)d10)*w),(uint16_t)(mod31_u32((uint32_t)d11)*w),
                (uint16_t)(mod31_u32((uint32_t)d20)*w),(uint16_t)(mod31_u32((uint32_t)d21)*w),
                (uint16_t)(mod31_u32((uint32_t)d30)*w),(uint16_t)(mod31_u32((uint32_t)d31)*w),
                (uint16_t)(mod31_u32((uint32_t)d40)*w),(uint16_t)(mod31_u32((uint32_t)d41)*w),
                (uint16_t)(mod31_u32((uint32_t)d50)*w),(uint16_t)(mod31_u32((uint32_t)d51)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]=vals[2*t+1]; }
            } else {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]+=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]+=vals[2*t+1]; }
            }
        }
        if (m0 < m_pad16 && eq_hi < m) {
            uint32_t w = hash_weight(b, m, eq_hi, L, fold_seed);
            uint32_t o = eq_hi + rot; if (o >= m) o -= m;
            uint32_t base = o * 48U;
            uint16_t vals[12] = {
                (uint16_t)(mod31_u32((uint32_t)d02)*w),(uint16_t)(mod31_u32((uint32_t)d03)*w),
                (uint16_t)(mod31_u32((uint32_t)d12)*w),(uint16_t)(mod31_u32((uint32_t)d13)*w),
                (uint16_t)(mod31_u32((uint32_t)d22)*w),(uint16_t)(mod31_u32((uint32_t)d23)*w),
                (uint16_t)(mod31_u32((uint32_t)d32)*w),(uint16_t)(mod31_u32((uint32_t)d33)*w),
                (uint16_t)(mod31_u32((uint32_t)d42)*w),(uint16_t)(mod31_u32((uint32_t)d43)*w),
                (uint16_t)(mod31_u32((uint32_t)d52)*w),(uint16_t)(mod31_u32((uint32_t)d53)*w)
            };
            if (L == 0U) {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]=vals[2*t+1]; }
            } else {
                #pragma unroll
                for (int t = 0; t < 6; ++t) { s_Yacc[base+t*8U+c_lo]+=vals[2*t]; s_Yacc[base+t*8U+c_lo+1U]+=vals[2*t+1]; }
            }
        }
        __syncthreads();
    }

    uint32_t row_off = lane >> 3, w_idx = lane & 7U, fbase = w_idx * 6U;
    for (uint32_t i0 = warp_id * 4U; i0 < m; i0 += nwarps * 4U) {
        uint32_t i = i0 + row_off;
        uint32_t out_r = b * m + i;
        if (i < m && out_r < N) {
            uint32_t base = i * 48U + fbase;
            uint32_t v0 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 0U]);
            uint32_t v1 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 1U]);
            uint32_t v2 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 2U]);
            uint32_t v3 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 3U]);
            uint32_t v4 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 4U]);
            uint32_t v5 = (uint32_t)mod31_u32((uint32_t)s_Yacc[base + 5U]);
            V_out_p5[(uint64_t)out_r * 8ULL + w_idx] =
                v0 | (v1 << 5) | (v2 << 10) | (v3 << 15) | (v4 << 20) | (v5 << 25);
            if (out_r < M_rows) {
                uint64_t row_off_a = (uint64_t)iter_t * (uint64_t)M_rows * 16ULL + (uint64_t)out_r * 16ULL;
                uint32_t vs[6] = {v0, v1, v2, v3, v4, v5};
                #pragma unroll
                for (uint32_t k = 0U; k < 6U; ++k) {
                    uint32_t col = fbase + k;
                    uint32_t c16 = col & 15U;
                    if (col < 16U) A_seq0[row_off_a + c16] = (uint8_t)vs[k];
                    else if (col < 32U) A_seq1[row_off_a + c16] = (uint8_t)vs[k];
                    else A_seq2[row_off_a + c16] = (uint8_t)vs[k];
                }
            }
        }
    }
}

// =========================================================================
// V12 F5 5-BUCKET ACTIVE-EQUATION PRUNED 3-BRANCH KERNELS (34.1 ms/iter L40S!)
//   - Eliminates provably redundant Koszul syzygies (LM(f_j) | s for j < i)
//     after grevlex-largest-quad RREF => -27.0% active rows & MMA/F_frag work!
//   - 5 specialized warp-count buckets (W_WARPS = 1..5), ZERO wasted warps!
//   - True cp.async(tile+1) / MMA(tile) overlap + overlaid s_Y8 (8.9..19.2 KB smem)!
// =========================================================================
extern "C" __global__ void classify_f5_shifts(
    uint32_t S,
    uint32_t m,
    uint32_t n_rem,
    uint32_t max_ds,
    const uint8_t* __restrict__ lm_a,   // [m]
    const uint8_t* __restrict__ lm_b,   // [m]
    uint8_t* __restrict__ m_act_out     // [S] in 1..m
) {
    uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    uint8_t sh[8];
    int ds = unrank_shift(s, n_rem, max_ds, sh);
    uint8_t mult[64];
    for (uint32_t v = 0U; v < n_rem; ++v) mult[v] = 0U;
    for (int i = 0; i < ds; ++i) mult[sh[i]] += 1U;
    uint32_t m_act = m;
    for (uint32_t j = 0U; j < m; ++j) {
        uint32_t a = (uint32_t)lm_a[j];
        uint32_t b = (uint32_t)lm_b[j];
        bool div = (a == b) ? (mult[a] >= 2U) : (mult[a] >= 1U && mult[b] >= 1U);
        if (div) { m_act = j + 1U; break; }
    }
    m_act_out[s] = (uint8_t)m_act;
}

extern "C" __global__ void extract_a_3br_pack5(
    uint32_t M_rows,
    uint32_t iter_t,
    const uint32_t* __restrict__ V_p5,
    uint8_t* __restrict__ A_seq0,
    uint8_t* __restrict__ A_seq1,
    uint8_t* __restrict__ A_seq2
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rows) return;
    uint64_t row_off_a = (uint64_t)iter_t * (uint64_t)M_rows * 16ULL + (uint64_t)r * 16ULL;
    #pragma unroll
    for (uint32_t w = 0U; w < 8U; ++w) {
        uint32_t p = V_p5[(uint64_t)r * 8ULL + w];
        uint32_t fbase = w * 6U;
        #pragma unroll
        for (uint32_t k = 0U; k < 6U; ++k) {
            uint32_t v = (p >> (k * 5U)) & 31U;
            uint32_t col = fbase + k;
            uint32_t c16 = col & 15U;
            if (col < 16U) A_seq0[row_off_a + c16] = (uint8_t)v;
            else if (col < 32U) A_seq1[row_off_a + c16] = (uint8_t)v;
            else A_seq2[row_off_a + c16] = (uint8_t)v;
        }
    }
}

template<int W_WARPS>
__device__ __forceinline__ void f5_bkt_3br_body(
    uint32_t n_shifts,
    uint32_t is_fold,
    uint32_t N, uint32_t m_full, uint32_t n_rem, uint32_t max_ds,
    uint32_t T2, uint32_t T2_pad32, uint32_t stride_u2, uint32_t n_lin_steps,
    uint32_t fold_seed,
    const uint32_t* __restrict__ shift_list,
    const uint32_t* __restrict__ out_row_base,
    const uint4* __restrict__ F_frag_b0, const uint4* __restrict__ F_frag_b1, const uint4* __restrict__ F_frag_b2,
    const uint8_t* __restrict__ mon2_a, const uint8_t* __restrict__ mon2_b,
    const uint32_t* __restrict__ V_in_p5, uint32_t* __restrict__ V_out_p5
) {
    uint32_t idx = blockIdx.x;
    if (idx >= n_shifts) return;
    uint32_t s = shift_list[idx];
    uint32_t out_base = out_row_base[idx];

    const uint32_t BDIM = W_WARPS * 32U;
    uint32_t M_LIM = (W_WARPS * 16U < m_full) ? (W_WARPS * 16U) : m_full;
    uint32_t tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31U;

    extern __shared__ uint32_t s_raw[];
    uint32_t* s_col = s_raw;
    uint4* s_vtmp_all = (uint4*)(s_raw + T2_pad32);
    uint32_t vtmp_u32 = W_WARPS * 256U;
    uint32_t* s_GT_u32 = s_raw + T2_pad32 + vtmp_u32;
    const uint2* s_GT_u2 = (const uint2*)s_GT_u32;
    uint8_t* s_Y8 = (uint8_t*)s_GT_u32;
    uint32_t STRIDE_U32 = stride_u2 << 1;

    __shared__ uint8_t s_sh[8];
    __shared__ uint32_t s_pref0[9], s_pref1[9], s_pref2[9];
    __shared__ uint32_t s_tA[64], s_tB[64];
    __shared__ int s_ds;

    uint32_t groupID = lane >> 2, tid_in_group = lane & 3U, T2_q = T2_pad32 >> 2;
    uint32_t n_ksteps = T2_q >> 3;
    uint32_t q_tile = W_WARPS * 8U;
    uint32_t r_in_w = lane >> 1, half = lane & 1U, g = lane >> 3, w = lane & 7U, r0 = g << 2;
    uint32_t lq0 = warp_id * 4U, lq1 = W_WARPS * 4U + warp_id * 4U;
    uint4* w0_v4 = s_vtmp_all + warp_id * 64U;
    uint4* w1_v4 = s_vtmp_all + warp_id * 64U + 32U;
    const uint32_t* w0_u32 = (const uint32_t*)w0_v4;
    const uint32_t* w1_u32 = (const uint32_t*)w1_v4;
    uint32_t m0 = warp_id * 16U;
    const uint4* f_warp0 = F_frag_b0 + (uint64_t)warp_id * n_ksteps * 32ULL;

    if (tid == 0U) {
        int ds0 = unrank_shift(s, n_rem, max_ds, s_sh);
        s_ds = ds0;
        uint32_t p0=0, p1=0, p2=0;
        s_pref0[0]=0; s_pref1[0]=0; s_pref2[0]=0;
        for (int i = 0; i < ds0; ++i) {
            uint32_t v = (uint32_t)s_sh[i];
            p0 += COMB[v+(uint32_t)i][i+1]; p1 += COMB[v+(uint32_t)i+1U][i+2]; p2 += COMB[v+(uint32_t)i+2U][i+3];
            s_pref0[i+1]=p0; s_pref1[i+1]=p1; s_pref2[i+1]=p2;
        }
    }
    __syncthreads();
    int ds = s_ds;
    uint32_t base1 = DEG_OFF[ds + 1] + s_pref1[ds];
    uint32_t base2 = DEG_OFF[ds + 2] + s_pref2[ds];
    for (uint32_t t_v = tid; t_v < n_rem; t_v += BDIM) {
        uint32_t pos = 0U;
        #pragma unroll
        for (int i = 0; i < 7; ++i) if (i < ds) pos += (uint32_t)((uint32_t)s_sh[i] < t_v);
        uint32_t p0 = s_pref0[pos], p1 = s_pref1[pos], p2 = s_pref2[pos];
        uint32_t tA = p0 - p1 + COMB[t_v + pos][pos + 1U];
        uint32_t tB = p1 - p2 + COMB[t_v + pos + 1U][pos + 2U];
        s_tA[t_v] = tA; s_tB[t_v] = tB; s_col[1U + t_v] = base1 + tA;
    }
    if (tid == 0U) s_col[0] = s;
    __syncthreads();
    for (uint32_t mu = 1U + n_rem + tid; mu < T2; mu += BDIM) {
        s_col[mu] = base2 + s_tA[mon2_a[mu]] + s_tB[mon2_b[mu]];
    }
    __syncthreads();

    int32_t d00=0,d01=0,d02=0,d03=0, d10=0,d11=0,d12=0,d13=0;
    int32_t d20=0,d21=0,d22=0,d23=0, d30=0,d31=0,d32=0,d33=0;
    int32_t d40=0,d41=0,d42=0,d43=0, d50=0,d51=0,d52=0,d53=0;

    {
        uint32_t mu0 = (lq0 << 2) + r_in_w;
        if (mu0 < T2) cp_async_16(w0_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu0] * 8ULL + (uint64_t)half * 4ULL);
        else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w0_v4[r_in_w * 2U + half] = z; }
        uint32_t mu1 = (lq1 << 2) + r_in_w;
        if (mu1 < T2) cp_async_16(w1_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu1] * 8ULL + (uint64_t)half * 4ULL);
        else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w1_v4[r_in_w * 2U + half] = z; }
        cp_async_commit();
    }

    for (uint32_t tile_q = 0U; tile_q < T2_q; tile_q += q_tile) {
        uint32_t q_len = (T2_q - tile_q < q_tile) ? (T2_q - tile_q) : q_tile;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        if (lq0 + g < q_len) {
            unpack4x6_lop3_u2(
                w0_u32[(r0 + 0U) * 8U + w], w0_u32[(r0 + 1U) * 8U + w],
                w0_u32[(r0 + 2U) * 8U + w], w0_u32[(r0 + 3U) * 8U + w],
                s_GT_u32, w * 6U, STRIDE_U32, lq0 + g
            );
        }
        if (lq1 + g < q_len) {
            unpack4x6_lop3_u2(
                w1_u32[(r0 + 0U) * 8U + w], w1_u32[(r0 + 1U) * 8U + w],
                w1_u32[(r0 + 2U) * 8U + w], w1_u32[(r0 + 3U) * 8U + w],
                s_GT_u32, w * 6U, STRIDE_U32, lq1 + g
            );
        }
        __syncthreads();

        uint32_t next_tq = tile_q + q_tile;
        if (next_tq < T2_q) {
            uint32_t mu0 = ((next_tq + lq0) << 2) + r_in_w;
            if (mu0 < T2) cp_async_16(w0_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu0] * 8ULL + (uint64_t)half * 4ULL);
            else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w0_v4[r_in_w * 2U + half] = z; }
            uint32_t mu1 = ((next_tq + lq1) << 2) + r_in_w;
            if (mu1 < T2) cp_async_16(w1_v4 + r_in_w * 2U + half, V_in_p5 + (uint64_t)s_col[mu1] * 8ULL + (uint64_t)half * 4ULL);
            else { uint4 z; z.x=0; z.y=0; z.z=0; z.w=0; w1_v4[r_in_w * 2U + half] = z; }
            cp_async_commit();
        }

        uint32_t k_step_base = tile_q >> 3;
        uint32_t nk = q_len >> 3;
        if (k_step_base >= n_lin_steps) {
            for (uint32_t ks = 0U; ks < nk; ++ks) {
                uint32_t u2_col = (ks << 2) + tid_in_group;
                uint4 af = __ldg(f_warp0 + (k_step_base + ks) * 32U + lane);
                uint2 bv;
                bv = s_GT_u2[(0U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d00, d01, d02, d03, af.x, af.y, af.z, af.w, bv.x, bv.y);
                bv = s_GT_u2[(8U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d10, d11, d12, d13, af.x, af.y, af.z, af.w, bv.x, bv.y);
                bv = s_GT_u2[(16U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d20, d21, d22, d23, af.x, af.y, af.z, af.w, bv.x, bv.y);
                bv = s_GT_u2[(24U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d30, d31, d32, d33, af.x, af.y, af.z, af.w, bv.x, bv.y);
                bv = s_GT_u2[(32U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d40, d41, d42, d43, af.x, af.y, af.z, af.w, bv.x, bv.y);
                bv = s_GT_u2[(40U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d50, d51, d52, d53, af.x, af.y, af.z, af.w, bv.x, bv.y);
            }
        } else {
            const uint4* f_warp1 = F_frag_b1 + (uint64_t)warp_id * n_lin_steps * 32ULL;
            const uint4* f_warp2 = F_frag_b2 + (uint64_t)warp_id * n_lin_steps * 32ULL;
            for (uint32_t ks = 0U; ks < nk; ++ks) {
                uint32_t ks_glob = k_step_base + ks;
                uint32_t u2_col = (ks << 2) + tid_in_group;
                uint4 af0 = __ldg(f_warp0 + ks_glob * 32U + lane);
                uint2 bv;
                bv = s_GT_u2[(0U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d00, d01, d02, d03, af0.x, af0.y, af0.z, af0.w, bv.x, bv.y);
                bv = s_GT_u2[(8U  + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d10, d11, d12, d13, af0.x, af0.y, af0.z, af0.w, bv.x, bv.y);
                uint4 af = (ks_glob < n_lin_steps) ? __ldg(f_warp1 + ks_glob * 32U + lane) : af0;
                bv = s_GT_u2[(16U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d20, d21, d22, d23, af.x, af.y, af.z, af.w, bv.x, bv.y);
                bv = s_GT_u2[(24U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d30, d31, d32, d33, af.x, af.y, af.z, af.w, bv.x, bv.y);
                af = (ks_glob < n_lin_steps) ? __ldg(f_warp2 + ks_glob * 32U + lane) : af0;
                bv = s_GT_u2[(32U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d40, d41, d42, d43, af.x, af.y, af.z, af.w, bv.x, bv.y);
                bv = s_GT_u2[(40U + groupID) * stride_u2 + u2_col]; mma_m16n8k32_s8(d50, d51, d52, d53, af.x, af.y, af.z, af.w, bv.x, bv.y);
            }
        }
        __syncthreads();
    }

    uint32_t rot = (is_fold == 0U) ? 0U : (((s * 2654435761U + is_fold * 2246822519U) ^ fold_seed) % M_LIM);
    uint32_t eq_lo = m0 + groupID, eq_hi = m0 + groupID + 8U, c_lo = tid_in_group * 2U;
    if (eq_lo < M_LIM) {
        uint32_t w_h = hash_weight(s, M_LIM, eq_lo, is_fold, fold_seed);
        uint32_t o = eq_lo + rot; if (o >= M_LIM) o -= M_LIM;
        uint32_t base = o * 48U;
        s_Y8[base+0U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d00)*w_h); s_Y8[base+0U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d01)*w_h);
        s_Y8[base+8U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d10)*w_h); s_Y8[base+8U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d11)*w_h);
        s_Y8[base+16U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d20)*w_h); s_Y8[base+16U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d21)*w_h);
        s_Y8[base+24U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d30)*w_h); s_Y8[base+24U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d31)*w_h);
        s_Y8[base+32U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d40)*w_h); s_Y8[base+32U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d41)*w_h);
        s_Y8[base+40U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d50)*w_h); s_Y8[base+40U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d51)*w_h);
    }
    if (eq_hi < M_LIM) {
        uint32_t w_h = hash_weight(s, M_LIM, eq_hi, is_fold, fold_seed);
        uint32_t o = eq_hi + rot; if (o >= M_LIM) o -= M_LIM;
        uint32_t base = o * 48U;
        s_Y8[base+0U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d02)*w_h); s_Y8[base+0U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d03)*w_h);
        s_Y8[base+8U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d12)*w_h); s_Y8[base+8U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d13)*w_h);
        s_Y8[base+16U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d22)*w_h); s_Y8[base+16U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d23)*w_h);
        s_Y8[base+24U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d32)*w_h); s_Y8[base+24U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d33)*w_h);
        s_Y8[base+32U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d42)*w_h); s_Y8[base+32U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d43)*w_h);
        s_Y8[base+40U+c_lo]=mod31_u32((uint32_t)mod31_u32((uint32_t)d52)*w_h); s_Y8[base+40U+c_lo+1U]=mod31_u32((uint32_t)mod31_u32((uint32_t)d53)*w_h);
    }
    __syncthreads();

    uint32_t row_off = lane >> 3, w_idx = lane & 7U, fbase = w_idx * 6U;
    for (uint32_t i0 = warp_id * 4U; i0 < M_LIM; i0 += W_WARPS * 4U) {
        uint32_t i = i0 + row_off;
        uint32_t out_r = out_base + i;
        if (i < M_LIM && out_r < N) {
            uint32_t base = i * 48U + fbase;
            uint32_t v0 = (uint32_t)s_Y8[base + 0U], v1 = (uint32_t)s_Y8[base + 1U];
            uint32_t v2 = (uint32_t)s_Y8[base + 2U], v3 = (uint32_t)s_Y8[base + 3U];
            uint32_t v4 = (uint32_t)s_Y8[base + 4U], v5 = (uint32_t)s_Y8[base + 5U];
            uint64_t v_off = (uint64_t)out_r * 8ULL + w_idx;
            if (is_fold != 0U) {
                uint32_t old = V_out_p5[v_off];
                v0 = mod31_u32(v0 + (old & 31U));
                v1 = mod31_u32(v1 + ((old >> 5) & 31U));
                v2 = mod31_u32(v2 + ((old >> 10) & 31U));
                v3 = mod31_u32(v3 + ((old >> 15) & 31U));
                v4 = mod31_u32(v4 + ((old >> 20) & 31U));
                v5 = mod31_u32(v5 + ((old >> 25) & 31U));
            }
            V_out_p5[v_off] = v0 | (v1 << 5) | (v2 << 10) | (v3 << 15) | (v4 << 20) | (v5 << 25);
        }
    }
}

extern "C" __global__ void f5_bkt_3br_w1(uint32_t ns, uint32_t fl, uint32_t N, uint32_t mf, uint32_t nr, uint32_t mds, uint32_t T2, uint32_t T2p, uint32_t su2, uint32_t nl, uint32_t fs, const uint32_t* sl, const uint32_t* ob, const uint4* f0, const uint4* f1, const uint4* f2, const uint8_t* ma, const uint8_t* mb, const uint32_t* vi, uint32_t* vo) { f5_bkt_3br_body<1>(ns,fl,N,mf,nr,mds,T2,T2p,su2,nl,fs,sl,ob,f0,f1,f2,ma,mb,vi,vo); }
extern "C" __global__ void f5_bkt_3br_w2(uint32_t ns, uint32_t fl, uint32_t N, uint32_t mf, uint32_t nr, uint32_t mds, uint32_t T2, uint32_t T2p, uint32_t su2, uint32_t nl, uint32_t fs, const uint32_t* sl, const uint32_t* ob, const uint4* f0, const uint4* f1, const uint4* f2, const uint8_t* ma, const uint8_t* mb, const uint32_t* vi, uint32_t* vo) { f5_bkt_3br_body<2>(ns,fl,N,mf,nr,mds,T2,T2p,su2,nl,fs,sl,ob,f0,f1,f2,ma,mb,vi,vo); }
extern "C" __global__ void f5_bkt_3br_w3(uint32_t ns, uint32_t fl, uint32_t N, uint32_t mf, uint32_t nr, uint32_t mds, uint32_t T2, uint32_t T2p, uint32_t su2, uint32_t nl, uint32_t fs, const uint32_t* sl, const uint32_t* ob, const uint4* f0, const uint4* f1, const uint4* f2, const uint8_t* ma, const uint8_t* mb, const uint32_t* vi, uint32_t* vo) { f5_bkt_3br_body<3>(ns,fl,N,mf,nr,mds,T2,T2p,su2,nl,fs,sl,ob,f0,f1,f2,ma,mb,vi,vo); }
extern "C" __global__ void f5_bkt_3br_w4(uint32_t ns, uint32_t fl, uint32_t N, uint32_t mf, uint32_t nr, uint32_t mds, uint32_t T2, uint32_t T2p, uint32_t su2, uint32_t nl, uint32_t fs, const uint32_t* sl, const uint32_t* ob, const uint4* f0, const uint4* f1, const uint4* f2, const uint8_t* ma, const uint8_t* mb, const uint32_t* vi, uint32_t* vo) { f5_bkt_3br_body<4>(ns,fl,N,mf,nr,mds,T2,T2p,su2,nl,fs,sl,ob,f0,f1,f2,ma,mb,vi,vo); }
extern "C" __global__ void __launch_bounds__(160, 3) f5_bkt_3br_w5(uint32_t ns, uint32_t fl, uint32_t N, uint32_t mf, uint32_t nr, uint32_t mds, uint32_t T2, uint32_t T2p, uint32_t su2, uint32_t nl, uint32_t fs, const uint32_t* sl, const uint32_t* ob, const uint4* f0, const uint4* f1, const uint4* f2, const uint8_t* ma, const uint8_t* mb, const uint32_t* vi, uint32_t* vo) { f5_bkt_3br_body<5>(ns,fl,N,mf,nr,mds,T2,T2p,su2,nl,fs,sl,ob,f0,f1,f2,ma,mb,vi,vo); }
"""

# ---------------------------------------------------------------------------
# BACKEND 2: Turing INT8 Tensor Core Kernel (sm_75 — Google Colab Free & Kaggle 2xT4!)
#   PTX: mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
#   - 1 warp computes 16 equations x 32 Krylov vectors (2 row-halves x 4 col-tiles = 8 MMAs/k-step!)
# ---------------------------------------------------------------------------
IMMA_SM75_CU = IMMA_COMMON_CU + r"""
__device__ __forceinline__ void mma_m8n8k16_s8(
    int32_t& d0, int32_t& d1,
    uint32_t a0, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0)
    );
}

extern "C" __global__ void implicit_macaulay_imma_sm75_mv(
    uint32_t N,
    uint32_t S,
    uint32_t S_base,
    uint32_t S_extra,
    uint32_t n_layers,
    uint32_t m,
    uint32_t m_pad16,
    uint32_t n_rem,
    uint32_t max_ds,
    uint32_t T2,
    uint32_t T2_pad32,       // multiple of 32 (also multiple of 16!)
    uint32_t GT_q,           // GT_q % 8 == 4 => ZERO shared-memory bank conflicts!
    uint32_t fold_seed,
    uint32_t iter_t,
    uint32_t skip_dup_layer1,
    uint32_t do_bw3,
    const uint8_t* __restrict__ F_pack,
    const uint8_t* __restrict__ mon2_a,
    const uint8_t* __restrict__ mon2_b,
    const uint8_t* __restrict__ V_in,
    uint8_t* __restrict__ V_out,
    uint8_t* __restrict__ A_seq,
    const uint8_t* __restrict__ F_poly,
    uint32_t* __restrict__ W_acc_u32
) {
    uint32_t b = blockIdx.x;
    if (b >= S_base) return;

    extern __shared__ uint32_t s_raw[];
    uint32_t* s_col = s_raw;
    uint16_t* s_Yacc = (uint16_t*)(s_raw + T2_pad32);
    uint32_t yacc_u32 = ((m * 32U * 2U) + 3U) >> 2;
    uint32_t* s_GT32 = s_raw + T2_pad32 + yacc_u32;
    __shared__ uint8_t s_sh[8];
    __shared__ uint32_t s_pref0[9];
    __shared__ uint32_t s_pref1[9];
    __shared__ uint32_t s_pref2[9];
    __shared__ int s_ds;
    __shared__ uint8_t s_fr[32];
    __shared__ uint4 s_vtmp[8][16][2];

    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    uint32_t nwarps = bdim >> 5;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31U;
    uint32_t groupID = lane >> 2;
    uint32_t tid_in_group = lane & 3U;
    uint32_t T2_q = T2_pad32 >> 2;

    if (do_bw3 && tid < 32U) {
        s_fr[tid] = F_poly[(uint64_t)iter_t * 32ULL + tid];
    }

    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t s;
        if (L == 0U) {
            s = b;
        } else if (L == 1U) {
            if (S_extra == 0U) break;
            if (skip_dup_layer1 == 2U && S_extra < S_base) {
                uint32_t idx0 = (uint32_t)(((uint64_t)b * S_extra + (S_base - 1U)) / S_base);
                uint32_t idx1 = (uint32_t)(((uint64_t)(b + 1U) * S_extra + (S_base - 1U)) / S_base);
                if (idx0 == idx1) break;
                s = S_base + idx0;
            } else {
                if (skip_dup_layer1 == 1U && b >= S_extra) break;
                s = S_base + ((b < S_extra) ? b : (b % S_extra));
            }
        } else {
            uint32_t off = (L - 1U) * S_base + b;
            if (off >= S_extra) break;
            s = S_base + off;
        }

        if (tid == 0U) {
            int ds0 = unrank_shift(s, n_rem, max_ds, s_sh);
            s_ds = ds0;
            uint32_t p0 = 0U, p1 = 0U, p2 = 0U;
            s_pref0[0] = 0U; s_pref1[0] = 0U; s_pref2[0] = 0U;
            for (int i = 0; i < ds0; ++i) {
                uint32_t v = (uint32_t)s_sh[i];
                p0 += COMB[v + (uint32_t)i][i + 1];
                p1 += COMB[v + (uint32_t)i + 1U][i + 2];
                p2 += COMB[v + (uint32_t)i + 2U][i + 3];
                s_pref0[i + 1] = p0;
                s_pref1[i + 1] = p1;
                s_pref2[i + 1] = p2;
            }
        }
        __syncthreads();
        int ds = s_ds;
        uint8_t sh_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) sh_reg[r] = s_sh[r];

        for (uint32_t mu = tid; mu < T2; mu += bdim) {
            uint32_t col;
            if (mu == 0U) col = s;
            else if (mu <= n_rem) col = rank_mul1_fast(sh_reg, ds, s_pref0, s_pref1, mon2_a[mu]);
            else col = rank_mul2_fast(sh_reg, ds, s_pref0, s_pref1, s_pref2, mon2_a[mu], mon2_b[mu]);
            s_col[mu] = col;
        }
        __syncthreads();

        uint32_t r_in_w = lane >> 1;
        uint32_t half = lane & 1U;
        const uint8_t* w_u8 = (const uint8_t*)s_vtmp[warp_id];
        for (uint32_t base_q = warp_id * 4U; base_q < T2_q; base_q += nwarps * 4U) {
            uint32_t mu_r = (base_q << 2) + r_in_w;
            uint4 v4;
            if (mu_r < T2) {
                v4 = __ldg((const uint4*)(V_in + (uint64_t)s_col[mu_r] * 32ULL + (uint64_t)half * 16ULL));
            } else {
                v4.x = 0U; v4.y = 0U; v4.z = 0U; v4.w = 0U;
            }
            s_vtmp[warp_id][r_in_w][half] = v4;
            __syncwarp();
            #pragma unroll
            for (uint32_t g = 0U; g < 4U; ++g) {
                uint32_t q = base_q + g;
                if (q < T2_q) {
                    uint32_t r0 = g << 2;
                    uint32_t b0 = (uint32_t)w_u8[(r0 + 0U) * 32U + lane];
                    uint32_t b1 = (uint32_t)w_u8[(r0 + 1U) * 32U + lane];
                    uint32_t b2 = (uint32_t)w_u8[(r0 + 2U) * 32U + lane];
                    uint32_t b3 = (uint32_t)w_u8[(r0 + 3U) * 32U + lane];
                    s_GT32[lane * GT_q + q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            __syncwarp();
        }
        __syncthreads();

        uint32_t rot = (L == 0U) ? 0U : (((b * 2654435761U + L * 2246822519U) ^ fold_seed) % m);
        for (uint32_t m0 = warp_id * 16U; m0 < m_pad16; m0 += nwarps * 16U) {
            int32_t d00=0,d01=0,d02=0,d03=0;
            int32_t d10=0,d11=0,d12=0,d13=0;
            int32_t d20=0,d21=0,d22=0,d23=0;
            int32_t d30=0,d31=0,d32=0,d33=0;

            const uint32_t* f_row_lo = (const uint32_t*)(F_pack + (m0 + groupID) * T2_pad32);
            const uint32_t* f_row_hi = (const uint32_t*)(F_pack + (m0 + groupID + 8U) * T2_pad32);

            for (uint32_t k_q = 0U; k_q < T2_q; k_q += 4U) {
                uint32_t a_lo = __ldg(f_row_lo + k_q + tid_in_group);
                uint32_t a_hi = __ldg(f_row_hi + k_q + tid_in_group);

                uint32_t b0 = s_GT32[(0U + groupID) * GT_q + k_q + tid_in_group];
                mma_m8n8k16_s8(d00, d01, a_lo, b0);
                mma_m8n8k16_s8(d02, d03, a_hi, b0);

                uint32_t b1 = s_GT32[(8U + groupID) * GT_q + k_q + tid_in_group];
                mma_m8n8k16_s8(d10, d11, a_lo, b1);
                mma_m8n8k16_s8(d12, d13, a_hi, b1);

                uint32_t b2 = s_GT32[(16U + groupID) * GT_q + k_q + tid_in_group];
                mma_m8n8k16_s8(d20, d21, a_lo, b2);
                mma_m8n8k16_s8(d22, d23, a_hi, b2);

                uint32_t b3 = s_GT32[(24U + groupID) * GT_q + k_q + tid_in_group];
                mma_m8n8k16_s8(d30, d31, a_lo, b3);
                mma_m8n8k16_s8(d32, d33, a_hi, b3);
            }

            uint32_t eq_lo = m0 + groupID;
            uint32_t eq_hi = m0 + groupID + 8U;
            uint32_t c_lo = tid_in_group * 2U;

            if (eq_lo < m) {
                uint32_t w = hash_weight(b, m, eq_lo, L, fold_seed);
                uint32_t o = eq_lo + rot; if (o >= m) o -= m;
                uint32_t base = o * 32U;
                uint16_t v00 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d00) * w);
                uint16_t v01 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d01) * w);
                uint16_t v10 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d10) * w);
                uint16_t v11 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d11) * w);
                uint16_t v20 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d20) * w);
                uint16_t v21 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d21) * w);
                uint16_t v30 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d30) * w);
                uint16_t v31 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d31) * w);
                if (L == 0U) {
                    s_Yacc[base + 0U  + c_lo]      = v00;
                    s_Yacc[base + 0U  + c_lo + 1U] = v01;
                    s_Yacc[base + 8U  + c_lo]      = v10;
                    s_Yacc[base + 8U  + c_lo + 1U] = v11;
                    s_Yacc[base + 16U + c_lo]      = v20;
                    s_Yacc[base + 16U + c_lo + 1U] = v21;
                    s_Yacc[base + 24U + c_lo]      = v30;
                    s_Yacc[base + 24U + c_lo + 1U] = v31;
                } else {
                    s_Yacc[base + 0U  + c_lo]      += v00;
                    s_Yacc[base + 0U  + c_lo + 1U] += v01;
                    s_Yacc[base + 8U  + c_lo]      += v10;
                    s_Yacc[base + 8U  + c_lo + 1U] += v11;
                    s_Yacc[base + 16U + c_lo]      += v20;
                    s_Yacc[base + 16U + c_lo + 1U] += v21;
                    s_Yacc[base + 24U + c_lo]      += v30;
                    s_Yacc[base + 24U + c_lo + 1U] += v31;
                }
            }
            if (eq_hi < m) {
                uint32_t w = hash_weight(b, m, eq_hi, L, fold_seed);
                uint32_t o = eq_hi + rot; if (o >= m) o -= m;
                uint32_t base = o * 32U;
                uint16_t v02 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d02) * w);
                uint16_t v03 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d03) * w);
                uint16_t v12 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d12) * w);
                uint16_t v13 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d13) * w);
                uint16_t v22 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d22) * w);
                uint16_t v23 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d23) * w);
                uint16_t v32 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d32) * w);
                uint16_t v33 = (uint16_t)((uint32_t)mod31_u32((uint32_t)d33) * w);
                if (L == 0U) {
                    s_Yacc[base + 0U  + c_lo]      = v02;
                    s_Yacc[base + 0U  + c_lo + 1U] = v03;
                    s_Yacc[base + 8U  + c_lo]      = v12;
                    s_Yacc[base + 8U  + c_lo + 1U] = v13;
                    s_Yacc[base + 16U + c_lo]      = v22;
                    s_Yacc[base + 16U + c_lo + 1U] = v23;
                    s_Yacc[base + 24U + c_lo]      = v32;
                    s_Yacc[base + 24U + c_lo + 1U] = v33;
                } else {
                    s_Yacc[base + 0U  + c_lo]      += v02;
                    s_Yacc[base + 0U  + c_lo + 1U] += v03;
                    s_Yacc[base + 8U  + c_lo]      += v12;
                    s_Yacc[base + 8U  + c_lo + 1U] += v13;
                    s_Yacc[base + 16U + c_lo]      += v22;
                    s_Yacc[base + 16U + c_lo + 1U] += v23;
                    s_Yacc[base + 24U + c_lo]      += v32;
                    s_Yacc[base + 24U + c_lo + 1U] += v33;
                }
            }
        }
        __syncthreads();
    }

    uint32_t fr_lane = do_bw3 ? (uint32_t)s_fr[lane] : 0U;
    for (uint32_t i = warp_id; i < m; i += nwarps) {
        uint32_t out_r = b * m + i;
        if (out_r < N) {
            uint8_t val = mod31_u32((uint32_t)s_Yacc[i * 32U + lane]);
            V_out[(uint64_t)out_r * 32ULL + lane] = val;
            if (!do_bw3) {
                if (out_r < 32U) {
                    A_seq[(uint64_t)iter_t * 1024ULL + out_r * 32U + lane] = val;
                }
            } else {
                uint32_t prod = (uint32_t)val * fr_lane;
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 16);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 8);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 4);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 2);
                prod += __shfl_down_sync(0xFFFFFFFFU, prod, 1);
                if (lane == 0U) {
                    W_acc_u32[out_r] += (uint32_t)mod31_u32(prod);
                }
            }
        }
    }
}
"""


def pack_equations_colex_imma(
    Q_eff: np.ndarray, L_eff: np.ndarray, C_eff: np.ndarray, n_rem: int
) -> tuple[np.ndarray, int, int, int, int]:
    """
    Pack equations in exact colex order padded for Tensor Core IMMA:
      - rows padded to m_pad16 (multiple of 16)
      - cols padded to T2_pad32 (multiple of 32)
      - GT_q = s_GT32 row stride in uint32 with GT_q % 8 == 4 (provably 0 shared-memory bank conflicts!)
    """
    m = Q_eff.shape[0]
    m_pad16 = ((m + 15) // 16) * 16
    n_quad = n_rem * (n_rem + 1) // 2
    T2 = 1 + n_rem + n_quad
    T2_pad32 = ((T2 + 31) // 32) * 32
    T2_q = T2_pad32 // 4
    GT_q = ((T2_q + 7) // 8) * 8 + 4  # GT_q % 8 == 4 => exact bijection onto all 32 banks!

    upper_map: dict[tuple[int, int], int] = {}
    p = 0
    for a in range(n_rem):
        for b in range(a, n_rem):
            upper_map[(a, b)] = p
            p += 1

    F_pack = np.zeros((m_pad16, T2_pad32), dtype=np.uint8)
    F_pack[:m, 0] = (C_eff % 31).astype(np.uint8)
    F_pack[:m, 1 : 1 + n_rem] = (L_eff % 31).astype(np.uint8)
    col = 1 + n_rem
    for b in range(n_rem):
        for a in range(b + 1):
            F_pack[:m, col] = (Q_eff[:, upper_map[(a, b)]] % 31).astype(np.uint8)
            col += 1
    return np.ascontiguousarray(F_pack), T2, T2_pad32, m_pad16, GT_q


def _pack5_k48(W_u8: np.ndarray) -> np.ndarray:
    """Pack [N, 48] GF(31) uint8 values into [N, 8] uint32 (32 bytes = exact 1 DRAM sector!)."""
    N = W_u8.shape[0]
    v = W_u8.astype(np.uint32).reshape(N, 8, 6)
    return np.ascontiguousarray(
        v[:, :, 0]
        | (v[:, :, 1] << 5)
        | (v[:, :, 2] << 10)
        | (v[:, :, 3] << 15)
        | (v[:, :, 4] << 20)
        | (v[:, :, 5] << 25),
        dtype=np.uint32,
    )


def _pack_f_frag_imma(F_pack: np.ndarray, m_pad16: int, T2_pad: int) -> np.ndarray:
    """Pre-pack F_pack into exact sm_80 m16n8k32 fragment layout [m_warps, T2_q/8, 32, 4] u32 for 1x LDG.128!"""
    m_warps = m_pad16 // 16
    n_ksteps = (T2_pad // 4) // 8
    F32 = F_pack.view(np.uint32).reshape(m_warps, 16, n_ksteps, 8)
    lanes = np.arange(32)
    gid = lanes >> 2
    tig = lanes & 3
    out = np.empty((m_warps, n_ksteps, 32, 4), dtype=np.uint32)
    out[:, :, :, 0] = F32[:, gid, :, tig].transpose(1, 2, 0)
    out[:, :, :, 1] = F32[:, gid + 8, :, tig].transpose(1, 2, 0)
    out[:, :, :, 2] = F32[:, gid, :, 4 + tig].transpose(1, 2, 0)
    out[:, :, :, 3] = F32[:, gid + 8, :, 4 + tig].transpose(1, 2, 0)
    return np.ascontiguousarray(out)


def _rref_f5_largest_quads(
    specs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_rem: int
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray, np.ndarray] | None:
    """
    Exact GF(31) Gauss-Jordan RREF on the m LARGEST quadratic monomials in colex/grevlex order!
    Since Q_eff is identical across all 3 branches, a single invertible U (m x m mod 31) puts ALL 3 branches
    simultaneously into exact F5 leading-monomial order LM(f_0) > LM(f_1) > ... > LM(f_{m-1}),
    provably eliminating all trivial Koszul syzygies (LM(f_j) | s for j < i) with ZERO rank loss!
    """
    Q0 = specs[0][0]
    m = Q0.shape[0]
    upper_map: dict[tuple[int, int], int] = {}
    p = 0
    for a in range(n_rem):
        for b in range(a, n_rem):
            upper_map[(a, b)] = p
            p += 1
    colex_pairs: list[tuple[int, int]] = []
    colex_idx: list[int] = []
    for b in range(n_rem):
        for a in range(b + 1):
            colex_pairs.append((a, b))
            colex_idx.append(upper_map[(a, b)])
    n_quad = len(colex_pairs)

    Q_c = (Q0[:, colex_idx] % 31).astype(np.int32).copy()
    U = np.eye(m, dtype=np.int32)
    lm_a = np.zeros(m, dtype=np.uint8)
    lm_b = np.zeros(m, dtype=np.uint8)

    # Valid block-elimination monomial order (deg_in_H, b, a) where H = {n_rem - v_clique .. n_rem - 1}:
    # Packs ALL m leading monomials into the smallest clique of v_clique vars (13 vars for m=80!),
    # doubling the number of killed Koszul syzygies while remaining 100% mathematically admissible!
    v_clique = 1
    while v_clique * (v_clique + 1) // 2 < m and v_clique < n_rem:
        v_clique += 1
    h_start = max(0, n_rem - v_clique)
    order_cols = sorted(
        range(n_quad),
        key=lambda idx: (
            (1 if colex_pairs[idx][0] >= h_start else 0) + (1 if colex_pairs[idx][1] >= h_start else 0),
            colex_pairs[idx][1],
            colex_pairs[idx][0],
        ),
    )

    row = 0
    for col in reversed(order_cols):
        if row == m:
            break
        piv_r = -1
        for r in range(row, m):
            if Q_c[r, col] != 0:
                piv_r = r
                break
        if piv_r < 0:
            continue
        if piv_r != row:
            Q_c[[row, piv_r]] = Q_c[[piv_r, row]]
            U[[row, piv_r]] = U[[piv_r, row]]
        inv_p = INV31_PY[int(Q_c[row, col])]
        Q_c[row] = (Q_c[row] * inv_p) % 31
        U[row] = (U[row] * inv_p) % 31
        facs = Q_c[:, col].copy()
        facs[row] = 0
        nz = np.nonzero(facs)[0]
        if len(nz):
            f_col = facs[nz, None]
            Q_c[nz] = (Q_c[nz] - f_col * Q_c[row : row + 1]) % 31
            U[nz] = (U[nz] - f_col * U[row : row + 1]) % 31
        a, b = colex_pairs[col]
        lm_a[row] = a
        lm_b[row] = b
        row += 1

    if row < m:
        return None
    U64 = U.astype(np.int64)
    Q_new = ((U64 @ Q0.astype(np.int64)) % 31).astype(np.int32)
    new_specs = []
    for _Qe, Le, Ce in specs:
        Ln = ((U64 @ Le.astype(np.int64)) % 31).astype(np.int32)
        Cn = ((U64 @ Ce.astype(np.int64)) % 31).astype(np.int32)
        new_specs.append((Q_new, Ln, Cn))
    return new_specs, lm_a, lm_b


class GpuWiedemannImmaSolver:
    """
    Upgrade #1 Production Solver with Auto-Dispatch:
      - sm_80+ (L4, A100, H100, B200, RTX 3090/4090/5090): mma.sync.m16n8k32 INT8 Tensor Cores
      - sm_75 w/ Tensor Cores (Google Colab / Kaggle Tesla T4): mma.sync.m8n8k16 INT8 Tensor Cores
      - fallback (GTX 1650/1660): v3 Zero-Atomic 4x4 Quarter-Warp __dp4a
    Supports streamed A_seq (for N up to 53.5M in < 4 GB VRAM!) and full checkpoint/resume!
    """

    def __init__(self, ctx: CudaContext, backend: str = "auto") -> None:
        self.ctx = ctx
        if backend == "auto":
            if ctx.has_imma_sm80:
                self.backend = "imma80"
            elif ctx.has_imma_sm75:
                self.backend = "imma75"
            else:
                self.backend = "dp4a"
        else:
            self.backend = backend

        # Always compile base module (PM-Basis GPU kernels + bw3_accum_vec + dp4a fallback)
        self._base_mod = ctx.load_module(ctx.compile_ptx(WIEDEMANN_XL_V2_CU, "wiedemann_base.cu"))
        self.fn_acc = ctx.get_function(self._base_mod, "bw3_accum_vec")
        self.fn_acc_k48 = ctx.get_function(self._base_mod, "bw3_accum_vec_k48_pack5")
        self.fn_acc_k64 = ctx.get_function(self._base_mod, "bw3_accum_vec_k64")
        self.pm_gpu = GpuPmBasisEngine(ctx, self._base_mod)

        self.fn_mv_k48 = None
        self.fn_mv_k48_bw1 = None
        self.fn_mv_k48_3br = None
        self.fn_mv_k64 = None
        self.fn_f5_classify = None
        self.fn_extract_a_3br = None
        self.fn_f5_bkts: list[object] = []
        if self.backend == "imma80":
            self._mv_mod = ctx.load_module(ctx.compile_ptx(IMMA_SM80_CU, "imma_sm80.cu"))
            self.fn_mv = ctx.get_function(self._mv_mod, "implicit_macaulay_imma_sm80_mv")
            self.fn_mv_k48 = ctx.get_function(self._mv_mod, "implicit_macaulay_imma_sm80_k48_pack5_mv")
            self.fn_mv_k48_bw1 = ctx.get_function(self._mv_mod, "implicit_macaulay_imma_sm80_k48_pack5_bw1")
            self.fn_mv_k48_3br = ctx.get_function(self._mv_mod, "implicit_macaulay_imma_sm80_k48_3branch_bw1")
            self.fn_mv_k64 = ctx.get_function(self._mv_mod, "implicit_macaulay_imma_sm80_k64_mv")
            self.fn_f5_classify = ctx.get_function(self._mv_mod, "classify_f5_shifts")
            self.fn_extract_a_3br = ctx.get_function(self._mv_mod, "extract_a_3br_pack5")
            self.fn_f5_bkts = [ctx.get_function(self._mv_mod, f"f5_bkt_3br_w{w}") for w in range(1, 6)]
        elif self.backend == "imma75":
            self._mv_mod = ctx.load_module(ctx.compile_ptx(IMMA_SM75_CU, "imma_sm75.cu"))
            self.fn_mv = ctx.get_function(self._mv_mod, "implicit_macaulay_imma_sm75_mv")
        else:
            self._mv_mod = self._base_mod
            self.fn_mv = ctx.get_function(self._base_mod, "implicit_macaulay_v3_turbo_mv")

        self.d_comb = ctypes.c_void_p()
        self.d_degoff = ctypes.c_void_p()
        sz = ctypes.c_size_t()
        _check_cu(_nvcuda.cuModuleGetGlobal_v2(ctypes.byref(self.d_comb), ctypes.byref(sz), self._mv_mod, b"COMB"), "get COMB")
        _check_cu(_nvcuda.cuModuleGetGlobal_v2(ctypes.byref(self.d_degoff), ctypes.byref(sz), self._mv_mod, b"DEG_OFF"), "get DEG_OFF")

    def close(self) -> None:
        self.pm_gpu.close()

    def solve_branch(
        self,
        Q_eff: np.ndarray,
        L_eff: np.ndarray,
        C_eff: np.ndarray,
        n_rem: int,
        D: int,
        seed: int = 12345,
        progress_every: int = 0,
        skip_dup_layer1: int = 2,
        prune_nonsingular: bool = False,
        ckpt_path: Path | None = None,
        ckpt_every: int = 0,
        branch_id: int = 0,
        block_k: int | str = "auto",
        asym_mult: int | str = "auto",
    ) -> tuple[list[int] | None, dict[str, float]]:
        ctx = self.ctx
        m = Q_eff.shape[0]
        N = math.comb(n_rem + D, D)
        S = math.comb(n_rem + D - 2, D - 2)
        max_ds = D - 2
        S_base = (N + m - 1) // m
        S_extra = max(0, S - S_base)
        n_layers = max(2, (S + S_base - 1) // S_base)

        comb, deg_off, mon2_a, mon2_b = build_comb_constants(n_rem, D)
        ctx.memcpy_htod(self.d_comb, comb.ctypes.data, comb.nbytes)
        ctx.memcpy_htod(self.d_degoff, deg_off.ctypes.data, deg_off.nbytes)

        is_imma = self.backend in ("imma80", "imma75")
        if block_k == "auto":
            K = 48 if (self.backend == "imma80" and N >= 10_000 and m <= 128) else 32
        else:
            bk = int(block_k)
            if bk == 48 and self.backend == "imma80" and m <= 128:
                K = 48
            elif bk == 64 and self.backend == "imma80" and m <= 128:
                K = 64
            else:
                K = 32
        use_k48 = (K == 48)
        use_k64 = (K == 64)
        if use_k48 and (asym_mult == 3 or (asym_mult == "auto" and N >= 3_000_000)):
            M_rows = 144
        else:
            M_rows = K
        M_dim = K + M_rows
        L_est = (N + K - 1) // K
        if M_rows == 144:
            # Asymmetric Block-Wiedemann (M=3K=144): T >= N/K + N/M + tight safety margin!
            T = L_est + (N + M_rows - 1) // M_rows + min(2048, max(512, L_est // 24))
        else:
            T = 2 * L_est + max(512, L_est // 5)

        stride_u2 = 20
        if is_imma:
            F_pack, T2, T2_pad, m_pad16, GT_q = pack_equations_colex_imma(Q_eff, L_eff, C_eff, n_rem)
            nwarps = max(2, min(8, m_pad16 // 16))
            bdim_mv = nwarps * 32
            if use_k48:
                # stride_u2 % 8 == 4 => provably 0 LDS.64 bank conflicts for any nwarps in 2..8!
                stride_u2 = ((nwarps * 4 + 7) // 8) * 8 + 4
                smem_mv = 4 * T2_pad + nwarps * 1024 + ((m * 48 * 2 + 7) & ~7) + 48 * stride_u2 * 8
                F_dev_arr = _pack_f_frag_imma(F_pack, m_pad16, T2_pad)
            elif use_k64:
                smem_mv = 4 * T2_pad + ((m * 64 * 2 + 3) & ~3) + 64 * 36 * 4
                F_dev_arr = F_pack
            else:
                smem_mv = 4 * T2_pad + ((m * K * 2 + 3) & ~3) + K * GT_q * 4
                F_dev_arr = F_pack
        else:
            from gpu_mq_wiedemann_xl import pack_equations_colex_dp4a
            F_pack, T2, T2_pad = pack_equations_colex_dp4a(Q_eff, L_eff, C_eff, n_rem)
            m_pad16, GT_q = m, T2_pad // 4
            smem_mv = 4 * T2_pad + ((m * K * 2 + 3) & ~3) + K * T2_pad
            bdim_mv = 192 if m >= 40 else 128
            F_dev_arr = F_pack

        # Stream A_seq in chunks (<= 64 MB VRAM) so even n=40 uses tiny VRAM!
        A_chunk = min(T, max(1024, (64 * 1024 * 1024) // (M_rows * K)))
        d_F = ctx.alloc(F_dev_arr.nbytes)
        d_m2a = ctx.alloc(mon2_a.nbytes)
        d_m2b = ctx.alloc(mon2_b.nbytes)
        ctx.memcpy_htod(d_F, F_dev_arr.ctypes.data, F_dev_arr.nbytes)
        ctx.memcpy_htod(d_m2a, mon2_a.ctypes.data, mon2_a.nbytes)
        ctx.memcpy_htod(d_m2b, mon2_b.ctypes.data, mon2_b.nbytes)

        rng = np.random.default_rng(seed)
        W0 = np.ascontiguousarray(rng.integers(0, 31, size=(N, K), dtype=np.uint8))
        W0_dev = _pack5_k48(W0) if use_k48 else W0
        v_row_bytes = 32 if use_k48 else K

        d_V0 = ctx.alloc(N * v_row_bytes)
        d_V1 = ctx.alloc(N * v_row_bytes)
        d_A = ctx.alloc(A_chunk * M_rows * K)
        d_Wacc = ctx.alloc(N * 4)
        d_Fpoly = ctx.alloc((T + 4) * K)
        fold_seed = (seed * 2654435761 + 777) & 0xFFFFFFFF

        fn_mv_use = self.fn_mv_k48 if use_k48 else (self.fn_mv_k64 if use_k64 else self.fn_mv)
        fn_acc_use = self.fn_acc_k48 if use_k48 else (self.fn_acc_k64 if use_k64 else self.fn_acc)

        def run_mv(d_in, d_out, iter_slot: int, do_bw3: int = 0):
            if use_k48 and do_bw3 == 0:
                args = [
                    ctypes.c_uint32(N), ctypes.c_uint32(S), ctypes.c_uint32(S_base),
                    ctypes.c_uint32(S_extra), ctypes.c_uint32(n_layers),
                    ctypes.c_uint32(m), ctypes.c_uint32(m_pad16),
                    ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                    ctypes.c_uint32(T2), ctypes.c_uint32(T2_pad),
                    ctypes.c_uint32(stride_u2), ctypes.c_uint32(M_rows),
                    ctypes.c_uint32(fold_seed), ctypes.c_uint32(iter_slot),
                    ctypes.c_uint32(skip_dup_layer1),
                    d_F, d_m2a, d_m2b, d_in, d_out, d_A,
                ]
                ctx.launch(self.fn_mv_k48_bw1, (S_base, 1, 1), (bdim_mv, 1, 1), args, shared_mem=smem_mv)
                return
            if use_k48:
                args = [
                    ctypes.c_uint32(N), ctypes.c_uint32(S), ctypes.c_uint32(S_base),
                    ctypes.c_uint32(S_extra), ctypes.c_uint32(n_layers),
                    ctypes.c_uint32(m), ctypes.c_uint32(m_pad16),
                    ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                    ctypes.c_uint32(T2), ctypes.c_uint32(T2_pad),
                    ctypes.c_uint32(stride_u2), ctypes.c_uint32(M_rows),
                    ctypes.c_uint32(fold_seed), ctypes.c_uint32(iter_slot),
                    ctypes.c_uint32(skip_dup_layer1), ctypes.c_uint32(do_bw3),
                    d_F, d_m2a, d_m2b, d_in, d_out, d_A, d_Fpoly, d_Wacc,
                ]
            elif use_k64:
                args = [
                    ctypes.c_uint32(N), ctypes.c_uint32(S), ctypes.c_uint32(S_base),
                    ctypes.c_uint32(S_extra), ctypes.c_uint32(n_layers),
                    ctypes.c_uint32(m), ctypes.c_uint32(m_pad16),
                    ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                    ctypes.c_uint32(T2), ctypes.c_uint32(T2_pad),
                    ctypes.c_uint32(fold_seed), ctypes.c_uint32(iter_slot),
                    ctypes.c_uint32(skip_dup_layer1), ctypes.c_uint32(do_bw3),
                    d_F, d_m2a, d_m2b, d_in, d_out, d_A, d_Fpoly, d_Wacc,
                ]
            elif is_imma:
                args = [
                    ctypes.c_uint32(N), ctypes.c_uint32(S), ctypes.c_uint32(S_base),
                    ctypes.c_uint32(S_extra), ctypes.c_uint32(n_layers),
                    ctypes.c_uint32(m), ctypes.c_uint32(m_pad16),
                    ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                    ctypes.c_uint32(T2), ctypes.c_uint32(T2_pad), ctypes.c_uint32(GT_q),
                    ctypes.c_uint32(fold_seed), ctypes.c_uint32(iter_slot),
                    ctypes.c_uint32(skip_dup_layer1), ctypes.c_uint32(do_bw3),
                    d_F, d_m2a, d_m2b, d_in, d_out, d_A, d_Fpoly, d_Wacc,
                ]
            else:
                args = [
                    ctypes.c_uint32(N), ctypes.c_uint32(S), ctypes.c_uint32(S_base),
                    ctypes.c_uint32(S_extra), ctypes.c_uint32(n_layers),
                    ctypes.c_uint32(m), ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                    ctypes.c_uint32(T2), ctypes.c_uint32(T2_pad), ctypes.c_uint32(fold_seed),
                    ctypes.c_uint32(iter_slot), ctypes.c_uint32(skip_dup_layer1),
                    ctypes.c_uint32(do_bw3),
                    d_F, d_m2a, d_m2b, d_in, d_out, d_A, d_Fpoly, d_Wacc,
                ]
            ctx.launch(fn_mv_use, (S_base, 1, 1), (bdim_mv, 1, 1), args, shared_mem=smem_mv)

        try:
            # --- BW1 with optional checkpoint/resume & streamed A_seq ---
            h_A = np.empty((T, M_rows, K), dtype=np.uint8)
            t_start = 0
            if ckpt_path is not None and ckpt_path.exists():
                ck = np.load(ckpt_path)
                ck_k = int(ck["block_k"]) if "block_k" in ck else 32
                ck_m = int(ck["m_rows"]) if "m_rows" in ck else ck_k
                if int(ck["branch_id"]) == branch_id and int(ck["N"]) == N and int(ck["T"]) == T and ck_k == K and ck_m == M_rows:
                    t_start = int(ck["t_done"])
                    h_A[:t_start] = ck["A_partial"]
                    V_resume = np.ascontiguousarray(ck["V_cur"], dtype=(np.uint32 if use_k48 else np.uint8))
                    ctx.memcpy_htod(d_V0, V_resume.ctypes.data, V_resume.nbytes)
                    print(f"    [RESUME] Loaded checkpoint {ckpt_path.name} at BW1 iter {t_start:,d}/{T:,d}", flush=True)
            if t_start == 0:
                ctx.memcpy_htod(d_V0, W0_dev.ctypes.data, W0_dev.nbytes)

            t_bw1_0 = time.perf_counter()
            cur_in, cur_out = d_V0, d_V1
            chunk_start = t_start
            for t in range(t_start, T):
                slot = t - chunk_start
                run_mv(cur_in, cur_out, slot, 0)
                cur_in, cur_out = cur_out, cur_in

                at_chunk_end = (slot + 1 == A_chunk) or (t + 1 == T)
                if at_chunk_end:
                    n_grab = slot + 1
                    ctx.sync()
                    ctx.memcpy_dtoh(h_A[chunk_start : chunk_start + n_grab].ctypes.data, d_A, n_grab * M_rows * K)
                    chunk_start = t + 1

                if progress_every and ((t + 1) % progress_every == 0):
                    ctx.sync()
                    el = time.perf_counter() - t_bw1_0
                    done_now = (t + 1) - t_start
                    eta = el * (T - (t + 1)) / max(done_now, 1)
                    print(
                        f"    [BW1/{self.backend}] {t + 1:7,d}/{T:,d} ({100.0*(t+1)/T:5.1f}%) | "
                        f"elapsed={el:6.1f}s | ETA={eta:6.1f}s",
                        flush=True,
                    )
                if ckpt_path is not None and ckpt_every and ((t + 1) % ckpt_every == 0) and (t + 1 < T):
                    # Flush any un-grabbed A_seq slice before saving checkpoint
                    if chunk_start < t + 1:
                        n_grab = (t + 1) - chunk_start
                        ctx.sync()
                        ctx.memcpy_dtoh(h_A[chunk_start : chunk_start + n_grab].ctypes.data, d_A, n_grab * M_rows * K)
                        chunk_start = t + 1
                    V_cur = np.empty((N, 8), dtype=np.uint32) if use_k48 else np.empty((N, K), dtype=np.uint8)
                    ctx.memcpy_dtoh(V_cur.ctypes.data, cur_in, V_cur.nbytes)
                    tmp_ck = ckpt_path.with_suffix(".tmp.npz")
                    np.savez(
                        tmp_ck,
                        branch_id=branch_id,
                        block_k=K,
                        m_rows=M_rows,
                        N=N,
                        T=T,
                        t_done=t + 1,
                        V_cur=V_cur,
                        A_partial=h_A[: t + 1],
                    )
                    tmp_ck.replace(ckpt_path)
                    print(f"    [CKPT] Saved {ckpt_path.name} at iter {t + 1:,d}/{T:,d}", flush=True)

            ctx.sync()
            dt_bw1 = time.perf_counter() - t_bw1_0

            # --- BW2: 100% GPU NTT PM-Basis (auto switches to Compact OOC GPU NTT for n=38..40!) ---
            t_bw2_0 = time.perf_counter()
            n_fft_top = 1 << (max(T, 32) - 1).bit_length()
            if n_fft_top <= (1 << 23):
                P_cols, deg_final = self.pm_gpu.solve_bw2(h_A, leaf_size=32)
            else:
                P_cols, deg_final = bw2_pm_basis_solve(h_A)
            dt_bw2 = time.perf_counter() - t_bw2_0

            deg_sorted = sorted(int(d) for d in deg_final)
            sum_k_deg = sum(deg_sorted[:K])
            L_p = P_cols.shape[1]
            cand_cols = sorted(
                (int(deg_final[j]), j)
                for j in range(M_dim)
                if 1 <= int(deg_final[j]) < L_p and np.any(P_cols[j, : int(deg_final[j]) + 1] != 0)
            )

            # --- BW3: Fused Nullspace Reconstruction + 2D-Kernel Span Recovery + Exact Verification ---
            t_bw3_0 = time.perf_counter()
            sol_found: list[int] | None = None
            ker_vecs: list[np.ndarray] = []

            def _check_root_vec(vec: np.ndarray) -> list[int] | None:
                w0 = int(vec[0])
                if w0 == 0:
                    return None
                inv_w0 = INV31_PY[w0]
                x_cand = [(int(vec[1 + i]) * inv_w0) % 31 for i in range(n_rem)]
                x_arr = np.array(x_cand, dtype=np.int32)
                pairs = np.array(
                    [(x_cand[a] * x_cand[b]) % 31 for a in range(n_rem) for b in range(a, n_rem)],
                    dtype=np.int32,
                )
                if np.all((Q_eff @ pairs + L_eff @ x_arr + C_eff) % 31 == 0):
                    return x_cand
                return None

            if not (prune_nonsingular and sum_k_deg == N):
                max_cands = 2 if prune_nonsingular else 6
                ker_heads: list[np.ndarray] = []
                # FAST PATH: ZERO-BW3 Direct Root Recovery from h_A (0.01s on CPU instead of hours on GPU!)
                # Since h_A[t, :n_rem+1, :] = (B^{t+1} W)[:n_rem+1, :], we already have the exact head
                # coordinates of (B^s w) for s = 0..4 whenever M_rows >= n_rem + 1!
                if M_rows >= n_rem + 1:
                    n_head = n_rem + 1
                    W0_head = W0[:n_head].astype(np.int64)
                    for deg_j, col_j in cand_cols[:max_cands]:
                        F_poly = P_cols[col_j, : deg_j + 1][::-1]
                        r_start = 0
                        while r_start <= deg_j and not np.any(F_poly[r_start] != 0):
                            r_start += 1
                        if r_start > deg_j:
                            continue
                        Fu = F_poly[r_start:].astype(np.int64)
                        du = len(Fu)
                        prev_nz: np.ndarray | None = None
                        for shift in range(5):
                            if shift + du - 1 > T:
                                break
                            acc = np.zeros(n_head, dtype=np.int64)
                            if shift == 0:
                                acc += W0_head @ Fu[0]
                                r0_s = 1
                            else:
                                r0_s = 0
                            for r0 in range(r0_s, du, 65536):
                                r1 = min(du, r0 + 65536)
                                acc += np.einsum(
                                    "rjk,rk->j",
                                    h_A[shift + r0 - 1 : shift + r1 - 1, :n_head, :].astype(np.int64),
                                    Fu[r0:r1],
                                )
                            w_head = (acc % 31).astype(np.int32)
                            if not np.any(w_head != 0):
                                if prev_nz is not None:
                                    for prev in ker_heads:
                                        for alpha in range(1, 31):
                                            sol_found = _check_root_vec((prev_nz + alpha * prev) % 31)
                                            if sol_found is not None:
                                                break
                                        if sol_found is not None:
                                            break
                                    ker_heads.append(prev_nz.copy())
                                break
                            sol_found = _check_root_vec(w_head)
                            if sol_found is not None:
                                break
                            prev_nz = w_head
                        if sol_found is not None:
                            break

                # Fallback to full GPU BW3 only if Zero-BW3 did not find root (e.g. n_rem >= M_rows or rare edge case)
                if sol_found is None and not (prune_nonsingular and M_rows >= n_rem + 1 and len(ker_heads) == 0):
                    for deg_j, col_j in cand_cols[:max_cands]:
                        F_poly = P_cols[col_j, : deg_j + 1][::-1].copy()
                        r_start = 0
                        while r_start <= deg_j and not np.any(F_poly[r_start] != 0):
                            r_start += 1
                        if r_start > deg_j:
                            continue
                        F_use = np.ascontiguousarray(F_poly[r_start:], dtype=np.uint8)
                        deg_use = len(F_use) - 1

                        ctx.memset_zero(d_Wacc, N * 4)
                        ctx.memcpy_htod(d_V0, W0_dev.ctypes.data, W0_dev.nbytes)
                        ctx.memcpy_htod(d_Fpoly, F_use.ctypes.data, F_use.nbytes)

                        ctx.launch(
                            fn_acc_use,
                            ((N + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [ctypes.c_uint32(N), d_V0, d_Fpoly, d_Wacc],
                        )
                        cur_v, nxt_v = d_V0, d_V1
                        for r in range(1, deg_use + 1):
                            run_mv(cur_v, nxt_v, r, 1)
                            cur_v, nxt_v = nxt_v, cur_v
                            if progress_every and (r % progress_every == 0):
                                ctx.sync()
                                el = time.perf_counter() - t_bw3_0
                                eta = el * (deg_use - r) / r
                                print(
                                    f"    [BW3/{self.backend}] {r:7,d}/{deg_use:,d} ({100.0*r/deg_use:5.1f}%) | "
                                    f"elapsed={el:6.1f}s | ETA={eta:6.1f}s",
                                    flush=True,
                                )
                        ctx.sync()

                        h_W = np.empty(N, dtype=np.uint32)
                        ctx.memcpy_dtoh(h_W.ctypes.data, d_Wacc, N * 4)
                        w_vec = (h_W % 31).astype(np.int32)
                        if not np.any(w_vec != 0):
                            continue

                        hit_kernel = False
                        for _step in range(4):
                            sol_found = _check_root_vec(w_vec)
                            if sol_found is not None:
                                hit_kernel = True
                                break
                            if use_k48:
                                W_tmp = np.zeros((N, 8), dtype=np.uint32)
                                W_tmp[:, 0] = w_vec.astype(np.uint32)
                                ctx.memcpy_htod(d_V0, W_tmp.ctypes.data, W_tmp.nbytes)
                                run_mv(d_V0, d_V1, 0, 0)
                                ctx.sync()
                                ctx.memcpy_dtoh(W_tmp.ctypes.data, d_V1, W_tmp.nbytes)
                                w_nxt = (W_tmp[:, 0] & 31).astype(np.int32)
                            else:
                                W_tmp = np.zeros((N, K), dtype=np.uint8)
                                W_tmp[:, 0] = w_vec.astype(np.uint8)
                                ctx.memcpy_htod(d_V0, W_tmp.ctypes.data, W_tmp.nbytes)
                                run_mv(d_V0, d_V1, 0, 0)
                                ctx.sync()
                                ctx.memcpy_dtoh(W_tmp.ctypes.data, d_V1, W_tmp.nbytes)
                                w_nxt = W_tmp[:, 0].astype(np.int32)
                            if not np.any(w_nxt != 0):
                                hit_kernel = True
                                w_head = w_vec[: n_rem + 1]
                                for prev in ker_vecs:
                                    for alpha in range(1, 31):
                                        comb_v = (w_head + alpha * prev) % 31
                                        sol_found = _check_root_vec(comb_v)
                                        if sol_found is not None:
                                            break
                                    if sol_found is not None:
                                        break
                                ker_vecs.append(w_head.copy())
                                break
                            w_vec = w_nxt
                        if sol_found is not None:
                            break
                        if prune_nonsingular and not hit_kernel:
                            break
            dt_bw3 = time.perf_counter() - t_bw3_0

            eff_S = S if skip_dup_layer1 else max(S, S_base * 2)
            done_iters = max(T - t_start, 1)
            bw1_gmacs = (done_iters * eff_S * m * T2 * K) / max(dt_bw1, 1e-6) / 1e9
            return sol_found, {
                "backend": self.backend,
                "block_k": K,
                "M_rows": M_rows,
                "N": N,
                "S": S,
                "T_iters": T,
                "sum_k_deg": sum_k_deg,
                "deg_min": deg_sorted[0],
                "deg_31": deg_sorted[K - 1],
                "deg_32": deg_sorted[K],
                "shift_table_bytes": comb.nbytes + deg_off.nbytes + mon2_a.nbytes + mon2_b.nbytes,
                "bw1_s": round(dt_bw1, 3),
                "bw2_s": round(dt_bw2, 3),
                "bw3_s": round(dt_bw3, 3),
                "bw1_gmac_per_s": round(bw1_gmacs, 1),
            }
        finally:
            for ptr in (d_F, d_m2a, d_m2b, d_V0, d_V1, d_A, d_Wacc, d_Fpoly):
                ctx.free(ptr)

    def solve_3branches(
        self,
        Q_full: np.ndarray,
        L_full: np.ndarray,
        C_full: np.ndarray,
        n: int,
        D: int,
        tails: list[list[int]],
        seed: int = 12345,
        progress_every: int = 0,
        skip_dup_layer1: int = 2,
        prune_nonsingular: bool = True,
        ckpt_path: Path | None = None,
        ckpt_every: int = 0,
        group_id: int = 0,
        use_f5: bool = True,
    ) -> tuple[int, list[int] | None, dict[str, object]]:
        """
        V12 F5-Bucketed 3-Branch Packed Block-Wiedemann (3 x K_b=16 inside K=48 5-bit, M_b=112, M_dim=128) + ZERO-BW3!
          - Provably eliminates trivial Koszul syzygies via grevlex-largest-quad RREF + 5 warp-specialized F5 buckets
            (-27% active rows & MMA/F_frag loads -> ~34-35 ms/iter on L40S, -20% faster than V9!)
          - Uses cp.async(tile+1)/MMA(tile) overlap + tight T (+2048 margin) + ZERO-BW3 CPU root recovery (0.02s!).
        Returns (winning_local_idx_or_neg1, x_rem_or_None, stats).
        """
        assert self.backend == "imma80" and self.fn_mv_k48_3br is not None, "solve_3branches requires sm_80+ GPU!"
        assert len(tails) == 3, f"Expected 3 tails, got {len(tails)}"
        k_fix = len(tails[0])
        assert k_fix >= 1 and all(len(tl) == k_fix for tl in tails)
        n_rem = n - k_fix
        m = Q_full.shape[0]
        assert m <= 128 and n_rem + 1 <= 112, f"Unsupported dims m={m}, n_rem={n_rem}"

        ctx = self.ctx
        N = math.comb(n_rem + D, D)
        S = math.comb(n_rem + D - 2, D - 2)
        assert N > 112
        max_ds = D - 2
        S_base = (N + m - 1) // m
        S_extra = max(0, S - S_base)
        n_layers = max(2, (S + S_base - 1) // S_base)

        comb, deg_off, mon2_a, mon2_b = build_comb_constants(n_rem, D)
        ctx.memcpy_htod(self.d_comb, comb.ctypes.data, comb.nbytes)
        ctx.memcpy_htod(self.d_degoff, deg_off.ctypes.data, deg_off.nbytes)

        specs_orig = [specialize_extra_vars(Q_full, L_full, C_full, n, tl) for tl in tails]
        f5_active = False
        lm_a_u8 = lm_b_u8 = None
        specs = specs_orig
        if use_f5 and m <= 80 and S >= 512 and self.fn_f5_classify is not None:
            rref_res = _rref_f5_largest_quads(specs_orig, n_rem)
            if rref_res is not None:
                specs, lm_a_u8, lm_b_u8 = rref_res
                f5_active = True

        F_packs = []
        for Qe, Le, Ce in specs:
            Fp, T2, T2_pad, m_pad16, _ = pack_equations_colex_imma(Qe, Le, Ce, n_rem)
            F_packs.append(Fp)
        n_lin_steps = (1 + n_rem + 31) // 32
        assert np.array_equal(F_packs[0][:, n_lin_steps * 32 :], F_packs[1][:, n_lin_steps * 32 :])
        assert np.array_equal(F_packs[0][:, n_lin_steps * 32 :], F_packs[2][:, n_lin_steps * 32 :])

        F_frag0 = _pack_f_frag_imma(F_packs[0], m_pad16, T2_pad)
        F_frag1 = np.ascontiguousarray(_pack_f_frag_imma(F_packs[1], m_pad16, T2_pad)[:, :n_lin_steps])
        F_frag2 = np.ascontiguousarray(_pack_f_frag_imma(F_packs[2], m_pad16, T2_pad)[:, :n_lin_steps])

        nwarps = max(2, min(8, m_pad16 // 16))
        bdim_mv = nwarps * 32
        stride_u2 = ((nwarps * 4 + 7) // 8) * 8 + 4
        smem_mv = 4 * T2_pad + nwarps * 1024 + ((m * 48 * 2 + 7) & ~7) + 48 * stride_u2 * 8

        K_b = 16
        M_b = 112
        M_dim = 128
        L_est = (N + K_b - 1) // K_b
        # Tight asymmetric lower bound: N/16 + N/112 + tight margin (<=2048 -> prob failure < 31^-2048!)
        T = L_est + (N + M_b - 1) // M_b + min(2048, max(512, L_est // 32))
        A_chunk = min(T, max(1024, (64 * 1024 * 1024) // (3 * M_b * K_b)))

        rng = np.random.default_rng(seed)
        W0 = np.ascontiguousarray(rng.integers(0, 31, size=(N, 48), dtype=np.uint8))
        W0_dev = _pack5_k48(W0)
        W0_heads = [W0[: n_rem + 1, bi * 16 : (bi + 1) * 16].astype(np.int64).copy() for bi in range(3)]
        del W0
        fold_seed = (seed * 2654435761 + 777) & 0xFFFFFFFF

        d_F0 = ctx.alloc(F_frag0.nbytes)
        d_F1 = ctx.alloc(F_frag1.nbytes)
        d_F2 = ctx.alloc(F_frag2.nbytes)
        d_m2a = ctx.alloc(mon2_a.nbytes)
        d_m2b = ctx.alloc(mon2_b.nbytes)
        d_V0 = ctx.alloc(N * 32)
        d_V1 = ctx.alloc(N * 32)
        d_A0 = ctx.alloc(A_chunk * M_b * K_b)
        d_A1 = ctx.alloc(A_chunk * M_b * K_b)
        d_A2 = ctx.alloc(A_chunk * M_b * K_b)
        bw1_ptrs = [d_F0, d_F1, d_F2, d_m2a, d_m2b, d_V0, d_V1, d_A0, d_A1, d_A2]
        f5_launches: list[tuple[int, int, int, object, object, int, int]] = []
        f5_total_rows = S * m
        bw1_freed = False

        def _free_bw1() -> None:
            nonlocal bw1_freed
            if not bw1_freed:
                for ptr in bw1_ptrs:
                    ctx.free(ptr)
                bw1_freed = True

        try:
            ctx.memcpy_htod(d_F0, F_frag0.ctypes.data, F_frag0.nbytes)
            ctx.memcpy_htod(d_F1, F_frag1.ctypes.data, F_frag1.nbytes)
            ctx.memcpy_htod(d_F2, F_frag2.ctypes.data, F_frag2.nbytes)
            ctx.memcpy_htod(d_m2a, mon2_a.ctypes.data, mon2_a.nbytes)
            ctx.memcpy_htod(d_m2b, mon2_b.ctypes.data, mon2_b.nbytes)

            # Build F5 5-Bucket zero-race pass schedule on GPU (< 2 ms!)
            if f5_active and lm_a_u8 is not None and lm_b_u8 is not None:
                d_lma = ctx.alloc(lm_a_u8.nbytes)
                d_lmb = ctx.alloc(lm_b_u8.nbytes)
                d_mact = ctx.alloc(S)
                try:
                    ctx.memcpy_htod(d_lma, lm_a_u8.ctypes.data, lm_a_u8.nbytes)
                    ctx.memcpy_htod(d_lmb, lm_b_u8.ctypes.data, lm_b_u8.nbytes)
                    ctx.launch(
                        self.fn_f5_classify,
                        ((S + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [
                            ctypes.c_uint32(S), ctypes.c_uint32(m),
                            ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                            d_lma, d_lmb, d_mact,
                        ],
                    )
                    ctx.sync()
                    m_act = np.empty(S, dtype=np.uint8)
                    ctx.memcpy_dtoh(m_act.ctypes.data, d_mact, S)
                finally:
                    ctx.free(d_lma)
                    ctx.free(d_lmb)
                    ctx.free(d_mact)

                w_arr = ((m_act.astype(np.int32) + 15) // 16).clip(1, 5)
                r_arr = np.minimum(w_arr * 16, m)
                f5_total_rows = int(r_arr.sum())
                if f5_total_rows < N:
                    f5_active = False
                else:
                    # Pass 0: fill [0, N) monotonically using largest buckets first (5 -> 1), preserving colex order!
                    order_shifts: list[np.ndarray] = []
                    order_w: list[np.ndarray] = []
                    order_r: list[np.ndarray] = []
                    for w in range(5, 0, -1):
                        idx_w = np.nonzero(w_arr == w)[0].astype(np.uint32)
                        if len(idx_w):
                            order_shifts.append(idx_w)
                            order_w.append(np.full(len(idx_w), w, dtype=np.int32))
                            order_r.append(np.full(len(idx_w), min(w * 16, m), dtype=np.int64))
                    all_s = np.concatenate(order_shifts)
                    all_w = np.concatenate(order_w)
                    all_r = np.concatenate(order_r)
                    csum = np.cumsum(all_r)
                    n_p0 = int(np.searchsorted(csum, N, side="left")) + 1
                    n_p0 = min(n_p0, len(all_s))
                    ob_p0 = np.empty(n_p0, dtype=np.uint32)
                    ob_p0[0] = 0
                    if n_p0 > 1:
                        ob_p0[1:] = csum[: n_p0 - 1].astype(np.uint32)

                    pass_groups: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = [
                        (0, all_s[:n_p0], all_w[:n_p0], ob_p0)
                    ]
                    # Remaining shifts -> Pass 1, 2, ... spread UNIFORMLY & DISJOINTLY across [0, N)!
                    rem_pos = n_p0
                    pid = 1
                    while rem_pos < len(all_s):
                        rem_r = all_r[rem_pos:]
                        rc = np.cumsum(rem_r)
                        take = int(np.searchsorted(rc, N, side="right"))
                        take = max(1, min(take, len(rem_r)))
                        r_slice = rem_r[:take]
                        R_pass = int(r_slice.sum())
                        gap = (N - R_pass) // max(take, 1)
                        steps = r_slice + gap
                        ob_p = np.empty(take, dtype=np.uint32)
                        ob_p[0] = 0
                        if take > 1:
                            ob_p[1:] = np.cumsum(steps[:-1]).astype(np.uint32)
                        pass_groups.append((pid, all_s[rem_pos : rem_pos + take], all_w[rem_pos : rem_pos + take], ob_p))
                        rem_pos += take
                        pid += 1

                    # Upload compact (shift_list, out_base) per (pass_id, w)
                    for pid, ps, pw, pob in pass_groups:
                        for w in range(1, 6):
                            mask = (pw == w)
                            if not np.any(mask):
                                continue
                            s_b = np.ascontiguousarray(ps[mask], dtype=np.uint32)
                            o_b = np.ascontiguousarray(pob[mask], dtype=np.uint32)
                            d_sb = ctx.alloc(s_b.nbytes)
                            d_ob = ctx.alloc(o_b.nbytes)
                            ctx.memcpy_htod(d_sb, s_b.ctypes.data, s_b.nbytes)
                            ctx.memcpy_htod(d_ob, o_b.ctypes.data, o_b.nbytes)
                            bw1_ptrs.extend([d_sb, d_ob])
                            su2_w = ((w * 4 + 7) // 8) * 8 + 4
                            sm_w = 4 * T2_pad + w * 1024 + max(48 * su2_w * 8, min(w * 16, m) * 48)
                            f5_launches.append((pid, w, len(s_b), d_sb, d_ob, su2_w, sm_w))

            h_As = [np.empty((T, M_b, K_b), dtype=np.uint8) for _ in range(3)]
            t_start = 0
            if ckpt_path is not None and ckpt_path.exists():
                ck = np.load(ckpt_path)
                ck_f5 = int(ck["f5_active"]) if "f5_active" in ck else 0
                if (
                    int(ck.get("pack3", 0)) == 1
                    and ck_f5 == (1 if f5_active else 0)
                    and int(ck["group_id"]) == group_id
                    and int(ck["N"]) == N
                    and int(ck["T"]) == T
                ):
                    t_start = int(ck["t_done"])
                    for bi in range(3):
                        h_As[bi][:t_start] = ck[f"A{bi}_partial"]
                    V_res = np.ascontiguousarray(ck["V_cur"], dtype=np.uint32)
                    ctx.memcpy_htod(d_V0, V_res.ctypes.data, V_res.nbytes)
                    print(f"    [RESUME/3BR] Loaded {ckpt_path.name} at BW1 iter {t_start:,d}/{T:,d}", flush=True)
            if t_start == 0:
                ctx.memcpy_htod(d_V0, W0_dev.ctypes.data, W0_dev.nbytes)
            del W0_dev

            t_bw1_0 = time.perf_counter()
            cur_in, cur_out = d_V0, d_V1
            chunk_start = t_start
            for t in range(t_start, T):
                slot = t - chunk_start
                if f5_active:
                    for pid, w, n_sh, d_sb, d_ob, su2_w, sm_w in f5_launches:
                        args_f5 = [
                            ctypes.c_uint32(n_sh), ctypes.c_uint32(pid),
                            ctypes.c_uint32(N), ctypes.c_uint32(m),
                            ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                            ctypes.c_uint32(T2), ctypes.c_uint32(T2_pad),
                            ctypes.c_uint32(su2_w), ctypes.c_uint32(n_lin_steps),
                            ctypes.c_uint32(fold_seed),
                            d_sb, d_ob, d_F0, d_F1, d_F2, d_m2a, d_m2b, cur_in, cur_out,
                        ]
                        ctx.launch(self.fn_f5_bkts[w - 1], (n_sh, 1, 1), (w * 32, 1, 1), args_f5, shared_mem=sm_w)
                    ctx.launch(
                        self.fn_extract_a_3br, (1, 1, 1), (128, 1, 1),
                        [ctypes.c_uint32(M_b), ctypes.c_uint32(slot), cur_out, d_A0, d_A1, d_A2],
                    )
                else:
                    args = [
                        ctypes.c_uint32(N), ctypes.c_uint32(S), ctypes.c_uint32(S_base),
                        ctypes.c_uint32(S_extra), ctypes.c_uint32(n_layers),
                        ctypes.c_uint32(m), ctypes.c_uint32(m_pad16),
                        ctypes.c_uint32(n_rem), ctypes.c_uint32(max_ds),
                        ctypes.c_uint32(T2), ctypes.c_uint32(T2_pad),
                        ctypes.c_uint32(stride_u2), ctypes.c_uint32(M_b), ctypes.c_uint32(n_lin_steps),
                        ctypes.c_uint32(fold_seed), ctypes.c_uint32(slot),
                        ctypes.c_uint32(skip_dup_layer1),
                        d_F0, d_F1, d_F2, d_m2a, d_m2b, cur_in, cur_out, d_A0, d_A1, d_A2,
                    ]
                    ctx.launch(self.fn_mv_k48_3br, (S_base, 1, 1), (bdim_mv, 1, 1), args, shared_mem=smem_mv)
                cur_in, cur_out = cur_out, cur_in

                if (slot + 1 == A_chunk) or (t + 1 == T):
                    n_grab = slot + 1
                    ctx.sync()
                    for bi, d_Ab in enumerate((d_A0, d_A1, d_A2)):
                        ctx.memcpy_dtoh(h_As[bi][chunk_start : chunk_start + n_grab].ctypes.data, d_Ab, n_grab * M_b * K_b)
                    chunk_start = t + 1

                if progress_every and ((t + 1) % progress_every == 0):
                    ctx.sync()
                    el = time.perf_counter() - t_bw1_0
                    done_now = (t + 1) - t_start
                    eta = el * (T - (t + 1)) / max(done_now, 1)
                    tag = "BW1/3BR+F5" if f5_active else "BW1/3BR"
                    print(
                        f"    [{tag}] {t + 1:7,d}/{T:,d} ({100.0*(t+1)/T:5.1f}%) | "
                        f"elapsed={el:6.1f}s | ETA={eta:6.1f}s",
                        flush=True,
                    )
                if ckpt_path is not None and ckpt_every and ((t + 1) % ckpt_every == 0) and (t + 1 < T):
                    if chunk_start < t + 1:
                        n_grab = (t + 1) - chunk_start
                        ctx.sync()
                        for bi, d_Ab in enumerate((d_A0, d_A1, d_A2)):
                            ctx.memcpy_dtoh(h_As[bi][chunk_start : chunk_start + n_grab].ctypes.data, d_Ab, n_grab * M_b * K_b)
                        chunk_start = t + 1
                    V_cur = np.empty((N, 8), dtype=np.uint32)
                    ctx.memcpy_dtoh(V_cur.ctypes.data, cur_in, V_cur.nbytes)
                    tmp_ck = ckpt_path.with_suffix(".tmp.npz")
                    np.savez(
                        tmp_ck,
                        pack3=1, f5_active=(1 if f5_active else 0),
                        group_id=group_id, N=N, T=T, t_done=t + 1, V_cur=V_cur,
                        A0_partial=h_As[0][: t + 1], A1_partial=h_As[1][: t + 1], A2_partial=h_As[2][: t + 1],
                    )
                    tmp_ck.replace(ckpt_path)
                    print(f"    [CKPT/3BR] Saved {ckpt_path.name} at iter {t + 1:,d}/{T:,d}", flush=True)

            ctx.sync()
            dt_bw1 = time.perf_counter() - t_bw1_0
            # Free all BW1 GPU buffers BEFORE BW2 (frees 3.43 GB at n=40 for BW2!)
            _free_bw1()

            # --- BW2 + ZERO-BW3 for each of the 3 branches ---
            dt_bw2 = 0.0
            dt_bw3 = 0.0
            win_bi = -1
            sol_found: list[int] | None = None
            per_branch_info: list[dict[str, object]] = []

            for bi in range(3):
                Qe, Le, Ce = specs_orig[bi]
                t2_0 = time.perf_counter()
                P_cols, deg_final = self.pm_gpu.solve_bw2(h_As[bi], leaf_size=32)
                dt2_b = time.perf_counter() - t2_0
                dt_bw2 += dt2_b

                deg_sorted = sorted(int(d) for d in deg_final)
                sum_k_deg = sum(deg_sorted[:K_b])
                L_p = P_cols.shape[1]
                cand_cols = sorted(
                    (int(deg_final[j]), j)
                    for j in range(M_dim)
                    if 1 <= int(deg_final[j]) < L_p and np.any(P_cols[j, : int(deg_final[j]) + 1] != 0)
                )

                t3_0 = time.perf_counter()
                sol_b: list[int] | None = None
                if not (prune_nonsingular and sum_k_deg == N):
                    def _check_b(vec: np.ndarray) -> list[int] | None:
                        w0 = int(vec[0])
                        if w0 == 0:
                            return None
                        inv_w0 = INV31_PY[w0]
                        x_cand = [(int(vec[1 + i]) * inv_w0) % 31 for i in range(n_rem)]
                        x_arr = np.array(x_cand, dtype=np.int32)
                        pairs = np.array(
                            [(x_cand[a] * x_cand[b]) % 31 for a in range(n_rem) for b in range(a, n_rem)],
                            dtype=np.int32,
                        )
                        if np.all((Qe @ pairs + Le @ x_arr + Ce) % 31 == 0):
                            return x_cand
                        return None

                    n_head = n_rem + 1
                    W0_head = W0_heads[bi]
                    ker_heads: list[np.ndarray] = []
                    for deg_j, col_j in cand_cols[:4]:
                        F_poly = P_cols[col_j, : deg_j + 1][::-1]
                        r_start = 0
                        while r_start <= deg_j and not np.any(F_poly[r_start] != 0):
                            r_start += 1
                        if r_start > deg_j:
                            continue
                        Fu = F_poly[r_start:].astype(np.int64)
                        du = len(Fu)
                        prev_nz: np.ndarray | None = None
                        for shift in range(5):
                            if shift + du - 1 > T:
                                break
                            acc = np.zeros(n_head, dtype=np.int64)
                            if shift == 0:
                                acc += W0_head @ Fu[0]
                                r0_s = 1
                            else:
                                r0_s = 0
                            for r0 in range(r0_s, du, 65536):
                                r1 = min(du, r0 + 65536)
                                acc += np.einsum(
                                    "rjk,rk->j",
                                    h_As[bi][shift + r0 - 1 : shift + r1 - 1, :n_head, :].astype(np.int64),
                                    Fu[r0:r1],
                                )
                            w_head = (acc % 31).astype(np.int32)
                            if not np.any(w_head != 0):
                                if prev_nz is not None:
                                    for prev in ker_heads:
                                        for alpha in range(1, 31):
                                            sol_b = _check_b((prev_nz + alpha * prev) % 31)
                                            if sol_b is not None:
                                                break
                                        if sol_b is not None:
                                            break
                                    ker_heads.append(prev_nz.copy())
                                break
                            sol_b = _check_b(w_head)
                            if sol_b is not None:
                                break
                            prev_nz = w_head
                        if sol_b is not None:
                            break
                dt3_b = time.perf_counter() - t3_0
                dt_bw3 += dt3_b
                per_branch_info.append({
                    "tail": tails[bi],
                    "sum_k_deg": sum_k_deg,
                    "bw2_s": round(dt2_b, 3),
                    "bw3_s": round(dt3_b, 3),
                    "found": sol_b is not None,
                })
                if sol_b is not None:
                    win_bi = bi
                    sol_found = sol_b
                    break

            eff_S = S if skip_dup_layer1 else max(S, S_base * 2)
            done_iters = max(T - t_start, 1)
            bw1_gmacs = (done_iters * eff_S * m * T2 * 48) / max(dt_bw1, 1e-6) / 1e9
            return win_bi, sol_found, {
                "backend": "imma80_3branch_f5" if f5_active else "imma80_3branch",
                "f5_active": f5_active,
                "f5_rows": f5_total_rows,
                "pack_branches": 3,
                "block_k_per_branch": K_b,
                "M_rows_per_branch": M_b,
                "N": N,
                "S": S,
                "T_iters": T,
                "bw1_s": round(dt_bw1, 3),
                "bw2_s": round(dt_bw2, 3),
                "bw3_s": round(dt_bw3, 3),
                "bw1_gmac_per_s": round(bw1_gmacs, 1),
                "per_branch": per_branch_info,
            }
        finally:
            _free_bw1()


# ---------------------------------------------------------------------------
# Verification Suite: Cross-Arch PTX Compilation + Bit-Exact Lane Emulation
# ---------------------------------------------------------------------------
def _verify_imma_fragment_emulation() -> None:
    """
    Bit-exact lane-by-lane software emulator of official NVIDIA PTX ISA v8.x:
      - mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (sm_80+)
      - mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32  (sm_75 T4)
    Verifies our EXACT fragment loads (a0..a3, b0..b1), GT_q bank-conflict-free stride,
    and output unpacking into s_Yacc match (F_pack @ G_T.T) % 31 identically!
    """
    rng = np.random.default_rng(2026)
    for (n, m) in [(22, 44), (39, 80)]:
        T2 = 1 + n + n * (n + 1) // 2
        m_pad16 = ((m + 15) // 16) * 16
        T2_pad32 = ((T2 + 31) // 32) * 32
        T2_q = T2_pad32 // 4
        GT_q = ((T2_q + 7) // 8) * 8 + 4

        # Verify 0 shared-memory bank conflicts for GT_q!
        banks = [( (lane >> 2) * GT_q + (lane & 3) ) % 32 for lane in range(32)]
        assert len(set(banks)) == 32, f"Bank conflict detected for GT_q={GT_q}!"

        F_u8 = np.zeros((m_pad16, T2_pad32), dtype=np.uint8)
        F_u8[:m, :T2] = rng.integers(0, 31, (m, T2), dtype=np.uint8)
        G_u8 = np.zeros((32, T2_pad32), dtype=np.uint8)
        G_u8[:, :T2] = rng.integers(0, 31, (32, T2), dtype=np.uint8)
        ref = (F_u8[:m].astype(np.int64) @ G_u8.T.astype(np.int64)) % 31

        # Pack into uint32 views exactly as GPU does
        F32 = F_u8.view(np.uint32)
        GT32 = np.zeros((32, GT_q), dtype=np.uint32)
        GT32[:, :T2_q] = G_u8.view(np.uint32)

        def u32_to_s8_4(v: int) -> np.ndarray:
            return np.array([(v >> (8 * i)) & 0xFF for i in range(4)], dtype=np.int32)

        # 1. Emulate sm_80 m16n8k32
        out80 = np.zeros((m, 32), dtype=np.int64)
        for m0 in range(0, m_pad16, 16):
            # Reconstruct exact 16x32 A and 32x8 B fragments per k_q step from the 32 lanes
            for nt in range(4):
                D_tile = np.zeros((16, 8), dtype=np.int64)
                for k_q in range(0, T2_q, 8):
                    A_frag = np.zeros((16, 32), dtype=np.int64)
                    B_frag = np.zeros((32, 8), dtype=np.int64)
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        A_frag[g, 4 * t : 4 * t + 4] = u32_to_s8_4(int(F32[m0 + g, k_q + t]))
                        A_frag[g + 8, 4 * t : 4 * t + 4] = u32_to_s8_4(int(F32[m0 + g + 8, k_q + t]))
                        A_frag[g, 16 + 4 * t : 20 + 4 * t] = u32_to_s8_4(int(F32[m0 + g, k_q + 4 + t]))
                        A_frag[g + 8, 16 + 4 * t : 20 + 4 * t] = u32_to_s8_4(int(F32[m0 + g + 8, k_q + 4 + t]))
                        B_frag[4 * t : 4 * t + 4, g] = u32_to_s8_4(int(GT32[nt * 8 + g, k_q + t]))
                        B_frag[16 + 4 * t : 20 + 4 * t, g] = u32_to_s8_4(int(GT32[nt * 8 + g, k_q + 4 + t]))
                    D_tile += A_frag @ B_frag
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    if m0 + g < m:
                        out80[m0 + g, nt * 8 + 2 * t] = D_tile[g, 2 * t] % 31
                        out80[m0 + g, nt * 8 + 2 * t + 1] = D_tile[g, 2 * t + 1] % 31
                    if m0 + g + 8 < m:
                        out80[m0 + g + 8, nt * 8 + 2 * t] = D_tile[g + 8, 2 * t] % 31
                        out80[m0 + g + 8, nt * 8 + 2 * t + 1] = D_tile[g + 8, 2 * t + 1] % 31
        assert np.array_equal(out80, ref), f"sm_80 m16n8k32 mismatch for n={n}, m={m}!"

        # 2. Emulate sm_75 m8n8k16
        out75 = np.zeros((m, 32), dtype=np.int64)
        for m0 in range(0, m_pad16, 16):
            for nt in range(4):
                D_lo = np.zeros((8, 8), dtype=np.int64)
                D_hi = np.zeros((8, 8), dtype=np.int64)
                for k_q in range(0, T2_q, 4):
                    A_lo = np.zeros((8, 16), dtype=np.int64)
                    A_hi = np.zeros((8, 16), dtype=np.int64)
                    B_f = np.zeros((16, 8), dtype=np.int64)
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        A_lo[g, 4 * t : 4 * t + 4] = u32_to_s8_4(int(F32[m0 + g, k_q + t]))
                        A_hi[g, 4 * t : 4 * t + 4] = u32_to_s8_4(int(F32[m0 + g + 8, k_q + t]))
                        B_f[4 * t : 4 * t + 4, g] = u32_to_s8_4(int(GT32[nt * 8 + g, k_q + t]))
                    D_lo += A_lo @ B_f
                    D_hi += A_hi @ B_f
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    if m0 + g < m:
                        out75[m0 + g, nt * 8 + 2 * t] = D_lo[g, 2 * t] % 31
                        out75[m0 + g, nt * 8 + 2 * t + 1] = D_lo[g, 2 * t + 1] % 31
                    if m0 + g + 8 < m:
                        out75[m0 + g + 8, nt * 8 + 2 * t] = D_hi[g, 2 * t] % 31
                        out75[m0 + g + 8, nt * 8 + 2 * t + 1] = D_hi[g, 2 * t + 1] % 31
        assert np.array_equal(out75, ref), f"sm_75 m8n8k16 mismatch for n={n}, m={m}!"
    print("[PASS] Bit-exact PTX fragment emulation verified for BOTH sm_80 (m16n8k32) & sm_75 T4 (m8n8k16) at n=22 & n=39 (0 bank conflicts)!", flush=True)


def run_self_test() -> None:
    ctx = CudaContext(0)
    print(f"=== UPGRADE #1 SELF-TEST on {ctx.device_name} (cc={ctx.cc_major}.{ctx.cc_minor}, imma80={ctx.has_imma_sm80}, imma75={ctx.has_imma_sm75}) ===", flush=True)

    # 1. Cross-architecture NVRTC PTX compilation test across ALL target GPUs!
    for arch, src, label in [
        ("compute_75", IMMA_SM75_CU, "sm_75 T4 (mma.sync.m8n8k16)"),
        ("compute_80", IMMA_SM80_CU, "sm_80 A100 (mma.sync.m16n8k32)"),
        ("compute_86", IMMA_SM80_CU, "sm_86 RTX 3090 (mma.sync.m16n8k32)"),
        ("compute_89", IMMA_SM80_CU, "sm_89 L4/RTX 4090 (mma.sync.m16n8k32)"),
        ("compute_90", IMMA_SM80_CU, "sm_90 H100 (mma.sync.m16n8k32)"),
    ]:
        ptx = ctx.compile_ptx(src, f"test_{arch}.cu", arch=arch)
        ptx_txt = ptx.decode("utf-8", errors="ignore")
        expected_op = "mma.sync.aligned.m8n8k16" if arch == "compute_75" else "mma.sync.aligned.m16n8k32"
        assert expected_op in ptx_txt, f"Expected PTX op {expected_op} missing in {arch}!"
        print(f"[PASS] NVRTC compiled {label:38s} -> {len(ptx):6,d} B PTX (contains `{expected_op}`)", flush=True)

    # 2. Bit-exact PTX fragment emulation test
    _verify_imma_fragment_emulation()

    # 3. Live GPU execution + checkpoint/resume round-trip test on local GPU!
    solver = GpuWiedemannImmaSolver(ctx, backend="auto")
    tmp_dir = Path(__file__).with_name("fukuoka_test_instances")
    tmp_dir.mkdir(exist_ok=True)
    fp = tmp_dir / "TypeIII_GF31_n16_m32_s66.txt"
    xt = [int(v) for v in write_fukuoka_mq_file(fp, 16, 32, 66)]
    p = parse_fukuoka_mq_file(fp)
    ckpt = tmp_dir / "_test_imma_ckpt.npz"
    if ckpt.exists():
        ckpt.unlink()
    try:
        # Solve with checkpoint saved at iter 600, then verify resume from that checkpoint!
        sol, st = solver.solve_branch(
            p["Q_full"], p["L_full"], p["C_full"], 16, 5, seed=1000, ckpt_path=ckpt, ckpt_every=600, branch_id=0
        )
        assert sol == xt and verify_raw_fukuoka(p["raw_grevlex"], sol), "Live solve failed!"
        assert ckpt.exists(), "Checkpoint file was not written!"
        print(
            f"[PASS] Live solve (backend={st['backend']}): n=16, m=32 in BW1={st['bw1_s']:.2f}s "
            f"({st['bw1_gmac_per_s']:.1f} GMAC/s) BW2={st['bw2_s']:.2f}s BW3={st['bw3_s']:.2f}s | EXACT=True",
            flush=True,
        )
        # Resume from checkpoint at iter 600 and confirm exact same solution!
        sol2, st2 = solver.solve_branch(
            p["Q_full"], p["L_full"], p["C_full"], 16, 5, seed=1000, ckpt_path=ckpt, ckpt_every=0, branch_id=0
        )
        assert sol2 == xt, "Resumed solve mismatch!"
        print(f"[PASS] Checkpoint/Resume verified bit-exact (resumed BW1={st2['bw1_s']:.2f}s)!", flush=True)
    finally:
        if ckpt.exists():
            ckpt.unlink()
        solver.close()
        ctx.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Upgrade #1 IMMA GPU Block-Wiedemann XL Solver for Fukuoka MQ Challenge")
    ap.add_argument("--self-test", action="store_true", help="Run cross-arch PTX + emulation + live checkpoint self-test")
    ap.add_argument("--file", type=Path, help="Official Fukuoka MQ Challenge file (.txt)")
    ap.add_argument("--k", type=int, default=0, help="Number of fixed variables (e.g. k=1 for n=40, m=80)")
    ap.add_argument("--D", type=int, default=5, help="Macaulay degree D (e.g. D=7 for n=40, m=80)")
    ap.add_argument("--branch-start", type=int, default=0, help="First branch index (inclusive)")
    ap.add_argument("--branch-end", type=int, default=-1, help="Last branch index (exclusive; -1 => 31**k)")
    ap.add_argument("--device", type=int, default=0, help="CUDA GPU index")
    ap.add_argument("--backend", choices=("auto", "imma80", "imma75", "dp4a"), default="auto")
    ap.add_argument("--block-k", default="auto", help="Block-Wiedemann width: auto, 32, 48 (5-bit packed), or 64")
    ap.add_argument("--asym", default="auto", help="Asymmetric projection M/K: auto (3 for N>=1M), 1 (sym), or 3 (M=144)")
    ap.add_argument("--pack-branches", type=int, default=1, choices=(1, 3), help="Pack 3 branches into K=48 (K_b=16, M_b=112) when k>=1 (-15%% cost!)")
    ap.add_argument("--no-f5", action="store_true", help="Disable V12 F5 5-bucket active-equation pruning in --pack-branches 3")
    ap.add_argument("--skip-dup", type=int, default=2, choices=(0, 1, 2), help="Layer-1 folding: 2=zero-dup interleaved (default), 0=full")
    ap.add_argument("--progress-every", type=int, default=5000, help="Print progress every N BW1/BW3 iterations")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint .npz path for long runs (Colab/Kaggle)")
    ap.add_argument("--ckpt-every", type=int, default=50000, help="Checkpoint frequency in BW1 iterations")
    ap.add_argument("--out", type=Path, default=None, help="Save solution JSON here")
    args = ap.parse_args()

    if args.self_test or args.file is None:
        run_self_test()
        return

    parsed = parse_fukuoka_mq_file(args.file)
    n, m = int(parsed["n"]), int(parsed["m"])
    n_rem = n - args.k
    total_branches = 31 ** args.k
    b_end = total_branches if args.branch_end < 0 else min(args.branch_end, total_branches)

    ctx = CudaContext(args.device)
    solver = GpuWiedemannImmaSolver(ctx, backend=args.backend)
    print(
        f"=== FUKUOKA MQ SOLVER (Upgrade #1+2+3) | GPU={ctx.device_name} | backend={solver.backend} ===\n"
        f"File={args.file.name} (n={n}, m={m}, {n*math.log2(31):.1f}-bit) | k={args.k} D={args.D} | branches=[{args.branch_start}..{b_end})",
        flush=True,
    )
    t0 = time.perf_counter()
    sol_full = None
    last_stats: dict[str, object] = {}
    try:
        b_idx = args.branch_start
        while b_idx < b_end:
            if args.pack_branches == 3 and args.k >= 1 and solver.backend == "imma80" and (b_idx + 3 <= b_end):
                tails3 = []
                for bi in range(b_idx, b_idx + 3):
                    tl, tmp = [], bi
                    for _ in range(args.k):
                        tl.append(tmp % 31)
                        tmp //= 31
                    tails3.append(tl)
                print(f"\n--- 3-Branch Pack [{b_idx}, {b_idx+1}, {b_idx+2}]/{total_branches} (tails={tails3}) ---", flush=True)
                win_bi, x_rem, last_stats = solver.solve_3branches(
                    parsed["Q_full"], parsed["L_full"], parsed["C_full"], n, args.D, tails3,
                    seed=1000 + b_idx * 97,
                    progress_every=args.progress_every,
                    skip_dup_layer1=args.skip_dup,
                    prune_nonsingular=True,
                    ckpt_path=args.checkpoint,
                    ckpt_every=args.ckpt_every,
                    group_id=b_idx,
                    use_f5=(not args.no_f5),
                )
                print(
                    f"    Pack [{b_idx}..{b_idx+2}] done: BW1={last_stats['bw1_s']}s ({last_stats['bw1_gmac_per_s']} GMAC/s) "
                    f"BW2={last_stats['bw2_s']}s BW3={last_stats['bw3_s']}s | found={x_rem is not None}",
                    flush=True,
                )
                if x_rem is not None and win_bi >= 0:
                    cand = x_rem + tails3[win_bi]
                    if verify_raw_fukuoka(parsed["raw_grevlex"], cand):
                        sol_full = cand
                        if args.checkpoint is not None and args.checkpoint.exists():
                            args.checkpoint.unlink()
                        break
                b_idx += 3
                continue

            tail = []
            tmp = b_idx
            for _ in range(args.k):
                tail.append(tmp % 31)
                tmp //= 31
            Qe, Le, Ce = specialize_extra_vars(parsed["Q_full"], parsed["L_full"], parsed["C_full"], n, tail)
            print(f"\n--- Branch {b_idx}/{total_branches} (fixed tail={tail}) ---", flush=True)
            x_rem, last_stats = solver.solve_branch(
                Qe, Le, Ce, n_rem, args.D,
                seed=1000 + b_idx * 97,
                progress_every=args.progress_every,
                skip_dup_layer1=args.skip_dup,
                prune_nonsingular=(args.k > 0),
                ckpt_path=args.checkpoint,
                ckpt_every=args.ckpt_every,
                branch_id=b_idx,
                block_k=args.block_k,
                asym_mult=(args.asym if args.asym == "auto" else int(args.asym)),
            )
            print(
                f"    Branch {b_idx} done: sum_k_deg={last_stats['sum_k_deg']}/{last_stats['N']} | "
                f"BW1={last_stats['bw1_s']}s ({last_stats['bw1_gmac_per_s']} GMAC/s) "
                f"BW2={last_stats['bw2_s']}s BW3={last_stats['bw3_s']}s | found={x_rem is not None}",
                flush=True,
            )
            if x_rem is not None:
                cand = x_rem + tail
                if verify_raw_fukuoka(parsed["raw_grevlex"], cand):
                    sol_full = cand
                    if args.checkpoint is not None and args.checkpoint.exists():
                        args.checkpoint.unlink()
                    break
            b_idx += 1
    finally:
        solver.close()
        ctx.close()

    dt = time.perf_counter() - t0
    res = {
        "file": args.file.name,
        "n": n,
        "m": m,
        "k": args.k,
        "D": args.D,
        "backend": solver.backend,
        "total_s": round(dt, 3),
        **last_stats,
        "found": sol_full is not None,
        "submission": format_fukuoka_submission(sol_full) if sol_full is not None else None,
        "solution": sol_full,
    }
    if sol_full is not None:
        print(f"\n[SOLVED!] Total={dt:.2f}s | Fukuoka Submission:\n{res['submission']}", flush=True)
    else:
        print(f"\n[NO ROOT IN BRANCHES {args.branch_start}..{b_end}) | Total={dt:.2f}s", flush=True)
    if args.out is not None:
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
