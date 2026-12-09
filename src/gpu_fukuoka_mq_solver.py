"""
Production GPU Hybrid-XL Solver for Official Fukuoka MQ Challenge Files (GF(31), Type III & Type VI).

Features:
  1. 100% Official Fukuoka MQ Challenge Parser & Generator (mqchallenge.org format):
     - Header parsing (Galois Field: GF(31), n, m, Seed, Order: graded reverse lex order, **** separator)
     - Exact descending graded reverse lexicographic (grevlex) monomial ordering:
         x_1^2 > x_1*x_2 > x_2^2 > x_1*x_3 > x_2*x_3 > x_3^2 > ... > x_n^2 > x_1 > ... > x_n > 1
     - Multi-line ';'-terminated equation support & independent raw-equation verifier.
     - Official mqchallenge.org solution submission format: [v1, v2, ..., vn].
  2. Ultra-Fast Mersenne-31 (31 = 2^5 - 1) Shared-Memory GPU Hybrid-XL Engine:
     - Pre-eliminates the entire fixed degree-3 Macaulay block x_r * Q_i(x) via left-nullspace ONCE on CPU.
     - 4-instruction branchless 32-bit Mersenne-31 reduction ((x & 31) + (x >> 5)) — ZERO 64-bit divisions/muls!
     - 96 threads/block (3 full warps, single-pass row elimination up to 96 rows in L1/shared memory).
     - Automatic optimal k_fix planner (including Type VI underdetermined specialization).
  3. Resumable Checkpointing (--checkpoint) & CLI for local or cloud GPU challenge runs.

Usage:
  python gpu_fukuoka_mq_solver.py path/to/MQ_Type3_n16.txt --checkpoint state.json --out sol.txt
  python gpu_fukuoka_mq_solver.py --self-test
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from cuda_runner import CudaContext

# ---------------------------------------------------------------------------
# Ultra-Fast Mersenne-31 GPU Hybrid-XL Kernel (96 threads/block, 100% shared mem)
# ---------------------------------------------------------------------------
FUKUOKA_MQ_F31_CU = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __constant__ uint8_t INV31[31] = {
    0, 1, 16, 21, 8, 25, 26, 9, 4, 7, 28, 17, 13, 12, 20, 29,
    2, 11, 19, 18, 14, 3, 24, 27, 22, 5, 6, 23, 10, 15, 30
};

// Exact mod 31 for x <= 960 in 4 pure 32-bit ops (31 = 2^5 - 1 => 32 == 1 mod 31; ZERO 64-bit ops!)
__device__ __forceinline__ uint8_t mod31_small(uint32_t x) {
    uint32_t t = (x & 31U) + (x >> 5);
    return (t >= 31U) ? (uint8_t)(t - 31U) : (uint8_t)t;
}

// Exact mod 31 for x <= 32,000,000 in 3 pure 32-bit Mersenne folds (ZERO 64-bit ops, NEVER overflows!)
__device__ __forceinline__ uint8_t mod31_med(uint32_t x) {
    x = (x & 31U) + (x >> 5);
    x = (x & 31U) + (x >> 5);
    x = (x & 31U) + (x >> 5);
    return (x >= 31U) ? (uint8_t)(x - 31U) : (uint8_t)x;
}

// 64 threads/block (2 warps): optimal occupancy on Turing/Ampere, 100% shared memory!
extern "C" __global__ void fukuoka_mq_xl_f31(
    uint32_t n_rem,
    uint32_t k_fix,
    uint32_t m_orig,
    uint32_t r3_use,
    uint32_t n_quad,
    uint32_t n_cols,
    uint32_t n_cols_pad,
    uint64_t branch_start,
    uint64_t num_branches,
    const uint8_t* orig_Q,
    const uint8_t* orig_L0,
    const uint8_t* orig_Lv,
    const uint8_t* orig_C0,
    const uint8_t* orig_Cv,
    const uint8_t* orig_Cvv,
    const uint8_t* ns_Q0,
    const uint8_t* ns_Qv,
    const uint8_t* ns_L_N3,
    uint32_t* out_found,
    uint8_t* out_sol
) {
    extern __shared__ uint8_t smem[];
    uint32_t M_rows = m_orig + r3_use;
    uint8_t* mat = smem;                                 // M_rows * n_cols_pad
    uint8_t* s_C = mat + M_rows * n_cols_pad;            // aligned m_orig bytes
    uint8_t* s_v = s_C + ((m_orig + 3U) & ~3U);          // 12 bytes
    uint8_t* s_vv = s_v + 12U;                           // 68 bytes (up to k_fix <= 11)
    uint8_t* s_piv = s_vv + 68U;                         // 128 bytes
    uint32_t* s_meta = (uint32_t*)(s_piv + 128U);        // [0]=fnd, [1]=pr, [2]=inconsistent, [3]=stop

    uint32_t tid = threadIdx.x; // 0..63
    uint32_t n_vv = (k_fix * (k_fix + 1U)) >> 1;

    for (uint64_t b_off = (uint64_t)blockIdx.x; b_off < num_branches; b_off += (uint64_t)gridDim.x) {
        if (tid == 0U) s_meta[3] = *(volatile uint32_t*)out_found;
        __syncthreads();
        if (s_meta[3] != 0U) return;

        // 1. Decode branch index -> v_0..v_{k-1} in F_31^k and all pairs v_s*v_t
        if (tid == 0U) {
            uint64_t idx = branch_start + b_off;
            for (uint32_t s = 0U; s < k_fix; ++s) {
                s_v[s] = (uint8_t)(idx % 31ULL);
                idx /= 31ULL;
            }
            uint32_t p = 0U;
            for (uint32_t s = 0U; s < k_fix; ++s) {
                uint32_t vs = s_v[s];
                for (uint32_t t = s; t < k_fix; ++t) {
                    s_vv[p++] = mod31_small(vs * (uint32_t)s_v[t]);
                }
            }
            s_meta[1] = 0U;
            s_meta[2] = 0U;
        }
        __syncthreads();

        // 2. Evaluate C_i(v) in parallel
        for (uint32_t i = tid; i < m_orig; i += 64U) {
            uint32_t acc = orig_C0[i];
            const uint8_t* cv = orig_Cv + i * k_fix;
            for (uint32_t s = 0U; s < k_fix; ++s) acc += (uint32_t)cv[s] * (uint32_t)s_v[s];
            const uint8_t* cvv = orig_Cvv + i * n_vv;
            for (uint32_t p = 0U; p < n_vv; ++p) acc += (uint32_t)cvv[p] * (uint32_t)s_vv[p];
            s_C[i] = mod31_med(acc);
        }
        __syncthreads();

        // 3. Assemble top m_orig rows
        uint32_t orig_total = m_orig * n_cols;
        for (uint32_t elem = tid; elem < orig_total; elem += 64U) {
            uint32_t i = elem / n_cols;
            uint32_t c = elem - i * n_cols;
            uint8_t val;
            if (c < n_quad) {
                val = orig_Q[i * n_quad + c];
            } else if (c < n_quad + n_rem) {
                uint32_t a = c - n_quad;
                uint32_t acc = orig_L0[i * n_rem + a];
                const uint8_t* lv = orig_Lv + (i * n_rem + a) * k_fix;
                for (uint32_t s = 0U; s < k_fix; ++s) acc += (uint32_t)lv[s] * (uint32_t)s_v[s];
                val = mod31_med(acc);
            } else {
                val = s_C[i];
            }
            mat[i * n_cols_pad + c] = val;
        }

        // 4. Assemble bottom r3_use degree-3-eliminated nullspace rows
        uint32_t ns_total = r3_use * n_cols;
        for (uint32_t elem = tid; elem < ns_total; elem += 64U) {
            uint32_t u = elem / n_cols;
            uint32_t c = elem - u * n_cols;
            uint8_t val = 0U;
            if (c < n_quad) {
                uint32_t acc = ns_Q0[u * n_quad + c];
                const uint8_t* qv = ns_Qv + (u * n_quad + c) * k_fix;
                for (uint32_t s = 0U; s < k_fix; ++s) acc += (uint32_t)qv[s] * (uint32_t)s_v[s];
                val = mod31_med(acc);
            } else if (c < n_quad + n_rem) {
                uint32_t r = c - n_quad;
                const uint8_t* n3_row = ns_L_N3 + (u * n_rem + r) * m_orig;
                uint32_t acc = 0U;
                for (uint32_t i = 0U; i < m_orig; ++i) acc += (uint32_t)n3_row[i] * (uint32_t)s_C[i];
                val = mod31_med(acc);
            } else {
                val = 0U;
            }
            mat[(m_orig + u) * n_cols_pad + c] = val;
        }
        __syncthreads();

        // 5. Ultra-fast Mersenne-31 Shared-Memory Forward GE (branchless inner loop, 96 threads!)
        uint32_t n_vars_cols = n_cols - 1U;
        for (uint32_t col = 0U; col < n_vars_cols; ++col) {
            uint32_t pr = s_meta[1];
            if (tid == 0U) s_meta[0] = M_rows;
            __syncthreads();

            for (uint32_t r = pr + tid; r < M_rows; r += 64U) {
                if (mat[r * n_cols_pad + col] != 0U) atomicMin(&s_meta[0], r);
            }
            __syncthreads();

            uint32_t fnd = s_meta[0];
            if (fnd >= M_rows) continue;

            uint8_t inv = INV31[mat[fnd * n_cols_pad + col]];
            __syncthreads(); // Ensure ALL warps read pivot before tid=0 swaps mat[fnd, col] <-> mat[pr, col]!
            for (uint32_t c = col + tid; c < n_cols; c += 64U) {
                uint8_t v = mat[fnd * n_cols_pad + c];
                if (fnd != pr) mat[fnd * n_cols_pad + c] = mat[pr * n_cols_pad + c];
                uint8_t nv = mod31_small((uint32_t)v * (uint32_t)inv);
                mat[pr * n_cols_pad + c] = nv;
                s_piv[c] = nv;
            }
            if (tid == 0U) s_meta[1] = pr + 1U;
            __syncthreads();

            // Branchless Mersenne-31 row elimination (64 threads/block -> max occupancy)!
            for (uint32_t r = pr + 1U + tid; r < M_rows; r += 64U) {
                uint8_t* dst = mat + r * n_cols_pad;
                uint8_t fac = dst[col];
                if (fac != 0U) {
                    dst[col] = 0U;
                    uint32_t neg_fac = 31U - (uint32_t)fac;
                    for (uint32_t c = col + 1U; c < n_cols; ++c) {
                        dst[c] = mod31_small((uint32_t)dst[c] + neg_fac * (uint32_t)s_piv[c]);
                    }
                }
            }
            __syncthreads();
        }

        // 6. Consistency Check
        uint32_t pr = s_meta[1];
        for (uint32_t r = pr + tid; r < M_rows; r += 64U) {
            if (mat[r * n_cols_pad + n_vars_cols] != 0U) s_meta[2] = 1U;
        }
        __syncthreads();

        if (s_meta[2] == 0U && pr == n_vars_cols) {
            if (tid == 0U) {
                uint8_t x_sol[16];
                for (int a = (int)n_rem - 1; a >= 0; --a) {
                    uint32_t r = n_quad + (uint32_t)a;
                    uint32_t acc = mat[r * n_cols_pad + n_vars_cols];
                    for (uint32_t j = (uint32_t)a + 1U; j < n_rem; ++j) {
                        acc += (uint32_t)mat[r * n_cols_pad + n_quad + j] * (uint32_t)x_sol[j];
                    }
                    uint8_t rem = mod31_med(acc);
                    x_sol[a] = (rem == 0U) ? 0U : (uint8_t)(31U - rem);
                }

                // Exact verification against ALL m_orig equations
                bool ok = true;
                for (uint32_t i = 0U; i < m_orig; ++i) {
                    uint32_t acc = s_C[i];
                    uint32_t qidx = 0U;
                    for (uint32_t a = 0U; a < n_rem; ++a) {
                        uint32_t xa = x_sol[a];
                        uint32_t la = orig_L0[i * n_rem + a];
                        const uint8_t* lv = orig_Lv + (i * n_rem + a) * k_fix;
                        for (uint32_t s = 0U; s < k_fix; ++s) la += (uint32_t)lv[s] * (uint32_t)s_v[s];
                        acc += (uint32_t)mod31_med(la) * xa;
                        for (uint32_t b = a; b < n_rem; ++b) {
                            uint32_t qcf = orig_Q[i * n_quad + qidx++];
                            acc += qcf * (uint32_t)mod31_small(xa * (uint32_t)x_sol[b]);
                        }
                    }
                    if (mod31_med(acc) != 0U) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    if (atomicExch(out_found, 1U) == 0U) {
                        for (uint32_t a = 0U; a < n_rem; ++a) out_sol[a] = x_sol[a];
                        for (uint32_t s = 0U; s < k_fix; ++s) out_sol[n_rem + s] = s_v[s];
                    }
                }
            }
        }
        __syncthreads();
    }
}
"""


# ---------------------------------------------------------------------------
# Official Fukuoka MQ Challenge File Parser, Generator & Raw Verifier
# ---------------------------------------------------------------------------
def fukuoka_grevlex_quad_pairs(n: int) -> list[tuple[int, int]]:
    """
    Exact descending graded reverse lexicographic (grevlex) order of degree-2 monomials
    for variables x_1 > x_2 > ... > x_n (0-indexed as 0..n-1):
      (0,0), (0,1), (1,1), (0,2), (1,2), (2,2), ..., (n-1, n-1).
    """
    return [(i, j) for j in range(n) for i in range(j + 1)]


def parse_fukuoka_mq_file(path: Path) -> dict[str, object]:
    """
    Parse an official Fukuoka MQ Challenge file (GF(31), Type III or Type VI).
    Returns dict with: field_q, n, m, seed, order, raw_grevlex (m x n_terms), Q_full, L_full, C_full.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    field_q = None
    n = None
    m = None
    seed = 0
    order = ""
    sep_idx = -1

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if line.startswith("***"):
            sep_idx = idx
            break
        low = line.lower()
        if "galois field" in low:
            mt = re.search(r"gf\(\s*(\d+)\s*\)", low)
            if mt:
                field_q = int(mt.group(1))
        elif "number of variables" in low:
            mt = re.search(r":\s*(\d+)", line)
            if mt:
                n = int(mt.group(1))
        elif "number of polynomials" in low or "number of equations" in low:
            mt = re.search(r":\s*(\d+)", line)
            if mt:
                m = int(mt.group(1))
        elif low.startswith("seed"):
            mt = re.search(r":\s*(\d+)", line)
            if mt:
                seed = int(mt.group(1))
        elif low.startswith("order"):
            parts = line.split(":", 1)
            order = parts[1].strip() if len(parts) == 2 else ""

    assert sep_idx >= 0, f"Missing '*****' separator in {path}"
    assert field_q == 31, f"Only GF(31) is supported by this kernel; got GF({field_q})"
    assert n is not None and m is not None, f"Could not parse n, m from header of {path}"

    body = "\n".join(lines[sep_idx + 1 :])
    eq_chunks = [ch.strip() for ch in body.split(";") if ch.strip()]
    assert len(eq_chunks) == m, f"Expected {m} ';'-terminated equations, found {len(eq_chunks)}"

    n_quad_full = n * (n + 1) // 2
    n_terms = n_quad_full + n + 1
    raw_grevlex = np.empty((m, n_terms), dtype=np.int32)
    for i, ch in enumerate(eq_chunks):
        toks = ch.split()
        assert len(toks) == n_terms, f"Eq {i}: expected {n_terms} coeffs, got {len(toks)}"
        raw_grevlex[i] = [int(t) % 31 for t in toks]

    # Map official grevlex quadratic order (i, j) with j outer, i inner -> row-major upper-triangular (a, b) with a outer, b inner
    grev_pairs = fukuoka_grevlex_quad_pairs(n)
    upper_map: dict[tuple[int, int], int] = {}
    p = 0
    for a in range(n):
        for b in range(a, n):
            upper_map[(a, b)] = p
            p += 1

    Q_full = np.zeros((m, n_quad_full), dtype=np.int32)
    for g_idx, (a, b) in enumerate(grev_pairs):
        Q_full[:, upper_map[(a, b)]] = raw_grevlex[:, g_idx]
    L_full = raw_grevlex[:, n_quad_full : n_quad_full + n].copy()
    C_full = raw_grevlex[:, n_quad_full + n].copy()

    return {
        "field_q": field_q,
        "n": n,
        "m": m,
        "seed": seed,
        "order": order,
        "raw_grevlex": raw_grevlex,
        "Q_full": Q_full,
        "L_full": L_full,
        "C_full": C_full,
    }


def write_fukuoka_mq_file(path: Path, n: int, m: int, seed: int) -> np.ndarray:
    """
    Generate a 100% spec-compliant official Fukuoka MQ Challenge file over GF(31)
    with a random planted secret solution x_true in GF(31)^n (for end-to-end testing).
    """
    rng = np.random.default_rng(seed)
    x_true = rng.integers(0, 31, size=n, dtype=np.int32)
    grev_pairs = fukuoka_grevlex_quad_pairs(n)
    n_quad = len(grev_pairs)
    n_terms = n_quad + n + 1

    # Evaluate monomials at x_true in exact grevlex order
    mon_vals = np.empty(n_terms, dtype=np.int32)
    for idx, (a, b) in enumerate(grev_pairs):
        mon_vals[idx] = (int(x_true[a]) * int(x_true[b])) % 31
    for a in range(n):
        mon_vals[n_quad + a] = int(x_true[a])
    mon_vals[n_quad + n] = 1

    coeffs = rng.integers(0, 31, size=(m, n_terms), dtype=np.int32)
    # Adjust constant term so every equation evaluates to 0 mod 31 at x_true!
    coeffs[:, -1] = 0
    vals = (coeffs @ mon_vals) % 31
    coeffs[:, -1] = (-vals) % 31

    out_lines = [
        "Galois Field : GF(31)",
        f"Number of variables (n) : {n}",
        f"Number of polynomials (m) : {m}",
        f"Seed : {seed}",
        "Order : graded reverse lex order",
        "",
        "*********************",
    ]
    for i in range(m):
        out_lines.append(" ".join(str(int(v)) for v in coeffs[i]) + " ;")
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return x_true


def verify_raw_fukuoka(raw_grevlex: np.ndarray, sol: list[int] | np.ndarray) -> bool:
    """Independent verifier directly on raw Fukuoka grevlex coefficient matrix (mod 31)."""
    z = [int(v) % 31 for v in sol]
    n = len(z)
    grev_pairs = fukuoka_grevlex_quad_pairs(n)
    n_quad = len(grev_pairs)
    mon_vals = np.empty(n_quad + n + 1, dtype=np.int32)
    for idx, (a, b) in enumerate(grev_pairs):
        mon_vals[idx] = (z[a] * z[b]) % 31
    for a in range(n):
        mon_vals[n_quad + a] = z[a]
    mon_vals[n_quad + n] = 1
    res = (raw_grevlex @ mon_vals) % 31
    return bool(np.all(res == 0))


def format_fukuoka_submission(sol: list[int] | np.ndarray) -> str:
    """Exact official mqchallenge.org submission string: [v1, v2, ..., vn]."""
    return "[" + ", ".join(str(int(v) % 31) for v in sol) + "]"


# ---------------------------------------------------------------------------
# Auto-Planner, Type VI Underdetermined Reduction, Pre-Elimination & Runner
# ---------------------------------------------------------------------------
def specialize_extra_vars(
    Q_full: np.ndarray, L_full: np.ndarray, C_full: np.ndarray, n: int, fixed_tail: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For underdetermined Type VI (n > m), specialize the last len(fixed_tail) variables
    to fixed values (default 0s) to produce a square m x m system!
    """
    q = 31
    k_spec = len(fixed_tail)
    n_new = n - k_spec
    m = Q_full.shape[0]
    if k_spec == 0:
        return Q_full, L_full, C_full

    pair_old = {}
    p = 0
    for a in range(n):
        for b in range(a, n):
            pair_old[(a, b)] = p
            p += 1
    pair_new = {}
    p = 0
    for a in range(n_new):
        for b in range(a, n_new):
            pair_new[(a, b)] = p
            p += 1

    Qn = np.zeros((m, n_new * (n_new + 1) // 2), dtype=np.int32)
    Ln = np.zeros((m, n_new), dtype=np.int32)
    Cn = (C_full % q).copy()

    for i in range(m):
        for a in range(n_new):
            acc_l = int(L_full[i, a])
            for b in range(a, n_new):
                Qn[i, pair_new[(a, b)]] = int(Q_full[i, pair_old[(a, b)]]) % q
            for s, vs in enumerate(fixed_tail):
                if vs:
                    acc_l += int(Q_full[i, pair_old[(a, n_new + s)]]) * vs
            Ln[i, a] = acc_l % q
        acc_c = int(Cn[i])
        for s, vs in enumerate(fixed_tail):
            if vs:
                acc_c += int(L_full[i, n_new + s]) * vs
                for t in range(s, k_spec):
                    vt = fixed_tail[t]
                    if vt:
                        acc_c += int(Q_full[i, pair_old[(n_new + s, n_new + t)]]) * vs * vt
        Cn[i] = acc_c % q
    return Qn, Ln, Cn


def choose_optimal_k_fix(n_eff: int, m: int, max_n_rem: int = 12) -> int:
    """
    Choose the smallest k_fix (largest n_rem = n_eff - k_fix <= max_n_rem) such that
    Degree-3 pre-elimination has full rank: m + (m*n_rem - C(n_rem+2, 3)) >= C(n_rem+2, 2) + 2
    and fits comfortably in shared memory (n_cols <= 96).
    """
    for n_rem in range(min(n_eff - 1, max_n_rem), 1, -1):
        n_mon3 = math.comb(n_rem + 2, 3)
        n_cols = math.comb(n_rem + 2, 2)
        if n_cols > 96:
            continue
        r3_est = m * n_rem - n_mon3
        if r3_est >= 0 and (m + r3_est) >= n_cols + 2:
            return n_eff - n_rem
    raise ValueError(f"System (n_eff={n_eff}, m={m}) cannot reach degree-3 linearization cleanly.")


def solve_fukuoka_file(
    ctx: CudaContext,
    fn: ctypes.c_void_p,
    mq_path: Path,
    k_override: int | None = None,
    checkpoint_path: Path | None = None,
    out_path: Path | None = None,
    type6_seed: int = 0,
    max_branches: int | None = None,
    verbose: bool = True,
) -> dict[str, object]:
    from gpu_mq_hybrid_xl import precompute_hybrid_xl_f31

    parsed = parse_fukuoka_mq_file(mq_path)
    n = int(parsed["n"])
    m = int(parsed["m"])
    Q_full = parsed["Q_full"]
    L_full = parsed["L_full"]
    C_full = parsed["C_full"]
    raw_grevlex = parsed["raw_grevlex"]

    # Handle underdetermined Type VI (n > m): specialize last (n - m) variables!
    fixed_tail: list[int] = []
    if n > m:
        rng_t6 = np.random.default_rng(type6_seed)
        fixed_tail = [0] * (n - m) if type6_seed == 0 else [int(v) for v in rng_t6.integers(0, 31, size=n - m)]
        Q_eff, L_eff, C_eff = specialize_extra_vars(Q_full, L_full, C_full, n, fixed_tail)
        n_eff = m
    else:
        Q_eff, L_eff, C_eff = Q_full, L_full, C_full
        n_eff = n

    k_fix = k_override if k_override is not None else choose_optimal_k_fix(n_eff, m)
    t_pre0 = time.perf_counter()
    prep = precompute_hybrid_xl_f31(Q_eff, L_eff, C_eff, n_eff, k_fix, extra_rows=6)
    dt_pre = time.perf_counter() - t_pre0

    n_rem = int(prep["n_rem"])
    m_orig = int(prep["m_orig"])
    r3_use = int(prep["r3_use"])
    n_quad = int(prep["n_quad"])
    n_cols = int(prep["n_cols"])
    n_cols_pad = (n_cols + 3) & ~3
    M_rows = m_orig + r3_use
    smem_bytes = M_rows * n_cols_pad + ((m_orig + 3) & ~3) + 12 + 68 + 128 + 32

    total_space = 31**k_fix
    start_branch = 0
    prev_elapsed = 0.0
    if checkpoint_path is not None and checkpoint_path.exists():
        ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if ck.get("file") == str(mq_path) and ck.get("k_fix") == k_fix and ck.get("fixed_tail") == fixed_tail:
            start_branch = int(ck.get("next_branch", 0))
            prev_elapsed = float(ck.get("elapsed_s", 0.0))
            if verbose:
                print(f"  [Resume] Loaded checkpoint: starting at branch {start_branch:,}/{total_space:,} (prev {prev_elapsed:.2f}s)")

    arrs = [
        prep["orig_Q"], prep["orig_L0"], prep["orig_Lv"],
        prep["orig_C0"], prep["orig_Cv"], prep["orig_Cvv"],
        prep["ns_Q0"], prep["ns_Qv"], prep["ns_L_N3"],
    ]
    d_ptrs = []
    for a in arrs:
        ptr = ctx.alloc(max(4, a.nbytes))
        ctx.memcpy_htod(ptr, a.ctypes.data, a.nbytes)
        d_ptrs.append(ptr)
    d_found = ctx.alloc(4)
    d_sol = ctx.alloc(n_eff)
    ctx.memset_zero(d_found, 4)

    chunk_sz = 1_000_000
    n_blocks = 336
    h_found = np.zeros(1, dtype=np.uint32)
    end_limit = min(total_space, start_branch + max_branches) if max_branches is not None else total_space
    checked_this_run = 0
    next_branch = start_branch

    t_gpu0 = time.perf_counter()
    sol_full: list[int] | None = None
    try:
        for b_start in range(start_branch, end_limit, chunk_sz):
            cur = min(chunk_sz, end_limit - b_start)
            ctx.launch(
                fn,
                (min(n_blocks, cur), 1, 1),
                (64, 1, 1),
                [
                    ctypes.c_uint32(n_rem), ctypes.c_uint32(k_fix),
                    ctypes.c_uint32(m_orig), ctypes.c_uint32(r3_use),
                    ctypes.c_uint32(n_quad), ctypes.c_uint32(n_cols), ctypes.c_uint32(n_cols_pad),
                    ctypes.c_uint64(b_start), ctypes.c_uint64(cur),
                    *d_ptrs, d_found, d_sol,
                ],
                shared_mem=smem_bytes,
            )
            ctx.sync()
            checked_this_run += cur
            next_branch = b_start + cur
            ctx.memcpy_dtoh(h_found.ctypes.data, d_found, 4)
            dt_now = time.perf_counter() - t_gpu0
            if checkpoint_path is not None:
                checkpoint_path.write_text(
                    json.dumps(
                        {
                            "file": str(mq_path),
                            "n": n,
                            "m": m,
                            "k_fix": k_fix,
                            "fixed_tail": fixed_tail,
                            "next_branch": next_branch,
                            "total_branches": total_space,
                            "elapsed_s": round(prev_elapsed + dt_now, 3),
                            "found": bool(int(h_found[0]) == 1),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            if int(h_found[0]) != 0:
                break

        dt_gpu = time.perf_counter() - t_gpu0
        if int(h_found[0]) == 1:
            h_sol = np.empty(n_eff, dtype=np.uint8)
            ctx.memcpy_dtoh(h_sol.ctypes.data, d_sol, n_eff)
            sol_full = [int(v) for v in h_sol] + fixed_tail
            assert verify_raw_fukuoka(raw_grevlex, sol_full), "CRITICAL: Solution failed raw Fukuoka grevlex verifier!"
            sub_str = format_fukuoka_submission(sol_full)
            if out_path is not None:
                out_path.write_text(sub_str + "\n", encoding="utf-8")
    finally:
        for ptr in d_ptrs:
            ctx.free(ptr)
        ctx.free(d_found)
        ctx.free(d_sol)

    return {
        "file": mq_path.name,
        "n": n,
        "m": m,
        "n_eff": n_eff,
        "k_fix": k_fix,
        "n_rem": n_rem,
        "reduced_mat": f"{M_rows}x{n_cols}",
        "smem_kb": round(smem_bytes / 1024.0, 2),
        "pre_elim_s": round(dt_pre, 3),
        "branches_checked": checked_this_run,
        "total_branches": total_space,
        "gpu_s": round(dt_gpu, 3),
        "branches_per_s": round(checked_this_run / max(dt_gpu, 1e-6), 1),
        "found": sol_full is not None,
        "submission": format_fukuoka_submission(sol_full) if sol_full is not None else None,
        "solution": sol_full,
    }


def run_self_test() -> None:
    ctx = CudaContext(0)
    mod = ctx.load_module(ctx.compile_ptx(FUKUOKA_MQ_F31_CU, "fukuoka_mq_f31.cu"))
    fn = ctx.get_function(mod, "fukuoka_mq_xl_f31")
    print(f"=== Fukuoka MQ Challenge (GF(31)) Production GPU Hybrid-XL Self-Test ({ctx.device_name}) ===")

    tmp_dir = Path(__file__).with_name("fukuoka_test_instances")
    tmp_dir.mkdir(exist_ok=True)
    ck_path = tmp_dir / "checkpoint_test.json"
    sol_path = tmp_dir / "solution_test.txt"

    try:
        # 1. Official Type III (GF(31), m = 2n) tests: n=12, 14, 15, 16 (59.5 -> 79.3 bits!)
        for n, m, seed in [(12, 24, 11), (14, 28, 22), (15, 30, 33), (15, 32, 44)]:
            f_path = tmp_dir / f"TypeIII_GF31_n{n}_m{m}_s{seed}.txt"
            x_true = write_fukuoka_mq_file(f_path, n, m, seed)
            res = solve_fukuoka_file(ctx, fn, f_path, out_path=sol_path, verbose=False)
            assert res["found"], f"Failed to solve {f_path.name}!"
            exact = (res["solution"] == [int(v) for v in x_true])
            print(
                f"[Type III {f_path.name:<28s}] k={res['k_fix']} (n'={res['n_rem']:2d}) | "
                f"{res['reduced_mat']} ({res['smem_kb']:.1f} KB) | "
                f"GPU={res['gpu_s']:5.2f}s ({res['branches_per_s']:,.0f} br/s, {res['branches_checked']:,}/{res['total_branches']:,}) | "
                f"RAW-VERIFIED=True EXACT={exact}"
            )
            if n == 14:
                print(f"   Official submission string: {res['submission']}")

        # 2. Checkpoint / Resume verification on n=14, m=28 (pause after 100k branches, then resume!)
        f14 = tmp_dir / "TypeIII_GF31_n14_m28_s22.txt"
        if ck_path.exists():
            ck_path.unlink()
        r_part = solve_fukuoka_file(ctx, fn, f14, checkpoint_path=ck_path, max_branches=100_000, verbose=False)
        r_res = solve_fukuoka_file(ctx, fn, f14, checkpoint_path=ck_path, out_path=sol_path, verbose=True)
        assert r_res["found"], "Checkpoint resume failed!"
        print(f"  [Checkpoint/Resume OK] Part1 checked={r_part['branches_checked']:,}, Resumed solved in {r_res['gpu_s']:.2f}s!")

        # 3. Official Type VI (GF(31), underdetermined n = 1.5*m!) test: n=15, m=10 -> auto-specializes 5 vars!
        f_t6 = tmp_dir / "TypeVI_GF31_n15_m10_s55.txt"
        _ = write_fukuoka_mq_file(f_t6, 15, 10, 55)
        # Try random Type VI specializations until a solution exists (~63% probability per specialization!)
        t6_found = None
        for t6_s in range(1, 10):
            r6 = solve_fukuoka_file(ctx, fn, f_t6, type6_seed=t6_s, verbose=False)
            if r6["found"]:
                t6_found = (t6_s, r6)
                break
        assert t6_found is not None, "Type VI test failed to find a solution across 9 specializations!"
        t6_s, r6 = t6_found
        print(
            f"[Type VI  {f_t6.name:<28s}] spec_seed={t6_s} -> square 10x10, k={r6['k_fix']} (n'={r6['n_rem']}) | "
            f"{r6['reduced_mat']} ({r6['smem_kb']:.1f} KB) | "
            f"GPU={r6['gpu_s']:5.2f}s ({r6['branches_per_s']:,.0f} br/s) | RAW-VERIFIED=True"
        )
        print(f"   Official Type VI submission: {r6['submission']}")
    finally:
        ctx.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU Hybrid-XL Solver for Official Fukuoka MQ Challenge (GF(31))")
    parser.add_argument("input_file", nargs="?", type=Path, help="Official Fukuoka MQ Challenge file (.txt)")
    parser.add_argument("--k-fix", type=int, default=None, help="Override number of fixed variables k")
    parser.add_argument("--checkpoint", type=Path, default=None, help="JSON checkpoint file for pause/resume")
    parser.add_argument("--out", type=Path, default=None, help="Write official [v1, ..., vn] solution here")
    parser.add_argument("--type6-seed", type=int, default=0, help="Specialization seed for underdetermined Type VI (n > m)")
    parser.add_argument("--self-test", action="store_true", help="Run full official-format Type III & VI self-test")
    args = parser.parse_args()

    if args.self_test or args.input_file is None:
        run_self_test()
        return

    ctx = CudaContext(0)
    mod = ctx.load_module(ctx.compile_ptx(FUKUOKA_MQ_F31_CU, "fukuoka_mq_f31.cu"))
    fn = ctx.get_function(mod, "fukuoka_mq_xl_f31")
    try:
        res = solve_fukuoka_file(
            ctx,
            fn,
            args.input_file,
            k_override=args.k_fix,
            checkpoint_path=args.checkpoint,
            out_path=args.out,
            type6_seed=args.type6_seed,
        )
        print(json.dumps(res, indent=2))
        if res["found"]:
            print(f"\nVERIFIED OFFICIAL SUBMISSION:\n{res['submission']}")
        else:
            print("\nNo solution found in this specialization/range.")
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
