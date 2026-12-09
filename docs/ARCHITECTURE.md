# MQ-Tensor-XL Architecture & Optimization History (V1 → V12)

This document details the mathematical and CUDA micro-architectural evolution of **MQ-Tensor-XL** from a baseline `__dp4a` Block-Wiedemann prototype (V1) to the verified **V12 F5-Bucketed 3-Branch INT8 Tensor Core Solver**.

---

## 1. Problem Formulation (Fukuoka MQ Challenge Type III)

Given $m = 2n$ quadratic equations $f_0(x) = \dots = f_{m-1}(x) = 0$ over $\mathbb{F}_{31}$ in $n$ variables:
1. **Hybrid Specialization ($k$ variables):** Fix the last $k$ variables to a candidate tail $c \in \mathbb{F}_{31}^k$, yielding $m$ equations in $n_{\text{rem}} = n - k$ variables with identical quadratic part $Q_{\text{eff}}$ across all $31^k$ branches.
2. **Implicit Macaulay Matrix ($M_D$):** Multiply each $f_i$ by all monomials $s$ of degree $\le D - 2$ ($S = \binom{n_{\text{rem}} + D - 2}{D - 2}$ shifts, $N = \binom{n_{\text{rem}} + D}{D}$ monomial columns). Fold the $S \cdot m$ rows into an $N \times N$ square operator $B = P_{\text{fold}} M_D$ without ever materializing $M_D$ in memory.
3. **Asymmetric Block-Wiedemann:**
   - **BW1:** Starting from random $W \in \mathbb{F}_{31}^{N \times K}$, compute $A_t = (B^{t+1} W)_{[:M_{\text{rows}}, :]} \in \mathbb{F}_{31}^{M_{\text{rows}} \times K}$ for $t = 0 \dots T-1$, where
     $$T = \left\lceil \frac{N}{K} \right\rceil + \left\lceil \frac{N}{M_{\text{rows}}} \right\rceil + \Delta_{\text{margin}}.$$
   - **BW2 (PM-Basis):** Compute a minimal matrix approximant $P(z)$ of $F(z) = [A(z), -I_{M_{\text{rows}}}]$ mod $z^T$ in $O(T \log^2 T)$ via exact GPU NTT divide-and-conquer.
   - **Singularity Pruning:** If the sum of the $K$ smallest column degrees satisfies $\sum_{j=0}^{K-1} d_{(j)} = N$, the branch is provably nonsingular (no root) and skipped immediately.
   - **ZERO-BW3:** Because $M_{\text{rows}} \ge n_{\text{rem}} + 1$, the first $n_{\text{rem}} + 1$ entries of $w = \sum_r B^r W F_r$ (which directly contain $[1, x_0, \dots, x_{n_{\text{rem}}-1}]$) are evaluated in `0.01–0.14 s` on CPU directly from `h_A` — completely eliminating the multi-hour GPU `BW3` pass!

### Exact Optimal Parameters for Type III `n = 40, m = 80` (#1 Target)
Exact affine Hilbert series $(1 - z^2)^{80} / (1 - z)^{n_{\text{rem}} + 1}$:
- $k = 0$ ($n_{\text{rem}} = 40$): $d_{\text{reg}} = 8$, $N = 377{,}348{,}994$ (`2.06×` more MACs than $k=1$).
- **$k = 1$ ($n_{\text{rem}} = 39$): $d_{\text{reg}} = 7$** — uniquely optimal!
  - $N = 53{,}524{,}680$, $S = 1{,}086{,}008$, $T_2 = 820$, `hs[7] = -365,560`.
  - 31 branches total (expected 16 branches to root; 10 three-branch packs + 1 remainder branch).
- Crossbred at $D \le 7$ over $\mathbb{F}_{31}$ is infeasible (`hs[7](n=40, m=80) = +779,779`, requiring $k_{\text{enum}} \ge 8 \implies 31^8 \approx 8.5 \times 10^{11}$ online solves).

---

## 2. Multi-Architecture Auto-Dispatch (`src/gpu_mq_wiedemann_imma.py`)

| Target Architecture | GPUs | Tensor Core / Compute Instruction | Kernel |
|---|---|---|---|
| `sm_80 / 86 / 89 / 90 / 100 / 120` | A100, L4, L40S, H100, B200, RTX 3090/4090/5090 | `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (4,096 INT8 MACs/instr) | V12 F5 5-Bucket 3-Branch / V10a 3-Branch / V8 Lean K=48 5-bit |
| `sm_75` w/ Tensor Cores | Tesla T4 (Colab/Kaggle), RTX 20xx | `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (1,024 INT8 MACs/instr) | `implicit_macaulay_imma_sm75_mv` |
| `sm_75` no TC / fallback | GTX 1650/1660, Pascal | `__dp4a` quarter-warp zero-atomic | `implicit_macaulay_v3_turbo_mv` |

---

## 3. Evolution of Performance & Cost (V1 → V12)

Every generation was live-verified (`EXACT = True`, `diffs = 0`) on Modal GPUs (`benchmarks/*.json`):

| Version | Key Engineering Upgrades | Real `n = 40` `L40S` (`BW1` / branch) | Est. `n = 40` Total `L40S` Hours (`BW1+BW2+BW3`) |
|---|---|---:|---:|
| **V1–V4** | `K=32` `uint8` IMMA + GPU NTT `BW2` + GPU `BW3` | ~38 h | ~950+ h |
| **V5** | `K=48` 5-bit packed (`32 B/row`) + Zero-dup `skip=2` + Zero-spill `gpu_m_basis_leaf_f31_k48` | ~29 h | ~760 h |
| **V7c** | Separable `s_tA/s_tB` + `LOP3` unpack + `6× LDS.64` 0-bank-conflict + `LDG.128` `F_frag` + Asym `M=144` | ~18.5 h | ~640 h (with GPU `BW3`) |
| **V8** | **ZERO-`BW3` CPU Root Recovery** (`7.9 h → 0.02 s`) + Lean `BW1`-only kernel (0 `do_bw3` regs) | `17.44 h` (`40.95 ms/iter`) | ~340 h (`BW2` `M_dim=192`) |
| **V9** | **3-Branch Packed (`3×K_b=16, M_b=112, M_dim=128`)** + **Compact Out-of-Core 2-Prime CRT `BW2`** (`0 OOM` at $n_{\text{fft}}=2^{22}$) | `15.04 h` (`41.36 ms/iter`) | `275.8 h` (`BW2` ~77 min/br) |
| **V12** | **Block-Elimination Clique F5 5-Bucket Pruning** (`-20.7%` rows) + **`cp.async/MMA` overlap** + **Tight `T = 3,825,240`** | **`13.05 h`** (**`36.85 ms/iter`**, `92.81 eff TMAC/s`) | **`242.1 h`** (**~4× fewer GPU-hours than V1!**) |

---

## 4. Physical Silicon Ceiling Analysis (`NVIDIA L40S`)

To verify how close V12 is to hardware limits on `L40S` (`864 GB/s` GDDR6, `48 MB` L2, `142` SMs), we profiled real `n = 40` (`N = 53.52M`) with surgical ablations:
- **Pure DRAM/L2 gather only (`no unpack, no MMA`):** `19.97 ms/iter`
- **Impossible 0-DRAM-miss + 0-L1-miss instruction floor (`v11_diag_floor`):** `28.91 ms/iter` (`118.30 TMAC/s`)
- **Production V12 F5 (`Pass 0 + Pass 1 fold + extract_A`):** **`36.85 ms/iter`** (**1.27×** of the impossible 0-miss instruction floor!)

This confirms the solver is near silicon-optimal on Ada Lovelace (`AD102`), and further cost reduction comes from combining **V12 F5** with **high-bandwidth consumer/spot GPUs** (`RTX 5090` at `1,792 GB/s`, `RTX 4090` at `1,008 GB/s`, `RTX 3090` at `936 GB/s`) via our atomic `--checkpoint` support.
