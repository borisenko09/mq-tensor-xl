# MQ-Tensor-XL

**INT8 Tensor Core Implicit Block-Wiedemann XL Solver over $\mathbb{F}_{31}$ (Fukuoka MQ Challenge Type III)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%20to%20sm__120-76B900.svg)](#multi-architecture-support)
[![Dependencies](https://img.shields.io/badge/Dependencies-NumPy%20only-orange.svg)](requirements.txt)

> **Українська версія:** [README.uk.md](README.uk.md) · **Deep-dive Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · **How These Ideas Optimize Other Solvers:** [docs/TRANSFERABLE_TECHNIQUES.md](docs/TRANSFERABLE_TECHNIQUES.md)

**MQ-Tensor-XL** is a zero-dependency Python + inline-PTX CUDA solver for large multivariate quadratic (MQ) polynomial systems over $\mathbb{F}_{31}$ ($m = 2n$, Fukuoka MQ Challenge Type III). It solves a **148.6-bit (`n = 30, m = 60`)** system in **63 seconds on a single `NVIDIA L40S`** (`~$0.034`), and scales cleanly — with **0 OOM** — to the **198.2-bit world-record target (`n = 40, m = 80`, $N = 53{,}524{,}680$)** for an estimated **`~$25–$48` on Spot RTX 4090 / RTX 5090 / RTX 3090** (or `242.1` L40S GPU-hours).

Beyond MQ cryptanalysis, this repository documents **8 general-purpose GPU and algebraic optimization techniques** — from **5-bit sector-aligned Tensor Core packing** to **ZERO-`BW3` CPU root recovery**, **block-elimination clique F5 bucketing**, and **Compact Out-of-Core 2-Prime CRT GPU NTT PM-Basis** — designed to be reused across post-quantum cryptanalysis, Gröbner bases, sparse linear algebra, and sub-byte quantized AI/HPC kernels.

---

## Core Innovations

```mermaid
flowchart LR
    A["Fukuoka MQ System<br/>GF(31), m = 2n"] --> B["Block-Elimination RREF<br/>13-var Clique F5 Order"]
    B --> C["BW1: 3-Branch Packed IMMA<br/>K=48 in 32B (5-bit) + 5 F5 Warp Buckets<br/>cp.async / MMA Overlap + Zero-Table Rank"]
    C --> D["BW2: Compact OOC 2-Prime CRT<br/>GPU NTT PM-Basis (M_dim=128)<br/>0 OOM up to n_fft = 2^22"]
    D --> E{"Singularity Check<br/>sum_k_deg == N ?"}
    E -- "Yes (wrong branch)" --> F["Pruned (0.000s BW3)"]
    E -- "No (root branch)" --> G["ZERO-BW3 Direct CPU Recovery<br/>from h_A in 0.01-0.14s"]
    G --> H["Verified Exact Root"]
```

1. **Zero-Table On-the-Fly Combinadic Indexing + Separable $O(n)$ Multiplication:** Replaces a **3.56 GB** Macaulay gather table at $n=40$ with a **2.3 KB** Pascal table in `__constant__` memory (`1` integer addition per quadratic monomial).
2. **5-Bit Sector-Aligned IMMA Packing (`K = 48` in `32 B = 1` DRAM Sector):** Packs 48 $\mathbb{F}_{31}$ vectors into a single 32-byte DRAM sector (`+50%` effective DRAM bandwidth over `uint8`), unpacked via single-shift `LOP3` into provably **0-bank-conflict** `uint2` (`LDS.64`) layouts for `mma.sync.m16n8k32.s8`.
3. **3-Branch Packed Asymmetric Block-Wiedemann (`3 × K_b = 16`, `M_b = 112`):** Evaluates 3 specialized branches simultaneously in one `K = 48` stream, sharing 100% of DRAM gathers and 92.3% of equation fragments (`Q_eff` is branch-invariant!), cutting `BW1` iterations/branch by `-14.6%` and shrinking `BW2` from `M_dim = 192 → 128`.
4. **Block-Elimination Clique F5 Syzygy Bucketing:** Uses an admissible block-elimination order $(\deg_H, b, a)$ over the minimal $v$-variable clique ($\binom{v+1}{2} \ge m$, $v = 13$ for $m = 80$) to eliminate **20.7–27.0%** of redundant Koszul syzygies with **zero rank loss**, dispatched across 5 warp-specialized buckets (`1..5` warps) with true `cp.async.cg` / `MMA` overlap.
5. **ZERO-`BW3` Direct CPU Root Recovery:** Since $M_{\text{rows}} \ge n_{\text{rem}} + 1$, the affine solution coordinates $[1, x_0, \dots, x_{n'-1}]$ are already captured inside `h_A` during `BW1`. Reconstructs exact roots on CPU in **`0.005–0.14 s`** instead of **~8 hours on GPU**.
6. **Compact Out-of-Core 2-Prime CRT GPU NTT PM-Basis (`BW2`):** Exact $\mathbb{F}_{31}$ polynomial matrix multiplication up to $n_{\text{fft}} = 2^{23}$ (`P1·P2 = 4.69e17`), exploiting $F(z) = [A(z), -I]$ (`8×` smaller top-level GEMM!) and adaptive host-tiled GPU NTT down to `2×2` tiles (`<= 12 GB` VRAM on 24 GB GPUs, `<= 29 GB` on 48 GB GPUs).
7. **Zero-Dependency Pure-Python NVRTC Runtime:** Only requires `numpy` + an NVIDIA GPU driver (`sm_75` through `sm_120`). Includes atomic `.npz` checkpoint/resume for Spot/Interruptible GPUs.

---

## Where These Ideas Help Other Projects

We wrote a dedicated engineering guide — **[docs/TRANSFERABLE_TECHNIQUES.md](docs/TRANSFERABLE_TECHNIQUES.md)** — explaining how each technique directly transfers to other domains:

| Technique in MQ-Tensor-XL | Where Else It Directly Accelerates Workloads |
|---|---|
| **Zero-Table Combinadic + Separable `s_tA+s_tB`** | Post-quantum MQ/UOV/MAYO/SNOVA/MinRank attacks, GPU F4/F5 Gröbner reducers, symmetric tensor contractions |
| **5-Bit Sector Packing + `LOP3` → `uint2` `LDS.64`** | **W4 / W5 / W6 quantized LLM GEMV/decoding kernels**, small-field cryptography ($\mathbb{F}_{16}, \mathbb{F}_{31}, \mathbb{F}_{127}$), LDPC/SDitH coding |
| **3-Branch Packed Asymmetric Block-Wiedemann** | Any hybrid guessing + sparse linear algebra solver (Hybrid XL, Hybrid MinRank, multi-RHS Krylov) |
| **Minimal-Clique Block-Elimination F5 Buckets** | F4/F5/MutantXL over any finite field; warp-bucketed irregular SpMM / GNN kernels |
| **ZERO-`BW3` Direct CPU Coordinate Extraction** | MinRank / Support-Minors, NFS/DLP Block-Wiedemann where only a bounded prefix of coordinates is needed |
| **Compact `[A, -I]` OOC 2-Prime CRT GPU NTT** | CADO-NFS `lingen`, FLINT/NTL GPU polynomial matrices, lattice Popov/Hermite normal form, BMS decoding |
| **Zero-Extra-Smem `cp.async` / `MMA` Overlap** | Any custom `sm_80+` Tensor Core kernel unpacking compressed inputs through staging smem |
| **Pure-Python `ctypes` NVRTC + Atomic Checkpoints** | Portable zero-build CUDA research repos & 2×–4× cheaper Spot/Interruptible GPU compute |

---

## Live-Verified Benchmarks (`NVIDIA L40S`, 100% Exact Solutions)

All raw benchmark logs are included verbatim in [`benchmarks/`](benchmarks/):

| Instance (`GF(31), m = 2n`) | Mode | `BW1` | `BW2` (GPU NTT) | `BW3` (ZERO-`BW3`) | Total | Verified |
|---|---|---:|---:|---:|---:|---|
| **Official `n = 20, m = 40`** (`D=5`) | V8 Single (`K=48`) | `0.15 s` | `0.28 s` | `0.005 s` | **`0.439 s`** | `EXACT = True` |
| **`n = 23, m = 46`** (`k=1, D=6`, 3 branches) | **V12 F5 3-Branch** | `4.17 s` (`1.39 s/br`) | `33.93 s` (`2` br) | `0.020 s` | `38.27 s` | `EXACT = True` |
| **`n = 28, m = 56`** (`D=6`, `N=1.34M`) | V8 Single (`K=48`) | `35.39 s` | `9.24 s` | `0.052 s` | **`44.68 s`** | `EXACT = True` |
| **`n = 30, m = 60`** (`148.6-bit`, `k=1, D=6`, 1 true br) | V8 Single (`K=48`) | `51.96 s` (`78.5 TMAC/s`) | `10.79 s` | `0.142 s` | **`63.32 s`** | `EXACT = True` |
| **`n = 30, m = 60`** (`148.6-bit`, `k=1, D=6`, **3 br** all BW2) | **V12 F5 3-Branch** | **`75.61 s` (`25.2 s/br`)** | `258.26 s` (`3` br) | `0.095 s` | `334.51 s` | `EXACT = True` |
| **Real `n = 40, m = 80`** (`198.2-bit`, `k=1, D=7`, `N=53.52M`) | **V12 F5 3-Branch** | **`36.85 ms/iter` (`13.05 h/br`)** | **`~77 min/br`** (`n_fft=2^22`, `28.9 GB` VRAM, `0 OOM`) | **`~0.05 s`** | **`~14.33 h/br`** | `diffs = 0`, `92.81 eff TMAC/s` |

*(Note: For small instances `n <= 32`, V8 single-branch wins in total wall time because `BW2` dominates; for large frontier instances `n = 38..40`, `BW1` is >90% of runtime and **V12 F5 3-Branch** cuts total GPU-hours by **~29%** vs V8 and **~62%** vs V7c!)*

### Projected Cost for World-#1 `Type III n = 40, m = 80` (`k = 1, D = 7`, 31 branches)
Exact expected `L40S` GPU-hours across 10 three-branch packs + 1 tail branch (stopping immediately upon finding the root): **`221.6 h (BW1) + 20.5 h (BW2) + 0.0 h (BW3) = 242.1 L40S-hours`**.

| GPU / Platform | Typical Rate | Est. GPU-Hours (avg) | Est. Avg Total Cost | Notes |
|---|---:|---:|---:|---|
| **Vast.ai `RTX 5090` Spot (`32 GB`, `1,792 GB/s`)** | `$0.14–$0.33/h` | `~120–145 h` | **`~$17–$48`** | `< 1 day` across 8 cards (requires `>= 64 GB` host RAM) |
| **Vast.ai `RTX 3090` Spot (`24 GB`, `936 GB/s`)** | `$0.09–$0.12/h` | `~270–305 h` | **`~$24–$37`** | Lowest-cost option with `--checkpoint` resume |
| **Vast.ai `RTX 4090` Spot (`24 GB`, `1,008 GB/s`)** | `$0.12–$0.20/h` | `~208–242 h` | **`~$25–$48`** | Same Ada `AD102` architecture as `L40S`, +17% DRAM BW |
| **Vast.ai `L40S` Spot (`48 GB`, `864 GB/s`)** | `$0.20–$0.47/h` | `242.1 h` | **`~$48–$114`** | Live-verified `0 OOM` (`28.9 GB` peak VRAM) |
| **Modal `L40S` On-Demand (`48 GB`)** | `$1.95/h` | `242.1 h` | **`$472`** | Zero-ops serverless benchmark reference |

---

## Quickstart

### 1. Install
Requires Python 3.10+, an NVIDIA GPU with CUDA driver + NVRTC (`libnvrtc.so` or `nvrtc64_*.dll`), and `numpy`:
```bash
pip install -r requirements.txt
```

### 2. Run Self-Test (Cross-Arch PTX Compilation + Emulation + Live Solve + Checkpoint/Resume)
```bash
python solve.py --self-test
```
Compiles and verifies PTX for all 5 target architectures (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`), runs bit-exact IMMA fragment emulation, and executes a live GPU solve + checkpoint/resume test on your GPU.

### 3. Solve the Included Demo Instance (`n = 18, m = 36`)
```bash
python solve.py --file examples/TypeIII_GF31_n18_m36_demo.txt --k 0 --D 5
```

### 4. Solve Frontier Instances (`n = 40, m = 80`) with V12 F5 3-Branch Packing & Checkpoints
Run parallel workers across branch triples `[0..3)`, `[3..6)`, ..., `[27..30)` and the final branch `[30..31)`:
```bash
python solve.py \
  --file TypeIII_n40_m80_seed0.txt \
  --k 1 --D 7 --pack-branches 3 \
  --branch-start 0 --branch-end 3 \
  --checkpoint ckpt_n40_g0.npz --ckpt-every 25000 \
  --out sol_n40.json
```

---

## Repository Structure

```text
mq-tensor-xl/
├── solve.py                         # Clean CLI entrypoint
├── src/
│   ├── cuda_runner.py               # Zero-dependency ctypes NVRTC + CUDA Driver API wrapper
│   ├── gpu_fukuoka_mq_solver.py     # Official Fukuoka MQ Challenge parser, generator & verifier
│   ├── gpu_mq_wiedemann_xl.py       # Compact Out-of-Core 2-Prime CRT GPU NTT PM-Basis (BW2)
│   └── gpu_mq_wiedemann_imma.py     # V12 IMMA Tensor Core 3-Branch F5 Block-Wiedemann solver
├── docs/
│   ├── ARCHITECTURE.md              # Full math, V1->V12 evolution, and silicon ceiling analysis
│   └── TRANSFERABLE_TECHNIQUES.md   # How these 8 ideas optimize other cryptanalysis & GPU workloads
├── benchmarks/                      # Raw verbatim JSON benchmark results on L4, L40S, H100, B200
├── examples/                        # Reproducible Fukuoka-format demo instance (n=18, m=36)
├── LICENSE                          # Apache License 2.0
├── NOTICE                           # Mandatory attribution notice (Apache-2.0 Section 4(d))
└── CITATION.cff                     # Native GitHub citation metadata
```

---

## License & Citation (Attribution Required)

This project is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)) with a mandatory **[NOTICE](NOTICE)** file.

Under **Section 4(d) of the Apache License 2.0**, any redistribution, fork, or derivative work using this code or its CUDA kernels **must retain the `NOTICE` file and give attribution to the original repository and authors**.

If you use **MQ-Tensor-XL** or any of its techniques in academic research, benchmarks, or derivative solvers, please cite this repository (or use GitHub's **"Cite this repository"** button powered by [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{mq_tensor_xl_2026,
  author       = {borisenko09},
  title        = {{MQ-Tensor-XL: INT8 Tensor Core Implicit Block-Wiedemann XL Solver over GF(31)}},
  year         = {2026},
  version      = {1.0.0},
  license      = {Apache-2.0},
  url          = {https://github.com/borisenko09/mq-tensor-xl}
}
```
