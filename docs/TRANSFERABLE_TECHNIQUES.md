# Transferable Techniques: How Ideas from MQ-Tensor-XL Optimize Other Solvers & GPU Workloads

Although **MQ-Tensor-XL** was engineered for the **Fukuoka MQ Challenge Type III ($\mathbb{F}_{31}, m = 2n$)**, almost none of its biggest speedups are specific to $\mathbb{F}_{31}$ or Type III. Each optimization solves a fundamental bottleneck in **sparse/structured finite-field linear algebra, polynomial matrix computation, or sub-byte Tensor Core GPU computing**.

Below are the **8 core techniques** built in this repository, their verified impact, and **where they directly accelerate other problems**.

---

## 1. Zero-Table On-the-Fly Combinadic Indexing + Separable $O(n)$ Monomial Multiplication

### What We Did
Naive implicit Macaulay / XL solvers store an explicit `S × T2` gather index table (`uint32`). At $n=40, k=1, D=7$ ($S = 1{,}086{,}008$, $T_2 = 820$), that table alone is **3.56 GB of VRAM** and adds **3.56 GB/iter** of DRAM index traffic.

Instead, we store only a **2.3 KB Pascal triangle `COMB[64][9]`** in `__constant__` cache. Each CUDA block unranks its shift $s$ once, computes two tiny $O(n_{\text{rem}})$ arrays `s_tA[a]` and `s_tB[b]` in shared memory (using exact colexicographic prefix sums), and evaluates every quadratic product index in **1 integer addition**:
```c
s_col[mu] = base2 + s_tA[mon2_a[mu]] + s_tB[mon2_b[mu]];
```
- **Code:** `src/gpu_mq_wiedemann_imma.py` (`unrank_shift`, `s_tA`/`s_tB` in `IMMA_SM80_CU`).
- **Impact:** Index table shrunk from **3.56 GB → 3.9 KB** (**900,000× smaller**); 1 addition per quadratic monomial instead of $O(D)$ binary search.

### Where Else It Helps
- **Post-Quantum Cryptanalysis (UOV, MAYO, SNOVA, QR-UOV, Crossbred, MinRank):** Any implicit Macaulay / Kipnis-Shamir / Support-Minors matrix-vector product over $\mathbb{F}_q$ or $\mathbb{F}_{2^k}$.
- **Gröbner Basis & Symbolic Algebra (F4, F5, MutantXL, Macaulay2/Magma-style GPU reducers):** Eliminates memory blowup when streaming huge Macaulay degree layers $D \ge 6$.
- **Symmetric Tensor Contraction & Quantum Chemistry / Combinatorial Optimization:** Any kernel indexing symmetric multi-indices $(i_1 \le \dots \le i_d)$ can replace index tables with constant-memory combinadics + separable prefix updates.

---

## 2. 5-Bit Sector-Aligned Packing (`K = 48` in `32 B = 1` DRAM Sector) + Single-Shift LOP3 Unpack + Bank-Conflict-Free `LDS.64`

### What We Did
Unpacked `uint8` storage of $K=32$ $\mathbb{F}_{31}$ vectors uses `32 B/row`, wasting 3 of every 8 bits (`37.5%` wasted DRAM bandwidth). Because $31 = 2^5 - 1$, each element needs only 5 bits:
- We pack **`K = 48` elements into 8 `uint32` words = `32 B` = exactly 1 NVIDIA GDDR6/HBM DRAM sector** (`50%` more vectors per DRAM byte!).
- In shared memory, `unpack4x6_lop3_u2` unpacks 4 rows × 6 columns directly into a `uint2`-interleaved layout with `stride_u2 % 8 == 4`, giving **provably 0 shared-memory bank conflicts** on `6× LDS.64` Tensor Core B-fragment loads!
- `F_frag` is pre-packed on host into exact `mma.sync.m16n8k32` warp-lane order so every k-step uses **1× `LDG.128`** (`uint4`) instead of 4× scalar `LDG.32`.
- **Code:** `unpack4x6_lop3_u2`, `_pack5_k48`, `_pack_f_frag_imma` in `src/gpu_mq_wiedemann_imma.py`.
- **Impact:** **+50% effective DRAM bandwidth** per Krylov vector; pushed real $n=38..40$ kernels to **83–99 raw TMAC/s** on `L40S` (`~85–89%` of physical GDDR6 ceiling).

### Where Else It Helps
- **Sub-Byte Quantized LLM / AI Inference (W4 / W5 / W6 GEMV & Batched Decoding):** Exact same problem! Packing 5-bit or 6-bit weights/activations into exact 32-byte DRAM sectors and unpacking directly into bank-conflict-free `uint2` (`LDS.64`) Tensor Core fragments (`mma.m16n8k32`) eliminates quantization unpack bottlenecks in `llama.cpp`, `Marlin`, `ExLlamaV2`, and `CUTLASS` custom kernels.
- **Any Small-Field GPU Cryptography ($\mathbb{F}_{16}$, $\mathbb{F}_{31}$, $\mathbb{F}_{64}$, $\mathbb{F}_{127}$, $\mathbb{F}_{251}$):**
  - $\mathbb{F}_{16}$ (4-bit): packs **`K = 64`** elements per 32-byte sector!
  - $\mathbb{F}_{127}$ (7-bit): packs **`K = 36`** elements per 32-byte sector!
  - Exact same `unpack + uint2 LDS.64 + pre-packed LDG.128` blueprint applies verbatim.
- **Low-Bitwidth Coding Theory (LDPC, Polar, Reed-Solomon, SDitH / Syndrome Decoding in NIST PQC Round 2).**

---

## 3. 3-Branch Packed Asymmetric Block-Wiedemann (`3 × K_b = 16` inside `K = 48`, `M_b = 112`)

### What We Did
In hybrid XL ($k \ge 1$ specialized variables), evaluating branches one-by-one wastes two things:
1. Symmetric $M = K$ requires $T \approx 2 N / K$ iterations; Asymmetric $M > K$ reduces iterations to $T \approx N/K + N/M$ (Coppersmith / Villard / Thomé).
2. All $q^k$ branches share **100% identical quadratic coefficients $Q_{\text{eff}}$** (780 of 820 columns = **92.3%** of all k-steps at $n=40$!).

By packing **3 independent branches** ($K_b = 16$ vectors each, $M_b = 112$ projected rows each) into the **same `K = 48` (`32 B/row`) stream**:
- All 3 branches share 100% of DRAM gathers, `s_col` indexing, `s_GT` unpacking, and `F_frag` for `ks >= n_lin_steps` (`24` of `26` k-steps!).
- Effective `BW1` iterations per branch drop from $1.375 \cdot N/48$ (single-branch asymmetric $M=144$) to **$1.173 \cdot N/48$ (`-14.6%`)**.
- Simultaneously, `BW2` matrix dimension shrinks from $M_{\text{dim}} = 192$ down to **$M_{\text{dim}} = 128$** (power of 2, **`~3×` faster `BW2`**, stays inside $n_{\text{fft}} = 2^{22}$ even at $n = 40$!).
- **Code:** `implicit_macaulay_imma_sm80_k48_3branch_bw1` & `solve_3branches` in `src/gpu_mq_wiedemann_imma.py`.

### Where Else It Helps
- **Any Hybrid Enumeration + Sparse Linear Algebra Attack:** Hybrid XL, Hybrid Gröbner, Hybrid MinRank, Boolean/$\mathbb{F}_q$ algebraic attacks where fixing $k$ variables leaves the top-degree block invariant across all $q^k$ branches.
- **Multi-RHS / Batched Sparse Iterative Solvers (Krylov / CG / Lanczos / Block-Wiedemann):** Packing multiple independent linear systems that share sparsity structure or high-degree operators amortizes DRAM fetches and cuts per-system Krylov length via asymmetric projection.

---

## 4. Block-Elimination Clique F5 Syzygy Pruning + Warp-Specialized Buckets

### What We Did
In a degree-$D$ Macaulay matrix with $m=80$ equations, trivial Koszul syzygies $f_j f_i - f_i f_j = 0$ make ~27% of all `(shift, equation)` rows provably redundant. Naively pruning them in grevlex order only kills ~21% of shifts because grevlex leading monomials spread across all variables.

Instead, we construct an **admissible block-elimination monomial order** $(\deg_H, b, a)$ where $H = \{x_{n'-v}, \dots, x_{n'-1}\}$ is the minimal clique with $\binom{v+1}{2} \ge m$ (**$v = 13$ variables for $m = 80$**!):
1. A single invertible $m \times m$ Gauss-Jordan RREF on $Q_{\text{eff}}$ (shared across all $q^k$ branches!) places all $m$ leading monomials inside $H \times H$.
2. Because $(\deg_H, b, a)$ is strictly compatible with multiplication ($u < v \implies tu < tv$), every row $s \cdot f_i$ with $\text{LM}(f_j) \mid s$ ($j < i$) is **mathematically guaranteed** to lie in the span of earlier surviving rows (**zero rank loss**).
3. A `< 1 ms` GPU classifier partitions shifts into **5 warp-specialized buckets (`1..5` warps)** with zero idle warps and uniform zero-race folding.
- **Code:** `_rref_f5_largest_quads`, `classify_f5_shifts`, `f5_bkt_3br_w1..w5` in `src/gpu_mq_wiedemann_imma.py`.
- **Impact:** Live-verified **-20.7% `BW1` time on $n=30$** (`95.3 s → 75.6 s`) and **-13.2% vs V9 / -25.2% vs V8 on real $n=40$** (`41.36 → 36.85 ms/iter`, `13.05 h/branch`) with **exact zero rank deficit** (`sum_k_deg == N` on every false branch).

### Where Else It Helps
- **F4 / F5 / Matrix-F5 / XL / MutantXL Solvers over Any Field ($\mathbb{F}_2, \mathbb{F}_{16}, \mathbb{F}_{31}, \mathbb{F}_{256}$):** Choosing a **minimal-clique block-elimination order** before F5 maximizes Koszul syzygy density on GPU while remaining 100% compatible with implicit Block-Wiedemann!
- **Irregular-Workload GPU Sparse Kernels (GNNs, SpMM, Adaptive Mesh Refinement):** Classifying rows/blocks into exact warp-count buckets (`1..W` warps) with per-bucket shared-memory sizing eliminates warp-level load imbalance without dynamic scheduling overhead.

---

## 5. ZERO-`BW3` Direct CPU Root Recovery from `BW1` Projections

### What We Did
Classic Block-Wiedemann runs three expensive phases: `BW1` (projection sequence), `BW2` (matrix generator via PM-Basis), and `BW3` (re-running `~N/K` matrix-vector products on GPU to reconstruct the $N$-dimensional kernel vector $w = \sum_r B^r W F_r$). At $n = 40$, GPU `BW3` would cost **~8 GPU-hours per winning branch**!

**Key Observation:** In XL / Macaulay systems, the solution $x = (x_1, \dots, x_{n'})$ is encoded purely in the **first $n' + 1$ coordinates** of the kernel vector $w$ (`[1, x_1, ..., x_{n'}]`). And `BW1` **already recorded** the first $M_{\text{rows}}$ coordinates of $B^{t+1} W$ inside `h_A[t, :M_rows, :]`!
- Whenever $M_{\text{rows}} \ge n' + 1$ (automatically satisfied for all $n \le 111$ in our $M_b = 112$ solver!), we compute the exact first $n'+1$ entries of $B^s w$ ($s = 0..4$) **directly on CPU from `h_A`** in `O(T · n' · K)`!
- **Code:** ZERO-`BW3` fast path in `solve_branch` and `solve_3branches` (`src/gpu_mq_wiedemann_imma.py`).
- **Impact:** **`BW3` dropped from hours on GPU to `0.005–0.14 s` on CPU** (`>100,000×` speedup; completely eliminated the `do_bw3` register pressure from `BW1` kernels as well!).

### Where Else It Helps
- **MinRank & Support-Minors Solvers:** Only the first $k+1$ coordinates (kernel / linear combination coefficients) are needed to recover the low-rank matrix — ZERO-`BW3` eliminates `BW3` completely!
- **Discrete Logarithm / NFS / Function Field Sieve Linear Algebra:** Whenever only a bounded prefix of coordinates (e.g., target factor-base elements or small-norm relations) is needed, `M_rows` can cover them directly during `BW1`.
- **Sparse Polynomial / Ideal Membership Root Extraction:** Any Macaulay-style solver recovering affine coordinates from a kernel vector.

---

## 6. Compact Out-of-Core 2-Prime CRT GPU NTT PM-Basis (`BW2`)

### What We Did
Exact $\mathbb{F}_{31}$ polynomial matrix multiplication over lengths $T \sim 4 \times 10^6$ overflows single 30-bit NTT primes (`P1 = 998244353`) once $M_{\text{dim}} \cdot 15^2 \cdot L > P_1 / 2$, and materializing $F(z) = [A(z), -I_{M_b}]$ at $n = 40$ would allocate **56.3 GB** (87.5% zeros!), OOMing 24 GB and 48 GB GPUs.

Our `GpuPmBasisEngine` solves both cleanly:
1. **Centered-Residue 2-Prime CRT (`P1 = 998244353`, `P2 = 469762049`):** Exact integer range $P_1 P_2 = 4.69 \times 10^{17}$ supports exact $n_{\text{fft}}$ up to $2^{23} = 8{,}388{,}608$ with zero precision loss.
2. **Recursive Algebraic Compression on $F(z) = [A(z), -I]$:** Never allocates the $8\times$-bloated zero-padded $F$. Computes $F_{\text{rem}} = (A \cdot P_1)[s_1:T] - Q_1[s_1:L_1]$ with inner dimension $K_b = 16$ instead of $M_{\text{dim}} = 128$ (**8× smaller & faster top-level GEMM**), and at the top level computes only the top $K_b$ rows $P = P_1 \cdot M_2$.
3. **Adaptive Out-of-Core Host-Tiled GPU NTT with `A_hat` Reuse:** Streams one `(R_blk, C_blk)` tile at a time (shrinking down to `2×2` if needed -> `<= 12 GB` VRAM on RTX 3090/4090, `<= 29 GB` on L40S) and reuses forward NTTs of `A` across all column tiles for **both** CRT primes (up to `32×` fewer forward NTTs of `A`).
4. **Register-Resident Leaf `gpu_m_basis_leaf_f31_*`:** Parallel rank sort (replacing serial insertion sort) + zero-spill scalar-register RREF + `dp4a` updates.
- **Code:** `GpuPmBasisEngine` in `src/gpu_mq_wiedemann_xl.py`.
- **Impact:** Live-verified `0 diffs` (1-prime & 2-prime CRT), `0 OOM` at $n_{\text{fft}} = 2^{22}$ (`4.19M`) on `L40S` (`28.9 GB` peak VRAM, ~77 min full $n=40$ `BW2`).

### Where Else It Helps
- **Exact Polynomial Matrix Algebra & Half-GCD (FLINT / NTL / SageMath GPU Backends):** Drop-in exact GPU polynomial matrix multiplication over any small/medium prime field $\mathbb{F}_p$.
- **Coppersmith Block-Wiedemann (CADO-NFS `bwc` / `lingen`):** `lingen` (linear generator computation) is literally the exact same PM-Basis / Half-GCD recursion — our compact $[A, -I]$ split and out-of-core 2-prime CRT GPU NTT directly accelerate large-scale `lingen`.
- **Lattice Reduction & Hermite/Popov Normal Form of Polynomial Matrices** and **Algebraic Geometry / Goppa / Reed-Solomon List Decoding (Berlekamp-Massey-Sakata)**.

---

## 7. True `cp.async.cg` / Tensor Core `MMA` Overlap with Zero Extra Shared Memory

### What We Did
Instead of allocating a second `s_GT` double-buffer (which would halve SM occupancy), we observe that the staging buffer `s_vtmp` (`w0_v4, w1_v4`) becomes **100% dead** the instant `unpack4x6_lop3_u2` finishes writing `s_GT`. Issuing `cp.async.cg` for `tile_q + 1` into `s_vtmp` **immediately before the `MMA` loop** overlaps asynchronous DRAM/L2 gathers with Tensor Core math at **0 bytes of extra shared memory**.
- **Code:** `implicit_macaulay_imma_sm80_k48_3branch_bw1` and `f5_bkt_3br_body` in `src/gpu_mq_wiedemann_imma.py`.

### Where Else It Helps
- Any custom CUDA Tensor Core kernel (`sm_80+`) that unpacks compressed inputs from staging smem into compute smem (quantized GEMM, sparse-dense `SpMM`, finite-field matmul, scientific stencil/FFT pipelines).

---

## 8. Zero-Dependency Pure-Python NVRTC + Atomic Checkpoint Spot-GPU Execution

### What We Did
- **`src/cuda_runner.py`** talks directly to `libcuda.so` / `nvcuda.dll` and `libnvrtc` via Python `ctypes`, auto-compiling PTX for the exact active GPU (`sm_75` through `sm_120`) with **only `numpy` installed** — zero `nvcc` build scripts, zero PyTorch/CuPy bloat, identical code across Windows, Linux, Colab, Kaggle, Vast.ai, RunPod, and Modal.
- **Atomic `.npz` checkpointing (`--checkpoint`, `--ckpt-every`)** enables safe execution on **Spot / Interruptible GPUs** (`2×–4×` cheaper per GPU-hour) and 12-hour free notebook sessions.

### Where Else It Helps
- **Reproducible Cryptanalysis & Scientific GPU Research:** Anyone shipping custom PTX/CUDA kernels (`mma.sync`, `cp.async`, `__dp4a`, NTTs) who wants users to run `pip install numpy && python solve.py` on any NVIDIA GPU without fighting CUDA/PyTorch ABI mismatches.
