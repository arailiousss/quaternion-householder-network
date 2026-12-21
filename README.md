# Quaternion Householder Network (`qhn`)

Minimal standalone pure-Zig (`0.17.1`) implementation of the canonical **Quaternion Householder Network (`ℍ × ℍ`)** extracted from the training factory — `0` Python, `0` clamps, `0` MLP, `0` Attention, `0` dead ablations, and constant `O(1)` recurrent state.

## Master Equation

For unconstrained gate inputs $(g, \mathbf{w}) \in \mathbb{R} \times \mathbb{R}^3$, let $p = 1 + g^2$ and $z = g^2 + \mathbf{w} \in \mathbb{H}$:

$$\mu(g, \mathbf{w}) = (1 - z)(1 + z)^{-1}, \qquad \beta = 1 - \mu, \qquad |\mu|^2 = 1 - \frac{4g^2}{(1 + g^2)^2 + \|\mathbf{w}\|_2^2} \le 1$$

$$H_t^{(h)} = \big(I_{m_h} - \beta_t^{(h)} a_t^{(h)} a_t^{(h)\top}\big) H_{t-1}^{(h)} + \beta_t^{(h)} a_t^{(h)} u_t^{(h)\top}, \qquad y_t^{(h)} = q_t^{(h)\top} H_t^{(h)}, \qquad h \in \{0, 1, 2, 3\}$$

$$\hat{\mathbf{z}}_t = \frac{\mathbf{1} + W_z x_n}{\sqrt{1 + |\mathbf{1} + W_z x_n|^2}} \in \mathbb{H}^{D/4} \; (|\hat{\mathbf{z}}_t| < 1), \qquad \mathbf{y}_t^{\text{out}} = \hat{\mathbf{z}}_t \cdot_{\mathbb{H}} \mathbf{y}_t \qquad (W_z = 0 \text{ at init, fused in } W_{\text{in}})$$

- **`3:1` `1D` layers (`l mod 4 != 3`, $M = 1, a_t = q_t = 1$):** $D/4$ quaternion Cayley channels (exact $\mathrm{SU}(2)$ at $g = 0$; hierarchical non-Abelian state-transition & multi-scale synthesis).
- **`2D` layers (`l mod 4 == 3`, $H = 4, m_h = M/4, d_h = D/4$):** `4` parallel contractive quaternion Householder heads with conserved total slots $H m_h = M$ ($\|a_t^{(h)}\|_2 = \|q_t^{(h)}\|_2 = 1$; rank-4 content-addressed associative memory & $k$-hop retrieval across tiers).
- **Temporal credit assignment:** Exact zero-noise `1D + 2D` Quaternion `RTRL` ($Z_t^{(1\text{D})} \in \mathbb{H}^{(D/4)\times D}$, $Z_t^{(2\text{D})} \in \mathbb{H}^{(H \cdot m_h)\times D}$, $C = \infty$, zero PRNG) updated via `C = 32` Compact WY Tensor-Core tiles (with multi-chunk Blelloch tree scans reusing forward `A_tree` via `CUBLAS_OP_T`).
- **Optimizer:** `Resolvent Muon` (Nesterov + `5`-step Polar Express Remez minimax quintic schedule with `1.02` Frobenius safety pre-scale + `1:1` decoupled weight decay) + Spectral $\mu$P + $\varphi^{-\text{age}_l}$ depth-geometric LR + factored `Resolvent Adam` on `E` and `b_g` (`0` warmup, `0` grad clip, `0` clamps).
- **Dyadic expansion (`4:1`):** `expandBlockDiagVH` maps four tier-$k$ checkpoints into one tier-$(k+1)$ checkpoint with zero weight loss and $< 1/7$ asymptotic pre-expansion FLOP overhead:

| Tier | Shape `(D, L, M)` | `1D:2D` | `2D` Heads `(H × m_h × d_h)` | Tight `P` | Parameters | `B = 1` State | Fits in RTX 3060 (12 GB) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `T1` | `256 × L4 × M32` | `3:1` | `4 × 8 × 64` | `592` | `1,070,080` | `11 KiB` | Yes |
| `T2` | `512 × L8 × M64` | `6:2` | `4 × 16 × 128` | `1,168` | `8,146,944` | `76 KiB` | Yes |
| `T3` | `1024 × L16 × M128` | `12:4` | `4 × 32 × 256` | `2,320` | `64,307,200` | `560 KiB` | Yes |
| `T4` | `2048 × L32 × M256` | `24:8` | `4 × 64 × 512` | `4,624` | `512,557,056` | `4.19 MiB` | Inference / small `B` |

## Build & Verify

`build.zig` auto-detects `ptxas` and `libcublas` (override with `-Dcuda-dir=...`, `-Dptxas=...`, `-Dcublas-dir=...`, `-Dcublas-so=...`).

```bash
# Blackwell (RTX 5090, sm_120a — default)
zig build && zig build test --summary all && ./zig-out/bin/qhn verify

# Ampere (RTX 3060 12 GB, sm_86)
zig build -Dgpu-arch=sm_86 && zig build test -Dgpu-arch=sm_86 --summary all && ./zig-out/bin/qhn verify

# Pure CPU (zero libc, zero CUDA)
zig build -Dcuda=false && zig build test -Dcuda=false --summary all

# Enable Lean anti-bloat & multi-arch Git hooks (once per clone)
git config core.hooksPath .githooks && git config merge.ff only
```

## CLI (`zig-out/bin/qhn`)

```bash
qhn info   <ckpt.rckpt>
qhn init   <out.rckpt> [--tier <1..7> | --d <D> --l <L> --m <M>] [--seed <u64>]
qhn expand <lo_a> <lo_b> <hi_a> <hi_b> <out.rckpt>
qhn eval   <ckpt.rckpt> <data_file> [--cpu]
qhn gen    <ckpt.rckpt> [--prompt <str>] [--bytes <n>] [--temp <f32>] [--seed <u64>]
qhn train  <ckpt.rckpt> <corpus_file> [--out <out.rckpt>] [--steps <n>] [--batch <B>] [--lr <f32>] [--wd <f32>]
qhn verify
```

## Zig Module Map

- `src/quat.zig` — Quaternion algebra (`mul`, `mulBwd`), Cayley gate, identity-centered bounded quaternion readout gate (`readoutGate`, `readoutGateBwd`), unified `step1d`/`step2d`, `rmsNorm`, `rmsNormBwdAdd`, `l2Normalize`.
- `src/ckpt.zig` — 40-byte `RTRANCKP` v4 checkpoint header, `Layout` (`3:1` `1D–1D–1D–2D`, `H = 4` split-slot `2D`), `tierDims`, `.rckpt`/`.v6ckpt` `std.Io` reader & writer.
- `src/cpu.zig` — Pure-Zig `CpuModel` (`initRandom`, zero-alloc `stepByte`, `evalBytesBpb`, `rollout`, analytical FP32 `backwardBatch`).
- `src/cuda.zig` — Bare-metal CUDA Driver + `cuBLAS` bindings (`VramArena`, L2 persistence, `gemmRowMajor`, strided batched GEMMs).
- `src/kernels.zig` — `40` pure-Zig `nvptx64-cuda` kernels (`9` common, `6` `1D` Cayley, `8` `2D` Compact WY / Rank-8 `mma.sync`, `6` Exact Quaternion `RTRL`, `11` `Muon NS-5` / `Resolvent Adam`).
- `src/gpu.zig` — `GpuEngine`, `blellochScan2d`, `GpuModel` (`C = 32` Compact WY + Exact Quaternion `RTRL`).
- `src/optim.zig` — `computeDepthLrDecay`, `stableRank`, `meanWOutStableRankRatio`, CUDA-graph-captured `MuonOptimizer`.
- `src/expand.zig` — Lossless `4:1` block-diagonal dyadic expansion (`expandBlockDiag2x`, `expandBlockDiagVH`).
- `src/bench.zig` — Self-contained 4-gate GPU validity suite (`qhn verify`).
- `src/main.zig` — Minimal `qhn` CLI entrypoint.
- `src/root.zig` — Public library root (`@import("qhn")`) and `15` unit/integration tests.
