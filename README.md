# Quaternion Householder Network (`qhn`)

Minimal standalone pure-Zig (`0.17.1`) implementation of the canonical **Quaternion Householder Network (`ℍ × ℍ`)** — `0` Python, `0` clamps, `0` MLP, `0` Attention, `0` dead ablations, and constant `O(1)` recurrent state.

## Master Equation

For unconstrained gate inputs $(g, \mathbf{w}) \in \mathbb{R} \times \mathbb{R}^3$ and per-slot contraction $\mathbf{d} \in \mathbb{R}^{m_h}$, let $r = g^2$, $p = 1 + r$, and $z = r + \mathbf{w} \in \mathbb{H}$:

$$\mu(g, \mathbf{w}) = (1 - z)(1 + z)^{-1}, \qquad \beta = 1 - \mu, \qquad \gamma = r(1 + \mu) = 2r(1 + z)^{-1}, \qquad |\mu|^2 = 1 - \frac{4r}{(1 + r)^2 + \|\mathbf{w}\|_2^2} \le 1$$

$$\alpha_{t,m}^{(h)} = \frac{1}{1 + (d_{t,m}^{(h)})^2} \in (0, 1], \qquad H_t^{(h)} = \big(I_{m_h} - \beta_t^{(h)} a_t^{(h)} a_t^{(h)\top}\big)\mathrm{Diag}\!\big(\boldsymbol{\alpha}_t^{(h)}\big) H_{t-1}^{(h)} + \gamma_t^{(h)} a_t^{(h)} u_t^{(h)\top}, \qquad y_t^{(h)} = q_t^{(h)\top} H_t^{(h)}, \qquad h \in \{0, 1, 2, 3\}$$

$$\hat{\mathbf{z}}_t = \frac{\mathbf{1} + W_z x_n}{\sqrt{1 + |\mathbf{1} + W_z x_n|^2}} \in \mathbb{H}^{D/4} \; (|\hat{\mathbf{z}}_t| < 1), \qquad \mathbf{y}_t^{\text{out}} = \mathbf{y}_t \cdot_{\mathbb{H}} \hat{\mathbf{z}}_t \qquad \big(\mathrm{SU}(2)_L \times \mathrm{SU}(2)_R = \mathrm{SO}(4);\; W_z = 0 \text{ at init, fused in } W_{\text{in}}\big)$$

- **`3:1` `1D` layers (`l mod 4 != 3`, $M = 1, a_t = q_t = 1, \alpha_t = 1$):** $D/4$ quaternion Cayley channels $h_t = \mu_t \cdot_{\mathbb{H}} h_{t-1} + \gamma_t \cdot_{\mathbb{H}} u_t$ (exact $\mathrm{SU}(2)$ at $g = 0$; hierarchical non-Abelian state-transition & multi-scale synthesis).
- **`2D` layers (`l mod 4 == 3`, $H = 4, m_h = M/4, d_h = D/4$):** `4` parallel contractive gated quaternion Householder heads with conserved total slots $H m_h = M$ ($\|a_t^{(h)}\|_2 = \|q_t^{(h)}\|_2 = 1$, per-slot real positive Cauchy contraction $\mathrm{Diag}(\boldsymbol{\alpha}_t^{(h)}) \in (0, 1]^{m_h \times m_h}$; multi-timescale rank-4 content-addressed associative memory & $k$-hop retrieval across tiers).
- **Temporal credit assignment & GPU solver:** Exact zero-noise `1D + 2D` Quaternion `RTRL` ($Z_t^{(1\text{D})} \in \mathbb{H}^{(D/4)\times D}$, $Z_t^{(2\text{D})} \in \mathbb{H}^{(H \cdot m_h)\times D}$, stored in `BF16`, $C = \infty$, zero PRNG) updated on a concurrent CUDA-Graph stream (`rtrl_stream || compute_stream`) via `128`-bit coalesced XOR-swizzled `BF16` Tensor-Core (`mma.sync.aligned.m16n8k16`) kernels (`rtrl_q1d_fused_update`, in-place `BF16` `rtrl_q2d_innov_tinv_bf16`, `rtrl_q2d_fused_advance`) with direct multi-chunk `C_CHUNK = 32` Compact WY collapse ($H_{32} = \mathrm{Diag}(G_{\text{end}}) H_0 + A_{\text{end}}^\top W$, rank-8 triangular `mma.sync` for $T^{-1}$, fused division-free `q2d_bwd_slot_decay` backward, zero `4 m_h × 4 m_h` tree expansion for any tile $C = 32 n_{\text{ch}}$).
- **Optimizer:** `Resolvent Muon` (Nesterov + `5`-step Polar Express Remez minimax quintic schedule with `1.02` Frobenius safety pre-scale, pure-Zig PTX `FP16-FP16` symmetric `SYRK` `mma.sync.aligned.m16n8k16.f16` with fused $bA + aI$ epilogue and zero `DtoD` copies, orthogonalized per independent geometric operator & `2D` head block, decoupled weight decay `wd = 0.05`) + Spectral $\mu$P + $\varphi^{-\text{age}_l}$ depth-geometric LR + factored `Resolvent Adam` on `E` and `b_g` (`0` warmup, `0` grad clip, `0` clamps), captured in 1 CUDA Graph across `--accum K` streaming tiles.
- **Dyadic expansion (`4:1`):** `expandBlockDiagVH` maps four tier-$k$ checkpoints into one tier-$(k+1)$ checkpoint with zero weight loss and $< 1/7$ asymptotic pre-expansion FLOP overhead:

| Tier | Shape `(D, L, M)` | `1D:2D` | `2D` Heads `(H × m_h × d_h)` | Tight `P` | Parameters | `B = 1` State | Fits in RTX 3060 (12 GB) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `T1` | `256 × L4 × M32` | `3:1` | `4 × 8 × 64` | `624` | `1,078,272` | `11 KiB` | Yes |
| `T2` | `512 × L8 × M64` | `6:2` | `4 × 16 × 128` | `1,232` | `8,212,480` | `76 KiB` | Yes |
| `T3` | `1024 × L16 × M128` | `12:4` | `4 × 32 × 256` | `2,448` | `64,831,488` | `560 KiB` | Yes |
| `T4` | `2048 × L32 × M256` | `24:8` | `4 × 64 × 512` | `4,880` | `516,751,360` | `4.19 MiB` | Inference / small `B` (`B=16 C=128 K=2` trains in `14.4 GiB` on 5090) |

## Build & Verify

`build.zig` auto-detects `ptxas` and `libcublas` via `CUDA_HOME` / `CUDA_PATH`, standard system paths, or local `vendor/cuda` (override with `-Dcuda-dir=...`, `-Dptxas=...`, `-Dcublas-dir=...`, `-Dcublas-so=...`).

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
qhn info   <ckpt.safetensors>
qhn init   <out.safetensors> [--tier <1..7> | --d <D> --l <L> --m <M>] [--seed <u64>]
qhn expand <lo_a> <lo_b> <hi_a> <hi_b> <out.safetensors>
qhn eval   <ckpt.safetensors> <data_file> [--cpu]
qhn gen    <ckpt.safetensors> [--prompt <str>] [--bytes <n>] [--temp <f32>] [--seed <u64>]
qhn train  <ckpt.safetensors> <corpus_file> [--out <out.safetensors>] [--steps <n>] [--batch <B>] [--tile <C>] [--accum <K>] [--lr <f32>] [--wd <f32>]
qhn verify
```

## Zig Module Map

- `src/quat.zig` — Quaternion algebra (`mul`, `mulBwd`), Cayley gate + bilinear fluctuation-dissipation drive (`cayley`), per-slot Cauchy contraction (`globalDecay`), right-hand $\mathrm{SO}(4)$ readout gate (`readoutGateFwd`, `readoutGateBwd`), unified `step1d`/`step2d`, `rmsNorm`, `rmsNormBwdAdd`, `l2Normalize`.
- `src/ckpt.zig` — Zero-dependency pure-Zig `.safetensors` reader & writer, `Layout` (`3:1` `1D–1D–1D–2D`, `H = 4` split-slot `2D`), `tierDims`.
- `src/cpu.zig` — Pure-Zig `CpuModel` (`initRandom`, zero-alloc `stepByte`, `evalBytesBpb`, `rollout`, analytical FP32 `backwardBatch`).
- `src/cuda.zig` — Bare-metal CUDA Driver + `cuBLAS` bindings (`launch`, `VramArena`, L2 persistence, dual-stream events, `gemmRowMajor`, `FP16`/`BF16` strided batched GEMMs).
- `src/kernels.zig` — `39` pure-Zig `nvptx64-cuda` kernels (`9` common, `6` `1D` Cayley, `8` `2D` Compact WY / Rank-8 `mma.sync` / fused slot-decay backward, `6` single-pass `BF16` Tensor-Core Exact `RTRL`, `10` `FP16-FP16` symmetric `SYRK` `Muon NS-5` / `Resolvent Adam`).
- `src/gpu.zig` — `GpuEngine`, `GpuModel` (direct multi-chunk `C_CHUNK = 32` Compact WY + dual-stream `BF16` Exact Quaternion `RTRL`).
- `src/optim.zig` — `computeDepthLrDecay`, `stableRank`, `meanWOutStableRankRatio`, CUDA-graph-captured `MuonOptimizer` (`stepBatch`, `stepBatchTiles`).
- `src/expand.zig` — Lossless `4:1` block-diagonal dyadic expansion (`expandBlockDiag2x`, `expandBlockDiagVH`).
- `src/bench.zig` — Self-contained 4-gate GPU validity suite (`qhn verify`).
- `src/main.zig` — Minimal `qhn` CLI entrypoint.
- `src/root.zig` — Public library root (`@import("qhn")`) and `15` unit/integration tests.
