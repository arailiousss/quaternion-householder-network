# Quaternion Householder Network (`qhn`)

[![CI](https://github.com/arailiousss/quaternion-householder-network/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/quaternion-householder-network/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Minimal standalone pure-Zig (`0.17.1`) implementation of the canonical **Quaternion Householder Network (`qhn`)** — `0` Python, `0` clamps, `0` MLP, `0` Attention, `0` dead ablations, and `O(1)`-in-sequence-length inference state.

## Master Equation

For unconstrained gate inputs $(g, \mathbf{w}) \in \mathbb{R} \times \mathbb{R}^3$ (`1D`), scalar write gate $g \in \mathbb{R}$ and per-slot contraction $\mathbf{d} \in \mathbb{R}^{m_h}$ (`2D`), let $r = g^2$ and $z = r + \mathbf{w} \in \mathbb{H}$:

$$\text{1D (`l mod 4 != 3`):}\quad \mu(g, \mathbf{w}) = (1 - z)(1 + z)^{-1}, \qquad \gamma = r(1 + \mu) = 2r(1 + z)^{-1}, \qquad |\mu|^2 = 1 - \frac{4r}{(1 + r)^2 + \|\mathbf{w}\|_2^2} \le 1$$

$$h_t = \mu_t \cdot_{\mathbb{H}} h_{t-1} + \gamma_t \cdot_{\mathbb{H}} u_t \in \mathbb{H}^{D/4}$$

$$\text{2D (`l mod 4 == 3`, } h \in \{0,1,2,3\}\text{):}\quad \beta_t^{(h)} = \frac{2(g_t^{(h)})^2}{1 + (g_t^{(h)})^2} \in [0, 2), \qquad \alpha_{t,m}^{(h)} = \frac{1}{1 + (d_{t,m}^{(h)})^2} \in (0, 1]$$

$$H_t^{(h)} = \big(I_{m_h} - \beta_t^{(h)} a_t^{(h)} a_t^{(h)\top}\big)\mathrm{Diag}\!\big(\boldsymbol{\alpha}_t^{(h)}\big) H_{t-1}^{(h)} + \beta_t^{(h)} a_t^{(h)} u_t^{(h)\top}, \qquad y_t^{(h)} = q_t^{(h)\top} H_t^{(h)}$$

$$\hat{z}_{t,k} = \frac{1 + (W_z x_n)_k}{\sqrt{1 + |1 + (W_z x_n)_k|^2}} \in \mathbb{H} \; (|\hat{z}_{t,k}| < 1), \qquad y_{t,k}^{\text{out}} = y_{t,k} \cdot_{\mathbb{H}} \hat{z}_{t,k}, \qquad k \in \{0, \dots, D/4 - 1\} \qquad \big(\text{contractive right-hand gate};\; |\hat{z}| = 1/\sqrt{2} \text{ at } W_z = 0\big)$$

- **`3:1` `1D` layers (`l mod 4 != 3`, $M = 1, a_t = q_t = 1, \alpha_t = 1$):** $D/4$ quaternion Cayley channels (exact $\mathrm{SU}(2)$ at $g = 0$; hierarchical non-Abelian feature-fiber state transitions).
- **`2D` layers (`l mod 4 == 3`, $H = 4, m_h = M/4, d_h = D/4$):** `4` parallel contractive real per-slot rational Householder heads with conserved total slots $H m_h = M$ ($\|a_t^{(h)}\|_2 = \|q_t^{(h)}\|_2 = 1$, per-slot real positive Cauchy contraction $\mathrm{Diag}(\boldsymbol{\alpha}_t^{(h)}) \in (0, 1]^{m_h \times m_h}$; non-Abelian $\mathrm{O}(m_h)$ slot-space transitions with provably unique overwrite-MSE optimum at $\mathbf{w}_{2\text{D}} = 0$ and quaternion bilinear readout $y \cdot_{\mathbb{H}} \hat{z}$).
- **Temporal credit assignment & GPU solver:** Exact zero-noise input-projection ($W_u$) `1D` Quaternion + `2D` Real `RTRL` ($Z_t^{(1\text{D})} = \partial h_t / \partial W_u \in \mathbb{H}^{(D/4)\times D}$, $Z_t^{(2\text{D})} = \partial H_t / \partial W_u \in \mathbb{R}^{(H \cdot m_h)\times D}$, stored in `BF16`; untruncated $C = \infty$ cross-tile credit on memory-write projections paired with exact tile-$C$ BPTT on nonlinear gate/address projections, zero PRNG) updated on a concurrent CUDA-Graph stream (`rtrl_stream || compute_stream`) via `128`-bit coalesced XOR-swizzled `BF16` Tensor-Core (`mma.sync.aligned.m16n8k16`) kernels (`rtrl_q1d_fused_update`, in-place `BF16` `rtrl_q2d_innov_tinv_bf16`, `rtrl_q2d_fused_advance`) with direct multi-chunk `C_CHUNK = 32` real Compact WY collapse ($H_{32} = \mathrm{Diag}(G_{\text{end}}) H_0 + A_{\text{end}}^\top W$, real `32 × 32` `T^{-1}` via `cuBLAS BF16Fast`, fused division-free `q2d_bwd_slot_decay` backward, zero `m_h × m_h` tree expansion for any tile $C = 32 n_{\text{ch}}$).
- **Optimizer:** `Resolvent Muon` (Nesterov + `5`-step Polar Express Remez minimax quintic schedule with `1.02` Frobenius safety pre-scale, pure-Zig PTX `FP16-FP16` symmetric `SYRK` `mma.sync.aligned.m16n8k16.f16` with fused $cA^2 + bA + aI$ epilogue and zero `DtoD` copies, orthogonalized per independent geometric operator & `2D` head block, decoupled weight decay `wd = 0.05`) + Spectral $\mu$P + $\varphi^{-\text{age}_l}$ depth-geometric LR + factored `Resolvent Adam` on `E` and `b_g` (`0` warmup, `0` grad clip, `0` clamps), captured in 1 CUDA Graph across `--accum K` streaming tiles.
- **Dyadic expansion (`4:1`):** `expandBlockDiagVH` embeds four tier-$k$ checkpoints into one tier-$(k+1)$ checkpoint via exact dyadic scaling (`E *= 0.5`, lower `W_out *= 0.5`, upper `W_out *= 0.25`) — preserving exact `1.0x` logit temperature and `2:1` width-clone function identity while keeping $< 1/7$ asymptotic pre-expansion FLOP overhead:

| Tier | Shape `(D, L, M)` | `1D:2D` | `2D` Heads `(H × m_h × d_h)` | Tight `P` | Parameters | `B = 1` State | Fits in RTX 3060 (12 GB) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `T1` | `256 × L4 × M32` | `3:1` | `4 × 8 × 64` | `624` | `1,078,272` | `11 KiB` | Yes |
| `T2` | `512 × L8 × M64` | `6:2` | `4 × 16 × 128` | `1,232` | `8,212,480` | `76 KiB` | Yes |
| `T3` | `1024 × L16 × M128` | `12:4` | `4 × 32 × 256` | `2,448` | `64,831,488` | `560 KiB` | Yes |
| `T4` | `2048 × L32 × M256` | `24:8` | `4 × 64 × 512` | `4,880` | `516,751,360` | `4.19 MiB` | Inference / small `B` (`B=16 C=128 K=2` trains in `13.4 GiB` arena / `14.9 GiB` total on 5090) |

## Verification & Throughput

All `4` self-contained correctness & capability smoke gates run in ~`3.2 s` on a single RTX 5090 (`./zig-out/bin/qhn verify`) — these verify mathematical consistency and core mechanisms rather than general-corpus language modeling (large-scale multi-domain pretraining lives in [`qhn-train`](https://github.com/arailiousss/qhn-train)):

- **Gate 1 (WY & `W_u`-RTRL Gradient Parity):** `T1`/`T2` Compact WY full-parameter gradient cosine `0.99995` / `0.99994` vs analytical FP32 CPU BPTT; single-pass `BF16` `1D` Quaternion / `2D` Real `W_u`-RTRL two-chunk cross-tile gradient cosine `0.999998` / `0.999987` (`norm_ratio ≈ 1.000`).
- **Gate 2 (Synthetic Non-Abelian $S_5$ Composition):** `T1` (`1.08M`) on 2-generator $S_5$ (`48` ID / `32` OOD episodes) achieves `100.0%` ID and `~57%` at `3×` OOD sequence length across `C = 32` RTRL tiles (chance `0.83%`; Abelian baseline `31.1%` / `11.2%`).
- **Gate 3 (Synthetic Cross-Tile MQAR & `64 KiB` Boundedness):** `~85–96%` cross-tile recall (`89.5%` canonical seed, threshold `>= 65%`) at lag `44–58 B > C = 32` (chance `10.0%`); `64 KiB` zero-reset streaming stays finite and bounded (`11 KiB` sequence-length-independent state, zero clamps).
- **Gate 4 (Convergence Smoke Test & `4:1` Expansion):** `300`-step self-contained streaming smoke test on embedded Zig source (`kernels.zig` + `gpu.zig`, 85/15 split; raw-byte `val_BPB` `7.93 → ~2.66`, `W_out` stable rank `~0.25 D`), plus residual/logit-aligned `4:1` `T1 → T2` expansion check.

Measured full training step latency (forward + backward + dual-stream exact `1D+2D` `RTRL` + `Resolvent Muon`, RTX 5090, `ReleaseFast`, total `nvidia-smi` VRAM):

| Tier | Parameters | Batch (`B × C × K`) | Step Time | Throughput | Peak VRAM |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `T2` | `8.21M` | `16 × 128 × 1` (`2,048` B/step) | `3.71 ms` | `552.0 kB/s` | `1.45 GiB` |
| `T3` | `64.8M` | `16 × 128 × 1` (`2,048` B/step) | `17.02 ms` | `120.3 kB/s` | `3.29 GiB` |
| `T4` | `516.8M` | `16 × 128 × 1` (`2,048` B/step) | `131.14 ms` | `15.6 kB/s` | `14.91 GiB` |
| `T4` | `516.8M` | `16 × 128 × 2` (`4,096` B/step) | `188.76 ms` | `21.7 kB/s` | `14.91 GiB` |
| `T4` | `516.8M` | `32 × 128 × 1` (`4,096` B/step) | `185.43 ms` | `22.1 kB/s` | `22.07 GiB` |

## Build & Verify

`build.zig` auto-detects `ptxas` and `libcublas` via `CUDA_HOME` / `CUDA_PATH`, standard system paths, or local `vendor/cuda` (override with `-Dcuda-dir=...`, `-Dptxas=...`, `-Dcublas-dir=...`, `-Dcublas-so=...`).

```bash
# Blackwell (RTX 5090, sm_120a — default)
zig build && zig build test --summary all && ./zig-out/bin/qhn verify

# Ampere (RTX 3060 12 GB, sm_86)
zig build -Dgpu-arch=sm_86 && zig build test -Dgpu-arch=sm_86 --summary all && ./zig-out/bin/qhn verify

# Pure CPU (zero libc, zero CUDA)
zig build -Dcuda=false && zig build test -Dcuda=false --summary all
```

## Quickstart

```bash
./zig-out/bin/qhn init model.safetensors --tier 1 --seed 2026
./zig-out/bin/qhn train model.safetensors README.md --steps 200 --batch 16 --tile 128 --accum 1
./zig-out/bin/qhn gen model.safetensors --prompt "# Quaternion" --bytes 128 --temp 0.7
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

- `src/quat.zig` — Quaternion algebra (`mul`, `mulBwd`), Cayley gate + unit-DC-gain bilinear Tustin drive (`cayley`), real `2D` rational Householder gate (`realBeta`), per-slot Cauchy contraction (`globalDecay`), bounded contractive right-hand readout gate (`readoutGateFwd`, `readoutGateBwd`), `step1d`/`step2d`, `rmsNorm`, `rmsNormBwdAdd`, `l2Normalize`.
- `src/ckpt.zig` — Zero-dependency pure-Zig `.safetensors` reader & writer, `Layout` (`3:1` `1D–1D–1D–2D`, `H = 4` split-slot `2D`), `tierDims`.
- `src/cpu.zig` — Pure-Zig `CpuModel` (`initRandom`, zero-alloc `stepByte`, `evalBytesBpb`, `rollout`, analytical FP32 `backwardBatch`).
- `src/cuda.zig` — Bare-metal CUDA Driver + `cuBLAS` bindings (`launch`, `VramArena`, L2 persistence, dual-stream events, `gemmRowMajor`, `FP16`/`BF16` strided batched GEMMs).
- `src/kernels.zig` — `37` pure-Zig `nvptx64-cuda` kernels (`9` common, `6` `1D` Cayley, `7` `2D` real Compact WY / fused slot-decay backward / coalesced quaternion readout, `5` single-pass `BF16` Tensor-Core Exact `RTRL`, `10` `FP16-FP16` symmetric `SYRK` `Muon NS-5` / `Resolvent Adam`).
- `src/gpu.zig` — `GpuEngine`, `GpuModel` (direct multi-chunk `C_CHUNK = 32` real Compact WY + dual-stream `BF16` Exact `1D+2D` `RTRL`).
- `src/optim.zig` — `computeDepthLrDecay`, `stableRank`, `meanWOutStableRankRatio`, CUDA-graph-captured `MuonOptimizer` (`stepBatch`, `stepBatchTiles`).
- `src/expand.zig` — Residual- and logit-aligned `4:1` block-diagonal dyadic expansion (`expandBlockDiag2x`, `expandBlockDiagVH`).
- `src/bench.zig` — Self-contained 4-gate GPU validity suite (`qhn verify`).
- `src/main.zig` — Minimal `qhn` CLI entrypoint.
- `src/root.zig` — Public library root (`@import("qhn")`) and `15` unit/integration tests.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
