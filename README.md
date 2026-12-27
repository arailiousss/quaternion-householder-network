# Quaternion Householder Network (`qhn`)

[![CI](https://github.com/arailiousss/quaternion-householder-network/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/quaternion-householder-network/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Minimal standalone pure-Zig (`0.17.1`) implementation of the canonical **Quaternion Householder Network (`qhn`)** — `0` Python, `0` clamps, `0` transcendental activations or Softmax (`0` `exp()`/`sigmoid`/`SiLU`; only `{+, -, *, /, sqrt}` across all forward activations, Born-Cayley probability weights, and backward gradients, with `log2` used solely for scalar BPB loss telemetry), `0` Attention, `0` dead ablations, and `O(1)`-in-sequence-length inference state.

## Master Equation

For unconstrained gate inputs $`(g, \mathbf{w}) \in \mathbb{R} \times \mathbb{R}^3`$ (`1D`), scalar write gate $`g \in \mathbb{R}`$ and per-slot contraction $`\mathbf{d} \in \mathbb{R}^{m_h}`$ (`2D`), let $`r = g^2`$ and $`z = r + \mathbf{w} \in \mathbb{H}`$:

```math
\text{Causal } k=4 \text{ Quaternion FIR (every layer, } c_{\ell,0,k}=1,\; c_{\ell,1..3,k}=0\text{ at init):}\quad \tilde{x}_{t,k} = \sum_{\tau=0}^{3} c_{\ell,\tau,k} \cdot_{\mathbb{H}} x_{n,t-\tau,k}
```

```math
\text{1D } (\ell \bmod 4 \neq 3):\quad \mu(g, \mathbf{w}) = (1 - z)(1 + z)^{-1}, \qquad \gamma = r(1 + \mu) = 2r(1 + z)^{-1}, \qquad |\mu|^2 = 1 - \frac{4r}{(1 + r)^2 + \|\mathbf{w}\|_2^2} \le 1
```

```math
h_t = \mu_t \cdot_{\mathbb{H}} h_{t-1} + \gamma_t \cdot_{\mathbb{H}} u_t \in \mathbb{H}^{D/4}
```

```math
\text{2D } (\ell \bmod 4 = 3,\; h \in \{0,\dots,H-1\}):\quad \beta_t^{(h)} = \frac{2(g_t^{(h)})^2}{1 + (g_t^{(h)})^2} \in [0, 2), \qquad \alpha_{t,m}^{(h)} = \frac{1}{1 + (d_{t,m}^{(h)})^2} \in (0, 1]
```

```math
H_t^{(h)} = \big(I_{m_h} - \beta_t^{(h)} a_t^{(h)} a_t^{(h)\top}\big)\mathrm{Diag}\!\big(\boldsymbol{\alpha}_t^{(h)}\big) H_{t-1}^{(h)} + \beta_t^{(h)} a_t^{(h)} u_t^{(h)\top}, \qquad y_t^{(h)} = q_t^{(h)\top} H_t^{(h)}
```

```math
\hat{z}_{t,k} = \frac{1 + (W_z \tilde{x}_t)_k}{\sqrt{1 + |1 + (W_z \tilde{x}_t)_k|^2}} \in \mathbb{H} \; (|\hat{z}_{t,k}| < 1), \qquad y_{t,k}^{\text{out}} = y_{t,k} \cdot_{\mathbb{H}} \hat{z}_{t,k}, \qquad k \in \{0, \dots, D/4 - 1\}
```

```math
\text{0D Q-GLU (every layer, } D_{\text{ff}} = D\text{):}\quad \tilde{z}_k = \frac{z_k}{\sqrt{1 + |z_k|^2}}, \qquad h_k = \frac{1 + \tilde{z}_{k,r}}{4}\,\bigl(u_k \cdot_{\mathbb{H}} z_k\bigr), \qquad (z, u) = W_{gu}\,x_{n,\text{mid}}
```

```math
\text{Static Quaternionic Engram } (\ell \bmod 4 = 2,\; d_s = D/8):\quad (k_t, v_t) = \tfrac{1}{2}\sum_{N \in \{2,3,4,6\}} M_s\big[\mathrm{hash}_N(b_{t-N+1:t})\big], \quad p_{\text{ffn}} = W_{\text{down}} h + W_{so}^\top\,\mathrm{QGLU}\!\big(\overline{W_{sq} x_{n,\text{mid}}} \cdot_{\mathbb{H}} k_t,\; v_t\big)
```

```math
\text{Reversible FP32 } \mathrm{SO}(4) \text{ mHC (4 streams, } p_k, q_k \in S^3\text{):}\quad X_{k+1} = p_k \cdot_{\mathbb{H}} X_k \cdot_{\mathbb{H}} q_k + \mathbf{h}_{\text{post},k}\,f_k^\top, \qquad X_k = \bar{p}_k \cdot_{\mathbb{H}} \big(X_{k+1} - \mathbf{h}_{\text{post},k}\,f_k^\top\big) \cdot_{\mathbb{H}} \bar{q}_k
```

```math
\text{Untied Born-Cayley } k=4 \text{ Head (zero } \exp\text{):}\quad s_{t,h} = W_{\text{head}}(e_h \cdot_{\mathbb{H}} x_{n,L}) + b_{\text{out}}, \quad \psi_4(s) = \left(\frac{s}{4} + \sqrt{1 + \left(\frac{s}{4}\right)^2}\right)^4, \quad p(v) = \frac{\psi_4(s_v)}{\sum_j \psi_4(s_j)}, \quad \frac{\partial (-\ln p(y))}{\partial s_v} = \frac{p(v) - \delta_{vy}}{\sqrt{1 + (s_v/4)^2}}
```

- **Causal `k = 4` Quaternion Depthwise FIR (`H92v3`):** Identity-initialized 4-tap left-quaternion shift-register (`4·D` params/layer, `O(1)` `3·D` persistent carry in `h_state`, `pos`-tiled parallel CUDA kernels) directly ahead of every `1D`/`2D` recurrence, packing 4 consecutive bytes into `{1, i, j, k}` before temporal state updates, trained with strict Depth-$`\mu`$P (`lr_b = lr / sqrt(L)`) and identity-centered weight decay toward `(c_0 = 1, c_{1..3} = 0)`.
- **`2D` layers (`l mod 4 == 3`, $`H = \max(4, D/512)`$, $`m_h = M/H`$, $`d_h = D/H`$):** Parallel contractive real per-slot rational Householder heads locked at the Pareto **`128 × 512` head quantum** across all official tiers `T1..T4` (`M = D/4`, `D/L = 64`, $`\|a_t^{(h)}\|_2 = \|q_t^{(h)}\|_2 = 1`$, per-slot real positive Cauchy contraction $`\mathrm{Diag}(\boldsymbol{\alpha}_t^{(h)}) \in (0, 1]^{m_h \times m_h}`$; non-Abelian $`\mathrm{O}(m_h)`$ slot-space transitions with quaternion bilinear readout $`y \cdot_{\mathbb{H}} \hat{z}`$).
- **`3:1` `1D` layers (`l mod 4 != 3`, $`M = 1, a_t = q_t = 1, \alpha_t = 1`$):** $`D/4`$ quaternion Cayley channels (exact $`\mathrm{SU}(2)`$ at $`g = 0`$; hierarchical non-Abelian feature-fiber state transitions).
- **`0D` Full-Square `Q-GLU` (`D_ff = D`, every layer) + Per-Block Static Quaternionic Engram (`l mod 4 == 2`, `H73`/`H84`/`H85`):** Memoryless Klein-ball half-space Quaternionic GLU paired at every 4-layer block with `O(1)` causal multi-scale byte-suffix (`N ∈ {2,3,4,6}`) static quaternionic conditional engram lookup (`d_s = D/8`, default `s_rows = 16·D`, `M_s_v = 0` zero-startup-noise init, 6-byte persistent rolling window in `h_state`, stationary sparse row-wise Resolvent RMSProp at `1× lr`).
- **Reversible FP32 $`\mathrm{SO}(4)`$ Quaternion Hyper-Connections (`H75d`):** 4-lane exact orthogonal left-right unit-quaternion residual manifold ($`\sigma_{1..4} = 1.000000`$, `+14` static scalars per sublayer, zero Sinkhorn loops, in-place reversal on one FP32 4-stream buffer using cached single-stream sub-layer outputs `f_k` with `0` extra 4-stream buffers and `0` recompute GEMMs).
- **Untied Born-Cayley `k = 4` Readout Head (`H78`/`H95v2`):** Decouples scale-invariant `L0` input preparation `E [256, D]` from the 4-horizon Hamilton-4 (`{1, i, j, k}`) Born-Cayley `k = 4` measurement matrix `W_head [256, D]` (initialized on the tied manifold `W_head := E` at step `0` with independent Factored Resolvent Adam statistics) plus a zero-wd byte prior `b_out [256]`, achieving `0` `exp()` across the entire codebase, heavy-tailed Student-$`t`$ probability tails, and built-in $`1/\sqrt{1 + (s/4)^2}`$ gradient self-damping.
- **Temporal credit assignment & GPU solver:** Exact zero-noise input-projection ($`W_u`$) `1D` Quaternion + `2D` Real `RTRL` ($`Z_t^{(1\text{D})} \in \mathbb{H}^{(D/4)\times D}`$, $`Z_t^{(2\text{D})} \in \mathbb{R}^{(H \cdot m_h)\times D}`$, stored in `BF16`; untruncated $`C = \infty`$ cross-tile credit on memory-write projections paired with exact tile-$`C`$ BPTT on nonlinear gate/address projections, zero PRNG) updated on a concurrent CUDA-Graph stream (`rtrl_stream || compute_stream`) via fused `BF16` Tensor-Core kernels (`rtrl_q1d_fused_update`, `rtrl_q2d_chunk_fused`) with direct multi-chunk `C_CHUNK = 32` real Compact WY collapse (`q2d_build_T_inv_L_and_QA`, `q2d_wy_{fwd,bwd}_fused`, `q2d_bwd_slot_decay`).
- **Optimizer:** `Resolvent Muon` (Nesterov + `PE-3+1`: 3× quintic + 1× cubic `15 D³` FP16-safe Polar Express Remez minimax schedule with `1.02` Frobenius safety pre-scale, pure-Zig PTX `FP16-FP16` symmetric `SYRK` `mma.sync.aligned.m16n8k16.f16` + fused 3-stage `muon_gemm_f16`, orthogonalized per independent geometric operator & `2D` head block, `wd = 0.05`) + Spectral $`\mu`$P + $`\varphi^{-\text{age}_l}`$ depth-geometric LR + independent factored `Resolvent Adam` on `E` and `W_head`, plus `Resolvent Adam` on `b_g`, `b_hc`, `W_fir` (identity-centered `wd`), and `b_out` (`wd = 0`) + stationary sparse row-wise Resolvent RMSProp on `M_s` ($`v_{\text{new}} = \beta_2 v_{\text{old}} + (1 - \beta_2)\bar{g}^2`$, $`\Delta M_{\text{row}} = -\eta\, g_{\text{row}} / \sqrt{\bar{g}^2 + v_{\text{new}} + \sigma_0^2}`$; `0` warmup, `0` grad clip, `0` clamps), captured in 1 CUDA Graph across `--accum K` streaming tiles.
- **Dyadic expansion (`4:1`):** `expandBlockDiagVH` embeds four tier-$`k`$ checkpoints into one tier-$`(k+1)`$ checkpoint via exact dyadic scaling (`E *= 0.5`, `W_head *= 0.5`, averaged `b_out`, width-concatenated `W_fir`, lower `W_out/W_down/W_so *= 0.5`, upper `*= 0.25`, `W_gate/W_up/W_sq` block-diagonal `1.0x`, modulo-doubled + width-concatenated Engram tables `M_s`, averaged lower / identity upper `SO(4)` `b_hc`) — preserving exact `1.0x` logit temperature, **function-preserving `2:1` clone invariance** (`< 1e-3` BPB / `< 2e-3` logit drift, exact as $`\varepsilon \to 0`$), and **exact head-disjoint `2D` expansion** (`4 → 8 → 16 → 32` unmodified `128 × 512` heads across `T1 → T4`):

| Tier | Shape `(D, L, M, D_ff)` | `1D:2D` | `2D` Heads `(H × m_h × d_h)` | Dense Params | Default Engram (`s_rows × 2d_s`) | Total Parameters | `B = 1` State |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **`T1`** | `2048 × L32 × M512 × FF2048` | `24:8` | `4 × 128 × 512` | `941,163,776` | `134,217,728` (`8 × 32K × 512`) | **`1,075,381,504`** | `8.94 MiB` |
| **`T2`** | `4096 × L64 × M1024 × FF4096` | `48:16` | `8 × 128 × 512` | `7,520,651,520` | `1,073,741,824` (`16 × 64K × 1024`) | **`8,594,393,344`** | `35.75 MiB` |
| **`T3`** | `8192 × L128 × M2048 × FF8192` | `96:32` | `16 × 128 × 512` | `60,143,177,984` | `8,589,934,592` (`32 × 128K × 2048`) | **`68,733,112,576`** | `143.00 MiB` |
| **`T4`** | `16384 × L256 × M4096 × FF16384` | `192:64` | `32 × 128 × 512` | `481,099,260,160` | `68,719,476,736` (`64 × 256K × 4096`) | **`549,818,736,896`** | `572.00 MiB` |

*(Smaller explicit diagnostic/seed dimensions — e.g. `256×L4×M64` (`2.24M`), `512×L8×M128` (`17.08M`), `1024×L8×M256` (`67.71M`) — are supported directly via `qhn init --d D --l L --m M` and power the self-contained `qhn verify` suite.)*

## Verification (`qhn verify`)

All `4` self-contained correctness & capability gates run in ~`15.3 s` on a single RTX 5090 (`./zig-out/bin/qhn verify`) using explicit diagnostic cells (`256×L4×M64` / `512×L8×M128`) — large-scale multi-domain pretraining lives in [`qhn-train`](https://github.com/arailiousss/qhn-train):

- **Gate 1 (WY & `W_u`-RTRL Gradient Parity):** `256×L4×M64` / `512×L8×M128` Compact WY full-parameter gradient cosine `0.999836` / `0.999834` vs analytical FP32 CPU BPTT; single-pass `BF16` `1D` Quaternion / `2D` Real `W_u`-RTRL two-chunk cross-tile gradient cosine `0.999997` / `0.999986` (`norm_ratio ≈ 1.000`).
- **Gate 2 (Synthetic Non-Abelian $`S_5`$ Composition):** `256×L4×M64` on 2-generator $`S_5`$ (`48` ID / `32` OOD episodes) achieves `100.0%` ID and `~45.6–49.4%` at `3×` OOD sequence length across `C = 32` RTRL tiles (chance `0.83%`; Abelian baseline `31.1%` / `11.2%`).
- **Gate 3 (Synthetic Cross-Tile MQAR & `64 KiB` Boundedness):** `99.6–100.0%` cross-tile recall (threshold `>= 65%`) at lag `44–58 B > C = 32` (chance `10.0%`); `64 KiB` zero-reset streaming stays finite and bounded (`31,768 B` O(1) state incl. `k = 4` FIR carry, `||H||_rms ≈ 0.73–0.80`, `max_loss ≈ 14.0–15.4`, zero clamps).
- **Gate 4 (Convergence Smoke Test & `4:1` Expansion):** `300`-step self-contained streaming smoke test on embedded Zig source (`kernels.zig` + `gpu.zig`, 85/15 split, `W_out stable_rank/D ≈ 0.25`), plus lossless `4:1` `256×L4×M64 → 512×L8×M128` (`17.08M` params) expansion check (`Step-0 BPB ≈ 2.12–2.15`).

## Mechanistic Measurements (Ongoing `T1` Run)

Read-only CPU algebraic probe of an ongoing continual-pretraining `T1` (`932M`, `v0.2.0` checkpoint at `opt_step = 68,905`, `2.26 GB` raw bytes seen, `val = 1.1267 BPB` across `code`, `science`, `prose`, `qa_long`) compared against its step-`0` initialization (`100%` Real $`\mathbb{R}`$, $`W_z = 0`$):

![QHN T1 932M Mechanistic Algebraic Anatomy](assets/t1_algebraic_anatomy.svg)

- **Emergent algebraic depth ladder (Panel A):** Starting from `100%` Real at step `0`, the `12,288` `1D` Cayley channels self-organize into Real byte integrators at `L00–L02` (`89–99%` $`\mathbb{R}`$) and isotropic 3D non-Abelian $`\mathrm{SU}(2)`$ at `L16–L30` (`89–98%` Full-3D $`\mathbb{H}`$, `w-PR = 2.82 / 3.00`), leaving only `1.0%` Complex ($`\mathbb{C}`$) overall.
- **Cross-layer geometric coupling (Panel B):** Readout gate imaginary energy $`\operatorname{Im}(\hat{z})^2`$ surges specifically on `2D` Householder layers (peaking at `35.65%` at `L31` vs `9.97%` at `L30`) to rotate real $`\mathrm{O}(m_h)`$ slot readouts back into $`\mathbb{H}`$, while `2D` memory forms a U-shaped timescale (`49 B → 14.5 B → 45 B` half-life).
- **4-domain causal knockouts (Panel C):** Every zero-retraining algebraic knockout degrades all 4 domains (`28/28` strictly positive $`\Delta\text{BPB}`$): killing only the irreducibly quaternionic `0D Q-GLU` cross-product $`\mathbf{u} \times \mathbf{z}`$ (`+1.052 BPB`), norm-matched `1D` $`\mathbb{H} \to \mathbb{R}`$ (`+0.582 BPB`), readout $`\operatorname{Im}(\hat{z}) = 0`$ (`+0.075 BPB`), norm-matched `1D` $`\mathbb{H} \to \mathbb{C}`$ (`+0.059–0.069 BPB`, highest on `qa_long`), and clamping `2D` $`\beta \le 1.0`$ (`+0.027 BPB`).
- **Emergent commutator chunking (Panel D):** Mean `1D` Lie commutator $`\|[\mu_t, \mu_{t+1}]\|`$ stays low inside words (`0.14–0.16`) and spikes (`0.20–0.26`) directly on punctuation, newlines, parentheses, and new clauses with zero tokenizer supervision.
- **Deep evolution (`opt_step = 68,905 → 142,852 → 152,852`, `2.26 → 5.01 GB`, `1.1267 → 1.0352 BPB`):** By `4.84–5.01 GB`, `1D` non-Abelian $`\mathrm{SU}(2)`$ overtakes `0D Q-GLU` as the #1 causal mechanism (`+0.582 → +1.055 BPB` vs `+1.052 → +0.661 BPB` across 4-domain mid-file knockouts), readout $`\operatorname{Im}(\hat{z}) = 0`$ surges `2.2–3.1×` (`+0.075 → +0.167 BPB` mid-file / `+0.078 → +0.239 BPB` start-of-file), a `4.2×` Abelian Complex ($`\mathbb{C}`$) band crystallizes in `L04–L10` (`1.0% → 4.2%`, peaking at `13.3%` in `L08`), live `1D` commutators jump `+32–35%` (`0.3464` peak in `L30`), `2D` write/query subspaces sharpen `30–40%` (`CaCq_cos = 0.012–0.050`), and `24/24` `1D` layers monotonically increase $`\|W_w\| / \|W_g\|`$ at locked `W_out` stable rank (`±0.002`) under zero-annealing `Resolvent Muon`. Full mechanistic tables: [`docs/t1_mechanistic_evolution.md`](docs/t1_mechanistic_evolution.md).
- **Long-context, NIAH, depth-ablation & cognitive benchmarks (`opt_step = 147,852–152,852`, `5.01 GB`):** Trained on `C = 512` B BPTT tiles (`C_CHUNK = 32` B Compact WY chunks + Exact `RTRL`, `B = 8`, `K = 8`, `mxfp8`), zero-reset continuous streaming drops monotonically from `2.4782 BPB` (`0..32 B`) to **`0.8363 BPB`** (`2048..4096 B`, **`8×` the `512 B` training tile**) with flat bounded $O(1)$ state norms (`1D ||h||_rms ≈ 0.23`, `2D ||H||_rms = 0.22`, `0` clamps/NaNs) and `12/12` strictly positive matched cold-start causal context gains (`+0.107 / +0.166 / +0.233 BPB` at `1 / 2 / 3 KB` prior context, persisting `+0.029 BPB` even `512–1024 B` past reset). Zero-KV-cache NIAH hits **`24/24 (100%)`** forced-choice and verbatim greedy `"Kyoto"` / `"sapphire"` out to **`1,023 B`** (`2×` tile) and retains **`+8.54 bits`** lift on `"7492"` at **`2,160 B`** (`4×` tile); per-block vs. matched-global `T = 512 B` ablations show `8/8` individually non-redundant `2D` layers (`L19 = +0.0855`, `L23 = +0.0704`, global `+0.8803 BPB`, `2.59×`) alongside `7.3×` (`7.56×` alg) super-additive distributed `1D` $`\mathrm{SU}(2)`$ (`7/8` blocks positive, global `+0.9085 BPB`) and `5.4×` `0D Q-GLU` (`+0.5931 BPB`); complete `2^4 = 16`-condition cross-mechanism factorials (`opt_step = 157,852`, `5.17 GB`, `1.0323 BPB`) under both `1D (H → R)` and `1D (H → C PCA)` reveal a mutually cushioning quaternion-mixing triad `{1D, 0D, z_hat}` (`1D × 0D = +1.5441`, `0D × z_hat = +1.0610`, `1D × z_hat = +0.2605`, 3-way `-1.7603 BPB`), show that **`~92.8%` of `1D`'s `1.171 BPB` Shapley attribution is ordinary Abelian $`\mathbb{C}`$ phase while `1D`'s 3D non-commutativity (`H → C`) unmasks `6–7×` when `0D` (`+0.221 BPB`) or `z_hat` (`+0.191 BPB`, `61%` of `1D × z_hat` synergy) is ablated**, and show `2D` sits serially coupled (`2D × z_hat = -0.2475`, `1D(H→R) × 2D = -0.6706` vs `1D(H→C) × 2D = +0.0287`); and a `40`-item battery jumps `init 13/40 (32.5%) → 31/40 (77.5%)` at `152,852` (`5/5` Code, `5/5` Nesting, `27/30 = 90.0%` non-trivia). Repeating the entire suite `+5,000` steps later on `opt_step = 162,852` (`5.34 GB`, new lows `prose = 1.2373`, `code = 0.7101`) reproduces all `11/11` Möbius signs while pushing `4 KB` streaming down to **`0.8202 BPB`**, `3 KB` causal gain up to **`+0.2562 BPB`** (`4/4` domains positive past `1 KB`), `L19/L23/L31` `2D` half-lives to **`396 / 391 / 842 B`**, `PASSCODE` exact greedy recall out to **`512 B`**, `K = 8` multi-needle discrimination to `4/4` vs. distractors (`3/4` vs. siblings), isolated `1D (H → C PCA)` up `+69.5%` (`+0.0315 → +0.0534 BPB`, `4/4` domains positive), and `4-Science` from `1/5 → 3/5`. Full benchmark report & verbatim raw archive: [`docs/t1_benchmarks.md`](docs/t1_benchmarks.md) & [`docs/raw/`](docs/raw/).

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
./zig-out/bin/qhn init model.safetensors --d 256 --l 4 --m 64 --seed 2026
./zig-out/bin/qhn train model.safetensors README.md --steps 200 --batch 16 --tile 128 --accum 1
./zig-out/bin/qhn gen model.safetensors --prompt "# Quaternion" --bytes 128 --temp 0.7
```

## CLI (`zig-out/bin/qhn`)

```bash
qhn info   <ckpt.safetensors>
qhn init   <out.safetensors> [--tier <1..4> | --d <D> --l <L> --m <M>] [--seed <u64>]
qhn expand <lo_a> <lo_b> <hi_a> <hi_b> <out.safetensors>
qhn eval   <ckpt.safetensors> <data_file> [--cpu]
qhn gen    <ckpt.safetensors> [--prompt <str>] [--bytes <n>] [--temp <f32>] [--seed <u64>]
qhn train  <ckpt.safetensors> <corpus_file> [--out <out.safetensors>] [--steps <n>] [--batch <B>] [--tile <C>] [--accum <K>] [--lr <f32>] [--wd <f32>]
qhn verify
```

## Zig Module Map

- `src/quat.zig` — Quaternion algebra (`mul`, `mulBwd`), Cayley gate + bilinear Tustin drive (`cayley`), real `2D` Householder gate (`realBeta`), Cauchy contraction (`globalDecay`), contractive readout gate (`readoutGateFwd/Bwd`), `0D` Klein-ball `Q-GLU` (`qgluFwd/Bwd`), `SO(4)` quaternion hyper-connection primitives (`sigAlg`, `unitQuat1`, `so4Fwd/Inv`, `so4WedgeAcc/Grad`), Born-Cayley `k = 4` (`bornCayley4`), Static Engram hash & gate (`hashByteSuffix`, `sparse2dGateFwd/Bwd`), `step1d`/`step2d`, `rmsNorm`, `l2Normalize`.
- `src/ckpt.zig` — Zero-dependency pure-Zig `.safetensors` reader & writer, `Layout` (`k = 4` Quaternion FIR `W_fir`, `3:1` `1D–1D–1D–2D`, `128 × 512` head-quantum, `D_ff = D`, `SO(4)` `b_hc`, Static Engram `W_sq/W_so/M_s`, untied Born-Cayley `W_head`/`b_out`), `tierDims` (`T1 = 1.08B .. T4 = 549.82B`).
- `src/cpu.zig` — Pure-Zig `CpuModel` (`initRandom`, zero-alloc `stepByte`, `evalBytesBpb`, `rollout`, analytical FP32 `backwardBatch` matching `k = 4` FIR, `SO(4)` mHC, Static Engram, and untied Born-Cayley `k = 4`).
- `src/cuda.zig` — Bare-metal CUDA Driver + `cuBLAS` bindings (`launch`, `VramArena`, L2 persistence, dual-stream events, `gemmRowMajor`, `FP16`/`BF16` strided batched GEMMs).
- `src/kernels.zig` — `40` pure-Zig `nvptx64-cuda` kernels (`18` common incl. reversible `SO(4)` `mhc_*`, `born_cayley_ce_fwd_bwd`, `qglu_{fwd,bwd}_bf16`, `sparse_2d_*`, `qfir_{fwd,bwd}_*`; `2` CTA-fused `1D` Cayley; `8` `2D` real Compact WY / slot-decay / readout; `2` fused `BF16` Tensor-Core Exact `RTRL`; `10` `FP16-FP16` `PE-3+1` `Resolvent Muon` / `Resolvent Adam` / sparse row-wise Resolvent RMSProp).
- `src/gpu.zig` — `GpuEngine`, `GpuModel` (direct multi-chunk `C_CHUNK = 32` real Compact WY + dual-stream `BF16` Exact `1D+2D` `RTRL` + `k = 4` Quaternion FIR + reversible FP32 `SO(4)` mHC + Static Quaternionic Engram + untied Born-Cayley `k = 4`).
- `src/optim.zig` — `computeDepthLrDecay`, `stableRank`, `meanWOutStableRankRatio`, CUDA-graph-captured `MuonOptimizer` (`PE-3+1`, independent factored `Resolvent Adam` on `E`/`W_head`, `Resolvent Adam` on `b_g`/`b_hc`/`W_fir`/`b_out`, sparse Resolvent RMSProp on `M_s`).
- `src/expand.zig` — Lossless `4:1` block-diagonal dyadic expansion (`expandBlockDiag2x`, `expandBlockDiagVH`) across dense layers, `W_fir`, untied `W_head`/`b_out`, modulo-doubled Engram tables `M_s`, and `SO(4)` `b_hc`.
- `src/bench.zig` — Self-contained 4-gate GPU validity suite (`qhn verify`).
- `src/main.zig` — Minimal `qhn` CLI entrypoint.
- `src/root.zig` — Public library root (`@import("qhn")`) and `15` unit/integration tests.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
