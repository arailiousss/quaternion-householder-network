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

- **Causal `k = 4` Quaternion Depthwise FIR (`H92v3`):** Identity-initialized 4-tap left-quaternion shift-register (`4·D` params/layer, `O(1)` `3·D` persistent carry in `h_state`, `pos`-tiled parallel CUDA kernels) directly ahead of every `1D`/`2D` recurrence, mixing 4 consecutive normalized quaternion states via left-quaternion multiplication before temporal state updates, trained with strict Depth-$`\mu`$P (`lr_b = lr / sqrt(L)`) and identity-centered weight decay toward `(c_0 = 1, c_{1..3} = 0)`.
- **`2D` layers (`l mod 4 == 3`, $`H = \max(4, D/512)`$, $`m_h = M/H`$, $`d_h = D/H`$):** Parallel contractive real per-slot rational Householder heads locked at the Pareto **`128 × 512` head quantum** across all official tiers `T1..T4` (`M = D/4`, `D/L = 64`, $`\|a_t^{(h)}\|_2 = \|q_t^{(h)}\|_2 = 1`$, per-slot real positive Cauchy contraction $`\mathrm{Diag}(\boldsymbol{\alpha}_t^{(h)}) \in (0, 1]^{m_h \times m_h}`$; contractive generalized Householder transitions $`I - \beta a a^\top`$ in the convex hull of $`\mathrm{O}(m_h)`$ with quaternion bilinear readout $`y \cdot_{\mathbb{H}} \hat{z}`$).
- **`3:1` `1D` layers (`l mod 4 != 3`, $`M = 1, a_t = q_t = 1, \alpha_t = 1`$):** $`D/4`$ quaternion Cayley channels (exact $`\mathrm{SU}(2)`$ at $`g = 0`$; hierarchical non-Abelian feature-fiber state transitions).
- **`0D` Full-Square `Q-GLU` (`D_ff = D`, every layer) + Per-Block Static Quaternionic Engram (`l mod 4 == 2`, `H73`/`H84`/`H85`):** Memoryless Klein-ball half-space Quaternionic GLU paired at every 4-layer block with `O(1)` causal multi-scale byte-suffix (`N ∈ {2,3,4,6}`) static quaternionic conditional engram lookup (`d_s = D/8`, `s_rows = 16·D`, `M_s_v = 0` zero-startup-noise init, 6-byte persistent rolling window in `h_state`, stationary sparse row-wise Resolvent RMSProp at `1× lr`).
- **Reversible FP32 $`\mathrm{SO}(4)`$ Quaternion Hyper-Connections (`H75d`):** 4-lane exact orthogonal left-right unit-quaternion residual manifold ($`\sigma_{1..4} = 1.000000`$, `+14` static scalars per sublayer, zero Sinkhorn loops, in-place reversal on one FP32 4-stream buffer using cached single-stream sub-layer outputs `f_k` with `0` extra 4-stream buffers and `0` recompute GEMMs).
- **Untied Born-Cayley `k = 4` Readout Head (`H78`/`H95v2`):** Decouples scale-invariant `L0` input preparation `E [256, D]` from the 4-horizon Hamilton-4 (`{1, i, j, k}`) Born-Cayley `k = 4` measurement matrix `W_head [256, D]` (initialized on the tied manifold `W_head := E` at step `0` with independent Factored Resolvent Adam statistics; training weights multi-token horizons $`h \in \{0..3\}`$ by $`\varphi^{-3h}`$ while `eval`/`gen` read $`h = 0`$) plus a zero-wd byte prior `b_out [256]`, achieving `0` `exp()` across the entire codebase, heavy-tailed Student-$`t`$-like power-law ($`|s|^{-4}`$) probability tails, and built-in $`1/\sqrt{1 + (s/4)^2}`$ gradient self-damping.
- **Temporal credit assignment & GPU solver:** Exact layer-local, zero-noise input-projection ($`W_u`$) `1D` Quaternion + `2D` Real `RTRL` ($`Z_t^{(1\text{D})} \in \mathbb{H}^{(D/4)\times D}`$, $`Z_t^{(2\text{D})} \in \mathbb{R}^{(H \cdot m_h)\times D}`$, stored in `BF16`; untruncated $`C = \infty`$ cross-tile credit on memory-write projections paired with exact tile-$`C`$ BPTT on nonlinear gate/address projections, zero PRNG) updated on a concurrent CUDA-Graph stream (`rtrl_stream || stream`) via fused `BF16` Tensor-Core kernels (`rtrl_q1d_fused_update`, `rtrl_q2d_chunk_fused`) with direct multi-chunk `C_CHUNK = 32` real Compact WY collapse (`q2d_build_T_inv_L_and_QA`, `q2d_wy_{fwd,bwd}_fused`, `q2d_bwd_slot_decay`).
- **Optimizer:** `Resolvent Muon` (matrix branch: Nesterov + `PE-3+1` 3× quintic + 1× cubic `15 D³` FP16-safe Polar Express Remez minimax schedule with `1.02` Frobenius safety pre-scale, pure-Zig PTX `FP16-FP16` symmetric `SYRK` `mma.sync.aligned.m16n8k16.f16` + fused 3-stage `muon_gemm_f16`, orthogonalized per independent geometric operator & `2D` head block, `wd = 0.05`) + Spectral $`\mu`$P + $`\varphi^{-\text{age}_l}`$ depth-geometric LR + independent factored `Resolvent Adam` on `E` and `W_head`, plus `Resolvent Adam` on `b_g`, `b_hc`, `W_fir` (identity-centered `wd`), and `b_out` (`wd = 0`) + stationary sparse row-wise Resolvent RMSProp on `M_s` ($`v_{\text{new}} = \beta_2 v_{\text{old}} + (1 - \beta_2)\bar{g}^2`$, $`\Delta M_{\text{row}} = -\eta\, g_{\text{row}} / \sqrt{\bar{g}^2 + v_{\text{new}} + \sigma_0^2}`$; `0` warmup, `0` grad clip, `0` clamps), captured in 1 CUDA Graph across `--accum K` streaming tiles.
- **Dyadic expansion (`4:1`):** `expandBlockDiagVH` embeds four tier-$`k`$ checkpoints into one tier-$`(k+1)`$ checkpoint via exact dyadic scaling (`E *= 0.5`, `W_head *= 0.5`, averaged `b_out`, width-concatenated `W_fir`, lower `W_out/W_down/W_so *= 0.5`, upper `*= 0.25`, `W_gate/W_up/W_sq` block-diagonal `1.0x`, modulo-doubled + width-concatenated Engram tables `M_s`, averaged lower / identity upper `SO(4)` `b_hc`) — preserving exact `1.0x` logit temperature, **function-preserving `2:1` clone invariance** (`< 1e-3` BPB / `< 2e-3` logit drift, exact as $`\varepsilon \to 0`$), residual- and logit-aligned `4:1` embedding, and **exact head-disjoint `2D` expansion** (`4 → 8 → 16 → 32` unmodified `128 × 512` heads across `T1 → T4`):

| Tier | Shape `(D, L, M, D_ff)` | `1D:2D` | `2D` Heads `(H × m_h × d_h)` | Dense Params | Default Engram (`s_rows × 2d_s`) | Total Parameters | `B = 1` State |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **`T1`** | `2048 × L32 × M512 × FF2048` | `24:8` | `4 × 128 × 512` | `941,163,776` | `134,217,728` (`8 × 32K × 512`) | **`1,075,381,504`** | `8.94 MiB` |
| **`T2`** | `4096 × L64 × M1024 × FF4096` | `48:16` | `8 × 128 × 512` | `7,520,651,520` | `1,073,741,824` (`16 × 64K × 1024`) | **`8,594,393,344`** | `35.75 MiB` |
| **`T3`** | `8192 × L128 × M2048 × FF8192` | `96:32` | `16 × 128 × 512` | `60,143,177,984` | `8,589,934,592` (`32 × 128K × 2048`) | **`68,733,112,576`** | `143.00 MiB` |
| **`T4`** | `16384 × L256 × M4096 × FF16384` | `192:64` | `32 × 128 × 512` | `481,099,260,160` | `68,719,476,736` (`64 × 256K × 4096`) | **`549,818,736,896`** | `572.00 MiB` |

*(Smaller explicit diagnostic/seed dimensions — e.g. `256×L4×M64` (`2.24M`), `512×L8×M128` (`17.08M`), `1024×L8×M256` (`67.71M`) — are supported directly via `qhn init <out.safetensors> --d D --l L --m M` and power the self-contained `qhn verify` suite.)*

## Verification (`qhn verify`)

All `4` self-contained correctness & capability gates run in ~`12.5 s` (default `zig build`) or ~`6.1 s` (`-Doptimize=ReleaseFast`) on a single RTX 5090 (`./zig-out/bin/qhn verify`) using explicit diagnostic cells (`64×L3/L4×M16`, `256×L4×M64`, `512×L8×M128`) — large-scale multi-domain pretraining lives in [`qhn-train`](https://github.com/arailiousss/qhn-train):

- **Gate 1 (WY & `W_u`-RTRL Gradient Parity):** `256×L4×M64` / `512×L8×M128` Compact WY full-parameter gradient cosine `0.999837` / `0.999833` vs analytical FP32 CPU BPTT; top-layer (`64×L3×M16` `L2` / `64×L4×M16` `L3`) single-pass `BF16` `1D` Quaternion / `2D` Real `W_u`-RTRL two-chunk cross-tile gradient cosine `0.999997` / `0.999986` (`norm_ratio ≈ 1.000` vs GPU `C = 64` BPTT, plus top-3 CPU finite-difference `dyn_fd_rel ≈ 0.008–0.012`).
- **Gate 2 (Synthetic Non-Abelian $`S_5`$ Composition):** `256×L4×M64` on 2-generator $`S_5`$ (`48` ID / `32` OOD episodes) achieves `99.8–100.0%` ID (`1..18` ops), `~43.8–50.6%` over `3×(1..54)`, and `~13.4–23.8%` on pure-OOD positions `20..54` (`16–29×` chance `0.83%`, asserted `>= 10%`) across `C = 32` RTRL tiles.
- **Gate 3 (Synthetic Cross-Tile MQAR & `64 KiB` Boundedness):** `84–100%` cross-tile recall (threshold `>= 65%`) at value-to-query lag `44–56 B > C = 32` (chance `10.0%`); `64 KiB` zero-reset streaming stays finite and bounded (`31,768 B` O(1) state incl. `k = 4` FIR carry, full-state `state_rms ≈ 0.75–0.86` `< 10.0`, `max_loss_nats ≈ 13.9–15.7` `< 50.0`, zero clamps).
- **Gate 4 (Convergence Smoke Test & `4:1` Expansion):** `300`-step self-contained streaming smoke test on embedded Zig source (`kernels.zig` + `gpu.zig`, 85/15 split, `Diag val_BPB: 8.15 -> ~2.80`, `W_out stable_rank/D ≈ 0.26`), plus residual- and logit-aligned `4:1` `256×L4×M64 → 512×L8×M128` (`17.08M` params) expansion check (`Step-0 val_BPB ≈ 2.90–2.94` on the exact same `27.33 kB` / `26.69 KiB` validation split).

## Formal Mathematical Proofs, Impossibility Atlas, & RTX 5090 Roofline (`v0.3.0`)

A complete formal treatise analyzing all `10` equations of **`QHN v0.3.0`** against diagonal SSMs, `Gated DeltaNet`, `Gated DeltaProduct` (`arXiv:2502.10297`), and Transformers — including **tight constructive bounds, `11` explicit impossibility theorems (covering competitors AND QHN's own sharp theoretical ceilings), `14/14` machine-checked pure-Zig proof witnesses, `21` trained-from-scratch `8×` OOD (`L_train = 64 → L = 512`) GPU formal-language & cross-tile overwrite benchmarks, and RTX 5090 Roofline + per-kernel microsecond profiles** — lives in [`docs/v030_mathematical_proofs.md`](docs/v030_mathematical_proofs.md):

- **Tight Constructive Expressivity & `14/14` Machine-Checked Witnesses ([`docs/raw/v030_witnesses.txt`](docs/raw/v030_witnesses.txt)):**
  - Exact **`L = 1` (`M = 1`, `1` transition/token)** solution of every finite subgroup of $\mathrm{SO}(3)$ ($|G| \le V-1$, with `BOS`) including $\mathrm{NC}^1$-complete $A_5$ (`100,000/100,000` on live `v0.3.0`, `max||w|| = 1.000000`, `min_margin = +39.088`) via `0D Q-GLU` Klein cancellation; exact **`L = 2` (`M = 1`, zero `2D` layers)** solution of full `120`-element $S_5 = A_5 \rtimes \mathbb{Z}_2$ (`100,000/100,000`, `min_margin = +18.741`) via Layer-0 real readout-gate Klein pairing; exact `1D` unconditional Lyapunov & `2D` energy dissipation identity (proving ungated/zero-decay `2D` suffers exact $\|H_t\|_F = \sqrt{t} \to \infty$ blow-up at $t = 10{,}000$ while uniform Cauchy contraction stays globally bounded); exact `0D Q-GLU` variance $\frac{78 - e^{1/2}E_1(1/2)}{256} = 0.3010824$; exact FP32 $\mathrm{SO}(4)$ half-manifold ($\operatorname{tr} M = 4p_r q_r > 0$) reversal (`1.49e-6` at `L=32`, `1.46e-5` at `L=256`) vs. Sinkhorn-20 collapse (`5.81e-4`); unconstrained logit-space invexity of Born-Cayley `k = 4` (`max_L1 = 4.56e-15`, plus centered-logit `b_out` $\Theta((V/\epsilon)^{1/8})$ margin & 1D linear-risk non-invexity counterexample); universal per-slot `C = 32` Compact WY $\kappa_F < 2{,}016$ & `T1` `W_u`-RTRL collapse (`1D: 2,048×`, `2D: 262,144×` head-local); `PE-3+1` minimax band `[0.7167, 1.2709]`; full `v0.3.0` power-of-2 `2:1` clone invariance (`|dBPB| = 1.87e-5`).
- **Complete Impossibility Atlas (`I1`–`I11`) & Trained-from-Scratch `8×` OOD GPU Verification ([`docs/raw/v030_formal_torture.txt`](docs/raw/v030_formal_torture.txt)):**
  - Confirms both constructive extrapolation (`Mod5(Z5)` `100.0%`, `FlipFlop(U2)` `100.0%`, `Dyck-4(d<=8)` `98.6%` at `8×` OOD `L = 512`; `A_5 L=2` `96.1%` at `2×` OOD; `3:1` cross-tile `lag 44..56 B > C = 32` `MQAR + Overwrite` `99.6%` ALL / `99.8%` OVERWRITE) **and QHN's own sharp theoretical walls**: `1L 1D` $S_5$ impossibility (`I3`, `2× = 0.8%` vs. `0.83%` chance; `L = 4` hits `26.6%`), finite-weight Krohn–Rhodes $A_6$ wall (`I5`/`I5b`, `min faithful dim = 5 > 4`: `L = 2/3` pure `1D` drop to `16.5%`/`19.8%` at `2×` = `16.67%` chance, while `3:1 L = 4` `2D` `m_h = 16` lifts `2×` to `71.0%` before decaying to `17.7%` by `8×` under `I6`), `1D`-only OOD associative failure (`I7`, `0.0%` vs. `3:1` `99.8%`), and `W_u`-RTRL cross-tile write-Jacobian truncation at `0%` intra-tile overlap (`I11a`, `9.9%` chance).
- **RTX 5090 (`sm_120a`, `450 W`) Roofline & `H96` Efficiency ([`docs/raw/v030_roofline_profile.txt`](docs/raw/v030_roofline_profile.txt)):**
  - `T1` (`2048×L32×M512`, `P = 5,648`, `1.075B`) achieves **`153.3 TFLOPS` (`73.2%` MFU@`209.5 TF`)** at `B=8, C=512, K=1`, **`18.92 kB/s` (`1.63 GB/d`, `60.5%` MFU)** at `K=8`, and **`19.58 kB/s` (`1.69 GB/d`, `61.2%` MFU, `30,274 MiB` VRAM)** at `B=10, C=512, K=8` — with trunk BF16 GEMMs at **`197.6 TFLOPS` (`94.3%`)** (`2D W_in` `207.0 TF` = `98.8%`), pure-Zig PTX `Resolvent Muon PE-3+1` at **`195.6–201.6 TFLOPS` (`93.4–96.2%`)**, and `H96` token-interleaved / smem-cached reversible FP32 `SO(4)` mHC at **`1,432–1,467 GB/s` (`79.9–81.9%` of `1,792 GB/s` GDDR7 pin BW)**.

## Mechanistic Measurements (Ongoing `T1` Run)

> **Architecture-version scope:** All `T1` empirical measurements below (`opt_step = 68,905 → 232,852`, `2.26 → 7.63 GB`) evaluate the live continual-pretraining **`v0.2.0` `932M`** core recurrence (single-stream residual, tied Softmax, trained via `qhn-train` in `mxfp8`), prior to the `v0.3.0` (`1.08B`) additions (`k = 4` FIR, `SO(4)` mHC, Static Engram, untied Born-Cayley `k = 4`).

Read-only CPU algebraic probe of `T1` (`932M`, `v0.2.0` checkpoint at `opt_step = 68,905`, `2.26 GB` raw bytes seen, `val = 1.1267 BPB` across `code`, `science`, `prose`, `qa_long`) compared against its step-`0` initialization (`100%` Real $`\mathbb{R}`$, $`W_z = 0`$):

![QHN T1 932M Mechanistic Algebraic Anatomy](assets/t1_algebraic_anatomy.svg)

- **Emergent algebraic depth ladder (Panel A):** Starting from `100%` Real at step `0`, the `12,288` `1D` Cayley channels self-organize into Real byte integrators at `L00–L02` (`89–99%` $`\mathbb{R}`$) and isotropic 3D non-Abelian $`\mathrm{SU}(2)`$ at `L16–L30` (`89–98%` Full-3D $`\mathbb{H}`$, `w-PR = 2.63–2.82 / 3.00`, peaking at `2.82` in `L25`), leaving only `1.0%` Complex ($`\mathbb{C}`$) overall.
- **Cross-layer geometric coupling (Panel B):** Readout gate imaginary energy $`\operatorname{Im}(\hat{z})^2`$ surges specifically on `2D` Householder layers (peaking at `35.65%` at `L31` vs `9.97%` at `L30`) to rotate real $`\mathrm{O}(m_h)`$ slot readouts back into $`\mathbb{H}`$, while `2D` memory forms a U-shaped timescale (`49 B → 14.5 B → 45 B` half-life).
- **4-domain causal knockouts (Panel C):** Every zero-retraining algebraic knockout degrades all 4 domains (`28/28` strictly positive $`\Delta\text{BPB}`$): killing only the irreducibly quaternionic `0D Q-GLU` cross-product $`\mathbf{u} \times \mathbf{z}`$ (`+1.052 BPB`), norm-matched `1D` $`\mathbb{H} \to \mathbb{R}`$ (`+0.582 BPB`), readout $`\operatorname{Im}(\hat{z}) = 0`$ (`+0.075 BPB`), norm-matched `1D` $`\mathbb{H} \to \mathbb{C}`$ (`+0.059–0.069 BPB`, highest on `qa_long`), and clamping `2D` $`\beta \le 1.0`$ (`+0.027 BPB`).
- **Emergent commutator chunking (Panel D):** Mean `1D` Lie commutator $`\|[\mu_t, \mu_{t+1}]\|`$ stays low inside words (`0.14–0.16`) and spikes (`0.20–0.26`) directly on punctuation, newlines, parentheses, and new clauses with zero tokenizer supervision.
- **Deep evolution (`opt_step = 68,905 → 142,852 / 147,852`, `2.26 → 4.68 / 4.84 GB`, `1.1267 → 1.0454 / 1.0362 BPB`; val `1.0352` at `152,852` / `5.01 GB`):** By `4.68–4.84 GB`, `1D` non-Abelian $`\mathrm{SU}(2)`$ overtakes `0D Q-GLU` as the #1 causal mechanism (`+0.582 → +1.055 BPB` vs `+1.052 → +0.661 BPB` across 4-domain mid-file knockouts at `147,852`), readout $`\operatorname{Im}(\hat{z}) = 0`$ surges `2.2–3.1×` (`+0.075 → +0.167 BPB` mid-file at `147,852` / `+0.078 → +0.239 BPB` start-of-file at `142,852`), a `4.2×` Abelian Complex ($`\mathbb{C}`$) band crystallizes in `L04–L10` (`1.0% → 4.2%`, peaking at `13.3%` in `L08`), live `1D` commutators jump `+32–34%` across `L12–L29` (`+35.9%` to `0.3464` peak in `L30`), `2D` write/query subspaces sharpen `31–39%` on `L03–L27` (`15–21%` on `L31`; `CaCq_cos = 0.012–0.050`), and `24/24` `1D` layers monotonically increase $`\|W_w\| / \|W_g\|`$ with `W_out` stable rank within `±0.003` (`±0.002` on `31/32` layers) under zero-annealing `Resolvent Muon`. Full mechanistic tables: [`docs/t1_mechanistic_evolution.md`](docs/t1_mechanistic_evolution.md).
- **Long-context, NIAH, depth-ablation & cognitive benchmarks (`opt_step = 147,852 → 207,852 → 212,852`, `4.84 → 6.97 GB`):** Trained on `C = 512` B BPTT tiles (`C_CHUNK = 32` B Compact WY chunks + Exact `RTRL`, `B = 8`, `K = 8`, `mxfp8`), zero-reset continuous streaming at `opt_step = 212,852` (`6.97 GB`, first sub-`1.01` all-time record **`1.0099 BPB`**: **`code = 0.6908`**, **`science = 0.8152`**, **`prose = 1.2212`**, `qa_long = 1.3123`) drops monotonically from `2.5610 BPB` (`0..32 B`) to a first sub-`0.80` **`0.7969 BPB`** (`2048..4096 B`, **`8×` the `512 B` training tile**, with `3 KB` warm **`code = 0.4688 BPB`** and first sub-`0.90` **`science = 0.8983 BPB`**) at tighter bounded $O(1)$ norms (`1D ||h||_rms = 0.1672`, `2D ||H||_rms = 0.1730`, `0` clamps/NaNs) and `12/12` positive matched cold-start causal context gains (`+1.0328 BPB` at `+0..+64 B`, `+0.0369 BPB` persisting `+512..+1024 B` past reset across `4/4` domains). Zero-KV-cache prose NIAH reaches new `1,023 B` (`2×` tile) highs (**`+13.76 bits`**, **`+2.40/B`**, `ARTIFACT +16.08 b`, `4/4` forced-choice across all `6` distances `0..1,023 B`, `512 B` margin `+3.25/B`), hits `4/4` positive causal lift at `2 KB` (`4×` tile: `PASSCODE +11.23 b [+1.35/B]`, `CITY +6.72 b [+0.83/B]`, `ARTIFACT +6.27 b [#2]`, `CODE_TOK +1.48 b`), and reaches `#1` byte-0 rank on `3/4` `K = 4` multi-needle keys (`delta` exact `"6318"`). Depth-resolved `B0..B7` ablations show **`0` negative blocks across `4/5` mechanisms** (`8/8` `0D`, `8/8` `2D β≤1`, `8/8` `2D Mem`, `7/8`+`0`neg `z_hat`), **`2D` memory (`+0.9627 BPB`) leading globally**, `1D` single-block specialization jumping `+76%` vs. `207k` (`B0 +0.0808 BPB`, sum `+0.2276`, ratio `3.84×`), and **`Readout Im(z_hat)` hitting new highs (`+0.2191` depth-ablation global; standalone probes `+0.2213` mid-file / `+0.3177` start-of-file)**; in the complete `2^4 = 16`-condition factorial, **3D non-commutative `1D (H → C PCA)` Shapley reaches a new high `0.1240 BPB` (`7.1%`)** (isolated `6.3%`, `z_hat` off `17.2%`, `0D+z` off `16.2%`, `11/11` Möbius signs matching `207k`); **`91.1%` of all `12,288` `1D` channels are now non-Real** (`R 8.9% / C 7.2% / H-2D 18.6% / H-3D 65.2%`, `L30` commutators `0.3979`, `L19` half-life `486.3 B`, `L31 M64 PR 110.0 / 128`, `L03 CaCq_cos 0.006`, `L16 W_w/W_g 0.863` rising to `0.865` at `213.8k`); and the `40`-item cognitive battery holds its all-time high **`34/40 (85.0%)`** (`5/5` Syntax, `5/5` Code `+3.42/B`, `5/5` Nesting `+2.90/B`, `5/5` Common, `4/5` Facts, `4/5` Induct `+0.92/B`, `3/5` Science `+1.06/B`). Full benchmark report & verbatim raw archive: [`docs/t1_benchmarks.md`](docs/t1_benchmarks.md) & [`docs/raw/`](docs/raw/).
- **Multi-architecture head-to-head (`9` external checkpoints across `Pythia-1B`, `OLMo-2 1B`, `DataDecide-DCLM 1B`, `NanoChat d24` Muon+FP8, `Gated-DeltaNet 1.3B`, `RWKV-7 1.4B`):** Evaluated directly on identical slices and synthetic suites via standalone pure-Zig CPU evaluators (`100%` byte-exact tokenizer round-trip), `O(1)`-state byte-level QHN `T1` (`6.97–7.14 GB`) beats byte-matched `Pythia-1B step1000` (`~8.4 GB`) on `cog40` (`34/40` vs. `31/40`, leading all `8/8` tiers in mean log-odds margin), ties `2025` `DataDecide-DCLM 1B` (`~14.4 GB`, `2.06×` data) at `34/40`, still exceeds **Muon+FP8-trained single-RTX-5090 `NanoChat d24`** (`1.38B`, `~30 GB`, `~4.3×` data) in log-odds margin on `5/8` `cog40` tiers + Mutable Overwrite (`2/4 [+0.01/B]`, `3/4` @ `177k`, `1/4` exact @ `207k` vs. `1/4 [-0.03/B]`), and holds the **`#1` `cog40` `3-Nesting` margin (`+2.90 bits/B`) across all `10` checkpoints (QHN + `9` external)** — including `100B`-token `Gated-DeltaNet 1.3B` (`+2.15/B`) and `332B`-token `RWKV-7 1.4B` (`+2.52/B`), both of which point to an `O(1)` Householder/Delta-rule strength on Mutable Overwrite (`4/4` vs. `0–2/4` for every dense Transformer) and `4/4` exact `2 KB` NIAH at full pretraining scale (subject to corpus/tokenizer/schedule confounds not yet isolated). Full tables & verbatim raw logs: [`docs/t1_benchmarks.md#11-head-to-head-baseline-comparison-eleutheraipythia-1b-deduped-step512--step3000`](docs/t1_benchmarks.md#11-head-to-head-baseline-comparison-eleutheraipythia-1b-deduped-step512--step3000) & [`docs/raw/`](docs/raw/).
- **External verification (`LAMBADA-OpenAI` parity, `64 KiB` `2025–2026` post-cutoff corpus, `2,000`-item procedural suite, & sub-`1.0` BPB milestone):** Our pure-Zig evaluators reproduce **three independent full-`5,153`-item PyTorch `lambada_openai` anchors** to published precision (`Pythia-1B step1000`: **`1187.55` vs. `1187.53` ppl / `10.67%` vs. `10.65%`**; `Pythia-1B step3000`: **`44.00` vs. `44.00` ppl / `31.96%` vs. `31.94%`**; `RWKV7-1.47B-Pile`: **`4.80` vs. `4.8` ppl / `67.01%` vs. `67.0%`**). On the brand-new **`2025–2026` `64 KiB` post-cutoff neutral corpus** (`2026` arXiv, `2025` Wikipedia, Jan `2025` RFC 9700, `2025–2026` Linux `sched_ext/idle.c`), byte-level `QHN T1` (`opt=222,852`, `7.30 GB`) achieves `1.1027` BPB on matched `16×4 KiB` windows (beating `Pythia step1000`'s `1.3076`, trailing `NanoChat d24@pt`'s `1.0788` and `DataDecide-DCLM`'s `1.0619` on `4 KiB` mean while leading both on `science_2026` and `code_schedext`) and **`1.0630` BPB** in continuous `4×16 KiB` zero-reset streaming (`32×` its `512 B` BPTT tile / `4×` its `4 KiB` `K×C` per-step stride, monotonically dropping `1.0873 → 1.0634 → 1.0507`), surpassing `NanoChat d24@pt`'s `2048`-token ceiling (`1.0788`, `1.38B`, Muon+FP8, `~30 GB`) and matching `DataDecide-DCLM` (`1.0619`, `~14.4 GB`). On the deterministic **`2,000`-item procedural suite** (`95%` Wilson CIs), `QHN T1` posts the **`#1` point estimate across all `7` models** on the `750` randomized bracket-stack nesting items (`dyck`/`json`/`code`: **`89.07%` `[86.6%, 91.1%]`**, statistically tied within 95% CI with `RWKV-7 1.4B` `87.60%` `[85.0%, 89.8%]`, `p = 0.376`, and ahead of `NanoChat d24` `85.07%`, `GDN 1.3B` `84.13%`, `Pythia step3000` `76.40%`, `DataDecide-DCLM` `57.73%`), outperforms `Pythia step3000` (`50.60%`) and `DataDecide-DCLM` (`47.40%`) on `500`-item `OVERWRITE` (**`64.40%`**, `93.6%` PIN; with `GDN` `90.0%` / `RWKV-7` `95.8%` confirming `O(1)` Delta-Rule scaling), and beats `Pythia step1000` (`~8.4 GB`) on `lambada_openai` (`n=1000`: **`115.17` vs. `1253.93` ppl**, **`18.10%` vs. `9.90%` acc** at `opt=232,852`, `2.79 days` cumulative RTX 5090 wall-clock, where live `T1` also crossed sub-`1.0` val loss at **`0.9994` BPB**: `prose 1.2060`, `science 0.8156`, `code 0.6807`, `qa_long 1.2952`), while transparently trailing on synthetic 3-char XML tags (`52.0%`) and random 3-char `ICL:induct` (`50.0%`). Full tables & SHA-256 hashes: [`docs/t1_benchmarks.md#12-external-verification-suite-lambada-openai-numerical-parity-64-kib-post-cutoff-20252026-neutral-corpus-and-2000-item-procedural-battery`](docs/t1_benchmarks.md#12-external-verification-suite-lambada-openai-numerical-parity-64-kib-post-cutoff-20252026-neutral-corpus-and-2000-item-procedural-battery).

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
./zig-out/bin/qhn train model.safetensors README.md --steps 200 --batch 16 --tile 128 --accum 1  # requires CUDA build
./zig-out/bin/qhn gen model.safetensors --prompt "# Quaternion" --bytes 128 --temp 0.7
```

## CLI (`zig-out/bin/qhn`)

```bash
qhn info   <ckpt.safetensors>
qhn init   <out.safetensors> [--tier <1..4> | --d <D> --l <L> --m <M>] [--seed <u64>]
qhn expand <lo_a> <lo_b> <hi_a> <hi_b> <out.safetensors>
qhn eval   <ckpt.safetensors> <data_file> [--cpu]
qhn gen    <ckpt.safetensors> [--prompt <str>] [--bytes <n>] [--temp <f32>] [--seed <u64>]
qhn train  <ckpt.safetensors> <corpus_file> [--out <out.safetensors>] [--steps <n>] [--batch <B>] [--tile <C>] [--accum <K>] [--lr <f32>] [--wd <f32>]  # CUDA
qhn verify  # CUDA
```

## Zig Module Map

- `src/quat.zig` — Quaternion algebra (`mul`, `mulBwd`), Cayley gate + bilinear Tustin drive (`cayley`), real `2D` Householder gate (`realBeta`), Cauchy contraction (`globalDecay`), contractive readout gate (`readoutGateFwd/Bwd`), `0D` Klein-ball `Q-GLU` (`qgluFwd/Bwd`), `SO(4)` quaternion hyper-connection primitives (`sigAlg`, `unitQuat1`, `so4Fwd/Inv`, `so4WedgeAcc/Grad`), Born-Cayley `k = 4` (`bornCayley4`), Static Engram hash & gate (`hashByteSuffix`, `sparse2dGateFwd/Bwd`), `step1d`/`step2d`, `rmsNorm`, `l2Normalize`.
- `src/ckpt.zig` — Zero-dependency pure-Zig `.safetensors` reader & writer, `Layout` (`k = 4` Quaternion FIR `W_fir`, `3:1` `1D–1D–1D–2D`, `128 × 512` head-quantum, `D_ff = D`, `SO(4)` `b_hc`, Static Engram `W_sq/W_so/M_s`, untied Born-Cayley `W_head`/`b_out`), `tierDims` (`T1 = 1.08B .. T4 = 549.82B`).
- `src/cpu.zig` — Pure-Zig `CpuModel` (`initRandom`, zero-alloc `stepByte`, `evalBytesBpb`, `rollout`, analytical FP32 `backwardBatch` matching `k = 4` FIR, `SO(4)` mHC, Static Engram, and untied Born-Cayley `k = 4`).
- `src/cuda.zig` — Bare-metal CUDA Driver + `cuBLAS` bindings (`launch`, `VramArena`, L2 persistence, dual-stream events, `gemmRowMajor`, `FP32`/`BF16` strided batched GEMMs).
- `src/kernels.zig` — `40` pure-Zig `nvptx64-cuda` kernels (`18` common incl. reversible `SO(4)` `mhc_*`, `born_cayley_ce_fwd_bwd`, `qglu_{fwd,bwd}_bf16`, `sparse_2d_*`, `qfir_{fwd,bwd}_*`; `2` CTA-fused `1D` Cayley; `8` `2D` real Compact WY / slot-decay / readout; `2` fused `BF16` Tensor-Core Exact `RTRL`; `10` `FP16-FP16` `PE-3+1` `Resolvent Muon` / `Resolvent Adam` / sparse row-wise Resolvent RMSProp).
- `src/gpu.zig` — `GpuEngine`, `GpuModel` (direct multi-chunk `C_CHUNK = 32` real Compact WY + dual-stream `BF16` Exact `1D+2D` `RTRL` + `k = 4` Quaternion FIR + reversible FP32 `SO(4)` mHC + Static Quaternionic Engram + untied Born-Cayley `k = 4`).
- `src/optim.zig` — `computeDepthLrDecay`, `stableRank`, `meanWOutStableRankRatio`, CUDA-graph-captured `MuonOptimizer` (`PE-3+1`, independent factored `Resolvent Adam` on `E`/`W_head`, `Resolvent Adam` on `b_g`/`b_hc`/`W_fir`/`b_out`, sparse Resolvent RMSProp on `M_s`).
- `src/expand.zig` — Residual- and logit-aligned `4:1` (and function-preserving `2:1` clone) block-diagonal dyadic expansion (`expandBlockDiag2x`, `expandBlockDiagVH`) across dense layers, `W_fir`, untied `W_head`/`b_out`, modulo-doubled Engram tables `M_s`, and `SO(4)` `b_hc`.
- `src/bench.zig` — Self-contained 4-gate GPU validity suite (`qhn verify`).
- `src/main.zig` — Minimal `qhn` CLI entrypoint.
- `src/root.zig` — Public library root (`@import("qhn")`) and `18` unit/integration tests.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
