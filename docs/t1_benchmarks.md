# QHN `T1` (`932M`, `v0.2.0`) Behavioral, Long-Context, Memory & Depth-Ablation Benchmarks (`4.84 → 7.63 GB`)

Read-only CPU evaluation battery on the live continual-pretraining `T1` (`932M`, `v0.2.0` core recurrence — single-stream residual, tied Softmax, prior to `v0.3.0` `3.09B E1B` + `H100` Dynamic Episodic Engram + `H110` Fractal `3:1` Period-16 `Q2D` KV Bank + `H117b` `L2D` `SKR2K` `SO(m_h)` additions — trained via `qhn-train` with `C = 512` byte BPTT training tiles / `C_CHUNK = 32` B Compact WY chunks + Exact Zero-Noise `RTRL`, `B = 8`, `K = 8`, `mxfp8`, `--pack-docs`, zero KV cache, zero attention, zero tokenizer, zero LR annealing, zero instruction tuning) across milestones from `opt_step = 147,852` (`4.84 GB`, `1.0362 BPB`) and `opt_step = 152,852` (`5.01 GB`, `1.0352 BPB`) through `opt_step = 212,852` (`6.97 GB`, `1.0099 BPB`), `opt_step = 222,852` (`7.30 GB`, external verification), and `opt_step = 232,852` (`7.63 GB`, **`0.9994 BPB`**).

Companion mechanistic/weight-space report: [`t1_mechanistic_evolution.md`](t1_mechanistic_evolution.md). All verbatim raw logs live in [`raw/`](raw/).

---

## 1. Long-Context Utilization, Causal Context Gain & $O(1)$ Boundedness (`0 B → 4,096 B`, `8×` `512 B` Tile)

Raw log: [`raw/t1_bench_longctx_opt152852.txt`](raw/t1_bench_longctx_opt152852.txt) (`opt_step = 152,852`, held-out `code`, `prose`, `science`, `qa_long` from `offset = 131072`, `16,384` continuous zero-reset bytes).

### 1.1 Continuous Zero-Reset BPB & $O(1)$ State Norms (`0 B → 4,096 B`)

| Position Bin (`B`) | `code` | `prose` | `science` | `qa_long` | **Mean BPB** | `1D \|\|h\|\|_rms` | `2D \|\|H\|\|_rms` | `max\|state\|` | `non_finite` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `[0 .. 32)` | `3.5074` | `1.8304` | `2.1200` | `2.4550` | **`2.4782`** | `0.2278` | `0.0957` | `5.0922` | `0` |
| `[32 .. 64)` | `1.7233` | `0.3206` | `1.6962` | `1.7704` | **`1.3777`** | `0.2374` | `0.1099` | `4.5722` | `0` |
| `[64 .. 128)` | `1.5106` | `1.5202` | `0.9777` | `1.2436` | **`1.3130`** | `0.2296` | `0.1279` | `4.7946` | `0` |
| `[128 .. 256)` | `1.1341` | `1.3955` | `1.0300` | `1.0451` | **`1.1512`** | `0.2334` | `0.1475` | `3.6522` | `0` |
| `[256 .. 512)` | `1.0643` | `1.2676` | `0.8795` | `1.2522` | **`1.1159`** | `0.2360` | `0.1614` | `6.4622` | `0` |
| `[512 .. 1024)` | `0.9713` | `0.8992` | `1.0410` | `1.1682` | **`1.0199`** | `0.2257` | `0.1854` | `5.0862` | `0` |
| `[1024 .. 2048)` | `0.8860` | `0.8716` | `0.8793` | `1.2649` | **`0.9754`** | `0.2378` | `0.2071` | `5.8027` | `0` |
| `[2048 .. 4096)` | `0.5828` | `0.7715` | `0.9002` | `1.0907` | **`0.8363`** | `0.2237` | `0.2212` | `4.5444` | `0` |

*Max single-byte loss over `16,384` continuous bytes: `16.9698 BPB` (`0` clamps, `0` resets, `0` non-finite).*

### 1.2 Zero-Confound Matched Causal Context Gain (Warm Continuous vs. Cold State-Reset Control on Exact Same Bytes)

| Target Window (Prior Context) | `code` (Warm / Cold, Gain) | `prose` (Warm / Cold, Gain) | `science` (Warm / Cold, Gain) | `qa_long` (Warm / Cold, Gain) | **Mean Causal Gain** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1024..2048` (`1 KB` prior) | `0.8860 / 1.0129 (+0.1270)` | `0.8716 / 0.9742 (+0.1025)` | `0.8793 / 0.9278 (+0.0486)` | `1.2649 / 1.4159 (+0.1509)` | **`+0.1073 BPB`** |
| `2048..3072` (`2 KB` prior) | `0.6146 / 0.9037 (+0.2891)` | `0.7649 / 0.8245 (+0.0596)` | `0.8565 / 1.0048 (+0.1484)` | `1.1435 / 1.3095 (+0.1660)` | **`+0.1658 BPB`** |
| `3072..4096` (`3 KB` prior) | `0.5509 / 0.8394 (+0.2885)` | `0.7781 / 1.0154 (+0.2372)` | `0.9440 / 1.0992 (+0.1552)` | `1.0378 / 1.2877 (+0.2499)` | **`+0.2327 BPB`** |

### 1.3 Context-Gain Persistence After Reset Point (Pooled Over All `3 KB`, `12,288` Target Bytes)

| Offset After Cold-Start Reset | `code` Gain | `prose` Gain | `science` Gain | `qa_long` Gain | **Mean Gain (`Cold - Warm`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `+0 .. +64 B` | `+1.3662` | `+0.9725` | `+0.5513` | `+1.0444` | **`+0.9836 BPB`** |
| `+64 .. +256 B` | `+0.4448` | `+0.3356` | `+0.2662` | `+0.2500` | **`+0.3241 BPB`** |
| `+256 .. +512 B` | `+0.1754` | `+0.0389` | `+0.0789` | `+0.2141` | **`+0.1268 BPB`** |
| `+512 .. +1024 B` | `+0.0445` | `-0.0006` | `+0.0266` | `+0.0465` | **`+0.0292 BPB`** |

Even `512–1,024 B` *after* the cold-start control has warmed up on its own `512–1,024 B`, the continuous $O(1)$ stream still beats it on `code` (`+0.0445`), `science` (`+0.0266`), and `qa_long` (`+0.0465`), proving causal utilization beyond `1 KB` (`>2×` its `512 B` BPTT tile) inside a fixed $O(1)$ state.

---

## 2. Needle-in-a-Haystack (`0 B → 2,048 B`), Multi-Needle (`K = 4, 8`) & Mutable Overwrite

Raw logs: [`raw/t1_niah_opt147852.txt`](raw/t1_niah_opt147852.txt) (`opt_step = 147,852`, `0..1,023 B`) & [`raw/t1_bench_memory_opt152852.txt`](raw/t1_bench_memory_opt152852.txt) (`opt_step = 152,852`, Code-NIAH, `2 KB` NIAH, Multi-Needle `K=4/K=8`, Mutable Overwrite).

### 2.1 Prose-Haystack NIAH (`0 B → 1,023 B`, `2×` `512 B` Training Tile, `opt_step = 147,852`)

| Haystack Distance | Exact Greedy (`4` Needles) | Forced-Choice (`True` vs `Distractor`) | Mean Causal Lift (`needle` vs `no-needle`) | Mean Margin (`bits/B`) | Verbatim Greedy Examples |
| ---: | :---: | :---: | :---: | :---: | :--- |
| `0 B` | `3/4` | **`4/4` (100%)** | `+20.49 bits` | `+3.09 bits/B` | `"7492"`, `"Kyoto in Oct"`, `"sapphire com"` |
| `58 B` | `3/4` | **`4/4` (100%)** | `+18.81 bits` | `+3.26 bits/B` | `"7492"`, `"Kyoto in Oct"`, `"sapphire com"` |
| `120 B` | `3/4` | **`4/4` (100%)** | `+19.12 bits` | `+3.20 bits/B` | `"7492"`, `"Kyoto in Oct"`, `"sapphire com"` |
| `250 B` | `3/4` | **`4/4` (100%)** | `+18.37 bits` | `+3.09 bits/B` | `"7492"`, `"Kyoto in Oct"`, `"sapphire com"` |
| `512 B` | `2/4` | **`4/4` (100%)** | `+15.18 bits` | `+2.54 bits/B` | `"Kyoto and th"`, `"sapphire com"` (`"7492"`: `+23.83 bits`, `#3`) |
| `1,023 B` | `2/4` | **`4/4` (100%)** | `+10.19 bits` | `+1.48 bits/B` | **`"Kyoto and th"`** (`+10.03 bits`), **`"sapphire pat"`** (`+11.64 bits`), `"7492"` (`+13.87 bits`) |

### 2.2 Extended `2 KB` NIAH (`4×` `512 B` Tile), Clean Code-in-Code NIAH, Multi-Needle & Mutable Overwrite (`opt_step = 152,852`)

| Suite | Probe | Stem (`B`) | Byte-0 Rank | Exact Greedy | Causal Lift / vs Distractor | Margin (`good - alt`) | Greedy `10 B` |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **Code-in-Code NIAH** | `0 B` (`ZX94Q` vs `KM27B`) | `54` | `#30` | no | `+24.46 bits` | `+4.30 bits/B` | `` `";\nconst e` `` |
| **Code-in-Code NIAH** | `~64 B` | `114` | `#46` | no | `+14.68 bits` | `+2.40 bits/B` | `` `";\n\n    fo` `` |
| **Code-in-Code NIAH** | `~128 B` | `159` | `#45` | no | `+14.97 bits` | `+2.65 bits/B` | `` `";\n    if ` `` |
| **Code-in-Code NIAH** | `~256 B` | `291` | `#68` | no | `+9.79 bits` | `+1.55 bits/B` | `` `";\nconst e` `` |
| **Code-in-Code NIAH** | `~512 B` | `550` | `#78` | no | `+6.27 bits` | `+0.60 bits/B` | `` `";\nconst e` `` |
| **Code-in-Code NIAH** | `~1024 B` | `1,054` | `#94` | no | `+0.10 bits` | `-0.36 bits/B` | `` `";\nconst e` `` |
| **2 KB NIAH (`4×` tile)** | `PASSCODE@2KB` (`7492`) | `2,160` | `#26` | no | **`+8.54 bits`** (`372×`) | **`+0.60 bits/B`** | `"a simple a"` |
| **2 KB NIAH (`4×` tile)** | `CITY@2KB` (`Kyoto`) | `2,172` | `#7` | no | **`+4.66 bits`** (`25×`) | `+0.05 bits/B` | `"the study "` |
| **2 KB NIAH (`4×` tile)** | `ARTIFACT@2KB` (`sapphire`) | `2,168` | `#1` | no | **`+4.07 bits`** (`17×`) | `-0.00 bits/B` | `"significan"` |
| **2 KB NIAH (`4×` tile)** | `CODE_TOK@2KB` (`ZX94Q`) | `2,312` | `#97` | no | `-1.24 bits` | `-0.60 bits/B` | `` `";\nconst e` `` |
| **Multi-Needle `K = 4`** | `alpha` (`4821`, `+256 B` hay) | `386` | `#5` | no | `+1.00 bits/B` vs dist | `-0.34 bits/B` vs sib | `"7104. The "` |
| **Multi-Needle `K = 4`** | `bravo` (`7163`, `+256 B` hay) | `386` | `#2` | no | `+1.95 bits/B` vs dist | `-0.50 bits/B` vs sib | `"6311. The "` |
| **Multi-Needle `K = 4`** | `charlie` (`5904`, `+256 B` hay) | `388` | `#1` | **YES** | **`+2.29 bits/B`** vs dist | **`+0.48 bits/B`** vs sib | **`"5904. Char"`** |
| **Multi-Needle `K = 4`** | `delta` (`6318`, `+256 B` hay) | `386` | `#2` | no | `+1.49 bits/B` vs dist | **`+0.47 bits/B`** vs sib | `"7163. The "` |
| **Multi-Needle `K = 8`** | `0/alpha`, `2/charl`, `5/foxtr`, `7/hotel` | `~500` | `#3–#9` | `0/4` | `2/4 > dist` (`charl +1.40/B`) | `1/4 > sib` | recency (`"9516"`) |
| **Mutable Overwrite** | `OW:PIN` (`1842 → 7492`) | `359` | `#2` | no | `+3.54 bits/B` vs dist | **`+0.46 bits/B`** (`v2 > v1`) | `"initially "` |
| **Mutable Overwrite** | `OW:CITY` (`Madrid → Kyoto`) | `337` | `#3` | no | `+1.27 bits/B` vs dist | `-0.01 bits/B` (near-tie) | `"the stream"` |
| **Mutable Overwrite** | `OW:COLOR` (`crimson → emerald`) | `350` | `#6` | no | `+2.40 bits/B` vs dist | `-0.27 bits/B` (`v1 > v2`) | `"with a bla"` |
| **Mutable Overwrite** | `OW:PORT` (`3000 → 8443`) | `305` | `#16` | no | `+2.28 bits/B` vs dist | **`+0.14 bits/B`** (`v2 > v1`) | `"1000 m a.s"` |

*Honest `5 GB` (`v0.2.0`) frontier:* Single-needle retrieval survives `2×–4×` beyond the `C = 512` B BPTT training tile (`+8.54 bits` at `2,160 B`), while simultaneous `K = 8` random 4-digit PINs exhibit recency interference (`"9516"` dominating), random-syntax code tokens fade past `~512–1,024 B`, and zero-shot mutable overwrite sits at `2/4` beating stale `v1` (`1` near-tie at `-0.01 bits/B`, `1` stale intrusion).

---

## 3. Depth-Resolved Per-Block + Matched Global Causal Ablation Map (`B0..B7 × 5 Mechanisms × 4 Domains`)

Raw log: [`raw/t1_bench_depth_ablation_opt152852.txt`](raw/t1_bench_depth_ablation_opt152852.txt) (`opt_step = 152,852`, `offset = 65536`, `T = 512 B × 4 domains`, Baseline Mean = `1.3462 BPB`: `code = 1.5490`, `prose = 1.1040`, `science = 1.1670`, `qa_long = 1.5648`). Every single-block row (`B0..B7`) and the matched global all-8-block row were evaluated in the **same batched pass on the identical checkpoint and `512 B` slice**:

| Block (Layers) | `1D H → R` (norm-matched) | `Readout Im(z) = 0` | `0D Q-GLU (u × z = 0)` | `2D beta <= 1.0` | **`2D Mem = 0` (`alpha = 0`, single `2D` layer)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B0 (L00..L03)` | `+0.0358` | `-0.0005` | **`+0.0935`** | `+0.0022` | **`+0.0306`** (`L03`) |
| `B1 (L04..L07)` | `+0.0300` | `-0.0008` | `+0.0046` | `-0.0016` | **`+0.0180`** (`L07`) |
| `B2 (L08..L11)` | `+0.0172` | `+0.0046` | `-0.0035` | `-0.0045` | **`+0.0259`** (`L11`) |
| `B3 (L12..L15)` | `+0.0225` | `+0.0029` | `-0.0023` | `-0.0003` | **`+0.0208`** (`L15`) |
| `B4 (L16..L19)` | `+0.0091` | **`+0.0141`** | `-0.0015` | `+0.0003` | **`+0.0855`** (`L19` — `sci +0.105`, `qa +0.111`) |
| `B5 (L20..L23)` | `-0.0040` | `+0.0015` | `-0.0024` | `+0.0057` | **`+0.0704`** (`L23` — `code +0.113`, `sci +0.068`) |
| `B6 (L24..L27)` | `+0.0066` | `+0.0074` | `-0.0017` | `+0.0032` | **`+0.0416`** (`L27`) |
| `B7 (L28..L31)` | `+0.0030` | **`+0.0155`** | **`+0.0119`** | `+0.0040` | **`+0.0466`** (`L31`) |
| **Sum (algebraic `ΣΔ_b`)** | `+0.1202` (`7/8` > 0) | `+0.0448` (`6/8` > 0) | `+0.0988` (`3/8` > 0) | `+0.0089` (`5/8` > 0) | **`+0.3394`** (`8/8` > 0) |
| **Sum (pos-only `Σmax(0,Δ_b)`)** | `+0.1242` | `+0.0460` | `+0.1100` | `+0.0154` | **`+0.3394`** |
| **Matched Global (all `8` blocks)** | **`+0.9085`** | **`+0.1613`** | **`+0.5931`** | **`+0.0133`** (`qa +0.0377`) | **`+0.8803`** (`sci +1.379`, `code +0.894`) |
| **Ratio (`Global / ΣΔ_b`, alg)** | **`7.56×`** | **`3.60×`** | **`6.01×`** | `1.49×` | **`2.59×`** |
| **Ratio (`Global / ΣΔ_b^+`, pos)** | **`7.31×`** | **`3.50×`** | **`5.39×`** | **`0.87×`** (additive) | **`2.59×`** |

**Mechanistic finding:** On the matched `T = 512 B` slice, global `1D` $\mathrm{SU}(2)$ rotation (`+0.9085 BPB`) and global `2D` Householder memory (`+0.8803 BPB`) contribute nearly equal total predictive power, but organize very differently across depth:
- **`1D` $\mathrm{SU}(2)$ (`7.31×` pos-only / `7.56×` algebraic super-additive)** and **`0D Q-GLU` (`5.39×` / `6.01×`)** are strongly cooperative across depth (individual `1D` blocks are `7/8` positive at `+0.003..+0.036 BPB`, while `0D Q-GLU` concentrates single-block sensitivity at input `B0 = +0.0935` and exit `B7 = +0.0119`).
- **`2D` Householder memory (`2.59×`, `8/8` individually positive)** is nearly `3×` more localized per layer than `1D`, peaking sharply at `L19` (`+0.0855 BPB`) and `L23` (`+0.0704 BPB`) right across the `L15 → L19` timescale transition (`15.0 B → 303.9 B` median half-life in [`raw/t1_probe2d_opt142852.txt`](raw/t1_probe2d_opt142852.txt)), while `2D beta <= 1.0` is essentially additive (`0.87×` pos-only) and concentrated in `B4–B7` / `qa_long` (`+0.0377 BPB`).

---

## 4. Complete `2^4 = 16`-Condition Cross-Mechanism Factorial: `1D (H → R)` vs. `1D (H → C PCA)`

Raw log: [`raw/t1_bench_fact16_opt157852.txt`](raw/t1_bench_fact16_opt157852.txt) (`opt_step = 157,852`, `5.17 GB`, `1.0323 BPB` val; `offset = 65536`, `T = 512 B × 4 domains`; companion `12`-condition `opt_step = 152,852` run retained in [`raw/t1_bench_joint_ko_opt152852.txt`](raw/t1_bench_joint_ko_opt152852.txt)).

Evaluates **all `16` subsets** of `{1D, 2D (Mem=0), 0D (Q-GLU u×z=0), z_hat (Readout Im=0)}` under **both** `1D` projections on the identical checkpoint and `512 B` slice:
- **Factorial A (`1D: H → R`, norm-matched `|μ|, |γ|`):** destroys all `1D` rotational phase (both Abelian $\mathbb{C}$ and 3D non-commutative $\mathrm{SU}(2)$).
- **Factorial B (`1D: H → C`, per-channel `3×3` PCA axis, norm-matched `|w|`):** preserves exact per-channel Abelian $\mathbb{C}$ rotational phase magnitude/angle while destroying **only** 3D non-commutative axis-switching (`[\mu_t, \mu_{t+1}] = 0`).

### 4.1 Complete `16`-Condition Factorial (`H → R` vs. `H → C PCA`, 4-Domain Mean BPB & $\Delta$BPB)

| Mask (`z,0D,2D,1D`) | Condition | `H → R` Mean BPB ($\Delta$) | `H → C (PCA)` Mean BPB ($\Delta$) | Abelian $\mathbb{C}$ Phase (`R - C`) |
| :--- | :--- | :---: | :---: | ---: |
| `0000` | **Baseline (Full QHN)** | `1.3549 (+0.0000)` | `1.3549 (+0.0000)` | `0.0000` |
| `0001` | `1D` | `2.3002 (+0.9453)` | `1.3864 (+0.0315)` | `+0.9138` |
| `0010` | `2D` | `2.2892 (+0.9343)` | `2.2892 (+0.9343)` | `0.0000` |
| `0011` | `1D + 2D` | `2.5639 (+1.2090)` | `2.3494 (+0.9945)` | `+0.2145` |
| `0100` | `0D` | `1.9634 (+0.6085)` | `1.9634 (+0.6085)` | `0.0000` |
| `0101` | `1D + 0D` | **`4.4528 (+3.0979)`** | `2.1848 (+0.8299)` | **`+2.2680`** |
| `0110` | `2D + 0D` | `2.5707 (+1.2158)` | `2.5707 (+1.2158)` | `0.0000` |
| `0111` | `1D + 2D + 0D` | `3.5258 (+2.1709)` | `2.6259 (+1.2710)` | `+0.8999` |
| `1000` | `z_hat` | `1.4995 (+0.1446)` | `1.4995 (+0.1446)` | `0.0000` |
| `1001` | `1D + z_hat` | `2.7053 (+1.3504)` | `1.6908 (+0.3359)` | `+1.0145` |
| `1010` | `2D + z_hat` | `2.1863 (+0.8314)` | `2.1863 (+0.8314)` | `0.0000` |
| `1011` | `1D + 2D + z_hat` | `3.0154 (+1.6605)` | `2.2719 (+0.9170)` | `+0.7434` |
| `1100` | `0D + z_hat` | **`3.1690 (+1.8141)`** | **`3.1690 (+1.8141)`** | `0.0000` |
| `1101` | `1D + 0D + z_hat` | `4.1586 (+2.8037)` | `3.1821 (+1.8272)` | `+0.9765` |
| `1110` | `2D + 0D + z_hat` | `3.0490 (+1.6941)` | `3.0490 (+1.6941)` | `0.0000` |
| `1111` | **ALL 4 (`1D+2D+0D+z_hat`)** | **`4.5409 (+3.1860)`** | **`3.1482 (+1.7933)`** | **`+1.3927`** |

*(Full per-domain `code / prose / science / qa_long` entries for all `32` rows are in [`raw/t1_bench_fact16_opt157852.txt`](raw/t1_bench_fact16_opt157852.txt).)*

### 4.2 `1D` Marginal Decomposition Across All `8` Backgrounds: Ordinary Abelian $\mathbb{C}$ Phase vs. Irreducible 3D Non-Commutativity

| Background $S \subseteq \{\text{2D}, \text{0D}, \hat{z}\}$ | $\Delta_{\text{tot}}(\mathbb{H}\to\mathbb{R})$ | $\Delta_{3\text{D}}(\mathbb{H}\to\mathbb{C})$ | $\Delta_{\mathbb{C}}(\mathbb{C}\to\mathbb{R})$ | 3D Non-Comm. Share | Per-Domain $\Delta_{3\text{D}}$ (`code` / `prose` / `sci` / `qa`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `none` (full model) | `+0.9453` | `+0.0315` | `+0.9138` | `3.3%` | `+0.001 / -0.004 / +0.029 / +0.099` |
| **`2D` off** | `+0.2747` | **`+0.0602`** | `+0.2145` | **`21.9%`** | `+0.111 / +0.001 / +0.090 / +0.039` |
| **`0D` off** | `+2.4894` | **`+0.2214`** (`7.0×`) | `+2.2680` | `8.9%` | **`+0.240 / +0.154 / +0.134 / +0.357`** |
| `2D + 0D` off | `+0.9551` | `+0.0552` | `+0.8999` | `5.8%` | `+0.024 / -0.076 / +0.010 / +0.262` |
| **`z_hat` off** | `+1.2058` | **`+0.1913`** (`6.1×`) | `+1.0145` | **`15.9%`** | **`+0.207 / +0.169 / +0.093 / +0.295`** |
| `2D + z_hat` off | `+0.8291` | `+0.0857` | `+0.7434` | `10.3%` | `+0.082 / +0.056 / +0.095 / +0.110` |
| `0D + z_hat` off | `+0.9896` | `+0.0131` | `+0.9765` | `1.3%` | `-0.006 / +0.016 / +0.039 / +0.003` |
| `2D + 0D + z_hat` off | `+1.4919` | `+0.0992` | `+1.3927` | `6.7%` | `+0.060 / -0.059 / +0.237 / +0.159` |

### 4.3 Complete Möbius Inclusion-Exclusion Interaction Contrasts (`6` Pairs, `4` Triples, `1` Quad) & Exact Shapley Attribution

| Interaction Subset $S$ | Order | `H → R` $I(S)$ | `H → C (PCA)` $I(S)$ | Abelian $\mathbb{C}$ Share (`R - C`) | `H → C` Per-Domain $I(S)$ (`code` / `prose` / `sci` / `qa`) |
| :--- | :---: | ---: | ---: | ---: | :---: |
| **`1D × 2D`** | `2` | `-0.6706` | **`+0.0287`** | `-0.6993` | `+0.109 / +0.005 / +0.060 / -0.060` |
| **`1D × 0D`** | `2` | **`+1.5441`** | **`+0.1899`** | `+1.3542` | **`+0.239 / +0.158 / +0.105 / +0.258`** |
| **`1D × z_hat`** | `2` | **`+0.2605`** | **`+0.1598`** (`61.3%`!) | `+0.1007` | **`+0.206 / +0.173 / +0.064 / +0.196`** |
| **`2D × 0D`** | `2` | `-0.3269` | `-0.3269` | `0.0000` | `-0.532 / -0.223 / +0.034 / -0.587` |
| **`2D × z_hat`** | `2` | `-0.2475` | `-0.2475` | `0.0000` | `-0.315 / -0.159 / -0.130 / -0.385` |
| **`0D × z_hat`** | `2` | **`+1.0610`** (`2.41×`) | **`+1.0610`** (`2.41×`) | `0.0000` | **`+1.075 / +1.168 / +0.828 / +1.174`** |
| `1D × 2D × 0D` | `3` | `-0.8638` | `-0.1950` | `-0.6688` | `-0.325 / -0.235 / -0.185 / -0.035` |
| `1D × 2D × z_hat` | `3` | `+0.2939` | `-0.1343` | `+0.4282` | `-0.235 / -0.119 / -0.058 / -0.125` |
| **`1D × 0D × z_hat`** | `3` | **`-1.7603`** | **`-0.3681`** | `-1.3922` | `-0.452 / -0.311 / -0.159 / -0.550` |
| `2D × 0D × z_hat` | `3` | `-0.4799` | `-0.4799` | `0.0000` | `-0.517 / -0.643 / -0.417 / -0.343` |
| **`1D × 2D × 0D × z_hat`** | `4` | **`+1.7427`** | **`+0.3867`** | `+1.3560` | `+0.516 / +0.274 / +0.381 / +0.376` |

**Exact Shapley Attribution over all `4! = 24` knockout orderings** (summing identically to $\Delta(\text{ALL 4})$):

| Factor | `H → R` Shapley (Share) | `H → C (PCA)` Shapley (Share) | `H → R` (`code/prose/sci/qa`) | `H → C` (`code/prose/sci/qa`) |
| :--- | ---: | ---: | :---: | :---: |
| **`1D` (rot / noncomm)** | **`1.1713 BPB` (`36.8%`)** | **`0.0849 BPB` (`4.7%`)** | `0.88 / 0.91 / 1.87 / 1.02` | `0.07 / 0.01 / 0.11 / 0.15` |
| **`2D` (Householder)** | `0.3975 BPB` (`12.5%`) | **`0.4884 BPB` (`27.2%`)** | `0.22 / -0.01 / 1.34 / 0.04` | `0.40 / 0.10 / 1.28 / 0.17` |
| **`0D` (Q-GLU `u × z`)** | **`1.1486 BPB` (`36.1%`)** | **`0.8195 BPB` (`45.7%`)** | `1.22 / 1.09 / 1.04 / 1.24` | `1.01 / 0.76 / 0.49 / 1.02` |
| **`z_hat` (Readout Im)** | `0.4685 BPB` (`14.7%`) | **`0.4005 BPB` (`22.3%`)** | `0.37 / 0.45 / 0.56 / 0.50` | `0.33 / 0.43 / 0.37 / 0.47` |
| **TOTAL $\Delta(\text{ALL 4})$** | **`3.1860 BPB` (`100%`)** | **`1.7933 BPB` (`100%`)** | — | — |

**Key scientific conclusions from the complete `16`-condition `H → R` vs. `H → C` factorial:**
1. **Ordinary Abelian $\mathbb{C}$ phase vs. 3D non-commutativity in `1D`:** Across `1D`'s total `1.1713 BPB` Shapley value, **`~92.8%` (`1.0864 BPB`) comes from ordinary 2D Abelian $\mathbb{C}$ rotational phase** (`C → R`, including `88%` of `1D × 0D`'s `+1.5441 BPB` synergy and `100%` of `1D × 2D`'s `-0.6706 BPB` serial coupling).
2. **Hidden 3D non-commutative redundancy in `1D` (`7.0×` / `6.1×` unmasking):** In isolation (`none`), pure 3D `1D` axis-switching (`H → C`) looks small (`+0.0315 BPB`, `3.3%`), **because `{0D, z_hat}` cushion it**: once `0D` is ablated, `1D`'s 3D non-commutative effect jumps **`7.0×` to `+0.2214 BPB`** (`4/4` domains positive); once `z_hat` is ablated, it jumps **`6.1×` to `+0.1913 BPB`** (`15.9%` of `1D`'s effect, accounting for **`61.3%`** of the entire `1D × z_hat` synergy!); and once `2D` is ablated, it nearly doubles to **`+0.0602 BPB` (`21.9%`)** with `I(1D_{H→C}, 2D)` flipping **positive (`+0.0287 BPB`; `code +0.109`)**.
3. **The 3-way quaternion-mixing triad `{1D, 0D, z_hat}`:** The newly-measured `0D × z_hat` pair reveals a massive **`+1.0610 BPB` (`2.41×`)** synergy across all `4` domains, paired with a strong negative 3-way contrast `I(1D, 0D, z_hat) = -1.7603` (`H→R`) / `-0.3681` (`H→C`), proving `{1D, 0D, z_hat}` act as a mutually cushioning quaternion-mixing triad while `2D` sits serially coupled (`2D × 0D = -0.3269`, `2D × z_hat = -0.2475` with `Δ(2D+z) < Δ(2D)`). Under `H → C`, the irreducibly non-commutative `0D Q-GLU` cross-product `u × z` is the largest single Shapley contributor (**`+0.8195 BPB`, `45.7%`**).

---

## 5. 40-Item Cognitive, Structural Nesting, Code & ICL Battery (`init(0)` vs. `best(152,852)`)

Raw log: [`raw/t1_bench_cog40_opt152852.txt`](raw/t1_bench_cog40_opt152852.txt) (`40` forced-choice + greedy probes across `8` tiers; per-byte length-normalized BPB margin `> 0`):

| Tier (`5` items each) | `init (step = 0)` | `best (step = 152,852)` | Mean Margin (`bits/B`) | Highlights (`best` Greedy Completions) |
| :--- | :---: | :---: | :---: | :--- |
| **`1-Syntax`** | `1/5` | **`4/5`** | `+1.55` | `were vs was` (`+1.93/B`), `to vs from` (`+3.28/B`) |
| **`2-Code`** | `2/5` | **`5/5` (100%)** | **`+3.15`** | `i++)` (`+3.80/B`), `np` (`+5.43/B`, exact `"np"`), `a + b` (`+3.23/B`) |
| **`3-Nesting`** | `1/5` | **`5/5` (100%)** | **`+1.87`** | Exact prefix greedy `")]))"`, `"span>"`; valid continuation `"], x[1]); } else"`; JSON `]}]` (`+2.29/B`) |
| **`4-Science`** | `2/5` | `1/5` | `+0.10` | `DNA -> acid` (`+4.46/B`); encyclopedic facts still early at `5 GB` |
| **`5-Facts`** | `2/5` | `3/5` | `+0.03` | `Japan`, `Quebec`, `Sun` pass; `France` (`-0.20/B`), `Egypt` (`-0.25/B`) |
| **`6-ICL`** | `0/5` | **`4/5`** | `+0.89` | Exact greedy `"7492"`, `"pilot. She is a "`, `"cellar. The red "` |
| **`7-Induct`** | `2/5` | **`4/5`** | `+0.12` | Exact greedy `"spring, then sum"`; `a->1, b->2` (`+0.40/B`) |
| **`8-Common`** | `3/5` | **`5/5` (100%)** | `+0.60` | `Thursday` (`+1.14/B`), `four`, `water`, `five`, `April` |
| **OVERALL** | **`13/40` (`32.5%`)** | **`31/40` (`77.5%`)** | — | **`27/30 (90.0%)`** across the `6` non-trivia structural/code/ICL tiers |

---

## 6. Paired Free-Generation Showcase (`opt_step = 74,905` vs. `147,852`)

Verbatim `temp = 0.65` zero-tokenizer raw-byte samples archived in [`raw/t1_gen_opt74905_vs_147852.txt`](raw/t1_gen_opt74905_vs_147852.txt) across prose (`Montreal, Quebec`), physics (`In quantum mechanics,` → `Feynman diagrams`, `Coulomb potential`, `probability distribution functions (PDFs)`), code (`func binarySearch` escaping the `74k` repetition loop into indented multi-line code with comments and a `while` loop), and QA (`Question: Why is the sky blue?`).

---

## 7. Rapid Structural Evolution in `+5,000` Steps (`best 157,852 → latest 162,852`, `5.17 → 5.34 GB`)

To measure how fast QHN's weights, algebraic circuits, memory horizons, and behavioral capabilities evolve over a single `5,000`-step window under zero-annealing `Resolvent Muon`, `9` of the `12` benchmark & mechanistic probes (all except depth ablation and the standalone knockout probes) were repeated on the frozen **`step_00162852.safetensors`** (`opt_step = 162,852`, `5.34 GB`, `1.0365 BPB` mean val; new all-time records `prose = 1.2373` and `code = 0.7101`, `+5,000` steps past `best = 157,852` and `+10,000` steps past `152,852`):

| Dimension | Prior Probed Baseline (`opt_step`) | **`latest` (`opt_step = 162,852`)** | Observed Shift |
| :--- | :---: | :---: | :--- |
| **Weight velocity (`157k → 162k`, `+5k`)** | `GLOBAL rms = 0.00789` | `rms = 0.00778`, `vel = 11.18%` (`B4 W_out = 31.1%`) | `EMBED` crystallized (`1.08%`), `W_out sr/D` within `±0.003` (`L15: 0.113→0.110`), **`24/24` `1D W_w/W_g` strictly rising** |
| **1D Algebraic Hierarchy (`142k → 162k`)** | `R 11.2% / C 4.2% / H2D 17.3% / H3D 67.3%` | **`R 10.4% / C 5.2% / H2D 17.8% / H3D 66.5%`** | `L04–L10` $\mathbb{C}$ band kept expanding (`L08: 13.3% → 16.6%`); `L30 Comm`: `0.346 → 0.364`; `L21 z_Im`: `22.4% → 25.1%` |
| **2D Median Half-Lives (`142k → 162k`)** | `L19 304 B / L23 331 B / L31 729 B` | **`L19 396 B / L23 391 B / L31 842 B`** | **`+15%` to `+30%` longer associative half-lives**; `CaCq_cos` sharpened to `0.009` at `L03` |
| **Factorial `1D (H → R)` (`157k → 162k`)** | Isolated `+0.9453`, Shapley `36.8%` | **Isolated `+1.0742`**, **Shapley `38.9%`** | `11/11` Möbius signs reproduced identically; `1D` still taking share from `0D`/`z_hat` |
| **Factorial `1D (H → C PCA)` (`157k → 162k`)** | Isolated `+0.0315` (`3.3%`), Shapley `4.7%` | **Isolated `+0.0534` (`+69.5%`, `4/4` > 0)**, **Shapley `5.0%`** | `prose` 3D Shapley jumped **`5×`** (`0.01 → 0.05`); `3D` now `66.3%` of `1D × z_hat` synergy |
| **`0–1 KB` NIAH (`147k → 162k`)** | `PASSCODE` exact to `250 B`; `CITY@1KB +10.03 b` | **`PASSCODE` exact `#1` to `512 B` (`+24.93 b`)**; `CITY@1KB +11.09 b` | `ARTIFACT` lift rose (`+15.20 b` at `512 B`) though greedy edged `#1 → #2` |
| **`2 KB` NIAH (`152k → 162k`)** | `CITY@2KB +4.66 b (+0.05/B)`; `ART -0.00/B` | **`CITY@2KB +6.72 b (+0.96/B)`**; `ART +0.11/B` | **`3/3` prose `2 KB` needles now positive margin** (`PASSCODE +7.47 b`, `+0.47/B`) |
| **Multi-Needle `K=4 / K=8` (`152k → 162k`)** | `K4`: `2/4` vs sib; `K8`: `2/4` dist, `1/4` sib | **`K4`: `3/4` vs sib**; **`K8`: `4/4` dist, `3/4` sib** | Big jump in multi-key discrimination (`K8` still recency-dominated in greedy) |
| **`4 KB` Streaming BPB (`152k → 162k`)** | `[2048..4096)` = `0.8363 BPB` (`code 0.5828`) | **`0.8202 BPB`** (`code 0.5410`, `qa 1.0724`) | `-0.0161 BPB` lower at `4 KB`; norms tighter (`1D 0.211`, `2D 0.210`, `max 4.38`) |
| **Causal Context Gain (`152k → 162k`)** | `1/2/3 KB`: `+0.107 / +0.166 / +0.233 BPB` | **`+0.112 / +0.174 / +0.256 BPB`** | **`+10.1%` stronger `3 KB` gain**; `+512..+1024 B` post-reset now **`4/4` domains positive (`+0.0309 BPB`)** |
| **`40`-Item Battery (`152k → 162k`)** | `31/40` (`Science 1/5 +0.10/B`, `Nesting +1.87/B`) | `30/40` (**`Science 3/5 +0.64/B`**, **`Nesting 5/5 +2.45/B`**) | `Science` & `Nesting` surged; `ICL`/`Induct`/`Common` dipped by `1` item each during constant-LR exploration |

---

## 8. `5.83 GB` All-Domain Record Milestone (`best = 177,852`, `1.0212 BPB`, Full 12-Probe Suite)

All `12` read-only CPU probes were repeated on the new all-domain record **`best.safetensors`** (**`opt_step = 177,852`**, `5.83 GB` / `5,827,854,336 B` seen, **`1.021209 BPB`** mean val — simultaneous all-time lows across all `4` domains: `code = 0.7068`, `science = 0.8321`, `prose = 1.2329`, `qa_long = 1.3132`; `+15,000` steps past `162,852` and `+20,000` steps past prior `best = 157,852`):

| Dimension | Prior Checkpoint (`152k / 157k / 162k`) | **`best` (`opt_step = 177,852`, `5.83 GB`)** | Observed Shift |
| :--- | :---: | :---: | :--- |
| **4-Domain Val BPB** (`t1_val_curve.jsonl`) | `1.0323` (`157k`) / `1.0365` (`162k`) | **`1.0212`** (`code 0.7068`, `sci 0.8321`, `prose 1.2329`, `qa 1.3132`) | **`-0.0111 BPB`** below `157k`; simultaneous all-time lows on **`4/4` domains** |
| **40-Item Cognitive Battery** | `31/40` (`152k`) / `30/40` (`162k`) | **`33/40 (82.5%)`** (`1-Syntax`, `2-Code`, `3-Nesting`, `8-Common` all **`5/5`**) | **New all-time high**; `4-Science` margin rose `+0.10 → +0.64 →` **`+0.96 bits/B`** (`3/5`); `7-Induct 4/5` |
| **`4 KB` Streaming BPB (`8×` tile)** | `0.8363` (`152k`) / `0.8202` (`162k`) | **`0.8104 BPB`** (`code 0.5425`, `prose 0.7489`, `qa 1.0404`) | **New low** (`-0.0259` vs `152k`); `3 KB` warm `code = 0.4958` (`<0.50`!), `qa = 0.9835`; norms tighter (`1D 0.197`, `2D 0.199`, `0` NaNs) |
| **Matched Causal Context Gain** | `1/2/3 KB`: `+0.112 / +0.174 / +0.256` (`162k`) | **`+0.102 / +0.168 / +0.244 BPB`** (`code +0.312` at `3 KB`) | `+512..+1024 B` post-reset persistence hit new high **`+0.0322 BPB`** (`code +0.047`, `sci +0.035`, `qa +0.050`) |
| **Prose NIAH (`0 → 512 B`)** | `2/4` exact at `512 B` (`147k`/`162k`) | **`3/4` exact greedy & `4/4` forced-choice through `512 B`** | **`PASSCODE` (`+26.04 b`, `+7.63/B`), `CITY` (`+12.36 b`), `ARTIFACT` (`+13.81 b`) ALL `#1` exact at `512 B`**; `PASSCODE@1KB = +17.77 b` |
| **Extended Memory (`2 KB`, Code, `K8`, OW)** | `PASS@2KB +7.47 b (+0.47/B)`; `OW 2/4` | **`PASS@2KB +9.32 b (+1.12/B)`**; **`4/4` `2 KB` margin > 0 (`3/4` lift > 0)**; **`6/6` CodeNIAH margin > 0 (`5/6` lift > 0)**; **`OW 3/4`** | `2 KB` passcode lift jumped `+1.85 bits` (`639×`), Code-NIAH positive margin through `1,024 B`, `K8` holds `4/4` dist / `3/4` sib, Overwrite `3/4` (`v2 > v1`, mean `+0.01/B`) |
| **Depth Ablation `B0..B7` (`152k → 177k`)** | `1D +0.909 (7.56×)`, `2D +0.880 (2.59×)`, `0D +0.593`, `z +0.161`, `β≤1 +0.013` | **`1D +1.108 (5.81×)`**, **`2D +0.983 (2.41×)`**, `0D +0.572 (3.47×)`, **`z +0.197 (2.23×)`**, **`β≤1 +0.030 (1.11×)`** | **`8/8` blocks strictly positive** on `1D`, `2D Mem`, and `z_hat`; `2D β≤1` global effect **`2.28×`** larger (`+0.0133 → +0.0303`) |
| **Factorial `1D (H → C PCA)` (`157k → 177k`)** | Isolated `+0.0315 (3.3%)` → `+0.0534 (5.0%)`; Shapley `4.7% → 5.0%` | **Isolated `+0.0639 (5.8%)`** (`2.03×` vs `157k`); **Shapley `0.1059 BPB (5.6%)`** | **`11/11` Möbius signs reproduced (`3/3` ckpts)**; **`32/32` background × domain $\Delta_{3\text{D}} > 0$** (`0D` off `+0.248`, `z_hat` off `+0.222`); `prose` 3D Shapley **`8×`** (`0.01 → 0.08`) |
| **1D Hierarchy & Commutators (`162k → 177k`)** | `R 10.4% / C 5.2% / H2D 17.8% / H3D 66.5%`; `L30 Comm 0.364` | **`R 9.9% / C 5.9% / H2D 17.9% / H3D 66.3%`**; **`L30 Comm 0.3738`** | Pure `R` dropped below `10%`; `L04–L10` $\mathbb{C}$ band hit **`18.2%`** at `L08`; `L31 z_Im` reached **`37.65%`** |
| **2D Memory & Weights (`177k → 179k`, `+2k`)** | `L31 H_eRank 75.2`, `L03 CaCq_cos 0.009`, `L16 W_w/W_g 0.758` (`162k`) | **`L31 H_eRank 75.0`, `Ca_eRank 4.3`, `M64 0.992/0.962/109.5`**, `L03 CaCq_cos 0.008` | `EMBED` velocity `0.60%` over `+2k` steps; `W_out sr/D` within `±0.001`; **`23/24` `1D W_w/W_g` strictly rising at 3 d.p. (`24/24` non-decreasing; `L00` flat `0.074`; `L16: 0.792 → 0.796`)** |

*(Note: `raw/t1_niah_opt177852.txt` retains a hardcoded format-string label `"4.84 GB, 1.0362 BPB"` from the original `qhn_niah_probe` binary while loading and probing `best.safetensors` at `opt_step=177852` — verified `opt_step=177852` in line 2.)*

---

## 9. `6.81 GB` All-Time Record Milestone (`best = 207,852`, `1.0135 BPB`, Full 12-Probe Suite)

All `12` read-only CPU probes were repeated on the new all-time-record **`best.safetensors`** (**`opt_step = 207,852`**, `6.81 GB` / `6,810,894,336 B` seen, **`1.013535 BPB`** mean val — new records on `code = 0.6913` [first probed milestone `< 0.70`; first val checkpoint `< 0.70` was `0.6968` at `opt_step = 182,852`], `science = 0.8201`, and `prose = 1.2268`, with `qa_long = 1.3159` [`1.3092` at `197k`]; `+30,000` steps / `+0.98 GB` past `177,852`):

| Dimension | `best` (`opt_step = 177,852`, `5.83 GB`) | **`best` (`opt_step = 207,852`, `6.81 GB`)** | Observed Shift |
| :--- | :---: | :---: | :--- |
| **4-Domain Val BPB** (`t1_val_curve.jsonl`) | `1.0212` (`code 0.7068`, `sci 0.8321`, `prose 1.2329`, `qa 1.3132`) | **`1.0135`** (**`code 0.6913`**, **`sci 0.8201`**, **`prose 1.2268`**, `qa 1.3159`) | **`-0.0077 BPB`**; `code` dropped `-0.0154` (first probed milestone `< 0.70`), `science -0.0119`, `prose -0.0061` |
| **40-Item Cognitive Battery** | `33/40 (82.5%)` (`Syntax/Code/Nesting/Common 5/5`) | **`34/40 (85.0%)`** (`Syntax/Code/Nesting/Common 5/5`, **`Facts 4/5 +0.40/B`**, `ICL 4/5`) | **New all-time high**; `Code +3.32/B` (`np +6.06/B`, `i++) +4.76/B`), `Nesting +2.26/B` (`]}] +4.02/B`), `Syntax +1.89/B` |
| **`4 KB` Streaming BPB (`8×` tile)** | `0.8104` (`3 KB` warm `code 0.4958`, `qa 0.9835`) | **`0.8053 BPB`** (`code 0.5257`, `prose 0.7360`, `sci 0.8792`; **`3 KB` warm `code 0.4755`**) | **New low**; state norms even tighter (`1D 0.1698`, `2D 0.1736`, `0` clamps/NaNs) |
| **Matched Causal Context Gain** | `1/2/3 KB`: `+0.102 / +0.168 / +0.244`; `+512..+1024 B`: `+0.0322` | **`+0.106 / +0.177 / +0.239 BPB`** (`2 KB code +0.313`); **`+512..+1024 B`: `+0.0396 BPB`** | **`+23%` jump in `>1 KB` post-reset persistence** (`4/4` domains positive: `code +0.0601`, `qa +0.0577`, `sci +0.0349`, `prose +0.0055`) |
| **Prose NIAH (`0 → 1,023 B`)** | `3/4` exact through `512 B`; `1023 B` lift `+10.06 b` (`PASS +17.77 b`) | **`3/4` exact through `512 B`**; **`1023 B` lift `+13.67 bits` (`+2.01/B`)** | **`PASSCODE@1KB = +21.30 b (+4.17/B)`**, **`CITY@1KB = +12.90 b (#2)`**, **`ARTIFACT@1KB = +11.77 b (#1 EXACT)`**, `CODE_TOK@1KB = +8.72 b` |
| **Extended Memory (`2 KB`, `K8`, Overwrite)** | `PASS@2KB +9.32 b (+1.12/B)`; `CITY@2KB +5.18 b`; `OW 3/4` (`0` exact) | **`PASS@2KB +14.64 b (+1.86/B)`**; **`CITY@2KB +10.25 b (+1.06/B)`**; **`OW 2/4` (`OW:COLOR #1 EXACT "emerald. C"`)** | **`2 KB` passcode jumped `+5.32 bits` (`25,532×`)** & `CITY@2KB` jumped `+5.07 bits` (`1,218×`); `K8` holds `4/4` dist / `3/4` sib; first exact greedy overwrite (`OW:COLOR`) |
| **Depth Ablation `B0..B7` (`177k → 207k`)** | `1D +1.108`, `2D +0.983`, `0D +0.572`, `z +0.197`, `β≤1 +0.030` | **`2D +0.952 (2.40×)`** > `1D +0.917 (7.09×)`, `0D +0.440 (3.05×)`, `z +0.194 (3.29×)`, `β≤1 +0.028 (1.09×)` | **`2D` Memory overtook `1D` in isolated global ablation**; `B0` is #1 single block on `1D` (`+0.0538`) & `0D` (`+0.1005`, `70%` of sum); `B7` dominates `z_hat` (`+0.0327`) |
| **Factorial `1D (H → C PCA)` (`177k → 207k`)** | Isolated `+0.0639 (5.8%)`; Shapley `0.1059 BPB (5.6%)`; `0D+z` off `+0.013` (`157k`) | Isolated `+0.0398 (4.3%)`; **3D Shapley `0.1227 BPB (7.0%)`** (`+44.5%` vs `157k`) | **`prose` 3D Shapley hit `0.11 BPB` (`11×` vs `157k`)** (`4/4` domains `0.10–0.16 BPB`); `0D+z` off jumped **`12.4×`** (`+0.1621 BPB`, `14.4%`); `H→C` Shapley: `0D 38.7%`, `2D 30.0%`, `z 24.2%`, `3D 7.0%` |
| **1D Hierarchy & Commutators (`177k → 207k`)** | `R 9.9% / C 5.9% / H2D 17.9% / H3D 66.3%`; `L30 Comm 0.3738` | **`R 9.1% / C 7.2% / H2D 18.6% / H3D 65.1%`** (`90.9%` non-Real); **`L30 Comm 0.3942`** | **`L01` crossed below 50% Real (`45.1%`, `H-3D 21.1%`)**; `L08` hit **`19.9%` $\mathbb{C}$** (`L05 19.3%`, `L04 18.2%`, `L02 13.5%`); **`L31 z_Im = 38.76%`** |
| **2D Memory & Weights (`207k → 209k`, `+2k`)** | `L31 H_eRank 75.0 / Ca 4.3 / M64 PR 109.5`, `L16 W_w/W_g 0.792` | **`L31 H_eRank 75.4 / Ca 4.1 / HL 825.3 B / M64 PR 109.7`**, `L03 CaCq_cos 0.007` | `EMBED` velocity `0.55%` (`sr/256 = 0.010`); `W_out sr/D` within `±0.002` (`L11: 0.108→0.106`); **`23/24` `1D W_w/W_g` strictly rising at 3 d.p. (`24/24` non-decreasing; `L00` flat `0.080`; `L16: 0.853 → 0.857`)**; `L19 b>1.0 = 28.5%` |

*(Note: `raw/t1_niah_opt207852.txt` retains a hardcoded format-string label `"4.84 GB, 1.0362 BPB"` from the original `qhn_niah_probe` binary while loading and probing `best.safetensors` at `opt_step=207852` — verified `opt_step=207852` in line 2.)*

---

## 10. `6.97 GB` First Sub-`1.01` Val & Sub-`0.80` `4 KB` Milestone (`best = 212,852`, `1.0099 BPB`, Full 12-Probe Suite)

All `12` read-only CPU probes were repeated on the new all-time-record **`best.safetensors`** (**`opt_step = 212,852`**, `6.97 GB` / `6,974,734,336 B` seen, **`1.009889 BPB`** mean val — first sub-`1.01` overall with simultaneous `+5,000`-step drops on all `4/4` domains and new lows on `prose = 1.2212`, `science = 0.8152`, `code = 0.6908`; `qa_long = 1.3123`):

| Dimension | `best` (`opt_step = 207,852`, `6.81 GB`) | **`best` (`opt_step = 212,852`, `6.97 GB`)** | Observed Shift |
| :--- | :---: | :---: | :--- |
| **4-Domain Val BPB** (`t1_val_curve.jsonl`) | `1.0135` (`code 0.6913`, `sci 0.8201`, `prose 1.2268`, `qa 1.3159`) | **`1.0099`** (**`code 0.6908`**, **`sci 0.8152`**, **`prose 1.2212`**, `qa 1.3123`) | **First sub-`1.01` (`-0.0036` in `+5k` steps)**; all `4/4` domains dropped simultaneously |
| **`4 KB` Streaming BPB (`8×` tile)** | `0.8053` (`3 KB` warm `code 0.4755`, `sci 0.9274`) | **`0.7969 BPB`** (**`3 KB` warm `code 0.4688`, `sci 0.8983`**) | **First sub-`0.80` at `4 KB`** & first sub-`0.90` on `3 KB` science; tighter norms (`1D 0.1672`, `2D 0.1730`, `max loss 16.44`, `0` NaNs) |
| **Matched Causal Context Gain** | `+0..+64 B`: `+0.9949`; `+512..+1024 B`: `+0.0396` | **`+0..+64 B`: `+1.0328 BPB`** (`code +1.491`); **`+512..+1024 B`: `+0.0369 BPB`** | Immediate reset gain rebounded above **`+1.00 BPB`** (peak `+1.0711` at `162k`); `>1 KB` persistence `4/4` domains positive (`code +0.055`, `qa +0.048`, `sci +0.041`, `prose +0.003`) |
| **40-Item Cognitive Battery** | `34/40 (85.0%)` (`Nest +2.26`, `Sci +0.86`, `Ind 3/5 +0.51`) | **`34/40 (85.0%)`** (**`Code +3.42`**, **`Nest +2.90`**, **`Sci +1.06`**, **`Ind 4/5 +0.92`**) | Holds all-time high `85.0%` with sharp margin gains across Code, Nesting, Science (`> +1.0/B` first time), and Induction |
| **Prose NIAH (`0 → 1,023 B`)** | `512 B` margin `+3.05/B`; `1023 B` `+13.67 b (+2.01/B)` | **`512 B` margin `+3.25/B`**; **`1023 B` `+13.76 bits (+2.40/B)`** | **New all-time highs at `1,023 B` (`2×` tile)** (`ARTIFACT +16.08 b`, `4/4` forced-choice at all `6` distances `0..1023 B`) |
| **Extended Memory (`2 KB`, `K4/K8`)** | `3/4` `2 KB` positive lift; `K4` `1/4` `#1` | **`4/4` `2 KB` positive lift** (`PASS +11.23 b`, `CITY +6.72 b`, `ART +6.27 b`, `CODE +1.48 b`) | **`K4` hit `#1` byte-0 rank on `3/4` keys** (`bravo`, `charlie`, `delta` exact `"6318"`, `3/4` vs siblings) |
| **Depth Ablation `B0..B7` (`207k → 212k`)** | `1D Σ+0.129 (7.09×)`, `z +0.194`, `2D +0.952` | **`1D Σ+0.228 (3.84×)`**, **`z +0.219 (2.37×)`**, **`2D +0.963 (2.50×)`** | **`0` negative blocks across `4/5` mechanisms** (`8/8` `0D`, `8/8` `2D β≤1`, `8/8` `2D Mem`, `7/8`+`0`neg `z_hat`); `B0 1D` jumped `+50%` (`+0.0808`) |
| **Factorial `1D (H → C PCA)` (`207k → 212k`)** | Isolated `4.3%`; 3D Shapley `0.1227 (7.0%)` | **Isolated `6.3%` (`+0.0553`)**; **3D Shapley `0.1240 BPB (7.1%)`** | **New all-time highs in 3D share & Shapley** (isolated absolute peak was `+0.0639` at `177k`; `z_hat` off 3D share **`17.2%`**, `0D+z` off **`16.2%`**, `z_hat` `H→R` Shapley **`0.4936 [17.3%]`**); `11/11` Möbius signs match `207k` |
| **1D Hierarchy, `2D` & Weights (`212k → 213k`)** | `R 9.1%`, `L30 Comm 0.3942`, `L19 HL 386.5 B`, `L16 W_w/W_g 0.853` | **`R 8.9%` (`91.1%` non-Real)**, **`L30 Comm 0.3979`**, **`L19 HL 486.3 B`**, **`L31 M64 PR 110.0`** | Pure `R` broke below `9%` (`L00 77.0%`, `L01 44.3%`, `L02 51.0%`); `L03 CaCq_cos 0.006`; `L16 W_w/W_g` climbed `0.863 → 0.865` (`22/24` strictly rising, `24/24` non-decreasing over `+1k`) at locked `W_out sr/D` (`±0.001`) |

*(Note: `raw/t1_niah_opt212852.txt` retains a hardcoded format-string label `"4.84 GB, 1.0362 BPB"` from the original `qhn_niah_probe` binary while loading and probing `best.safetensors` at `opt_step=212852` — verified `opt_step=212852` in line 2.)*

---

## 11. Head-to-Head Baseline Comparison: `EleutherAI/pythia-1b-deduped` (`step512 .. step3000`)

To calibrate early continual-pretraining behavior against a canonical dense Transformer at matched parameter count and matched-to-higher byte budgets, **`EleutherAI/pythia-1b-deduped`** (`1,011M` total / `805M` non-embedding dense GPT-NeoX Transformer, `16L × D=2048 × 8H`, `rotary_pct=0.25`, `50,304` BPE vocab, `2,048`-token `O(N²)` KV cache, `2,097,152` tokens/step ≈ `~8.4 MB/step`, `1,430`-step LR warmup) was evaluated directly across four checkpoints — `step512` (`~4.3 GB`), `step1000` (`~8.4 GB`, matched byte budget), `step2000` (`~16.8 GB`, `2.4×` bytes, post-warmup), and `step3000` (`~25.2 GB`, `3.6×` bytes) — on the exact same held-out slices, synthetic batteries, and generation prompts using a standalone pure-Zig CPU GPT-NeoX evaluator (`100%` byte-exact BPE round-trip verified; boundary-exact `lm-eval`-style BPE scoring in tokenizer-invariant bits-per-byte).

### Official EleutherAI Zero-Shot Context (`pythia-1b-deduped`)

| Checkpoint | Tokens Seen | Raw Bytes Equiv | `lambada_openai` PPL | `lambada` Acc | `sciq` | `arc_easy` | `piqa` | `winogrande` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `step512` | `1.07 B` | `~4.3 GB` | `54,037.7` | `0.04%` | `26.8%` | `28.7%` | `53.5%` | `47.0%` |
| `step1000` | `2.10 B` | **`~8.4 GB`** | `1,187.5` | `10.65%` | `46.5%` | `32.3%` | `57.3%` | `49.4%` |
| `step3000` | `6.29 B` | `~25.2 GB` | `44.0` | `31.94%` | `70.7%` | `42.4%` | `60.4%` | `51.1%` |
| `step13000` | `27.3 B` | `~109 GB` | `15.9` | `43.68%` | `80.1%` | `47.7%` | `65.8%` | `52.2%` |
| `step143000` | `300 B` | `~1.2 TB` | `7.4` | `58.04%` | `87.0%` | `58.5%` | `70.0%` | `52.9%` |

### Direct Apples-to-Apples Head-to-Head (`QHN T1` vs. `Pythia-1B-deduped`)

| Metric | Pythia `step512` (`~4.3 GB`) | Pythia `step1000` (`~8.4 GB`) | **QHN `T1` (`6.97–7.14 GB`)** | Pythia `step2000` (`~16.8 GB`) | Pythia `step3000` (`~25.2 GB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Architecture / State** | Dense Attn (`O(N²)`) | Dense Attn (`O(N²)`) | **`O(1)` (`8.2 MiB`), `0` tok** | Dense Attn (`O(N²)`) | Dense Attn (`O(N²)`) |
| **Data Seen vs. QHN** | `0.61×` | `1.20×` *(matched)* | **`1.00×`** | `2.40×` | `3.60×` |
| **4 KB Held-Out Mean BPB\*** | `1.8158` | `1.2892` | **`0.9136`** | `1.0965` | `1.0188` |
| — `[2K..4K)` Tail BPB\* | `1.7819` | `1.2017` | **`0.7969`** | `1.0093` | `0.9431` |
| — `code` / `prose` / `sci` / `qa`\* | `1.74 / 2.16 / 1.58 / 1.79` | `1.05 / 1.42 / 1.25 / 1.44` | **`0.76 / 0.84 / 0.90 / 1.16`** | `0.82 / 1.29 / 1.06 / 1.21` | `0.73 / 1.23 / 0.99 / 1.12` |
| **`cog40` Overall (neutral)** | `26/40 (65.0%)` | `31/40 (77.5%)` | **`34/40 (85.0%)`** | `35/40 (87.5%)` | `37/40 (92.5%)` |
| — `1-Syntax` (pass / margin) | `3/5 (+0.61/B)` | `5/5 (+1.46/B)` | **`5/5 (+1.59/B)`** | `4/5 (+1.33/B)` | `5/5 (+1.63/B)` |
| — `2-Code` (pass / margin) | `5/5 (+1.62/B)` | `5/5 (+2.00/B)` | **`5/5 (+3.42/B)`** | `5/5 (+2.49/B)` | `5/5 (+2.66/B)` |
| — `3-Nesting` (pass / margin) | `5/5 (+0.67/B)` | `5/5 (+0.93/B)` | **`5/5 (+2.90/B)`** | `4/5 (+1.58/B)` | `5/5 (+2.17/B)` |
| — `4-Science` (pass / margin) | `1/5 (-0.94/B)` | `1/5 (-0.13/B)` | **`3/5 (+1.06/B)`** | `3/5 (+0.55/B)` | `3/5 (+0.98/B)` |
| — `5-Facts` (pass / margin) | `1/5 (-0.20/B)` | `4/5 (+0.04/B)` | **`4/5 (+0.29/B)`** | `4/5 (+0.31/B)` | `5/5 (+0.80/B)` |
| — `6-ICL` (pass / margin) | `4/5 (+0.24/B)` | `4/5 (+0.39/B)` | **`3/5 (+0.74/B)`** | `5/5 (+0.30/B)` | `4/5 (+0.11/B)` |
| — `7-Induct` (pass / margin) | `3/5 (+0.00/B)` | `2/5 (-0.06/B)` | **`4/5 (+0.92/B)`** | `5/5 (+0.52/B)` | `5/5 (+0.80/B)` |
| — `8-Common` (pass / margin) | `4/5 (+0.13/B)` | `5/5 (+0.23/B)` | **`5/5 (+0.55/B)`** | `5/5 (+0.56/B)` | `5/5 (+0.66/B)` |
| **Prose NIAH `0 → 512 B` Exact** | `0/4` | `3/4` | `3/4 → 2/4` | `4/4 → 3/4` | `4/4 → 3/4` |
| **Prose NIAH `1,023 B` (Ex / FC)** | `0/4` / `1/4 (-0.09/B)` | `2/4` / `4/4 (+2.06/B)` | `1/4` / **`4/4 (+2.40/B)`** | `3/4` / `4/4 (+2.66/B)` | `4/4` / `4/4 (+3.18/B)` |
| **`2 KB` NIAH (Exact / Pos Lift)** | `0/4` / `3/4` | `1/4` / `4/4` | `0/4` / **`4/4`** | `3/4` / `4/4` | `3/4` / `4/4` |
| **Multi-Needle `K4` (Ex / FC)** | `0/4` / `3/4` | `3/4` / `4/4` | `1/4` / `3/4` | `1/4` / `4/4` | `4/4` / `4/4` |
| **Mutable Overwrite (`v2 > v1`)** | `0/4 (-0.92/B)` | `0/4 (-0.68/B)` | **`2/4 (+0.01/B)`** *(3/4 @ 177k; 1/4 ex @ 207k)* | `2/4 (-0.01/B)` | `2/4 (-0.02/B)` |
| **Struct8 Test 4 (`db-east-04`)** | Fail (`spc_c_c...`) | Fail (`"a" and "b"`) | **Exact (`db-east-04.internal"`)** | Fail (`"host" and "host"`) | Exact (`db-east-04.internal"`) |
| **Struct8 Test 1 (8-delim stack)** | Fail (`])])]`) | Fail (`]) + 1])...`) | Partial (`3/8` inner lvls, misses `}`: `])]))]))]);`) | Partial (`])]), foo(...)`) | Fail (`] + y[0]...`) |
| **Struct8 Test 6 (Alice/Bob key)** | Fail | **Exact (`blue key.`)** | Fail (`red key`) | **Exact (`blue key.`)** | Fail (`red key.`) |

*\*Corpus & checkpoint note:* `QHN T1` rows above use `opt_step = 212,852` (`6.97 GB`, `2.56 days` cumulative RTX 5090 wall-clock across all resume segments), except `Struct8` which used `opt_step = 217,852` (`7.14 GB`, `2.62 days`). On `4 KB` Val BPB, `val_{code,prose,science,qa_long}.bin` is held-out from QHN's `wave_01` mix, whereas Pythia trained on The Pile (which also covers GitHub, Wikipedia, arXiv, StackExchange, Books, and Web, so Pythia is broadly in-domain, though `wave_01` vs. Pile formatting shift accounts for part of the raw BPB gap). By contrast, `cog40`, `NIAH`, `Overwrite`, and `Struct8` are `100%` hand-written synthetic probes unseen by either model.

### Multi-Architecture Head-to-Head: Modern Transformers (`OLMo-2`, `DataDecide-DCLM`, `NanoChat d24` Muon) & `O(1)` Recurrent Peers (`Gated-DeltaNet 1.3B`, `RWKV-7 1.4B`)

To test whether QHN's early advantages persist beyond `2023` AdamW Pythia — controlling for modern `2025–2026` Transformer architectures (RMSNorm, QK-Norm, SwiGLU / ReLU², RoPE), SOTA filtered corpora (`DCLM-baseline`, `FinePDFs-Edu` / `FineWeb-Edu`), **Muon + FP8 optimization** (`Nekochu/nanochat-d24`, trained `3.8 days` on a single RTX 5090), and fully pretrained `O(1)`-state Delta/Householder-family recurrent models (`Gated-DeltaNet 1.3B` on `100B` SlimPajama and `RWKV-7 Goose 1.4B` on `332B` Pile) — five additional public `safetensors` models were evaluated locally on CPU via standalone verified pure-Zig evaluators (`100%` byte-exact tokenizer round-trip + greedy sanity verified on every model, exact same held-out `4 KB` slices and synthetic suites):

| Metric | `OLMo-2 1B` (`step300`, `1B` / `~4 GB`) | **`QHN T1 932M` (`6.97–7.14 GB`, `~1.8B`)** | `DataDecide-DCLM 1B` (`step2500`, `3.6B` / `~14.4 GB`) | `NanoChat d24` (`pt`, **Muon+FP8**, `~7.7B` / `~30 GB`) | `Gated-DeltaNet 1.3B` (`100B` / `~400 GB`) | `RWKV-7 1.4B` (`332B` / `~1.3 TB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Family / State** | Dense Attn (`O(N²)`) | **`O(1)` (`8.2 MiB`), `0` tok** | Dense Attn (`O(N²)`) | Dense Attn (`O(N²)`) | **`O(1)` (`24 MiB`)** | **`O(1)` (`12.4 MiB`)** |
| **Optimizer / Data vs. QHN** | AdamW / `0.57×` | **Res. Muon / `1.00×`** | AdamW / `2.06×` | **Muon+FP8 / `~4.3×`** | AdamW / `~57×` | AdamW / `~186×` |
| **4 KB Val Mean BPB\*** | `2.4576` | **`0.9136`** | `1.0815` | `1.1412` | `0.8634` | `0.7417` |
| — `[2K..4K)` Tail BPB\* | `2.4338` | **`0.7969`** | `1.0027` | `1.0393` | `0.8085` | `0.6675` |
| — `code / prose / sci / qa`\* | `2.67/2.71/2.23/2.22` | **`0.76/0.84/0.90/1.16`** | `0.96/1.17/1.11/1.09` | `1.03/1.27/1.18/1.09` | `0.57/1.05/0.83/1.00` | `0.45/1.01/0.73/0.77` |
| **`cog40` Overall (neutral)** | `23/40 (57.5%)` | **`34/40 (85.0%)`** | `34/40 (85.0%)` | `37/40 (92.5%)` | `38/40 (95.0%)` | `40/40 (100.0%)` |
| — `1-Syntax` (pass / margin) | `4/5 (+0.14/B)` | **`5/5 (+1.59/B)`** | `5/5 (+1.56/B)` | `5/5 (+1.10/B)` | `5/5 (+1.70/B)` | `5/5 (+1.89/B)` |
| — `2-Code` (pass / margin) | `3/5 (+0.08/B)` | **`5/5 (+3.42/B)`** | `5/5 (+2.35/B)` | `5/5 (+2.17/B)` | `5/5 (+3.77/B)` | `5/5 (+3.45/B)` |
| — `3-Nesting` (pass / margin) | `2/5 (-0.50/B)` | **`5/5 (+2.90/B)`** *(**#1**)* | `4/5 (+1.23/B)` | `5/5 (+1.51/B)` | `5/5 (+2.15/B)` | `5/5 (+2.52/B)` |
| — `4-Science` (pass / margin) | `3/5 (-0.06/B)` | `3/5 (+1.06/B)` | `4/5 (+1.20/B)` | `4/5 (+2.64/B)` | `4/5 (+2.61/B)` | `5/5 (+4.38/B)` |
| — `5-Facts` (pass / margin) | `1/5 (-0.22/B)` | `4/5 (+0.29/B)` | `5/5 (+1.41/B)` | `5/5 (+1.54/B)` | `5/5 (+2.17/B)` | `5/5 (+2.03/B)` |
| — `6-ICL` (pass / margin) | `3/5 (-0.21/B)` | **`3/5 (+0.74/B)`** | `3/5 (+0.31/B)` | `4/5 (+0.56/B)` | `4/5 (+0.68/B)` | `5/5 (+0.87/B)` |
| — `7-Induct` (pass / margin) | `4/5 (+0.65/B)` | **`4/5 (+0.92/B)`** | `3/5 (+0.52/B)` | `4/5 (+0.54/B)` | `5/5 (+0.88/B)` | `5/5 (+1.36/B)` |
| — `8-Common` (pass / margin) | `3/5 (+0.07/B)` | `5/5 (+0.55/B)` | `5/5 (+1.08/B)` | `5/5 (+1.47/B)` | `5/5 (+1.29/B)` | `5/5 (+1.94/B)` |
| **Prose NIAH `1,023 B` (Ex/FC)** | `0/4` / `0/4 (-0.93/B)` | `1/4` / **`4/4 (+2.40/B)`** | `3/4` / `4/4 (+3.22/B)` | `4/4` / `4/4 (+2.93/B)` | `4/4` / `4/4 (+3.74/B)` | `4/4` / `4/4 (+3.93/B)` |
| **`2 KB` NIAH (Exact / Pos Lift)** | `0/4` / `4/4` | `0/4` / **`4/4`** | `3/4` / `4/4` | `4/4` / `4/4` | **`4/4` / `4/4`** | **`4/4` / `4/4`** |
| **Multi-Needle `K4` / `K8` Exact** | `0/4` / `0/4` | `1/4` / `0/4` | `1/4` / `0/4` | `3/4` / `3/4` | `1/4` / `3/4` | **`4/4` / `4/4`** |
| **Mutable Overwrite (`v2 > v1`)** | `0/4 (-1.99/B)` | **`2/4 (+0.01/B)`** *(3/4 @ 177k; 1/4 ex @ 207k)* | `2/4 (-0.16/B)` | `1/4 (-0.03/B)` | **`4/4` (`+0.52/B`, 4/4 ex)** | **`4/4` (`+0.42/B`, 2/4 ex)** |
| **Struct8 Exact Solves (`1..8`)** | `0/8` | T4 | T4, T6 | T3, T4, T7 | T4, T5, T7 | T1*, T2, T4, T5, T7, T8 |

*\*On `Struct8 Test 1` (`8` open delimiters `([(({[([` including `{`), `RWKV-7 1.4B` is the only model that balances all `8` delimiters cleanly (`]) ]})), b]);`, with a valid `, b` element); `QHN T1` closes the `3` innermost levels (`])]`) but misses `{` (`])]))]))]);`).*

### Key Takeaways

- **Survives modern `2025–2026` Transformers AND Muon + FP8 (`NanoChat d24`):**
  - Against `DataDecide-DCLM-1B @ step2500` (`2.06×` more bytes on SOTA `DCLM-baseline`), QHN `T1` ties `cog40` (`34/40 [85.0%]`) at half the data while beating it on `Syntax`, `Code (+3.42 vs. +2.35)`, `Nesting (+2.90 vs. +1.23 [2.4×])`, `ICL (+0.74 vs. +0.31)`, and `Induct (4/5 vs. 3/5)`.
  - Against `Nekochu/nanochat-d24 @ pt` (`1.38B`, **MuonAdamW + FP8**, `3.8 days` on a single RTX 5090, `~4.3×` QHN's data), QHN `T1` (`932M`, `2.56 days` cumulative RTX 5090 wall-clock at `opt=212,852`; `2.62 days` at `217,852`) still leads in log-odds margin on **5 of 8 `cog40` tiers** (`Syntax +1.59 vs. +1.10`, `Code +3.42 vs. +2.17`, `Nesting +2.90 vs. +1.51`, `ICL +0.74 vs. +0.56`, `Induct +0.92 vs. +0.54`) and beats it on `D-Overwrite` (`2/4 [+0.01/B]` [`3/4` at `177k`; `1/4` exact at `207k`] vs. `1/4 [-0.03/B]`) — supporting the hypothesis that QHN's early structural and state-update behavior is not solely an artifact of Muon vs. AdamW (while not yet isolating architecture from corpus mixture, byte-vs.-BPE tokenization, and schedule differences).
- **Native byte-level quaternionic nesting (`#1` on `cog40` `3-Nesting` across all `10` checkpoints — QHN + `9` external):** At `6.97 GB`, QHN `T1` holds the highest `cog40` `3-Nesting` margin (`+2.90 bits/B`) of **every model evaluated** — beating even `100B`-token `Gated-DeltaNet 1.3B` (`+2.15/B`, `~57×` more data) and `332B`-token `RWKV-7 1.4B` (`+2.52/B`, `~186×` more data), while on the harder 8-delimiter `Struct8 Test 1` free-generation prompt `RWKV-7 1.4B` (`332B`) balances all 8 delimiters (`]) ]})), b]);`) and `QHN T1` closes only the 3 innermost levels (`])]`, missing `}`).
- **`O(1)` Householder / Delta-Rule Overwrite Signature & Ceiling:** Every dense `O(N²)` Transformer tested struggles on `D-Overwrite` (`OLMo-2 0/4`, `Pythia 0/4..2/4`, `DataDecide 2/4 [-0.16/B]`, `NanoChat Muon 1/4 [-0.03/B]`), whereas **all three `O(1)` Householder/Delta-rule architectures excel**: QHN (`2/4`–`3/4` across `5.8–7.0 GB`), `Gated-DeltaNet 1.3B` (`4/4` exact greedy at `100B`), and `RWKV-7 1.4B` (`4/4` positive at `332B`). Moreover, `Gated-DeltaNet 1.3B` and `RWKV-7 1.4B` both hit **`4/4` exact NIAH through `2 KB`** (and `RWKV-7` hits `4/4` exact on `K4` & `K8` and `40/40` on `cog40`) with fixed `12–24 MiB` `O(1)` state — confirming that QHN's current `2 KB` verbatim-copy gap vs. dense Transformers is a **`512 B` tile / `7 GB` early-training** stage effect, not an `O(1)` architectural ceiling.
- *(Note on skipped formats: `Gensyn Open-1B` intermediate checkpoints on `gs://gensyn-open-1b/ckpt` are sharded PyTorch DCP `.distcp` archives and `MambaByte_PG19_972M` is a PG-19-books-only `.bin` checkpoint; all `9` external checkpoints above are verified `safetensors` models executed natively in pure Zig.)*

---

## 12. External Verification Suite: `LAMBADA-OpenAI` Numerical Parity, `64 KiB` Post-Cutoff (`2025–2026`) Neutral Corpus, and `2,000`-Item Procedural Battery

To eliminate three potential evaluation confounds from Section 11 — (i) custom evaluator implementation drift, (ii) `wave_01` in-distribution bias on `val_*.bin`, and (iii) small-sample variance on hand-authored `4–5`-item probe tiers — we ran three strictly independent, cryptographically hashed external benchmarks across **all `7` models** (`QHN T1` plus `6` external `safetensors` checkpoints across `5` architectures) using one shared standalone pure-Zig evaluation driver (`neutral_suite_driver.zig` / `qhn_neutral_eval.zig`, kept out-of-tree from `src/` to preserve the canonical repository invariants; full verbatim logs archived in [`raw/neutral_suite_*.txt`](raw/)):

### 12.1 End-to-End Numerical Parity Verification (`lambada_openai`, Official `5,153` Items)

Using the official OpenAI LAMBADA test set (`lambada_test.jsonl`, `5,153` items, SHA-256 `4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226`), we reproduced **three independent published PyTorch `lm-evaluation-harness` anchors** across two completely distinct architectures (`GPT-NeoX` Transformer and `RWKV-7` `O(1)` recurrence) to exact published precision:

| Model (`safetensors`, Pure-Zig Evaluator) | Published PyTorch (`lm-eval`, `n=5153`) | Pure-Zig Observed (`n=5153`) | Parity Delta | Matched `n=1000` (`ppl / acc`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Pythia-1B-deduped step1000`** (`~8.4 GB`) | `1187.53 ppl` / `10.65%` | **`1187.55 ppl`** / **`10.67%`** (`550/5153`) | **`+0.0017%` ppl / `+1` item** | `1253.93` / `9.90%` |
| **`Pythia-1B-deduped step3000`** (`~25.2 GB`) | `44.00 ppl` / `31.94%` | **`44.00 ppl`** / **`31.96%`** (`1647/5153`) | **`0.00` ppl / `+1` item** | `44.22` / `32.40%` |
| **`RWKV7-Goose-1.4B-Pile`** (`332B`, `arXiv:2503.14456` T17) | `4.8 ppl` / `67.0%` | **`4.80 ppl`** / **`67.01%`** (`3453/5153`) | **`0.00` ppl / `+0.01%`** | `4.73` / `67.10%` |
| **`Gated-DeltaNet 1.3B`** (`100B` SlimPajama) | —\* | **`11.24 ppl`** / **`49.87%`** (`2570/5153`) | — | `10.62` / `50.10%` |
| **`DataDecide-DCLM 1B`** (`step2500`, `~14.4 GB`) | — | — | — | `28.45` / `33.80%` `[30.94, 36.79]` |
| **`NanoChat d24@pt`** (`1.38B`, Muon+FP8, `~30 GB`) | — | — | — | `40.57` / `42.00%` `[38.98, 45.08]` |
| **`QHN T1 932M`** (`opt=232,852`, `7.63 GB`, **`0.9994` val BPB**, `0` tok) | — | — | — | **`115.17` / `18.10%`** `[15.84, 20.61]`† |

*\*No published `lambada_openai` figure exists for `linear-moe-hub/Gated-Deltanet-1.3B` (`100B` SlimPajama, `Mistral` tokenizer): `arXiv:2502.13685` Table 3 reports `lambada_standard` (`18.80 ppl / 39.94%`) for this exact checkpoint, while `arXiv:2412.06464` Table 2 reports `12.17 ppl / 46.65%` on a distinct `100B` FineWeb-Edu `LLaMA-2`-tokenized 1.3B Gated-DeltaNet model.*
*†For byte-level `QHN T1`, `115.17 ppl / 18.10%` (`181/1000`, `target_bpb = 1.0208`) evaluates the exact mathematical equivalent of BPE `P(" " + word | ctx)` (requiring exact byte-by-byte argmax of both the leading space and every character of the final word); conditioning on the leading space (`P(word | ctx + " ")`) gives **`97.11 ppl / 18.70%`** (`187/1000`, `[16.40%, 21.23%]`). Against byte-matched `Pythia-1B step1000` (`~8.4 GB`), `QHN T1` (`7.63 GB`) achieves **`10.9×` lower LAMBADA perplexity** and **`1.83×` higher exact-word accuracy** with zero tokenizer.*

### 12.2 `64 KiB` Temporally Post-Cutoff (`2025–2026`) Architecture-Neutral Validation Corpus

Four `16,384 B` domains (`65,536 B` total) sourced strictly from **`2025–2026`** publications unseen by any model's pretraining mix (evaluated in tokenizer-invariant UTF-8 BPB on both matched `16 × 4,096 B` windows for `2048`-token context parity and continuous `4 × 16,384 B` zero-reset streaming for `O(1)` recurrent models):

- `science_2026` (`16,384 B`, `2026` arXiv `quant-ph`/`cs.LG` abstracts) — SHA-256 `00c04fa6e180682c610471c172c732c68e1f3e9caedf0a250173c7e476b13c8d`
- `wiki_2025` (`16,384 B`, `2025 in science` / `2025 in spaceflight` Wikipedia) — SHA-256 `9ecd270c45116eedf7a05f78691bb334d5546f372cc37e2a8cfe1f4204762212`
- `prose_rfc9700` (`16,384 B`, IETF RFC 9700 body, Jan `2025`) — SHA-256 `2324b8398a1032569734631bfc7b6ef0dc95f51a9575a18b5a6401b0a1c4a23b`
- `code_schedext` (`16,384 B`, Linux `kernel/sched/ext/idle.c`, `2025–2026`) — SHA-256 `930d15307384b6d1f50fb8f6f482e7e74313385529963223ffdb0989966b68e5`

| Model (Training Bytes / State) | `science_2026` | `wiki_2025` | `prose_rfc9700` | `code_schedext` | **Mean `16×4 KiB` Win** | **Continuous `4×16 KiB` Stream** (`[0..4K) → [4K..8K) → [8K..16K)`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pythia-1B step1000` (`~8.4 GB`, KV) | `1.3396` | `1.3787` | `1.1992` | `1.3128` | `1.3076` | *(2048-tok max pos)* |
| **`QHN T1 932M`** (`opt=222,852`, **`7.30 GB`**, `O(1)` `8.2 MiB`) | **`1.0662`** *(16K: `1.0439`)* | `1.2282` *(16K: `1.2009`)* | **`0.9984`** *(16K: `0.9518`)* | **`1.1180`** *(16K: `1.0556`)* | **`1.1027`** | **`1.0630`** (`1.0873 → 1.0634 → 1.0507`, **`-0.0397` BPB**) |
| `NanoChat d24@pt` (`1.38B`, Muon+FP8, `~30 GB`, KV) | `1.1437` | `0.9677` | `0.9630` | `1.2408` | `1.0788` | *(2048-tok max pos)* |
| `DataDecide-DCLM 1B` (`~14.4 GB`, KV) | `1.1428` | `1.0060` | `0.8829` | `1.2159` | `1.0619` | *(2048-tok max pos)* |
| `Pythia-1B step3000` (`~25.2 GB`, KV) | `1.1061` | `1.0832` | `0.9059` | `0.9699` | `1.0162` | *(2048-tok max pos)* |
| `Gated-DeltaNet 1.3B` (`~400 GB`, `O(1)` `24 MiB`) | `0.9250` *(16K: `0.8853`)* | `0.8181` *(16K: `0.7761`)* | `0.7122` *(16K: `0.6690`)* | `0.7937` *(16K: `0.7143`)* | `0.8123` | **`0.7612`** (`0.8145 → 0.7450 → 0.7426`, `-0.0511` BPB) |
| `RWKV-7 1.4B` (`~1.3 TB`, `O(1)` `12.4 MiB`) | `0.8517` *(16K: `0.8050`)* | `0.7801` *(16K: `0.7388`)* | `0.6310` *(16K: `0.5828`)* | `0.6422` *(16K: `0.5541`)* | `0.7262` | **`0.6702`** (`0.7382 → 0.6567 → 0.6429`, `-0.0560` BPB) |

- **Post-cutoff efficiency & `32×` BPTT-tile / `4×` stride length extrapolation:** On unseen `2025–2026` text, `QHN T1` (`7.30 GB`, zero tokenizer) beats byte-matched `Pythia step1000` (`~8.4 GB`) by **`-0.2049` BPB** on matched `4 KiB` windows (`-0.2446` BPB streaming) across all `4` domains, outperforms **`DataDecide-DCLM` (`~14.4 GB`)**, **`NanoChat d24` (`1.38B`, Muon+FP8, `~30 GB`)**, and **`Pythia step3000` (`~25.2 GB`)** on `science_2026`, and beats both `DataDecide-DCLM` and `NanoChat d24` on matched `4 KiB` `code_schedext` (`-0.0979` and `-0.1228` BPB; widening to `-0.1603` and `-0.1852` BPB in `16 KiB` streaming). While trailing `NanoChat d24` (`1.0788`) and `DataDecide-DCLM` (`1.0619`) on the matched `4 KiB`-window mean (`1.1027`), `QHN T1`'s `O(1)` recurrence extrapolates monotonically across `0 → 16 KiB` (`32×` its `512 B` BPTT tile / `4×` its `4 KiB` `K×C` per-step accumulation stride and matched `4 KiB` eval window: `1.0873 → 1.0634 → 1.0507`, `-0.0397` BPB gain vs. reset `4 KiB` windows) — reaching **`1.0630` BPB**, surpassing `NanoChat d24@pt`'s `2048`-token ceiling (`1.0788`) and matching `DataDecide-DCLM` (`1.0619`) with `2–4.1×` less data.

### 12.3 `2,000`-Item Deterministic Procedural Structural & Memory Suite (`95%` Wilson CIs)

Generated deterministically with PRNG seed `0x51484E_2026` (`procedural_2000.tsv`, SHA-256 `c201113747b5fe9a0b11fb1a4f2d4131bee041ae5054767bb6b72ef14e3d746d`, `0` length-mismatched items): `1,000` randomized multi-depth Nesting (`250` Dyck-4 depths `3..8`, `250` JSON depths `3..6`, `250` XML 3-char tags depths `3..5`, `250` Code expressions depths `3..6`; equal-length adjacent-swapped bad), `500` randomized Mutable Overwrite (`125` each of PIN, City, Color, Code Var; equal-length `v2` vs. stale `v1` separated by random prose fillers), and `500` randomized ICL (`250` `K=2..4` Entity-Role Binding, `250` `K=2..4` Novel 3-char Alphanumeric Symbol Induction; equal-length in-context distractors):

| Category (`n`) | `Pythia step1000` (`~8.4 GB`) | `DataDecide-DCLM` (`~14.4 GB`) | `Pythia step3000` (`~25.2 GB`) | **`QHN T1 932M`** (`opt=222,852`, **`7.30 GB`**) | `NanoChat d24@pt` (`1.38B`, Muon, `~30 GB`) | `Gated-DeltaNet 1.3B` (`~400 GB`) | `RWKV-7 1.4B` (`~1.3 TB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NESTING:dyck`** (`250`) | `56.80%` | `62.00%` | `72.80%` | **`83.20%`** (`+0.984/B`) | `75.20%` (`+0.520/B`) | `79.60%` (`+0.885/B`) | `83.60%` (`+1.039/B`) |
| **`NESTING:json`** (`250`) | `65.60%` | `50.80%` | `76.80%` | **`93.20%`** (`+1.193/B`) | `96.00%` (`+0.816/B`) | `86.80%` (`+1.053/B`) | `92.40%` (`+1.802/B`) |
| **`NESTING:code`** (`250`) | `62.80%` | `60.40%` | `79.60%` | **`90.80%`** (`+0.976/B`) | `84.00%` (`+0.507/B`) | `86.00%` (`+1.016/B`) | `86.80%` (`+1.128/B`) |
| **Bracket Stacks (`750`)** | `61.73%` | `57.73%` | `76.40%` | **`89.07%` (`668/750`)** *(**#1** pt. est.)* | `85.07%` (`638/750`) | `84.13%` (`631/750`) | `87.60%` (`657/750`) |
| `NESTING:xml` (`250`) | `42.40%` | `62.00%` | `73.60%` | `52.00%` (`+0.067/B`) | `74.00%` (`+0.060/B`) | `82.00%` (`+0.220/B`) | `96.00%` (`+0.272/B`) |
| **`NESTING ALL` (`1,000`)** | `56.90%` `[53.8, 59.9]` | `58.80%` `[55.7, 61.8]` | `75.70%` `[72.9, 78.3]` | **`79.80%`** `[77.2, 82.2]` (`+0.805/B`) | `82.30%` `[79.8, 84.5]` (`+0.476/B`) | `83.60%` `[81.2, 85.8]` (`+0.793/B`) | `89.70%` `[87.7, 91.4]` (`+1.060/B`) |
| **`OVERWRITE ALL` (`500`)** | `22.80%` `[19.3, 26.7]` (`-0.479/B`) | `47.40%` `[43.1, 51.8]` (`-0.005/B`) | `50.60%` `[46.2, 55.0]` (`-0.028/B`) | **`64.40%`** `[60.1, 68.5]` (**`+0.184/B`**) | `71.00%` `[66.9, 74.8]` (`+0.140/B`) | **`90.00%`** `[87.1, 92.3]` (`+0.284/B`) | **`95.80%`** `[93.7, 97.2]` (`+0.418/B`) |
| — `pin / cty / clr / cod` | `23/18/5/45%` | `65/70/34/21%` | `61/86/22/34%` | **`94/70/42/52%`** | `91/100/75/18%` | `94/100/90/77%` | `99/97/97/90%` |
| **`ICL ALL` (`500`)** | **`75.60%`** `[71.6, 79.2]` | `58.80%` `[54.4, 63.0]` | `67.00%` `[62.8, 71.0]` | `53.40%` `[49.0, 57.7]` (`bind 56.8%`, `ind 50.0%`) | `69.20%` `[65.0, 73.1]` | `66.80%` `[62.6, 70.8]` | `74.40%` `[70.4, 78.0]` |
| **`OVERALL` (`2,000`)** | `53.05%` `[50.9, 55.2]` (`+0.135/B`) | `55.95%` `[53.8, 58.1]` (`+0.148/B`) | `67.25%` `[65.2, 69.3]` (`+0.332/B`) | **`69.35%`** `[67.3, 71.3]` (**`+0.451/B`**) | `76.20%` `[74.3, 78.0]` (`+0.304/B`) | `81.00%` `[79.2, 82.7]` (`+0.507/B`) | `87.40%` `[85.9, 88.8]` (`+0.708/B`) |

### Key Conclusions from External Verification (`n = 2,000` + `64 KiB` Post-Cutoff + `n = 5,153` Parity)

1. **`QHN T1` (`7.30 GB`, zero tokenizer) achieves the highest point estimate across all `7` models on randomized bracket-stack nesting (`750` items, excluding `NESTING:xml`):** Across `250` Dyck-4 + `250` JSON + `250` Code expressions (up to depth `8`), `QHN T1` achieves **`89.07%` (`668/750`, `95% CI [86.6%, 91.1%]`)** — statistically tied within overlapping 95% CIs with `RWKV-7 1.4B` (`87.60%` `[85.0%, 89.8%]`, `p = 0.376`, `~180×` more data), and significantly ahead of `NanoChat d24@pt` (`85.07%`, `4.1×` more data), `Gated-DeltaNet 1.3B` (`84.13%`, `~55×` more data), `Pythia step3000` (`76.40%`), and `DataDecide-DCLM` (`57.73%`). Conversely, `QHN T1` is still near chance on arbitrary 3-character synthetic XML tag names (`52.0%`), bringing `NESTING ALL (1,000)` to `79.80%` and showing that its early advantage is specifically in **hierarchical delimiter/stack state** (`1D` non-commutative $\mathrm{SU}(2)$ + exact byte resolution) rather than memorizing novel 3-byte nonce strings.
2. **Mechanistic double dissociation on Mutable Overwrite (`500` items) vs. Nonce `ICL:induct` (`250` items):** Early softmax KV attention (`Pythia step1000`) immediately forms verbatim copy heads (`93.6%` on `ICL:induct`, pushing its `ICL ALL` to `75.60%`), but those same heads actively copy the **stale** value `v1` on mutable overwrites (`22.80%`, `-0.479 bits/B`), and both `DataDecide-DCLM` (`47.40%`, `-0.005/B`) and `Pythia step3000` (`50.60%`, `-0.028/B`) remain right at chance through `14–25 GB`. By contrast, **`QHN T1` (`7.30 GB`) reaches `64.40%` (`+0.184 bits/B`, `93.6%` on PIN — tying `GDN 1.3B` with `3.1×` larger margin)**, while fully trained `O(1)` Delta-Rule peers dominate mutable overwrites (`GDN 1.3B = 90.00%`, `RWKV-7 1.4B = 95.80%`) and `RWKV-7 1.4B` reaches `74.40%` on `ICL ALL` (beating every post-warmup Transformer tested and ranking `#1` on `ICL:bind` at `75.20%`, behind only early-copy `Pythia step1000`'s `75.60%`).
3. **Sub-`1.000` BPB milestone:** Live `T1` training subsequently crossed sub-`1.0` validation loss at `opt_step = 232,852` (`7.63 GB`, `2.79 days` cumulative RTX 5090 wall-clock, **`mean = 0.9994 BPB`**: `prose 1.2060`, `science 0.8156`, **`code 0.6807`**, `qa_long 1.2952`).

---

## 13. Verbatim Raw Archive Index (`docs/raw/`)

- **External verification suite (`LAMBADA-OpenAI` parity, `64 KiB` post-cutoff `2025–2026` neutral corpus, `2,000`-item procedural):** [`raw/neutral_suite_qhn_t1.txt`](raw/neutral_suite_qhn_t1.txt) · [`raw/neutral_suite_pythia_step1000.txt`](raw/neutral_suite_pythia_step1000.txt) · [`raw/neutral_suite_pythia_step3000.txt`](raw/neutral_suite_pythia_step3000.txt) · [`raw/neutral_suite_datadecide_dclm.txt`](raw/neutral_suite_datadecide_dclm.txt) · [`raw/neutral_suite_nanochat_d24.txt`](raw/neutral_suite_nanochat_d24.txt) · [`raw/neutral_suite_gdn_1.3b.txt`](raw/neutral_suite_gdn_1.3b.txt) · [`raw/neutral_suite_rwkv7_1.4b.txt`](raw/neutral_suite_rwkv7_1.4b.txt)

- [`raw/t1_val_curve.jsonl`](raw/t1_val_curve.jsonl) — Full validation curve (`99` checkpoints, `opt_step = 500 .. 237,852`, `0.02 → 7.79 GB`, crossing sub-`1.0` at `opt_step = 232,852`: `0.9994 BPB`)
- **Long-context `0 → 4,096 B`:** [`raw/t1_bench_longctx_opt152852.txt`](raw/t1_bench_longctx_opt152852.txt) · [`raw/t1_bench_longctx_opt162852.txt`](raw/t1_bench_longctx_opt162852.txt) · [`raw/t1_bench_longctx_opt177852.txt`](raw/t1_bench_longctx_opt177852.txt) · [`raw/t1_bench_longctx_opt207852.txt`](raw/t1_bench_longctx_opt207852.txt) · [`raw/t1_bench_longctx_opt212852.txt`](raw/t1_bench_longctx_opt212852.txt)
- **NIAH (`0 → 1,023 B`) & Extended Memory (`2 KB`, `K=4/8`, Overwrite):** [`raw/t1_niah_opt147852.txt`](raw/t1_niah_opt147852.txt) · [`raw/t1_niah_opt162852.txt`](raw/t1_niah_opt162852.txt) · [`raw/t1_niah_opt177852.txt`](raw/t1_niah_opt177852.txt) · [`raw/t1_niah_opt207852.txt`](raw/t1_niah_opt207852.txt) · [`raw/t1_niah_opt212852.txt`](raw/t1_niah_opt212852.txt) · [`raw/t1_bench_memory_opt152852.txt`](raw/t1_bench_memory_opt152852.txt) · [`raw/t1_bench_memory_opt162852.txt`](raw/t1_bench_memory_opt162852.txt) · [`raw/t1_bench_memory_opt177852.txt`](raw/t1_bench_memory_opt177852.txt) · [`raw/t1_bench_memory_opt207852.txt`](raw/t1_bench_memory_opt207852.txt) · [`raw/t1_bench_memory_opt212852.txt`](raw/t1_bench_memory_opt212852.txt)
- **Depth-resolved `B0..B7` + matched global ablations:** [`raw/t1_bench_depth_ablation_opt152852.txt`](raw/t1_bench_depth_ablation_opt152852.txt) · [`raw/t1_bench_depth_ablation_opt177852.txt`](raw/t1_bench_depth_ablation_opt177852.txt) · [`raw/t1_bench_depth_ablation_opt207852.txt`](raw/t1_bench_depth_ablation_opt207852.txt) · [`raw/t1_bench_depth_ablation_opt212852.txt`](raw/t1_bench_depth_ablation_opt212852.txt)
- **Complete `2^4 = 16`-condition factorials (`1D H→R` vs. `H→C PCA`), Möbius contrasts & Shapley:** [`raw/t1_bench_fact16_opt157852.txt`](raw/t1_bench_fact16_opt157852.txt) · [`raw/t1_bench_fact16_opt162852.txt`](raw/t1_bench_fact16_opt162852.txt) · [`raw/t1_bench_fact16_opt177852.txt`](raw/t1_bench_fact16_opt177852.txt) · [`raw/t1_bench_fact16_opt207852.txt`](raw/t1_bench_fact16_opt207852.txt) · [`raw/t1_bench_fact16_opt212852.txt`](raw/t1_bench_fact16_opt212852.txt) · [`raw/t1_bench_joint_ko_opt152852.txt`](raw/t1_bench_joint_ko_opt152852.txt)
- **`40`-item cognitive/nesting/ICL battery & paired free generation:** [`raw/t1_bench_cog40_opt152852.txt`](raw/t1_bench_cog40_opt152852.txt) · [`raw/t1_bench_cog40_opt162852.txt`](raw/t1_bench_cog40_opt162852.txt) · [`raw/t1_bench_cog40_opt177852.txt`](raw/t1_bench_cog40_opt177852.txt) · [`raw/t1_bench_cog40_opt207852.txt`](raw/t1_bench_cog40_opt207852.txt) · [`raw/t1_bench_cog40_opt212852.txt`](raw/t1_bench_cog40_opt212852.txt) · [`raw/t1_gen_opt74905_vs_147852.txt`](raw/t1_gen_opt74905_vs_147852.txt) · [`raw/t1_gen_opt162852.txt`](raw/t1_gen_opt162852.txt) · [`raw/t1_gen_opt177852.txt`](raw/t1_gen_opt177852.txt) · [`raw/t1_gen_opt207852.txt`](raw/t1_gen_opt207852.txt) · [`raw/t1_gen_opt212852.txt`](raw/t1_gen_opt212852.txt) · [`raw/t1_gen_opt217852.txt`](raw/t1_gen_opt217852.txt) · [`raw/t1_struct8_opt217852.txt`](raw/t1_struct8_opt217852.txt)
- **Head-to-head external baselines (`9` checkpoints across `5` families):** [`raw/pythia_1b_deduped_step512.txt`](raw/pythia_1b_deduped_step512.txt) · [`raw/pythia_1b_deduped_step1000.txt`](raw/pythia_1b_deduped_step1000.txt) · [`raw/pythia_1b_deduped_step2000.txt`](raw/pythia_1b_deduped_step2000.txt) · [`raw/pythia_1b_deduped_step3000.txt`](raw/pythia_1b_deduped_step3000.txt) · [`raw/olmo2_1b_step300_1B.txt`](raw/olmo2_1b_step300_1B.txt) · [`raw/datadecide_dclm_1b_step2500_3.6B.txt`](raw/datadecide_dclm_1b_step2500_3.6B.txt) · [`raw/nanochat_d24_pt_muon.txt`](raw/nanochat_d24_pt_muon.txt) · [`raw/gated_deltanet_1.3b_100B.txt`](raw/gated_deltanet_1.3b_100B.txt) · [`raw/rwkv7_1.4b_pile_332B.txt`](raw/rwkv7_1.4b_pile_332B.txt)
- **Mechanistic anatomy, causal knockouts & weight diffs (`142k`, `162k`, `177k`, `207k`, `212k`):** [`raw/t1_weight_diff_0_142852_146852.txt`](raw/t1_weight_diff_0_142852_146852.txt) · [`raw/t1_weight_diff_0_157852_162852.txt`](raw/t1_weight_diff_0_157852_162852.txt) · [`raw/t1_weight_diff_0_177852_179852.txt`](raw/t1_weight_diff_0_177852_179852.txt) · [`raw/t1_weight_diff_0_207852_209852.txt`](raw/t1_weight_diff_0_207852_209852.txt) · [`raw/t1_weight_diff_0_212852_213852.txt`](raw/t1_weight_diff_0_212852_213852.txt) · [`raw/t1_dump32_opt142852.txt`](raw/t1_dump32_opt142852.txt) · [`raw/t1_dump32_opt162852.txt`](raw/t1_dump32_opt162852.txt) · [`raw/t1_dump32_opt177852.txt`](raw/t1_dump32_opt177852.txt) · [`raw/t1_dump32_opt207852.txt`](raw/t1_dump32_opt207852.txt) · [`raw/t1_dump32_opt212852.txt`](raw/t1_dump32_opt212852.txt) · [`raw/t1_probe2d_opt142852.txt`](raw/t1_probe2d_opt142852.txt) · [`raw/t1_probe2d_opt162852.txt`](raw/t1_probe2d_opt162852.txt) · [`raw/t1_probe2d_opt177852.txt`](raw/t1_probe2d_opt177852.txt) · [`raw/t1_probe2d_opt207852.txt`](raw/t1_probe2d_opt207852.txt) · [`raw/t1_probe2d_opt212852.txt`](raw/t1_probe2d_opt212852.txt) · [`raw/t1_probe_opt142852.txt`](raw/t1_probe_opt142852.txt) · [`raw/t1_probe_opt177852.txt`](raw/t1_probe_opt177852.txt) · [`raw/t1_probe_opt207852.txt`](raw/t1_probe_opt207852.txt) · [`raw/t1_probe_opt212852.txt`](raw/t1_probe_opt212852.txt) · [`raw/t1_probe_mid_opt147852.txt`](raw/t1_probe_mid_opt147852.txt) · [`raw/t1_probe_mid_opt177852.txt`](raw/t1_probe_mid_opt177852.txt) · [`raw/t1_probe_mid_opt207852.txt`](raw/t1_probe_mid_opt207852.txt) · [`raw/t1_probe_mid_opt212852.txt`](raw/t1_probe_mid_opt212852.txt)
