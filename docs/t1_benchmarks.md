# QHN `T1` (`932M`, `v0.2.0`) Behavioral, Long-Context, Memory & Depth-Ablation Benchmarks (`5.01 GB`)

Read-only CPU evaluation battery on the live continual-pretraining `T1` (`932M`, `v0.2.0`, `C = 512` byte BPTT training tiles / `C_CHUNK = 32` B Compact WY chunks + Exact Zero-Noise `RTRL`, `B = 8`, `K = 8`, `mxfp8`, `--pack-docs`, zero KV cache, zero attention, zero tokenizer, zero LR annealing, zero instruction tuning) at `opt_step = 147,852` (`4.84 GB`, `1.0362 BPB`) and `opt_step = 152,852` (`5.01 GB`, **`1.0352 BPB`**).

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
| **Code-in-Code NIAH** | `0 B` (`ZX94Q` vs `KM27B`) | `54` | `#30` | no | `+24.46 bits` | `+4.30 bits/B` | `""` |
| **Code-in-Code NIAH** | `~64 B` | `114` | `#46` | no | `+14.68 bits` | `+2.40 bits/B` | `""` |
| **Code-in-Code NIAH** | `~128 B` | `159` | `#45` | no | `+14.97 bits` | `+2.65 bits/B` | `""` |
| **Code-in-Code NIAH** | `~256 B` | `291` | `#68` | no | `+9.79 bits` | `+1.55 bits/B` | `""` |
| **Code-in-Code NIAH** | `~512 B` | `550` | `#78` | no | `+6.27 bits` | `+0.60 bits/B` | `""` |
| **Code-in-Code NIAH** | `~1024 B` | `1,054` | `#94` | no | `+0.10 bits` | `-0.36 bits/B` | `""` |
| **2 KB NIAH (`4×` tile)** | `PASSCODE@2KB` (`7492`) | `2,160` | `#26` | no | **`+8.54 bits`** (`372×`) | **`+0.60 bits/B`** | `"a simple a"` |
| **2 KB NIAH (`4×` tile)** | `CITY@2KB` (`Kyoto`) | `2,172` | `#7` | no | **`+4.66 bits`** (`25×`) | `+0.05 bits/B` | `"the study "` |
| **2 KB NIAH (`4×` tile)** | `ARTIFACT@2KB` (`sapphire`) | `2,168` | `#1` | no | **`+4.07 bits`** (`17×`) | `-0.00 bits/B` | `"significan"` |
| **2 KB NIAH (`4×` tile)** | `CODE_TOK@2KB` (`ZX94Q`) | `2,312` | `#97` | no | `-1.24 bits` | `-0.60 bits/B` | `""` |
| **Multi-Needle `K = 4`** | `alpha` (`4821`, `+256 B` hay) | `386` | `#5` | no | `+1.00 bits/B` vs dist | `-0.34 bits/B` vs sib | `"7104. The "` |
| **Multi-Needle `K = 4`** | `bravo` (`7163`, `+256 B` hay) | `386` | `#2` | no | `+1.95 bits/B` vs dist | `-0.50 bits/B` vs sib | `"6311. The "` |
| **Multi-Needle `K = 4`** | `charlie` (`5904`, `+256 B` hay) | `388` | `#1` | **YES** | **`+2.29 bits/B`** vs dist | **`+0.48 bits/B`** vs sib | **`"5904. Char"`** |
| **Multi-Needle `K = 4`** | `delta` (`6318`, `+256 B` hay) | `386` | `#2` | no | `+1.49 bits/B` vs dist | **`+0.47 bits/B`** vs sib | `"7163. The "` |
| **Multi-Needle `K = 8`** | `0/alpha`, `2/charl`, `5/foxtr`, `7/hotel` | `~500` | `#3–#9` | `0/4` | `2/4 > dist` (`charl +1.40/B`) | `1/4 > sib` | recency (`"9516"`) |
| **Mutable Overwrite** | `OW:PIN` (`1842 → 7492`) | `359` | `#2` | no | `+3.54 bits/B` vs dist | **`+0.46 bits/B`** (`v2 > v1`) | `"initially "` |
| **Mutable Overwrite** | `OW:CITY` (`Madrid → Kyoto`) | `337` | `#3` | no | `+1.27 bits/B` vs dist | `-0.01 bits/B` (tie) | `"the stream"` |
| **Mutable Overwrite** | `OW:COLOR` (`crimson → emerald`) | `350` | `#6` | no | `+2.40 bits/B` vs dist | `-0.27 bits/B` (`v1 > v2`) | `"with a bla"` |
| **Mutable Overwrite** | `OW:PORT` (`3000 → 8443`) | `305` | `#16` | no | `+2.28 bits/B` vs dist | **`+0.14 bits/B`** (`v2 > v1`) | `"1000 m a.s"` |

*Honest `5 GB` (`v0.2.0`) frontier:* Single-needle retrieval survives `2×–4×` beyond the `C = 512` B BPTT training tile (`+8.54 bits` at `2,160 B`), while simultaneous `K = 8` random 4-digit PINs exhibit recency interference (`"9516"` dominating), random-syntax code tokens fade past `~512–1,024 B`, and zero-shot mutable overwrite sits at `2/4` beating stale `v1` (`1` tie, `1` stale intrusion).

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
- **`2D` Householder memory (`2.59×`, `8/8` individually positive)** is nearly `3×` more localized per layer than `1D`, peaking sharply at `L19` (`+0.0855 BPB`) and `L23` (`+0.0704 BPB`) right across the `15 B → 304 B` timescale transition, while `2D beta <= 1.0` is essentially additive (`0.87×` pos-only) and concentrated in `B4–B7` / `qa_long` (`+0.0377 BPB`).

---

## 4. Cross-Mechanism Factorial Global Knockouts (`1D × 2D × 0D × z_hat`)

Raw log: [`raw/t1_bench_joint_ko_opt152852.txt`](raw/t1_bench_joint_ko_opt152852.txt) (`opt_step = 152,852`, `offset = 65536`, `T = 512 B × 4 domains`, all `12` conditions evaluated in a single matched `B = 48` pass).

### 4.1 Single, Pairwise, Triple & Quad Global Knockouts

| Condition | `code` BPB ($\Delta$) | `prose` BPB ($\Delta$) | `science` BPB ($\Delta$) | `qa_long` BPB ($\Delta$) | **Mean BPB ($\Delta$BPB)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Full QHN)** | `1.5490 (+0.0000)` | `1.1040 (+0.0000)` | `1.1670 (+0.0000)` | `1.5648 (+0.0000)` | **`1.3462 (+0.0000)`** |
| **`1D` only (`H → R`, norm-matched)** | `2.4310 (+0.8820)` | `1.8580 (+0.7539)` | `2.2080 (+1.0410)` | `2.5220 (+0.9572)` | `2.2548 (+0.9085)` |
| **`2D` only (`Mem = 0`, `alpha = 0`)** | `2.4432 (+0.8942)` | `1.6180 (+0.5139)` | `2.5461 (+1.3791)` | `2.2987 (+0.7340)` | `2.2265 (+0.8803)` |
| **`0D` only (`Q-GLU u × z = 0`)** | `2.3612 (+0.8121)` | `1.6387 (+0.5347)` | `1.3219 (+0.1549)` | `2.4355 (+0.8708)` | `1.9393 (+0.5931)` |
| **`z_hat` only (`Im = 0`, norm-matched)** | `1.6681 (+0.1191)` | `1.2873 (+0.1832)` | `1.2710 (+0.1040)` | `1.8036 (+0.2388)` | `1.5075 (+0.1613)` |
| **Joint `1D + 2D`** | `2.5503 (+1.0012)` | `1.9157 (+0.8116)` | `3.5407 (+2.3737)` | `2.4152 (+0.8504)` | `2.6055 (+1.2592)` |
| **Joint `1D + 0D`** | `4.7230 (+3.1740)` | `3.9621 (+2.8581)` | `3.8948 (+2.7278)` | `4.9096 (+3.3449)` | **`4.3724 (+3.0262)`** |
| **Joint `2D + 0D`** | `2.8030 (+1.2540)` | `1.9751 (+0.8711)` | `2.7455 (+1.5785)` | `2.5495 (+0.9848)` | `2.5183 (+1.1721)` |
| **Joint `1D + z_hat`** | `2.8496 (+1.3006)` | `2.3648 (+1.2607)` | `2.6275 (+1.4605)` | `2.9821 (+1.4173)` | `2.7060 (+1.3598)` |
| **Joint `2D + z_hat`** | `2.2782 (+0.7292)` | `1.6569 (+0.5529)` | `2.5846 (+1.4176)` | `2.1667 (+0.6019)` | `2.1716 (+0.8254)` |
| **Triple `1D + 2D + 0D`** | `3.3964 (+1.8474)` | `2.7734 (+1.6694)` | `5.1623 (+3.9953)` | `3.4139 (+1.8491)` | `3.6865 (+2.3403)` |
| **Quad `1D + 2D + 0D + z_hat`** | `4.1382 (+2.5892)` | `3.4761 (+2.3720)` | `5.8366 (+4.6695)` | `4.1631 (+2.5983)` | **`4.4035 (+3.0573)`** |

### 4.2 Cross-Mechanism Interaction Matrix: $I(A, B) = \Delta(A + B) - [\Delta(A) + \Delta(B)]$

| Interaction | Additive Sum | Observed Joint | Interaction $I$ | Ratio | Per-Domain $I$ (`code` / `prose` / `science` / `qa_long`) | Interpretation |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **`1D × 0D`** | `+1.5016` | **`+3.0262`** | **`+1.5245 BPB`** | **`2.02×`** | `+1.480 / +1.569 / +1.532 / +1.517` | **Strong mutual-backup quaternion pair** (`4/4` uniform synergy) |
| **`1D × z_hat`** | `+1.0698` | **`+1.3598`** | **`+0.2900 BPB`** | **`1.27×`** | `+0.299 / +0.324 / +0.316 / +0.221` | **Complementary quaternion phase rotators** (`4/4` synergy) |
| **`1D × 2D`** | `+1.7888` | `+1.2592` | **`-0.5296 BPB`** | **`0.70×`** | `-0.775 / -0.456 / -0.046 / -0.841` | **Serial pipeline on `code`/`prose`/`qa`; orthogonal on `science` (`0.98×`)** |
| **`2D × 0D`** | `+1.4734` | `+1.1721` | **`-0.3013 BPB`** | **`0.80×`** | `-0.452 / -0.177 / +0.045 / -0.620` | **Serial pipeline on `code`/`prose`/`qa`; orthogonal on `science`** |
| **`2D × z_hat`** | `+1.0416` | `+0.8254` | **`-0.2162 BPB`** | **`0.79×`** | `-0.284 / -0.144 / -0.065 / -0.371` | **Direct causal proof: `z_hat` rotates `2D` readouts into $\mathbb{H}$** (`Δ(2D+z) < Δ(2D)`) |
| **Triple `1D+2D+0D`** | `+2.3819` | `+2.3403` | `-0.0416 BPB` | `0.98×` | — | Turning off `2D` under broken `1D+0D` removes misaligned memory interference (`-0.69 BPB` vs `1D+0D`) except on `science` (`+1.27 BPB`) |
| **Quad `ALL 4`** | `+2.5432` | **`+3.0573`** | **`+0.5140 BPB`** | **`1.20×`** | — | Removing all 4 geometric operators collapses mean loss to `4.4035 BPB` (`science 5.8366 BPB`) |

---

## 5. 40-Item Cognitive, Structural Nesting, Code & ICL Battery (`init(0)` vs. `best(152,852)`)

Raw log: [`raw/t1_bench_cog40_opt152852.txt`](raw/t1_bench_cog40_opt152852.txt) (`40` forced-choice + greedy probes across `8` tiers; per-byte length-normalized BPB margin `> 0`):

| Tier (`5` items each) | `init (step = 0)` | `best (step = 152,852)` | Mean Margin (`bits/B`) | Highlights (`best` Greedy Completions) |
| :--- | :---: | :---: | :---: | :--- |
| **`1-Syntax`** | `1/5` | **`4/5`** | `+1.55` | `were vs was` (`+1.93/B`), `to vs from` (`+3.28/B`) |
| **`2-Code`** | `2/5` | **`5/5` (100%)** | **`+3.15`** | `i++)` (`+3.80/B`), `np` (`+5.43/B`, exact `"np"`), `a + b` (`+3.23/B`) |
| **`3-Nesting`** | `1/5` | **`5/5` (100%)** | **`+1.87`** | Exact greedy `")]))"`, `"span>"`, `"], x[1]); } else"`; JSON `]}]` (`+2.29/B`) |
| **`4-Science`** | `2/5` | `1/5` | `+0.10` | `DNA -> acid` (`+4.46/B`); encyclopedic facts still early at `5 GB` |
| **`5-Facts`** | `2/5` | `3/5` | `+0.03` | `Japan`, `Quebec`, `Sun` pass; `France` (`-0.20/B`), `Egypt` (`-0.25/B`) |
| **`6-ICL`** | `0/5` | **`4/5`** | `+0.89` | Exact greedy `"7492"`, `"pilot. She is a "`, `"cellar. The red "` |
| **`7-Induct`** | `2/5` | **`4/5`** | `+0.12` | Exact greedy `"spring, then sum"`; `a->1, b->2` (`+0.40/B`) |
| **`8-Common`** | `3/5` | **`5/5` (100%)** | `+0.60` | `Thursday` (`+1.14/B`), `four`, `water`, `five`, `April` |
| **OVERALL** | **`13/40` (`32.5%`)** | **`31/40` (`77.5%`)** | — | **`27/30 (90.0%)`** across the `6` non-trivia structural/code/ICL tiers |

---

## 6. Paired Free-Generation Showcase (`opt_step = 74,905` vs. `147,852`)

Verbatim `temp = 0.65` zero-tokenizer raw-byte samples archived in [`raw/t1_gen_opt74905_vs_147852.txt`](raw/t1_gen_opt74905_vs_147852.txt) across prose (`Montreal, Quebec`), physics (`In quantum mechanics,` → `Feynman diagrams`, `Coulomb potential`, `probability distribution functions (PDFs)`), code (`func binarySearch` escaping the `74k` repetition loop into indented multi-line code with comments and `while` loops), and QA (`Question: Why is the sky blue?`).

---

## 7. Verbatim Raw Archive Index (`docs/raw/`)

- [`raw/t1_val_curve.jsonl`](raw/t1_val_curve.jsonl) — Full validation curve (`79` checkpoints, `opt_step = 500 .. 152,852`, `0.02 → 5.01 GB`)
- [`raw/t1_bench_longctx_opt152852.txt`](raw/t1_bench_longctx_opt152852.txt) — `0 → 4,096 B` zero-reset streaming, $O(1)$ state norms, & matched `1 KB / 2 KB / 3 KB` causal context gain
- [`raw/t1_niah_opt147852.txt`](raw/t1_niah_opt147852.txt) — `0 → 1,023 B` NIAH (`4` needles × `6` distances + controls)
- [`raw/t1_bench_memory_opt152852.txt`](raw/t1_bench_memory_opt152852.txt) — Code-in-Code NIAH, `2 KB` NIAH, Multi-Needle `K=4/K=8`, & Mutable Overwrite
- [`raw/t1_bench_depth_ablation_opt152852.txt`](raw/t1_bench_depth_ablation_opt152852.txt) — `8`-block × `5`-mechanism × `4`-domain depth-resolved + matched global causal ablation map
- [`raw/t1_bench_joint_ko_opt152852.txt`](raw/t1_bench_joint_ko_opt152852.txt) — `12`-condition cross-mechanism factorial global knockouts (`1D × 2D × 0D × z_hat`)
- [`raw/t1_bench_cog40_opt152852.txt`](raw/t1_bench_cog40_opt152852.txt) — `40`-item cognitive, structural nesting, code & ICL battery (`init(0)` vs. `best(152,852)`)
- [`raw/t1_gen_opt74905_vs_147852.txt`](raw/t1_gen_opt74905_vs_147852.txt) — Paired `temp = 0.65` raw-byte free generation samples (`74,905` vs. `147,852`)
