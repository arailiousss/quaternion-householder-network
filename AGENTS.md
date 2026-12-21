---
description: Strict Lean Engineering, Occam's Razor, exact nomenclature, and Git anti-bloat invariants for Quaternion Householder Network (qhn).
trigger: always_on
---

# Quaternion Householder Network — Lean Engineering & Anti-Bloat Invariants

Apply these non-negotiable constraints whenever analyzing, modifying, benchmarking, or committing to `quaternion-householder-network`:

1. **One Canonical Mechanism on `main` (Zero Ablation Flags):**
   - Never add runtime mode flags (`if (mode == ...)`), CLI ablation toggles, alternative kernel variants, or one-off `bench-*` subcommands to `main`.
   - Never add post-hoc clamps, gradient clipping, LR warmup, or stacked epicycles; preserve the clamp-free Quaternion Cayley–Householder Master Equation (`1D` Cayley + `2D` Householder, `C = 32` Compact WY, Exact Zero-Noise Quaternion `RTRL`, `Resolvent Muon` Polar Express-5 + Spectral $\mu$P + $\varphi^{-\text{age}_l}$).
2. **Hard Complexity Ceiling (`<= 7,500` Zig LoC):**
   - Total lines across `build.zig` and `src/*.zig` (currently `6,977` LoC) must remain `<= 7,500`. To add a new mechanism that exceeds budget, delete an epicycle or simplify existing code.
3. **Git Objects Are the Experiment Ledger (`0` `.md`/`.tsv` Logs in `main`):**
   - Never commit `IMPROVEMENT_LOG.md`, `HYPOTHESES.md`, or `.tsv` ledgers to `main`.
   - Run all A/B experiments by comparing compiled binaries across an ephemeral `/tmp` `git worktree` using the `lean-git-hypothesis` skill (`object-format=sha256`).
   - Archive falsified hypotheses via annotated `reject/<id>-<slug>` Git tags and delete the experiment worktree/branch (`0` lines added to `main`).
   - Promote survivors as a single fast-forward atomic commit with structured `Hypothesis:` / `Baseline:` / `Treatment:` / `Delta-LoC:` trailers.
4. **Exact Mathematical Nomenclature & Portability:**
   - Name all identifiers, comments, and commits strictly after their mathematical operators and equations — never biological or foundry metaphors ("stem cell", "organ", "chiplet", "litho").
   - Never hardcode machine-local user or mount paths (`$HOME/...` or custom mount roots).
   - Every commit on `main` must pass `zig build && zig build test` (`15/15`), `./zig-out/bin/qhn verify` (`4/4`), `zig build -Dgpu-arch=sm_86` (RTX 3060), and `zig build test -Dcuda=false` (zero `libc`).
