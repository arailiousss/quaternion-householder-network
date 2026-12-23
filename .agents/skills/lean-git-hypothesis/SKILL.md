---
name: lean-git-hypothesis
description: >-
  Execute a zero-bloat Lean Engineering A/B hypothesis test on Quaternion Householder Network
  using ephemeral git worktrees, paired ReleaseFast binary benchmarks, annotated reject/* tags
  for falsified ideas, fast-forward trailer commits for survivors, and git bisect run for regressions.
  Activate whenever testing, benchmarking, optimizing, or modifying mechanisms in quaternion-householder-network.
---

# Lean Engineering × Native Git Hypothesis Workflow (`qhn`)

Follow this exact 5-step procedure so no dead code, runtime flags, or log bloat ever enters `main`.

## 1. Pre-Flight Deduplication & Baseline Lock
1. Confirm `main` is clean and inspect prior survivors and falsifications in `.git`:
   ```bash
   git status -s
   git tag -l 'reject/*' -n6
   git log --grep='^Hypothesis:' --oneline -n 20
   ```
   Stop and report if the proposed mechanism duplicates an existing `reject/*` tag unless a new falsifiable premise changed.
2. Build the $H_0$ Control binary on `main` once:
   ```bash
   zig build -Doptimize=ReleaseFast
   ```

## 2. Isolate Treatment $H_k$ in a `/tmp` Worktree (Zero Runtime Flags)
1. Spawn an isolated worktree (repository uses `object-format=sha256`):
   ```bash
   git worktree add -b exp/<id>-<slug> /tmp/qhn-<id> main
   ```
2. Edit `/tmp/qhn-<id>/src/*.zig` **in place** — replace the target equation/kernel directly without adding `bool` flags, `enum` modes, or permanent CLI subcommands.
3. Audit complexity against the `7,500` Zig LoC ceiling:
   ```bash
   git -C /tmp/qhn-<id> diff --stat main
   wc -l /tmp/qhn-<id>/build.zig /tmp/qhn-<id>/src/*.zig
   ```

## 3. Pre-Registered Paired Binary Null Test ($H_0$ vs $H_k$)
1. Compile and gate Treatment $H_k$:
   ```bash
   (cd /tmp/qhn-<id> && \
     zig build -Dgpu-arch=sm_86 && \
     zig build -Dcuda=false && zig build test -Dcuda=false && \
     zig build -Doptimize=ReleaseFast && zig build test && ./zig-out/bin/qhn verify)
   ```
2. Compare `./zig-out/bin/qhn` ($H_0$) vs `/tmp/qhn-<id>/zig-out/bin/qhn` ($H_k$) back-to-back on identical fixed seeds (`--seed`) and identical held-out byte slices in `/tmp`, then delete temporary `/tmp/*.safetensors` files.
3. **Pass Gate:** All `15/15` tests + `4/4` `qhn verify` gates + `sm_86` & `-Dcuda=false` builds pass, **and** $H_k$ achieves a clear win in held-out BPB, tok/s, VRAM, or net LoC reduction at iso-BPB.

## 4. Dichotomous Exit (No Limbo Code)

### Case A — `REJECT` (`0` Bytes Added to `main`)
Archive the exact code + metrics in an annotated tag, then prune the worktree and branch:
```bash
git -C /tmp/qhn-<id> add -u && git -C /tmp/qhn-<id> commit -m "exp(<id>): <mechanism>"
git tag -a reject/<id>-<slug> exp/<id>-<slug> -m "Hypothesis: <claim>
Baseline (main@$(git rev-parse --short main)): <H0 metrics>
Treatment: <Hk metrics>
Verdict: REJECT — <reason>"
git worktree remove --force /tmp/qhn-<id>
git branch -D exp/<id>-<slug>
```

### Case B — `PASS` (Atomic Fast-Forward on `main`)
Remove any temporary probe edits, commit with trailers, fast-forward `main`, and prune:
```bash
git -C /tmp/qhn-<id> add -u
git -C /tmp/qhn-<id> commit -m "<concise imperative summary>

Hypothesis: <claim>
Baseline: <H0 metric> (main@$(git rev-parse --short main))
Treatment: <Hk metric> (delta=<diff>)
Delta-LoC: <+N/-M> (total=<L>/7500)
Verify: 15/15 tests, 4/4 gates, sm_86, -Dcuda=false"
git -C /tmp/qhn-<id> rebase main
git merge --ff-only exp/<id>-<slug>
git worktree remove /tmp/qhn-<id>
git branch -d exp/<id>-<slug>
```
*(Optional: attach large raw benchmark tables via `git notes --ref=experiments add -m "..." HEAD`; push only when requested by the user.)*

## 5. Regression Bisection
To isolate any numerical or throughput regression across linear history:
```bash
git bisect start HEAD <good_sha>
git bisect run sh -c 'zig build -Doptimize=ReleaseFast && ./zig-out/bin/qhn verify'
```
