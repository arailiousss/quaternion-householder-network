//! 4-Gate GPU Architectural Validity Suite (`qhn verify`, `src/bench.zig`).
//!
//! Self-contained — embeds `src/kernels.zig` + `src/gpu.zig` as its raw UTF-8 corpus (0 external files).
//!   Gate 1/4: C=32 Compact WY / Blelloch parity + WuOnly 1D & 2D UORO cross-tile unbiasedness.
//!   Gate 2/4: Hurwitz Non-Abelian S_5 permutation tracking across C=32 UORO tiles & 3x OOD (Thm 3).
//!   Gate 3/4: Cross-tile C=32 UORO MQAR (lag 44..58 > C=32) & 64 KiB 0-reset O(1) stability (Thms 1,2,4).
//!   Gate 4/4: Resolvent Muon NS-5 + phi^(-age_l) raw-byte streaming & 4:1 T1 -> T2 expansion (Thms 5,7).

const std = @import("std");
const ckpt = @import("ckpt.zig");
const cpu = @import("cpu.zig");
const cu = @import("cuda.zig");
const gpu = @import("gpu.zig");
const optim = @import("optim.zig");
const expand = @import("expand.zig");

const EMBEDDED_CORPUS: []const u8 = @embedFile("kernels.zig") ++ @embedFile("gpu.zig");

fn cosineSim(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var n1: f64 = 0.0;
    var n2: f64 = 0.0;
    for (a, b) |av, bv| {
        const fa: f64 = av;
        const fb: f64 = bv;
        dot += fa * fb;
        n1 += fa * fa;
        n2 += fb * fb;
    }
    return dot / (@sqrt(n1) * @sqrt(n2) + 1.0e-12);
}

fn normRatio(a: []const f32, b: []const f32) f64 {
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const fa: f64 = av;
        const fb: f64 = bv;
        na += fa * fa;
        nb += fb * fb;
    }
    return @sqrt(na) / (@sqrt(nb) + 1.0e-12);
}

fn activate2dRotors(m: *cpu.CpuModel) void {
    const D = m.lay.D;
    const M = m.lay.M;
    const scale: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(D)));
    for (0..m.lay.L) |l| {
        if (m.lay.is1d(l)) continue;
        const bg = m.W[m.lay.offBG(l)..];
        bg[1] = 0.35;
        bg[2] = -0.25;
        bg[3] = 0.20;
        const win = m.W[m.lay.offWIn(l)..];
        for (0..3) |ri| {
            const row = win[(D + 2 * M + 1 + ri) * D ..][0..D];
            for (row, 0..) |*v, ci| {
                v.* = if (((ri + ci) & 1) == 0) scale else -scale;
            }
        }
    }
}

pub fn checkUoroUnbiasedLayer(
    gpa: std.mem.Allocator,
    D: usize,
    L: usize,
    M: usize,
    layer_idx: usize,
    B: u32,
    n_rep: usize,
    seed: u64,
) !struct { cos: f64, ratio: f64 } {
    const C: u32 = gpu.C_CHUNK;
    const b_u: usize = B;
    const c_u: usize = C;
    const T: usize = b_u * c_u;
    const T2: usize = b_u * (2 * c_u);
    const wu_off = ckpt.Layout.compute(D, L, M).offWIn(layer_idx);
    const wu_len = D * D;

    var host_m = try cpu.CpuModel.initRandom(gpa, D, L, M, seed);
    defer host_m.deinit(gpa);
    activate2dRotors(&host_m);

    var eng = gpu.GpuEngine.init(
        gpu.estimatePermBytes(host_m.lay, B, 2),
        gpu.estimateWorkBytes(host_m.lay, B, 2 * C, true),
    );
    defer eng.deinit();

    var mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
    const d_st = mod.allocBatchState(&eng, B);

    const seq0 = try gpa.alloc(i16, T);
    defer gpa.free(seq0);
    const seq1 = try gpa.alloc(i16, T);
    defer gpa.free(seq1);
    const tgt_mask = try gpa.alloc(i32, T);
    defer gpa.free(tgt_mask);
    const tgt1 = try gpa.alloc(i32, T);
    defer gpa.free(tgt1);
    const seq_all = try gpa.alloc(i16, T2);
    defer gpa.free(seq_all);
    const tgt_all = try gpa.alloc(i32, T2);
    defer gpa.free(tgt_all);
    const loss_t = try gpa.alloc(f32, T);
    defer gpa.free(loss_t);
    const loss_2 = try gpa.alloc(f32, T2);
    defer gpa.free(loss_2);
    const grad_tmp = try gpa.alloc(f32, host_m.lay.n_total);
    defer gpa.free(grad_tmp);
    const g_exact = try gpa.alloc(f32, wu_len);
    defer gpa.free(g_exact);
    const g_t1 = try gpa.alloc(f32, wu_len);
    defer gpa.free(g_t1);
    const g_mc = try gpa.alloc(f32, wu_len);
    defer gpa.free(g_mc);
    const g_mc_acc = try gpa.alloc(f64, wu_len);
    defer gpa.free(g_mc_acc);
    @memset(g_mc_acc, 0.0);

    var prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b9);
    const rng = prng.random();
    var ep0: [32]i16 = undefined;
    var ep1: [32]i16 = undefined;
    var ep_t1: [32]i32 = undefined;
    for (0..32) |i| {
        ep0[i] = @intCast(rng.intRangeLessThan(u8, 32, 126));
        ep1[i] = @intCast(rng.intRangeLessThan(u8, 32, 126));
        ep_t1[i] = @intCast(rng.intRangeLessThan(u8, 32, 126));
    }
    for (0..b_u) |bi| {
        for (0..c_u) |ci| {
            seq0[bi * c_u + ci] = ep0[ci];
            seq1[bi * c_u + ci] = ep1[ci];
            tgt_mask[bi * c_u + ci] = -1;
            tgt1[bi * c_u + ci] = ep_t1[ci];
            seq_all[bi * 2 * c_u + ci] = ep0[ci];
            seq_all[bi * 2 * c_u + c_u + ci] = ep1[ci];
            tgt_all[bi * 2 * c_u + ci] = -1;
            tgt_all[bi * 2 * c_u + c_u + ci] = ep_t1[ci];
        }
    }

    // 1. Exact C=64 cross-tile BPTT gradient (Tile 0 masked to -1, Tile 1 active)
    mod.zeroBatchState(&eng, d_st, B);
    mod.zeroGrad(&eng);
    mod.forwardBackwardBatch(&eng, seq_all, tgt_all, d_st, B, 2 * C, true, loss_2);
    mod.downloadGrad(&eng, grad_tmp);
    @memcpy(g_exact, grad_tmp[wu_off..][0..wu_len]);

    // 2. Intra-tile-only Tile 1 gradient (no cross-tile credit)
    mod.zeroBatchState(&eng, d_st, B);
    mod.forwardBackwardBatch(&eng, seq0, tgt_mask, d_st, B, C, false, loss_t);
    mod.zeroGrad(&eng);
    mod.forwardBackwardBatch(&eng, seq1, tgt1, d_st, B, C, true, loss_t);
    mod.downloadGrad(&eng, grad_tmp);
    @memcpy(g_t1, grad_tmp[wu_off..][0..wu_len]);
    for (0..wu_len) |i| g_exact[i] -= g_t1[i];

    // 3. Monte Carlo WuOnly UORO cross-tile estimator across n_rep * B trajectories
    mod.enableUoro(&eng, B);
    mod.zeroUoroState(&eng);
    for (0..n_rep) |_| {
        mod.zeroBatchState(&eng, d_st, B);
        mod.zeroUoroTracesKeepStep(&eng);
        mod.zeroGrad(&eng);
        mod.forwardBackwardBatch(&eng, seq0, tgt_mask, d_st, B, C, true, loss_t);
        mod.zeroGrad(&eng);
        mod.forwardBackwardBatch(&eng, seq1, tgt1, d_st, B, C, true, loss_t);
        mod.downloadGrad(&eng, grad_tmp);
        for (0..wu_len) |i| g_mc_acc[i] += @as(f64, grad_tmp[wu_off + i]) - @as(f64, g_t1[i]);
    }
    const inv_r: f64 = 1.0 / @as(f64, @floatFromInt(n_rep));
    for (0..wu_len) |i| g_mc[i] = @floatCast(g_mc_acc[i] * inv_r);

    return .{ .cos = cosineSim(g_mc, g_exact), .ratio = normRatio(g_mc, g_exact) };
}

const S5Table = struct {
    perms: [120][5]u8,
    mul: [120][5]u8,

    fn init() S5Table {
        var self: S5Table = undefined;
        var cur = [5]u8{ 0, 1, 2, 3, 4 };
        var idx: usize = 0;
        while (idx < 120) : (idx += 1) {
            self.perms[idx] = cur;
            if (idx + 1 < 120) {
                var i: usize = 4;
                while (i > 0 and cur[i - 1] >= cur[i]) : (i -= 1) {}
                var j: usize = 4;
                while (cur[j] <= cur[i - 1]) : (j -= 1) {}
                std.mem.swap(u8, &cur[i - 1], &cur[j]);
                std.mem.reverse(u8, cur[i..]);
            }
        }
        const gens = [5][5]u8{
            .{ 1, 0, 2, 3, 4 },
            .{ 1, 2, 3, 4, 0 },
            .{ 0, 2, 1, 3, 4 },
            .{ 0, 1, 3, 2, 4 },
            .{ 0, 1, 2, 4, 3 },
        };
        for (0..120) |pi| {
            for (0..5) |gi| {
                var res: [5]u8 = undefined;
                for (0..5) |k| res[k] = self.perms[pi][gens[gi][k]];
                var found: u8 = 0;
                for (0..120) |qi| {
                    if (std.mem.eql(u8, &self.perms[qi], &res)) {
                        found = @intCast(qi);
                        break;
                    }
                }
                self.mul[pi][gi] = found;
            }
        }
        return self;
    }
};

fn evalS5(
    gpa: std.mem.Allocator,
    tab: *const S5Table,
    mod: *gpu.GpuModel,
    eng: *gpu.GpuEngine,
    d_st: cu.CUdeviceptr,
    d_scores: cu.CUdeviceptr,
    k_mults: usize,
    n_eps: usize,
    seed: u64,
) !f64 {
    const ep_len = 1 + k_mults;
    const n_tiles = (ep_len + 31) / 32;
    const seq = try gpa.alloc(i16, n_tiles * 32);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, n_tiles * 32);
    defer gpa.free(tgt);
    var losses: [32]f32 = undefined;
    var h_scores: [32 * 256]f32 = undefined;

    const prev_cap = mod.out_scores_capture;
    mod.out_scores_capture = d_scores;
    defer mod.out_scores_capture = prev_cap;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var correct: usize = 0;
    var total: usize = 0;
    for (0..n_eps) |_| {
        @memset(seq, '\n');
        @memset(tgt, 32);
        var st: u8 = 0;
        seq[0] = '\n';
        tgt[0] = 32;
        for (0..k_mults) |mi| {
            const op: u8 = rng.intRangeLessThan(u8, 0, 2);
            st = tab.mul[st][op];
            seq[1 + mi] = @intCast('A' + op);
            tgt[1 + mi] = @intCast(32 + st);
        }
        mod.zeroBatchState(eng, d_st, 1);
        for (0..n_tiles) |ti| {
            const off = ti * 32;
            mod.forwardBackwardBatch(eng, seq[off .. off + 32], tgt[off .. off + 32], d_st, 1, 32, false, &losses);
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&h_scores, d_scores, 32 * 256 * @sizeOf(f32), eng.stream), "dl s5 sc");
            eng.sync();
            for (0..32) |li| {
                const p = off + li;
                if (p == 0 or p > k_mults) continue;
                const gold: usize = @intCast(tgt[p]);
                const row = h_scores[li * 256 ..][0..256];
                var best_b: usize = 0;
                var best_v: f32 = row[0];
                for (1..256) |bi| if (row[bi] > best_v) {
                    best_v = row[bi];
                    best_b = bi;
                };
                if (best_b == gold) correct += 1;
                total += 1;
            }
        }
    }
    return @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(total));
}

pub fn runValiditySuite(gpa: std.mem.Allocator, io: std.Io) !void {
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    std.debug.print("\n===========================================================================\n", .{});
    std.debug.print("[QHN VERIFY] 4-Gate Canonical Validity Suite (C=32 WY + WuOnly UORO + Muon)\n", .{});
    std.debug.print("===========================================================================\n", .{});

    // Gate 1/4: Compact WY parity (T1, T2) + WuOnly 1D & 2D UORO cross-tile unbiasedness
    std.debug.print("\n--- Gate 1/4: WY Parity & WuOnly 1D/2D UORO Cross-Tile Unbiasedness ---\n", .{});
    for ([_][3]usize{ .{ 256, 2, 32 }, .{ 512, 4, 64 } }) |cfg| {
        const D = cfg[0];
        const L = cfg[1];
        const M = cfg[2];
        const B: u32 = 2;
        const C: u32 = 32;
        const T: usize = B * C;
        var host_m = try cpu.CpuModel.initRandom(gpa, D, L, M, 777 + D);
        defer host_m.deinit(gpa);
        activate2dRotors(&host_m);
        var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(host_m.lay, B, 0), gpu.estimateWorkBytes(host_m.lay, B, C, true));
        defer eng.deinit();
        const mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
        const d_st = mod.allocBatchState(&eng, B);
        const seq = try gpa.alloc(i16, T);
        defer gpa.free(seq);
        const tgt = try gpa.alloc(i32, T);
        defer gpa.free(tgt);
        for (0..T) |i| {
            seq[i] = @intCast((i * 19 + 33) % 95 + 32);
            tgt[i] = @intCast(((i + 1) * 19 + 33) % 95 + 32);
        }
        const st_c = try gpa.alloc(f32, host_m.lay.stateFloats() * B);
        defer gpa.free(st_c);
        const g_c = try gpa.alloc(f32, host_m.lay.n_total);
        defer gpa.free(g_c);
        const g_g = try gpa.alloc(f32, host_m.lay.n_total);
        defer gpa.free(g_g);
        const lc = try gpa.alloc(f32, T);
        defer gpa.free(lc);
        const lg = try gpa.alloc(f32, T);
        defer gpa.free(lg);
        @memset(st_c, 0.0);
        @memset(g_c, 0.0);
        try host_m.backwardBatch(gpa, seq, tgt, st_c, B, C, lc, g_c);
        mod.forwardBackwardBatch(&eng, seq, tgt, d_st, B, C, true, lg);
        mod.downloadGrad(&eng, g_g);
        const gcos = cosineSim(g_c, g_g);
        std.debug.print("  [WY]   {d}xL{d}xM{d} (B={d} C=32): grad_cos={d:.6}\n", .{ D, L, M, B, gcos });
        if (gcos <= 0.9994 or std.math.isNan(gcos)) return error.Gate1WyParityFailed;
    }
    const u1d = try checkUoroUnbiasedLayer(gpa, 64, 1, 16, 0, 64, 64, 301);
    const u2d = try checkUoroUnbiasedLayer(gpa, 64, 2, 16, 1, 64, 64, 302);
    std.debug.print("  [UORO] 1D L0 Wu (B=64, R=64): cos={d:.5} norm_ratio={d:.4}\n", .{ u1d.cos, u1d.ratio });
    std.debug.print("  [UORO] 2D L1 Wu (B=64, R=64): cos={d:.5} norm_ratio={d:.4}\n", .{ u2d.cos, u2d.ratio });
    if (u1d.cos <= 0.96 or u2d.cos <= 0.96 or @abs(u1d.ratio - 1.0) > 0.10 or @abs(u2d.ratio - 1.0) > 0.10) return error.Gate1UoroFailed;
    std.debug.print("  [GATE 1 PASS]\n", .{});

    // Gate 2/4: Hurwitz Non-Abelian S_5 across C=32 UORO tiles & 3x OOD (Theorem 3)
    std.debug.print("\n--- Gate 2/4: Hurwitz Non-Abelian S_5 (C=32 UORO + Muon NS-5, 3x OOD) ---\n", .{});
    {
        const tab = S5Table.init();
        const lay = ckpt.Layout.compute(256, 2, 32);
        const B: u32 = 32;
        const C: u32 = 32;
        const T: usize = B * C;
        var host_m = try cpu.CpuModel.initRandom(gpa, lay.D, lay.L, lay.M, 2026);
        defer host_m.deinit(gpa);
        var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(lay, B, 2), @max(gpu.estimateWorkBytes(lay, B, C, true), gpu.estimateWorkBytes(lay, 1, C, false)));
        defer eng.deinit();
        var mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
        mod.enableUoro(&eng, B);
        _ = eng.pinPersistentInL2();
        var opt = try optim.MuonOptimizer.init(gpa, &eng, lay, T);
        defer opt.deinit();
        var lm: [2]f32 = undefined;
        _ = optim.computeDepthLrDecay(lay.L, &lm);
        try opt.setDepthLrDecay(gpa, &eng, 4.0, &lm);

        const d_bst = mod.allocBatchState(&eng, B);
        const d_ev = mod.allocBatchState(&eng, 1);
        const d_sc = eng.perm_arena.alloc(32 * 256 * @sizeOf(f32));
        const seq = try gpa.alloc(i16, T);
        defer gpa.free(seq);
        const tgt = try gpa.alloc(i32, T);
        defer gpa.free(tgt);
        var prng = std.Random.DefaultPrng.init(0x55550001);
        const rng = prng.random();
        var lane_st: [32]u8 = @splat(0);
        var lane_pos_ep: [32]u8 = undefined;
        var lane_started: [32]bool = undefined;
        for (0..B) |bi| {
            const init_p: u8 = @intCast(bi % 20);
            lane_pos_ep[bi] = init_p;
            lane_started[bi] = (init_p == 0);
        }
        const cfg = optim.MuonConfig{ .lr = 3.0e-3, .wd = 0.01 };
        for (0..1800) |_| {
            for (0..B) |bi| {
                for (0..C) |ci| {
                    const p = lane_pos_ep[bi];
                    if (p == 0) {
                        lane_st[bi] = 0;
                        lane_started[bi] = true;
                        seq[bi * C + ci] = '\n';
                        tgt[bi * C + ci] = 32;
                        lane_pos_ep[bi] = 1;
                    } else {
                        const op: u8 = rng.intRangeLessThan(u8, 0, 2);
                        lane_st[bi] = tab.mul[lane_st[bi]][op];
                        seq[bi * C + ci] = @intCast('A' + op);
                        tgt[bi * C + ci] = if (lane_started[bi]) @intCast(32 + lane_st[bi]) else -1;
                        lane_pos_ep[bi] = if (p + 1 >= 20) 0 else p + 1;
                    }
                }
            }
            _ = opt.stepBatch(&eng, &mod, seq, tgt, d_bst, B, C, cfg, false);
        }
        eng.sync();
        const id_acc = try evalS5(gpa, &tab, &mod, &eng, d_ev, d_sc, 18, 48, 0x99990001);
        const ood_acc = try evalS5(gpa, &tab, &mod, &eng, d_ev, d_sc, 54, 32, 0x99990002);
        std.debug.print("  [S5]   T1 (256xL2xM32): ID={d:5.1}% | 3x-OOD={d:5.1}% (chance=0.83%, Abelian=31.1%/11.2%)\n", .{ id_acc * 100.0, ood_acc * 100.0 });
        if (id_acc < 0.78 or ood_acc < 0.25) return error.Gate2S5Failed;
        std.debug.print("  [GATE 2 PASS]\n", .{});
    }

    // Gate 3/4: Cross-tile C=32 UORO MQAR (lag 44..58 > C=32) & 64 KiB 0-reset O(1) stability
    std.debug.print("\n--- Gate 3/4: Cross-Tile C=32 UORO MQAR & 64 KiB O(1) Stability ---\n", .{});
    {
        const lay = ckpt.Layout.compute(256, 2, 32);
        const B: u32 = 32;
        const C: u32 = 32;
        const T: usize = B * C;
        var host_m = try cpu.CpuModel.initRandom(gpa, lay.D, lay.L, lay.M, 404);
        defer host_m.deinit(gpa);
        var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(lay, B, 2), @max(gpu.estimateWorkBytes(lay, B, C, true), gpu.estimateWorkBytes(lay, 1, 4096, false)));
        defer eng.deinit();
        var mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
        mod.enableUoro(&eng, B);
        _ = eng.pinPersistentInL2();
        var opt = try optim.MuonOptimizer.init(gpa, &eng, lay, T);
        defer opt.deinit();
        var lm: [2]f32 = undefined;
        _ = optim.computeDepthLrDecay(lay.L, &lm);
        try opt.setDepthLrDecay(gpa, &eng, 4.0, &lm);

        const d_bst = mod.allocBatchState(&eng, B);
        const d_ev = mod.allocBatchState(&eng, 1);
        const d_sc = eng.perm_arena.alloc(32 * 256 * @sizeOf(f32));
        const seq = try gpa.alloc(i16, T);
        defer gpa.free(seq);
        const tgt = try gpa.alloc(i32, T);
        defer gpa.free(tgt);
        var prng = std.Random.DefaultPrng.init(0xA550C1A7);
        const rng = prng.random();
        const genMqar36 = struct {
            fn go(r: std.Random, dst: *[36]u8) void {
                dst[0] = '\n';
                var keys = [12]u8{ 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L' };
                r.shuffle(u8, &keys);
                var vals: [4]u8 = undefined;
                for (0..4) |i| {
                    vals[i] = '0' + r.intRangeLessThan(u8, 0, 10);
                    dst[1 + 2 * i] = keys[i];
                    dst[2 + 2 * i] = vals[i];
                }
                for (9..28) |i| dst[i] = 'm' + r.intRangeLessThan(u8, 0, 8);
                var ord = [4]usize{ 0, 1, 2, 3 };
                r.shuffle(usize, &ord);
                for (0..4) |qi| {
                    dst[28 + 2 * qi] = keys[ord[qi]];
                    dst[29 + 2 * qi] = vals[ord[qi]];
                }
            }
        }.go;
        const fillEp64 = struct {
            fn go(r: std.Random, dst: *[64]u8, q_pos: *[4]usize) void {
                dst[0] = '\n';
                var keys = [12]u8{ 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L' };
                r.shuffle(u8, &keys);
                var vals: [4]u8 = undefined;
                for (0..4) |i| {
                    vals[i] = '0' + r.intRangeLessThan(u8, 0, 10);
                    dst[1 + 2 * i] = keys[i];
                    dst[2 + 2 * i] = vals[i];
                }
                for (9..52) |i| dst[i] = 'm' + r.intRangeLessThan(u8, 0, 8);
                var ord = [4]usize{ 0, 1, 2, 3 };
                r.shuffle(usize, &ord);
                for (0..4) |qi| {
                    const p = 52 + 2 * qi;
                    dst[p] = keys[ord[qi]];
                    dst[p + 1] = vals[ord[qi]];
                    q_pos[qi] = p;
                }
                for (60..64) |i| dst[i] = 'm' + r.intRangeLessThan(u8, 0, 8);
            }
        }.go;

        var lane_ep: [32][36]u8 = undefined;
        var lane_cur: [32]usize = undefined;
        var started: [32]bool = @splat(false);
        for (0..B) |bi| {
            genMqar36(rng, &lane_ep[bi]);
            lane_cur[bi] = (bi * 7) % 36;
            if (lane_cur[bi] == 0) started[bi] = true;
        }
        const cfg = optim.MuonConfig{ .lr = 3.0e-3, .wd = 0.01 };
        for (0..1200) |_| {
            for (0..B) |bi| {
                for (0..C) |ci| {
                    const c = lane_cur[bi];
                    if (c == 0) {
                        genMqar36(rng, &lane_ep[bi]);
                        started[bi] = true;
                    }
                    seq[bi * C + ci] = lane_ep[bi][c];
                    const is_q = started[bi] and (c == 28 or c == 30 or c == 32 or c == 34);
                    tgt[bi * C + ci] = if (is_q) @intCast(lane_ep[bi][c + 1]) else -1;
                    lane_cur[bi] = (c + 1) % 36;
                }
            }
            _ = opt.stepBatch(&eng, &mod, seq, tgt, d_bst, B, C, cfg, false);
        }
        eng.sync();

        const prev_cap = mod.out_scores_capture;
        mod.out_scores_capture = d_sc;
        var ep_ev: [64]u8 = undefined;
        var qp: [4]usize = undefined;
        var ev_seq: [32]i16 = undefined;
        var ev_tgt: [32]i32 = undefined;
        var ev_loss: [32]f32 = undefined;
        var h_sc: [32 * 256]f32 = undefined;
        var mq_ok: usize = 0;
        var mq_tot: usize = 0;
        for (0..64) |_| {
            fillEp64(rng, &ep_ev, &qp);
            mod.zeroBatchState(&eng, d_ev, 1);
            for (0..32) |i| {
                ev_seq[i] = ep_ev[i];
                ev_tgt[i] = ep_ev[i + 1];
            }
            mod.forwardBackwardBatch(&eng, &ev_seq, &ev_tgt, d_ev, 1, 32, false, &ev_loss);
            for (0..32) |i| {
                ev_seq[i] = ep_ev[32 + i];
                ev_tgt[i] = if (32 + i + 1 < 64) ep_ev[32 + i + 1] else '\n';
            }
            mod.forwardBackwardBatch(&eng, &ev_seq, &ev_tgt, d_ev, 1, 32, false, &ev_loss);
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&h_sc, d_sc, 32 * 256 * @sizeOf(f32), eng.stream), "dl mq sc");
            eng.sync();
            for (qp) |p| {
                const li = p - 32;
                const gold: usize = @intCast(ev_tgt[li]);
                const row = h_sc[li * 256 ..][0..256];
                var bb: usize = 0;
                var bv: f32 = row[0];
                for (1..256) |bi| if (row[bi] > bv) {
                    bv = row[bi];
                    bb = bi;
                };
                if (bb == gold) mq_ok += 1;
                mq_tot += 1;
            }
        }
        mod.out_scores_capture = prev_cap;
        const mq_acc = @as(f64, @floatFromInt(mq_ok)) / @as(f64, @floatFromInt(mq_tot));

        const roll_s = try gpa.alloc(i16, 4096);
        defer gpa.free(roll_s);
        const roll_t = try gpa.alloc(i32, 4096);
        defer gpa.free(roll_t);
        const roll_l = try gpa.alloc(f32, 4096);
        defer gpa.free(roll_l);
        const h_st = try gpa.alloc(f32, lay.stateFloats());
        defer gpa.free(h_st);
        mod.zeroBatchState(&eng, d_ev, 1);
        var max_loss: f32 = 0.0;
        for (0..16) |_| {
            for (0..4096) |i| {
                roll_s[i] = @intCast(rng.intRangeLessThan(u8, 32, 127));
                roll_t[i] = @intCast(rng.intRangeLessThan(u8, 32, 127));
            }
            mod.forwardBackwardBatch(&eng, roll_s, roll_t, d_ev, 1, 4096, false, roll_l);
            for (roll_l) |lv| {
                if (!std.math.isFinite(lv)) return error.LyapunovDiverged;
                if (lv > max_loss) max_loss = lv;
            }
        }
        mod.downloadBatchState(&eng, d_ev, h_st, 1);
        var st_sq: f64 = 0.0;
        for (h_st) |sv| {
            if (!std.math.isFinite(sv)) return error.LyapunovStateNonFinite;
            st_sq += @as(f64, sv) * @as(f64, sv);
        }
        const st_rms = @sqrt(st_sq / @as(f64, @floatFromInt(h_st.len)));
        std.debug.print("  [MQAR] Cross-tile recall (lag 44..58B > C=32): {d:5.1}% (chance=10.0%)\n", .{mq_acc * 100.0});
        std.debug.print("  [O(1)] 0-reset T=65536B | state_bytes={d}B | ||H||_rms={d:.4} | max_loss={d:.3}\n", .{ lay.stateFloats() * 4, st_rms, max_loss });
        if (mq_acc < 0.65) return error.Gate3MqarFailed;
        std.debug.print("  [GATE 3 PASS]\n", .{});
    }

    // Gate 4/4: Resolvent Muon NS-5 + phi^(-age_l) raw-byte streaming & 4:1 T1 -> T2 expansion
    std.debug.print("\n--- Gate 4/4: Muon NS-5 Raw-Byte Streaming & 4:1 T1->T2 Expansion ---\n", .{});
    {
        const split = (EMBEDDED_CORPUS.len * 85) / 100;
        const tr = EMBEDDED_CORPUS[0..split];
        const va = EMBEDDED_CORPUS[split..];
        const lay = ckpt.Layout.compute(256, 2, 32);
        const B: u32 = 16;
        const C: u32 = 32;
        const T: usize = B * C;
        var host_m = try cpu.CpuModel.initRandom(gpa, lay.D, lay.L, lay.M, 777);
        defer host_m.deinit(gpa);
        var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(lay, B, 2), gpu.estimateWorkBytes(lay, B, C, true));
        defer eng.deinit();
        var mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
        mod.enableUoro(&eng, B);
        var opt = try optim.MuonOptimizer.init(gpa, &eng, lay, T);
        defer opt.deinit();

        const init_bpb = mod.evalBytesBpb(&eng, va);
        const d_bst = mod.allocBatchState(&eng, B);
        const seq = try gpa.alloc(i16, T);
        defer gpa.free(seq);
        const tgt = try gpa.alloc(i32, T);
        defer gpa.free(tgt);
        var lane_pos: [16]usize = undefined;
        const stride = (tr.len - C - 1) / B;
        for (0..B) |bi| lane_pos[bi] = bi * stride;
        const cfg = optim.MuonConfig{ .lr = 2.0e-3, .wd = 0.05 };
        for (0..300) |_| {
            for (0..B) |bi| {
                if (lane_pos[bi] + C + 1 > tr.len) {
                    lane_pos[bi] = 0;
                    mod.resetLane(&eng, d_bst, B, @intCast(bi));
                }
                const off = lane_pos[bi];
                for (0..C) |ci| {
                    seq[bi * C + ci] = tr[off + ci];
                    tgt[bi * C + ci] = tr[off + ci + 1];
                }
                lane_pos[bi] += C;
            }
            _ = opt.stepBatch(&eng, &mod, seq, tgt, d_bst, B, C, cfg, false);
        }
        eng.sync();
        const val_bpb = mod.evalBytesBpb(&eng, va);
        mod.downloadWeights(&eng, host_m.W);
        const sr = optim.meanWOutStableRankRatio(host_m.W, lay);

        var t2 = try expand.expandBlockDiagVH(gpa, &host_m, &host_m, &host_m, &host_m);
        defer t2.deinit(gpa);
        var eng2 = gpu.GpuEngine.init(gpu.estimatePermBytes(t2.lay, 1, 1), gpu.estimateWorkBytes(t2.lay, 1, C, false));
        defer eng2.deinit();
        const mod2 = gpu.GpuModel.initFromCpu(&eng2, &t2);
        const t2_bpb = mod2.evalBytesBpb(&eng2, va[0..@min(va.len, 2048)]);

        std.debug.print("  [MUON] T1 val_BPB: {d:.4} -> {d:.4} (delta={d:.4}) | W_out stable_rank/D={d:.3}\n", .{ init_bpb, val_bpb, val_bpb - init_bpb, sr });
        std.debug.print("  [4:1]  T2 (512xL4xM64, {d} params) Step-0 BPB={d:.4}\n", .{ t2.lay.n_total, t2_bpb });
        if (val_bpb >= init_bpb - 1.5 or sr <= 0.15 or !std.math.isFinite(t2_bpb)) return error.Gate4MuonExpandFailed;
        std.debug.print("  [GATE 4 PASS]\n", .{});
    }

    const dt_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1.0e9;
    std.debug.print("\n[QHN VERIFY COMPLETE] All 4 validity gates passed in {d:.2}s!\n", .{dt_s});
}
