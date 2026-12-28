//! 4-Gate GPU Architectural Validity Suite (`qhn verify`, `src/bench.zig`).
//!
//! Self-contained — embeds `src/kernels.zig` + `src/gpu.zig` as its raw UTF-8 corpus (0 external files).
//!   Gate 1/4: C=32 Compact WY parity + Exact Zero-Noise Layer-Local 1D & 2D Quaternion RTRL parity.
//!   Gate 2/4: Hurwitz Non-Abelian S_5 permutation tracking across C=32 RTRL tiles & 3x OOD (Thm 3).
//!   Gate 3/4: Cross-tile C=32 RTRL MQAR (val->query lag 44..56B > C=32) & 64 KiB 0-reset O(1) boundedness (Thms 1,2,4).
//!   Gate 4/4: Resolvent Muon PE-3+1 raw-byte streaming & residual-/logit-aligned 4:1 dyadic expansion (256xL4xM64 -> 512xL8xM128).

const std = @import("std");
const ckpt = @import("ckpt.zig");
const cpu = @import("cpu.zig");
const cu = @import("cuda.zig");
const gpu = @import("gpu.zig");
const optim = @import("optim.zig");
const expand = @import("expand.zig");

const EMBEDDED_CORPUS: []const u8 = @embedFile("kernels.zig") ++ @embedFile("gpu.zig");

fn vecStats(a: []const f32, b: []const f32) struct { dot: f64, na: f64, nb: f64 } {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const fa: f64 = av;
        const fb: f64 = bv;
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    return .{ .dot = dot, .na = na, .nb = nb };
}

pub fn cosineSim(a: []const f32, b: []const f32) f64 {
    const s = vecStats(a, b);
    return s.dot / (@sqrt(s.na) * @sqrt(s.nb) + 1.0e-12);
}

pub fn normRatio(a: []const f32, b: []const f32) f64 {
    const s = vecStats(a, b);
    return @sqrt(s.na) / (@sqrt(s.nb) + 1.0e-12);
}

fn argmax256(row: []const f32) usize {
    var best_b: usize = 0;
    var best_v: f32 = row[0];
    for (1..256) |bi| if (row[bi] > best_v) {
        best_v = row[bi];
        best_b = bi;
    };
    return best_b;
}

fn fillMqarEp(r: std.Random, dst: []u8, q_start: usize, q_pos: ?*[4]usize) void {
    dst[0] = '\n';
    var keys = [12]u8{ 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L' };
    r.shuffle(u8, &keys);
    var vals: [4]u8 = undefined;
    for (0..4) |i| {
        vals[i] = '0' + r.intRangeLessThan(u8, 0, 10);
        dst[1 + 2 * i] = keys[i];
        dst[2 + 2 * i] = vals[i];
    }
    for (9..q_start) |i| dst[i] = 'm' + r.intRangeLessThan(u8, 0, 8);
    var ord = [4]usize{ 0, 1, 2, 3 };
    r.shuffle(usize, &ord);
    for (0..4) |qi| {
        const p = q_start + 2 * qi;
        dst[p] = keys[ord[qi]];
        dst[p + 1] = vals[ord[qi]];
        if (q_pos) |qp| qp[qi] = p;
    }
    for (q_start + 8..dst.len) |i| dst[i] = 'm' + r.intRangeLessThan(u8, 0, 8);
}

fn activate2dRotors(m: *cpu.CpuModel) void {
    const D = m.lay.D;
    const H = m.lay.nHeads();
    const hm = H * m.lay.mHead();
    const scale: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(D)));
    for (0..m.lay.L) |l| {
        if (m.lay.is1d(l)) continue;
        const bg = m.W[m.lay.offBG(l)..];
        const win = m.W[m.lay.offWIn(l)..];
        const m_h = m.lay.mHead();
        for (0..H) |h| {
            const hf: f32 = @floatFromInt(h);
            bg[h] = 0.85 - 0.08 * hf;
            const row = win[(2 * D + 2 * hm + h) * D ..][0..D];
            for (row, 0..) |*v, ci| v.* = if (((h + ci) & 1) == 0) scale else -scale;
            for (0..m_h) |mi| bg[H + h * m_h + mi] = 0.08 + 0.14 * @as(f32, @floatFromInt((mi + h) % 5));
        }
    }
}

pub fn checkRtrlExactLayer(
    gpa: std.mem.Allocator,
    D: usize,
    L: usize,
    M: usize,
    layer_idx: usize,
    B: u32,
    seed: u64,
) !struct { cos: f64, ratio: f64, fd_rel: f64 } {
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

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const seq0 = try aa.alloc(i16, T);
    const seq1 = try aa.alloc(i16, T);
    const tgt_mask = try aa.alloc(i32, T);
    const tgt1 = try aa.alloc(i32, T);
    const seq_all = try aa.alloc(i16, T2);
    const tgt_all = try aa.alloc(i32, T2);
    const loss_2 = try aa.alloc(f32, T2);
    const loss_t = loss_2[0..T];
    const grad_tmp = try aa.alloc(f32, host_m.lay.n_total);
    const g_exact = try aa.alloc(f32, wu_len);
    const g_t1 = try aa.alloc(f32, wu_len);
    const g_rtrl = try aa.alloc(f32, wu_len);

    var prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b9);
    const rng = prng.random();
    for (0..b_u) |bi| for (0..c_u) |ci| {
        const s0: i16 = @intCast(rng.intRangeLessThan(u8, 32, 126));
        const s1: i16 = @intCast(rng.intRangeLessThan(u8, 32, 126));
        const t1: i32 = @intCast(rng.intRangeLessThan(u8, 32, 126));
        seq0[bi * c_u + ci] = s0;
        seq1[bi * c_u + ci] = s1;
        tgt_mask[bi * c_u + ci] = -1;
        tgt1[bi * c_u + ci] = t1;
        seq_all[bi * 2 * c_u + ci] = s0;
        seq_all[bi * 2 * c_u + c_u + ci] = s1;
        tgt_all[bi * 2 * c_u + ci] = -1;
        tgt_all[bi * 2 * c_u + c_u + ci] = t1;
    };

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

    // 3. Single-pass deterministic Exact Quaternion RTRL cross-tile gradient (R = 1, zero noise)
    mod.enableRtrl(&eng, B);
    mod.zeroBatchState(&eng, d_st, B);
    mod.zeroRtrlState(&eng);
    mod.zeroGrad(&eng);
    mod.forwardBackwardBatch(&eng, seq0, tgt_mask, d_st, B, C, true, loss_t);
    mod.zeroGrad(&eng);
    mod.forwardBackwardBatch(&eng, seq1, tgt1, d_st, B, C, true, loss_t);
    mod.downloadGrad(&eng, grad_tmp);
    for (0..wu_len) |i| g_rtrl[i] = grad_tmp[wu_off + i] - g_t1[i];

    // 4. Orthogonal CPU unrolled 2x32-byte dynamic-state FD on top-3 |g_rtrl| probes (incoming state NOT fixed)
    var top_idx = [3]usize{ 0, 1, 2 };
    var top_val = [3]f32{ -1.0, -1.0, -1.0 };
    for (0..wu_len) |i| {
        var iv = i;
        var av = @abs(g_rtrl[i]);
        for (0..3) |r| if (av > top_val[r]) {
            std.mem.swap(f32, &av, &top_val[r]);
            std.mem.swap(usize, &iv, &top_idx[r]);
        };
    }
    const cpu_st = try aa.alloc(f32, host_m.lay.stateFloats() * b_u);
    const eps: f32 = 5.0e-3;
    var max_fd_rel: f64 = 0.0;
    for (top_idx) |k| {
        const orig = host_m.W[wu_off + k];
        var l_pm: [2]f64 = undefined;
        for ([_]f32{ eps, -eps }, 0..) |dv, si| {
            host_m.W[wu_off + k] = orig + dv;
            @memset(cpu_st, 0.0);
            @memset(grad_tmp, 0.0);
            _ = try host_m.backwardBatch(gpa, seq0, tgt_mask, cpu_st, b_u, c_u, loss_t, grad_tmp);
            l_pm[si] = try host_m.backwardBatch(gpa, seq1, tgt1, cpu_st, b_u, c_u, loss_t, grad_tmp);
        }
        host_m.W[wu_off + k] = orig;
        const num_tot = (l_pm[0] - l_pm[1]) / (@as(f64, orig + eps) - @as(f64, orig - eps));
        const ana_tot: f64 = g_t1[k] + g_rtrl[k];
        max_fd_rel = @max(max_fd_rel, @abs(ana_tot - num_tot) / @max(@as(f64, 1.0e-1), @max(@abs(ana_tot), @abs(num_tot))));
    }

    return .{ .cos = cosineSim(g_rtrl, g_exact), .ratio = normRatio(g_rtrl, g_exact), .fd_rel = max_fd_rel };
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

fn evalS5(gpa: std.mem.Allocator, tab: *const S5Table, cell: *DiagCell, k_mults: usize, n_eps: usize, seed: u64) !struct { all: f64, ood_only: f64 } {
    const n_tiles = (1 + k_mults + 31) / 32;
    const seq = try gpa.alloc(i16, n_tiles * 32);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, n_tiles * 32);
    defer gpa.free(tgt);
    var losses: [32]f32 = undefined;
    var h_scores: [32 * 256]f32 = undefined;

    const prev_cap = cell.mod.out_scores_capture;
    cell.mod.out_scores_capture = cell.d_sc;
    defer cell.mod.out_scores_capture = prev_cap;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var ok_all: usize = 0;
    var ok_ood: usize = 0;
    for (0..n_eps) |_| {
        @memset(seq, '\n');
        @memset(tgt, 32);
        var st: u8 = 0;
        for (0..k_mults) |mi| {
            const op: u8 = rng.intRangeLessThan(u8, 0, 2);
            st = tab.mul[st][op];
            seq[1 + mi] = @intCast('A' + op);
            tgt[1 + mi] = @intCast(32 + st);
        }
        cell.mod.zeroBatchState(&cell.eng, cell.d_ev, 1);
        for (0..n_tiles) |ti| {
            const off = ti * 32;
            cell.mod.forwardBackwardBatch(&cell.eng, seq[off .. off + 32], tgt[off .. off + 32], cell.d_ev, 1, 32, false, &losses);
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&h_scores, cell.d_sc, 32 * 256 * @sizeOf(f32), cell.eng.stream), "dl s5 sc");
            cell.eng.sync();
            for (0..32) |li| {
                const p = off + li;
                if (p == 0 or p > k_mults) continue;
                if (argmax256(h_scores[li * 256 ..][0..256]) == @as(usize, @intCast(tgt[p]))) {
                    ok_all += 1;
                    if (p > 19) ok_ood += 1;
                }
            }
        }
    }
    const ood_steps = if (k_mults > 19) n_eps * (k_mults - 19) else 1;
    return .{
        .all = @as(f64, @floatFromInt(ok_all)) / @as(f64, @floatFromInt(n_eps * k_mults)),
        .ood_only = @as(f64, @floatFromInt(ok_ood)) / @as(f64, @floatFromInt(ood_steps)),
    };
}

const DiagCell = struct {
    lay: ckpt.Layout,
    eng: gpu.GpuEngine,
    mod: gpu.GpuModel,
    opt: optim.MuonOptimizer,
    d_bst: cu.CUdeviceptr,
    d_ev: cu.CUdeviceptr,
    d_sc: cu.CUdeviceptr,

    fn init(gpa: std.mem.Allocator, seed: u64, eval_c: u32) !DiagCell {
        const lay = ckpt.Layout.compute(256, 4, 64);
        var host_m = try cpu.CpuModel.initRandom(gpa, lay.D, lay.L, lay.M, seed);
        defer host_m.deinit(gpa);
        var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(lay, 32, 2), @max(gpu.estimateWorkBytes(lay, 32, 32, true), gpu.estimateWorkBytes(lay, 1, eval_c, false)));
        var mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
        mod.enableRtrl(&eng, 32);
        _ = eng.pinPersistentInL2();
        var opt = try optim.MuonOptimizer.init(gpa, &eng, lay, 32 * 32);
        var lm: [4]f32 = undefined;
        _ = optim.computeDepthLrDecay(lay.L, &lm);
        try opt.setDepthLrDecay(gpa, &eng, 4.0, &lm);
        return .{ .lay = lay, .eng = eng, .mod = mod, .opt = opt, .d_bst = mod.allocBatchState(&eng, 32), .d_ev = mod.allocBatchState(&eng, 1), .d_sc = eng.perm_arena.alloc(32 * 256 * @sizeOf(f32)) };
    }
    fn deinit(self: *DiagCell) void {
        self.opt.deinit();
        self.eng.deinit();
    }
};

pub const VecParity = struct { cos: f64, ratio: f64 };

pub fn vecParity(gpu_v: []const f32, cpu_v: []const f32) VecParity {
    return .{ .cos = cosineSim(gpu_v, cpu_v), .ratio = normRatio(gpu_v, cpu_v) };
}

pub const WyParity = struct {
    mean_dloss: f64,
    max_dloss: f64,
    state: VecParity,
    grad: VecParity,
    fir_st: VecParity,
    fir_gr: VecParity,
    bout_gr: VecParity,
    whead_gr: VecParity,
    emb_gr: VecParity,
    s2d_gr: VecParity,
};

pub fn checkWyParityModel(gpa: std.mem.Allocator, host_m: *const cpu.CpuModel, B: u32, C: u32, n_steps: usize) !WyParity {
    const b_u: usize = B;
    const c_u: usize = C;
    const T: usize = b_u * c_u;
    var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(host_m.lay, B, 0), gpu.estimateWorkBytes(host_m.lay, B, C, true));
    defer eng.deinit();
    const gmod = gpu.GpuModel.initFromCpu(&eng, host_m);
    const d_state = gmod.allocBatchState(&eng, B);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const st_cpu = try aa.alloc(f32, host_m.lay.stateFloats() * b_u);
    const st_gpu = try aa.alloc(f32, host_m.lay.stateFloats() * b_u);
    const grad_cpu = try aa.alloc(f32, host_m.lay.n_total);
    const grad_gpu = try aa.alloc(f32, host_m.lay.n_total);
    const seq = try aa.alloc(i16, T);
    const tgt = try aa.alloc(i32, T);
    const loss_cpu = try aa.alloc(f32, T);
    const loss_gpu = try aa.alloc(f32, T);
    @memset(st_cpu, 0.0);
    @memset(grad_cpu, 0.0);
    gmod.zeroBatchState(&eng, d_state, B);
    gmod.zeroGrad(&eng);

    var sum_dloss: f64 = 0.0;
    var max_dloss: f64 = 0.0;
    for (0..n_steps) |step| {
        for (0..T) |i| {
            seq[i] = @intCast((i * 19 + step * 37 + 33) % 95 + 32);
            tgt[i] = @intCast(((i + 1) * 19 + step * 37 + 33) % 95 + 32);
        }
        _ = try host_m.backwardBatch(gpa, seq, tgt, st_cpu, b_u, c_u, loss_cpu, grad_cpu);
        gmod.forwardBackwardBatch(&eng, seq, tgt, d_state, B, C, true, loss_gpu);
        for (loss_cpu, loss_gpu) |lc, lg| {
            const d = @abs(@as(f64, lc) - @as(f64, lg));
            sum_dloss += d;
            if (d > max_dloss) max_dloss = d;
        }
    }
    gmod.downloadBatchState(&eng, d_state, st_gpu, B);
    gmod.downloadGrad(&eng, grad_gpu);
    const lay = host_m.lay;
    const fir_st0 = lay.offFirState(0) * b_u;
    const fir_st_n = lay.L * 3 * lay.D * b_u;
    return .{
        .mean_dloss = sum_dloss / @as(f64, @floatFromInt(T * n_steps)),
        .max_dloss = max_dloss,
        .state = vecParity(st_gpu, st_cpu),
        .grad = vecParity(grad_gpu, grad_cpu),
        .fir_st = vecParity(st_gpu[fir_st0..][0..fir_st_n], st_cpu[fir_st0..][0..fir_st_n]),
        .fir_gr = vecParity(grad_gpu[lay.offWFir(0)..][0 .. lay.L * 4 * lay.D], grad_cpu[lay.offWFir(0)..][0 .. lay.L * 4 * lay.D]),
        .bout_gr = vecParity(grad_gpu[lay.offBOut()..][0..256], grad_cpu[lay.offBOut()..][0..256]),
        .whead_gr = vecParity(grad_gpu[lay.offWHead()..][0 .. 256 * lay.D], grad_cpu[lay.offWHead()..][0 .. 256 * lay.D]),
        .emb_gr = vecParity(grad_gpu[0 .. 256 * lay.D], grad_cpu[0 .. 256 * lay.D]),
        .s2d_gr = vecParity(grad_gpu[lay.n_dense..], grad_cpu[lay.n_dense..]),
    };
}

pub fn checkWyParity(gpa: std.mem.Allocator, D: usize, L: usize, M: usize, B: u32, C: u32, n_steps: usize, seed: u64) !WyParity {
    var host_m = try cpu.CpuModel.initRandom(gpa, D, L, M, seed);
    defer host_m.deinit(gpa);
    activate2dRotors(&host_m);
    return checkWyParityModel(gpa, &host_m, B, C, n_steps);
}

pub fn runValiditySuite(gpa: std.mem.Allocator, io: std.Io) !void {
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    std.debug.print("\n===========================================================================\n", .{});
    std.debug.print("[QHN VERIFY] 4-Gate Canonical Validity Suite (C=32 WY + Exact RTRL + Muon)\n", .{});
    std.debug.print("===========================================================================\n", .{});

    // Gate 1/4: Compact WY parity (256xL4xM64, 512xL8xM128) + Exact Zero-Noise 1D & 2D RTRL cross-tile parity
    std.debug.print("\n--- Gate 1/4: WY Parity & Exact Zero-Noise 1D/2D RTRL Parity ---\n", .{});
    for ([_][3]usize{ .{ 256, 4, 64 }, .{ 512, 8, 128 } }) |cfg| {
        const res = try checkWyParity(gpa, cfg[0], cfg[1], cfg[2], 2, 32, 1, 777 + cfg[0]);
        std.debug.print("  [WY]   {d}xL{d}xM{d} (B=2 C=32): grad_cos={d:.6}\n", .{ cfg[0], cfg[1], cfg[2], res.grad.cos });
        if (res.grad.cos <= 0.9994 or std.math.isNan(res.grad.cos)) return error.Gate1WyParityFailed;
    }
    const r1d = try checkRtrlExactLayer(gpa, 64, 3, 16, 2, 4, 301);
    const r2d = try checkRtrlExactLayer(gpa, 64, 4, 16, 3, 4, 302);
    std.debug.print("  [RTRL] 1D L2 Wu (B=4, R=1 exact): cos={d:.6} norm_ratio={d:.5} dyn_fd_rel={d:.4}\n", .{ r1d.cos, r1d.ratio, r1d.fd_rel });
    std.debug.print("  [RTRL] 2D L3 Wu (B=4, R=1 exact): cos={d:.6} norm_ratio={d:.5} dyn_fd_rel={d:.4}\n", .{ r2d.cos, r2d.ratio, r2d.fd_rel });
    if (r1d.cos <= 0.999 or r2d.cos <= 0.999 or @abs(r1d.ratio - 1.0) > 0.01 or @abs(r2d.ratio - 1.0) > 0.01 or r1d.fd_rel >= 2.5e-2 or r2d.fd_rel >= 2.5e-2) return error.Gate1RtrlFailed;
    std.debug.print("  [GATE 1 PASS]\n", .{});

    // Gate 2/4: Hurwitz Non-Abelian S_5 across C=32 RTRL tiles & 3x OOD (Theorem 3)
    std.debug.print("\n--- Gate 2/4: Hurwitz Non-Abelian S_5 (C=32 RTRL + Muon PE-3+1, 3x OOD) ---\n", .{});
    {
        const tab = S5Table.init();
        const B: u32 = 32;
        const C: u32 = 32;
        var cell = try DiagCell.init(gpa, 2026, C);
        defer cell.deinit();
        var seq: [B * C]i16 = undefined;
        var tgt: [B * C]i32 = undefined;
        var prng = std.Random.DefaultPrng.init(0x55550001);
        const rng = prng.random();
        var lane_st: [32]u8 = @splat(0);
        var lane_pos_ep: [32]u8 = undefined;
        var lane_started: [32]bool = undefined;
        for (0..B) |bi| {
            lane_pos_ep[bi] = @intCast(bi % 20);
            lane_started[bi] = (lane_pos_ep[bi] == 0);
        }
        const cfg = optim.MuonConfig{ .lr = 3.0e-3, .wd = 0.01 };
        for (0..1800) |_| {
            for (0..B) |bi| for (0..C) |ci| {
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
            };
            _ = cell.opt.stepBatch(&cell.eng, &cell.mod, &seq, &tgt, cell.d_bst, B, C, cfg, false);
        }
        cell.eng.sync();
        const id = try evalS5(gpa, &tab, &cell, 18, 48, 0x99990001);
        const ood = try evalS5(gpa, &tab, &cell, 54, 32, 0x99990002);
        std.debug.print("  [S5]   Diag (256xL4xM64): ID={d:5.1}% | 3x(1..54)={d:5.1}% | pure-OOD(20..54)={d:5.1}% (chance=0.83%)\n", .{ id.all * 100.0, ood.all * 100.0, ood.ood_only * 100.0 });
        if (id.all < 0.78 or ood.ood_only < 0.10) return error.Gate2S5Failed;
        std.debug.print("  [GATE 2 PASS]\n", .{});
    }

    // Gate 3/4: Cross-tile C=32 RTRL MQAR (lag 44..58 > C=32) & 64 KiB 0-reset O(1) stability
    std.debug.print("\n--- Gate 3/4: Cross-Tile C=32 RTRL MQAR & 64 KiB O(1) Stability ---\n", .{});
    {
        const B: u32 = 32;
        const C: u32 = 32;
        var cell = try DiagCell.init(gpa, 404, 4096);
        defer cell.deinit();
        var seq: [B * C]i16 = undefined;
        var tgt: [B * C]i32 = undefined;
        var prng = std.Random.DefaultPrng.init(0xA550C1A7);
        const rng = prng.random();
        var lane_ep: [32][36]u8 = undefined;
        var lane_cur: [32]usize = undefined;
        var started: [32]bool = @splat(false);
        for (0..B) |bi| {
            fillMqarEp(rng, &lane_ep[bi], 28, null);
            lane_cur[bi] = (bi * 7) % 36;
            if (lane_cur[bi] == 0) started[bi] = true;
        }
        const cfg = optim.MuonConfig{ .lr = 3.0e-3, .wd = 0.01 };
        for (0..1600) |_| {
            for (0..B) |bi| for (0..C) |ci| {
                const c = lane_cur[bi];
                if (c == 0) {
                    fillMqarEp(rng, &lane_ep[bi], 28, null);
                    started[bi] = true;
                }
                seq[bi * C + ci] = lane_ep[bi][c];
                tgt[bi * C + ci] = if (started[bi] and (c == 28 or c == 30 or c == 32 or c == 34)) @intCast(lane_ep[bi][c + 1]) else -1;
                lane_cur[bi] = (c + 1) % 36;
            };
            _ = cell.opt.stepBatch(&cell.eng, &cell.mod, &seq, &tgt, cell.d_bst, B, C, cfg, false);
        }
        cell.eng.sync();

        const prev_cap = cell.mod.out_scores_capture;
        cell.mod.out_scores_capture = cell.d_sc;
        var ep_ev: [64]u8 = undefined;
        var qp: [4]usize = undefined;
        var ev_seq: [32]i16 = undefined;
        var ev_tgt: [32]i32 = undefined;
        var ev_loss: [32]f32 = undefined;
        var h_sc: [32 * 256]f32 = undefined;
        var mq_ok: usize = 0;
        var mq_tot: usize = 0;
        for (0..64) |_| {
            fillMqarEp(rng, &ep_ev, 52, &qp);
            cell.mod.zeroBatchState(&cell.eng, cell.d_ev, 1);
            for (0..2) |ti| {
                for (0..32) |i| {
                    ev_seq[i] = ep_ev[ti * 32 + i];
                    ev_tgt[i] = if (ti * 32 + i + 1 < 64) ep_ev[ti * 32 + i + 1] else '\n';
                }
                cell.mod.forwardBackwardBatch(&cell.eng, &ev_seq, &ev_tgt, cell.d_ev, 1, 32, false, &ev_loss);
            }
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&h_sc, cell.d_sc, 32 * 256 * @sizeOf(f32), cell.eng.stream), "dl mq sc");
            cell.eng.sync();
            for (qp) |p| {
                const li = p - 32;
                if (argmax256(h_sc[li * 256 ..][0..256]) == @as(usize, @intCast(ev_tgt[li]))) mq_ok += 1;
                mq_tot += 1;
            }
        }
        cell.mod.out_scores_capture = prev_cap;
        const mq_acc = @as(f64, @floatFromInt(mq_ok)) / @as(f64, @floatFromInt(mq_tot));

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const aa = arena.allocator();
        const roll_s = try aa.alloc(i16, 4096);
        const roll_t = try aa.alloc(i32, 4096);
        const roll_l = try aa.alloc(f32, 4096);
        const h_st = try aa.alloc(f32, cell.lay.stateFloats());
        cell.mod.zeroBatchState(&cell.eng, cell.d_ev, 1);
        var max_loss: f32 = 0.0;
        for (0..16) |_| {
            for (0..4096) |i| {
                roll_s[i] = @intCast(rng.intRangeLessThan(u8, 32, 127));
                roll_t[i] = @intCast(rng.intRangeLessThan(u8, 32, 127));
            }
            cell.mod.forwardBackwardBatch(&cell.eng, roll_s, roll_t, cell.d_ev, 1, 4096, false, roll_l);
            for (roll_l) |lv| {
                if (!std.math.isFinite(lv)) return error.LyapunovDiverged;
                if (lv > max_loss) max_loss = lv;
            }
        }
        cell.mod.downloadBatchState(&cell.eng, cell.d_ev, h_st, 1);
        var st_sq: f64 = 0.0;
        for (h_st) |sv| {
            if (!std.math.isFinite(sv)) return error.LyapunovStateNonFinite;
            st_sq += @as(f64, sv) * @as(f64, sv);
        }
        const st_rms = @sqrt(st_sq / @as(f64, @floatFromInt(h_st.len)));
        std.debug.print("  [MQAR] Cross-tile recall (val->query lag 44..56B > C=32): {d:5.1}% (chance=10.0%)\n", .{mq_acc * 100.0});
        std.debug.print("  [O(1)] 0-reset T=65536B | state_bytes={d}B | state_rms={d:.4} | max_loss_nats={d:.3}\n", .{ cell.lay.stateFloats() * 4, st_rms, max_loss });
        if (mq_acc < 0.65 or st_rms >= 10.0 or max_loss >= 50.0) return error.Gate3MqarFailed;
        std.debug.print("  [GATE 3 PASS]\n", .{});
    }

    // Gate 4/4: Resolvent Muon PE-3+1 + phi^(-age_l) raw-byte streaming & 4:1 dyadic expansion
    std.debug.print("\n--- Gate 4/4: Muon PE-3+1 Raw-Byte Streaming & 4:1 Dyadic Expansion ---\n", .{});
    {
        const split = (EMBEDDED_CORPUS.len * 85) / 100;
        const tr = EMBEDDED_CORPUS[0..split];
        const va = EMBEDDED_CORPUS[split..];
        const lay = ckpt.Layout.compute(256, 4, 64);
        const B: u32 = 16;
        const C: u32 = 32;
        const T: usize = B * C;
        var host_m = try cpu.CpuModel.initRandom(gpa, lay.D, lay.L, lay.M, 777);
        defer host_m.deinit(gpa);
        var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(lay, B, 2), gpu.estimateWorkBytes(lay, B, C, true));
        defer eng.deinit();
        var mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
        mod.enableRtrl(&eng, B);
        var opt = try optim.MuonOptimizer.init(gpa, &eng, lay, T);
        defer opt.deinit();

        const init_bpb = mod.evalBytesBpb(&eng, va);
        const d_bst = mod.allocBatchState(&eng, B);
        var seq: [B * C]i16 = undefined;
        var tgt: [B * C]i32 = undefined;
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
            _ = opt.stepBatch(&eng, &mod, &seq, &tgt, d_bst, B, C, cfg, false);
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
        const t2_bpb = mod2.evalBytesBpb(&eng2, va);

        std.debug.print("  [MUON] Diag val_BPB: {d:.4} -> {d:.4} (delta={d:.4}) | W_out stable_rank/D={d:.3}\n", .{ init_bpb, val_bpb, val_bpb - init_bpb, sr });
        std.debug.print("  [4:1]  512xL8xM128 ({d} params) Step-0 val_BPB={d:.4}\n", .{ t2.lay.n_total, t2_bpb });
        if (val_bpb >= init_bpb - 1.5 or sr <= 0.15 or !std.math.isFinite(t2_bpb) or t2_bpb >= init_bpb - 1.0) return error.Gate4MuonExpandFailed;
        std.debug.print("  [GATE 4 PASS]\n", .{});
    }

    const dt_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1.0e9;
    std.debug.print("\n[QHN VERIFY COMPLETE] All 4 validity gates passed in {d:.2}s!\n", .{dt_s});
}
