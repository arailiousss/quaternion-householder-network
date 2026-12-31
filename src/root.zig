//! Quaternion Householder Network (`qhn`) — canonical `k=4` Quaternion FIR + Fractal `3:1` Period-16 (`1D`/`L2D`/`Q2D`) + `SO(4)` mHC + Static+Episodic Engram + untied Born-Cayley `k=4`.
//!   Part 1: Master Equation + CPU reference + `.safetensors` (`quat`, `ckpt`, `cpu`).
//!   Part 2: Minimal CUDA engine + direct multi-chunk `C = 32` Compact WY + head-major `Q2D` bank (`cuda`, `gpu`).
//!   Part 3: Exact Zero-Noise `1D + L2D + Q2D` `RTRL` (`C = infinity`).
//!   Part 4: `Resolvent Muon PE-3+1` + Spectral-uP + `phi^(-age_l)` + Sparse Resolvent RMSProp (`optim`).
//!   Part 5: Residual- and logit-aligned `4:1` block-diagonal dyadic expansion (`expand`).
//!   Part 6: 4-gate validity suite (`bench`) + minimal CLI (`main.zig`).

const std = @import("std");

pub const build_options = @import("build_options");
pub const quat = @import("quat.zig");
pub const ckpt = @import("ckpt.zig");
pub const cpu = @import("cpu.zig");
pub const expand = @import("expand.zig");
pub const optim = @import("optim.zig");
pub const cuda = if (build_options.enable_cuda) @import("cuda.zig") else struct {};
pub const gpu = if (build_options.enable_cuda) @import("gpu.zig") else struct {};
pub const bench = if (build_options.enable_cuda) @import("bench.zig") else struct {};

fn froSq(buf: []const f32) f64 {
    var s: f64 = 0.0;
    for (buf) |v| s += @as(f64, v) * @as(f64, v);
    return s;
}

fn bumpQuat(q: quat.Quat, i: usize, d: f32) quat.Quat {
    var v = [4]f32{ q.r, q.x, q.y, q.z };
    v[i] += d;
    return .{ .r = v[0], .x = v[1], .y = v[2], .z = v[3] };
}

test "Theorem 1A: Cayley contractivity & SU(2) unitary limit" {
    const gs = [_]f32{ -1000.0, -3.5, -0.25, 0.0, 0.1, 1.0, 17.0, 1000.0 };
    const ws = [_][3]f32{ .{ 0.0, 0.0, 0.0 }, .{ 0.3, -0.7, 0.2 }, .{ 12.0, -5.0, 9.0 }, .{ -100.0, 50.0, -20.0 } };
    const u = quat.Quat{ .r = 0.4, .x = -1.2, .y = 0.8, .z = -0.3 };

    for (gs) |g| for (ws) |w| {
        const gate = quat.cayley(g, w[0], w[1], w[2]);
        const n2 = gate.mu.normSq();
        try std.testing.expect(std.math.isFinite(n2) and n2 <= 1.0 + 1.0e-6);

        const r = g * g;
        const p = 1.0 + r;
        const diss = (4.0 * r) / (p * p + w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        try std.testing.expectApproxEqAbs(1.0 - diss, n2, 1.0e-5);
        try std.testing.expectApproxEqAbs(r * diss, gate.gamma.normSq(), 1.0e-4 * @max(@as(f32, 1.0), gate.gamma.normSq()));
        if (g == 0.0) {
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), n2, 1.0e-5);
            try std.testing.expectApproxEqAbs(u.normSq(), quat.step1d(u, u, gate).normSq(), 1.0e-4);
        } else if (w[0] == 0.0 and w[1] == 0.0 and w[2] == 0.0) {
            const fp = quat.step1d(u, u, gate);
            inline for (.{ "r", "x", "y", "z" }) |f| try std.testing.expectApproxEqAbs(@field(u, f), @field(fp, f), 1.0e-5);
        }
    };
}

test "Theorem 1B: quaternion algebra & mulBwd finite-difference check" {
    const a, const b, const c, const dc = .{ quat.Quat{ .r = 0.7, .x = -0.4, .y = 0.2, .z = 0.9 }, quat.Quat{ .r = -0.5, .x = 0.3, .y = -0.8, .z = 0.1 }, quat.Quat{ .r = 0.2, .x = 0.6, .y = -0.1, .z = -0.7 }, quat.Quat{ .r = 0.9, .x = -0.3, .y = 0.5, .z = -0.2 } };
    const ab_c, const a_bc = .{ quat.Quat.mul(quat.Quat.mul(a, b), c), quat.Quat.mul(a, quat.Quat.mul(b, c)) };
    inline for (.{ "r", "x", "y", "z" }) |f| try std.testing.expectApproxEqAbs(@field(ab_c, f), @field(a_bc, f), 1.0e-6);
    try std.testing.expectApproxEqAbs(a.norm() * b.norm(), quat.Quat.mul(a, b).norm(), 1.0e-5);
    const ab, const ba = .{ quat.Quat.mul(a, b), quat.Quat.mul(b, a) };
    try std.testing.expect(@abs(ab.x - ba.x) + @abs(ab.y - ba.y) + @abs(ab.z - ba.z) > 0.1);
    const grads = quat.Quat.mulBwd(a, b, dc);
    const eps: f32 = 2.0e-3;
    const da_arr, const db_arr = .{ [4]f32{ grads.da.r, grads.da.x, grads.da.y, grads.da.z }, [4]f32{ grads.db.r, grads.db.x, grads.db.y, grads.db.z } };
    inline for (0..4) |i| {
        const pa, const ma = .{ quat.Quat.mul(bumpQuat(a, i, eps), b), quat.Quat.mul(bumpQuat(a, i, -eps), b) };
        const pb, const mb = .{ quat.Quat.mul(a, bumpQuat(b, i, eps)), quat.Quat.mul(a, bumpQuat(b, i, -eps)) };
        try std.testing.expectApproxEqAbs(da_arr[i], ((pa.r - ma.r) * dc.r + (pa.x - ma.x) * dc.x + (pa.y - ma.y) * dc.y + (pa.z - ma.z) * dc.z) / (2.0 * eps), 1.0e-3);
        try std.testing.expectApproxEqAbs(db_arr[i], ((pb.r - mb.r) * dc.r + (pb.x - mb.x) * dc.x + (pb.y - mb.y) * dc.y + (pb.z - mb.z) * dc.z) / (2.0 * eps), 1.0e-3);
    }
}

test "Theorem 2A: 2D Householder with M=1 reduces identically to 1D Cayley" {
    const D = 8;
    var H2d = [_]f32{ 0.3, -0.5, 0.2, 0.8, -0.4, 0.1, 0.6, -0.2 };
    var h1d = H2d;
    const one = [_]f32{1.0};
    var kv: [D]f32 = undefined;
    var dlt: [D]f32 = undefined;
    var y: [D]f32 = undefined;

    for (0..16) |t| {
        const tf: f32 = @floatFromInt(t);
        const u = [_]f32{
            @sin(tf * 0.7), @cos(tf * 0.5),  @sin(tf * 1.1), @cos(tf * 0.3),
            @sin(tf * 0.9), -@cos(tf * 0.4), @sin(tf * 0.2), @cos(tf * 1.3),
        };
        const g_t = 0.15 * @sin(tf);
        const gate = quat.cayley(g_t, 0.0, 0.0, 0.0);
        quat.step2d(&H2d, &u, &one, &one, quat.realBeta(g_t), &one, &kv, &dlt, &y);
        for (0..D / 4) |k| {
            const hn = quat.step1d(.{ .r = h1d[4 * k], .x = h1d[4 * k + 1], .y = h1d[4 * k + 2], .z = h1d[4 * k + 3] }, .{ .r = u[4 * k], .x = u[4 * k + 1], .y = u[4 * k + 2], .z = u[4 * k + 3] }, gate);
            h1d[4 * k ..][0..4].* = .{ hn.r, hn.x, hn.y, hn.z };
        }
        for (0..D) |j| {
            try std.testing.expectApproxEqAbs(h1d[j], H2d[j], 1.0e-5);
            try std.testing.expectApproxEqAbs(h1d[j], y[j], 1.0e-5);
        }
    }
}

test "Theorem 2B: 2D spectral contractivity & g=0 isometry" {
    const M, const D = .{ 16, 16 };
    var prng = std.Random.DefaultPrng.init(0x51a1_2026);
    const rng = prng.random();
    var H: [M * D]f32 = undefined;
    var H_u: [M * D]f32 = undefined;
    for (&H) |*v| v.* = @floatCast(rng.floatNorm(f64));
    @memcpy(&H_u, &H);
    const norm0 = @sqrt(froSq(&H));
    const zero_u: [D]f32 = @splat(0.0);
    const one_al: [M]f32 = @splat(1.0);
    var raw_a: [M]f32 = undefined;
    var a: [M]f32 = undefined;
    var slot_al: [M]f32 = undefined;
    var kv: [D]f32 = undefined;
    var dlt: [D]f32 = undefined;
    var y: [D]f32 = undefined;
    var prev_c = norm0;
    for (0..256) |_| {
        for (&raw_a) |*v| v.* = @floatCast(rng.floatNorm(f64));
        _ = quat.l2Normalize(&raw_a, &a);
        const g: f32 = @floatCast(0.2 + @abs(rng.floatNorm(f64)));
        for (&slot_al) |*v| v.* = quat.globalDecay(@floatCast(0.1 + @abs(rng.floatNorm(f64))));
        quat.step2dRot(&H_u, &zero_u, &a, &a, quat.realBeta(0.0), 0.7, &one_al, &kv, &dlt, &y);
        quat.step2dRot(&H, &zero_u, &a, &a, quat.realBeta(g), 0.7, &slot_al, &kv, &dlt, &y);
        const cur_c = @sqrt(froSq(&H));
        try std.testing.expect(cur_c <= prev_c + 1.0e-5);
        prev_c = cur_c;
    }
    try std.testing.expectApproxEqAbs(norm0, @sqrt(froSq(&H_u)), 1.0e-4);
}

test "Theorem 7: dyadic parameter counts, 128x512 head quantum & tier state sizes" {
    const specs = [_]struct { t: usize, dense_base: usize, engram_blk: usize, st_base: usize, h: usize }{
        .{ .t = 1, .dense_base = 931_987_456, .engram_blk = 8 * (2 * 256 * 2048 + (524_288 + 1024) * 512), .st_base = 8_585_216, .h = 4 },
        .{ .t = 2, .dense_base = 7_451_443_200, .engram_blk = 16 * (2 * 512 * 4096 + (1_048_576 + 1024) * 1024), .st_base = 34_340_864, .h = 8 },
        .{ .t = 3, .dense_base = 59_600_011_264, .engram_blk = 32 * (2 * 1024 * 8192 + (2_097_152 + 1024) * 2048), .st_base = 137_363_456, .h = 16 },
        .{ .t = 4, .dense_base = 476_783_312_896, .engram_blk = 64 * (2 * 2048 * 16384 + (4_194_304 + 1024) * 4096), .st_base = 549_453_824, .h = 32 },
    };
    for (specs) |s| {
        const td = ckpt.tierDims(s.t);
        const lay = ckpt.Layout.compute(td.D, td.L, td.M);
        const old_wg = ((lay.nHeads() + 7) / 8) * 8;
        const old_P = 2 * td.D + ((3 * lay.nHeads() * lay.mHead() + old_wg + 15) / 16) * 16;
        const old_Pq2 = 2 * td.D + ((2 * lay.nHeads() * lay.mHead() + old_wg + 15) / 16) * 16;
        const p_extra = (lay.n2d() * (lay.P - old_P) + lay.nQ2d() * (lay.P_q2d - old_Pq2)) * td.D;
        const q2_st_extra = lay.nQ2d() * (lay.q2dStateFloats() - td.M * lay.dHead()) * 4;
        try std.testing.expectEqual(s.dense_base + p_extra - (lay.nQ2d() * (old_P - old_Pq2) * td.D) + 256 * td.D + 256 + 2 * td.L * 16 + td.L * 4 * td.D + s.engram_blk, lay.n_total);
        try std.testing.expectEqual(s.st_base + q2_st_extra + 36 + td.L * 3 * td.D * 4, lay.stateFloats() * 4);
        try std.testing.expectEqual(s.h, lay.nHeads());
        try std.testing.expectEqual(@as(usize, 128), lay.mHead());
        try std.testing.expectEqual(@as(usize, 512), lay.dHead());
    }
}

test "Zero-clamp Lyapunov boundedness: 64 KiB random stream with b_g = 0" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 4, 8 }) |L_chk| {
        var model = try cpu.CpuModel.initRandom(gpa, 32, L_chk, 8, 42);
        defer model.deinit(gpa);
        for (0..model.lay.L) |l| @memset(model.W[model.lay.offBG(l) .. model.lay.offBG(l) + model.lay.D], 0.0);

        var s = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
        defer s.deinit(gpa);
        const st = try model.allocState(gpa);
        defer gpa.free(st);

        var prng = std.Random.DefaultPrng.init(0xcafe_babe);
        const rng = prng.random();
        var logits: [256]f32 = undefined;
        for (0..65_536) |_| model.stepByte(&s, st, rng.int(u8), &logits);

        var sq: f64 = 0.0;
        for (st) |v| {
            try std.testing.expect(std.math.isFinite(v));
            sq += @as(f64, v) * @as(f64, v);
        }
        try std.testing.expect(@sqrt(sq / @as(f64, @floatFromInt(st.len))) < 10.0);
        for (logits) |v| try std.testing.expect(std.math.isFinite(v) and @abs(v) < 50.0);
    }
}

test "Safetensors round-trip checkpoint compatibility" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var model = try cpu.CpuModel.initRandom(gpa, 32, 4, 8, 7);
    defer model.deinit(gpa);
    model.opt_step = 123;
    model.h_init[0] = 0.42;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    for ([_]bool{ true, false }) |save_h| {
        const path = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/rt_{d}.safetensors", .{ tmp.sub_path, @intFromBool(save_h) });
        try model.saveCkpt(gpa, io, path, save_h);
        const hdr = try ckpt.readHeader(gpa, io, path);
        try std.testing.expect(hdr.version == ckpt.VERSION and hdr.opt_step == 123);
        var rel = try cpu.CpuModel.loadCkpt(gpa, io, path, false);
        defer rel.deinit(gpa);
        try std.testing.expect(rel.opt_step == model.opt_step and rel.lay.n_total == model.lay.n_total);
        try std.testing.expectEqualSlices(f32, model.W, rel.W);
        if (save_h) try std.testing.expectEqualSlices(f32, model.h_init, rel.h_init) else try std.testing.expectEqual(@as(f32, 0.0), rel.h_init[0]);
    }
}

fn perturbModel(m: *cpu.CpuModel, trained: bool) void {
    const D = m.lay.D;
    for (0..m.lay.L) |l| {
        if (m.lay.is2d(l)) {
            const bg = m.W[m.lay.offBG(l)..];
            for (0..m.lay.nHeads()) |h| {
                bg[h] = 0.75 + 0.15 * @as(f32, @floatFromInt(h));
                for (0..m.lay.mHead()) |mi| bg[m.lay.nHeads() + h * m.lay.mHead() + mi] = 0.08 + 0.10 * @as(f32, @floatFromInt((mi + h) % 5));
                for (m.W[m.lay.offWIn(l) + (2 * D + 2 * m.lay.nHeads() * m.lay.mHead() + m.lay.nHeads() + h) * D ..][0..D], 0..) |*v, ci| v.* = if (((h + ci) & 1) == 0) 0.03 else -0.02;
            }
        } else if (m.lay.isQ2d(l)) {
            const bg = m.W[m.lay.offBG(l)..];
            for (0..m.lay.nHeads()) |h| bg[h] = 0.75 + 0.12 * @as(f32, @floatFromInt(h));
        }
        if (trained) for (m.W[m.lay.offWFir(l)..][0 .. 4 * D], 0..) |*v, i| {
            v.* += @as(f32, @floatFromInt(@as(i32, @intCast((i + 3 * l) % 5)) - 2)) * 0.1;
        };
    }
    if (!trained) return;
    for (0..m.lay.nSparse2d()) |s| for (m.W[m.lay.offMS(s)..][0 .. m.lay.sTotalRows() * 2 * m.lay.d_s], 0..) |*v, i| if (v.* == 0.0) {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i + s) % 7)) - 3)) * 0.2;
    };
    for (m.W[m.lay.offBOut()..][0..256], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;
    for (m.W[m.lay.offWHead()..][0 .. 256 * D], 0..) |*v, i| v.* += @as(f32, @floatFromInt(@as(i32, @intCast((i * 5 + 1) % 9)) - 4)) * 0.03;
    for (0..2 * m.lay.L) |k| for (m.W[m.lay.offBHc(k)..][0..14], 0..) |*v, i| {
        v.* += @as(f32, @floatFromInt(@as(i32, @intCast((k + i) % 5)) - 2)) * 0.05;
    };
}

fn checkCentralFd(gpa: std.mem.Allocator, model: *cpu.CpuModel, seq: []const i16, tgt: []const i32, st_init: []const f32, B: usize, C: usize, n_tiles: usize, grad: []const f32, probe_indices: []const usize) !void {
    const st = try gpa.alloc(f32, st_init.len);
    defer gpa.free(st);
    const dummy = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(dummy);
    const losses = try gpa.alloc(f32, B * C);
    defer gpa.free(losses);
    const eps: f32 = 5.0e-3;
    for (probe_indices) |idx| {
        const ana: f64 = grad[idx];
        const orig = model.W[idx];
        var l_pm: [2]f64 = .{ 0.0, 0.0 };
        for ([_]f32{ eps, -eps }, 0..) |dv, si| {
            model.W[idx] = orig + dv;
            @memcpy(st, st_init);
            for (0..n_tiles) |ti| {
                @memset(dummy, 0.0);
                l_pm[si] += try model.backwardBatch(gpa, seq[ti * B * C ..][0 .. B * C], tgt[ti * B * C ..][0 .. B * C], st, B, C, losses, dummy);
            }
        }
        model.W[idx] = orig;
        const num: f64 = (l_pm[0] - l_pm[1]) / (@as(f64, orig + eps) - @as(f64, orig - eps));
        const rel = @abs(ana - num) / @max(@as(f64, 1.0e-1), @max(@abs(ana), @abs(num)));
        if (rel >= 1.0e-2) std.debug.print("CPU BPTT FD MISMATCH idx={d}: ana={e:.6} num={e:.6} rel={e:.3}\n", .{ idx, ana, num, rel });
        try std.testing.expect(rel < 1.0e-2);
    }
}

fn evalAndCheckFd(gpa: std.mem.Allocator, model: *cpu.CpuModel, seq: []const i16, tgt: []const i32, B: usize, C: usize, probes: []const usize) !void {
    const st = try gpa.alloc(f32, model.lay.stateFloats() * B);
    defer gpa.free(st);
    const grad = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(grad);
    const losses = try gpa.alloc(f32, B * C);
    defer gpa.free(losses);
    @memset(st, 0.0);
    @memset(grad, 0.0);
    _ = try model.backwardBatch(gpa, seq, tgt, st, B, C, losses, grad);
    @memset(st, 0.0);
    try checkCentralFd(gpa, model, seq, tgt, st, B, C, 1, grad, probes);
}

test "Part 2A: analytical CPU BPTT matches central finite differences" {
    const gpa = std.testing.allocator;
    const D = 32;
    var model = try cpu.CpuModel.initRandom(gpa, D, 4, 16, 12345);
    defer model.deinit(gpa);
    perturbModel(&model, true);
    const seq = [_]i16{ 'i', 'f', ' ', '(', 'a', ')', 'x', '+', 'y', '=', '1', ';' };
    const tgt = [_]i32{ 'f', ' ', '(', 'a', ')', -1, '+', 'y', '=', '1', ';', '\n' };
    const H3, const hm3, const wg3 = .{ model.lay.nHeads(), model.lay.nHeads() * model.lay.mHead(), model.lay.wgRows() };
    var win_probe: u64 = 0;
    for (seq[0..4]) |sb| win_probe = (win_probe << 8) | @as(u64, @intCast(sb));
    const ms_p = model.lay.offMS(0) + @as(usize, quat.hashByteSuffix(win_probe, quat.S2D_LENS[2], quat.S2D_SEEDS[2], @intCast(model.lay.s_rows - 1))) * 2 * model.lay.d_s;
    const w0, const w2, const w3 = .{ model.lay.offWIn(0), model.lay.offWIn(2), model.lay.offWIn(3) };
    try evalAndCheckFd(gpa, &model, &seq, &tgt, 2, 6, &.{
        @as(usize, 'i') * D + 3,             model.lay.offWHead() + @as(usize, 's') * D + 4, model.lay.offBOut() + @as(usize, 's'),          model.lay.offBOut() + @as(usize, ' '),
        w0 + 5,                              w0 + D * D + 2,                                 w0 + (D + 4) * D + 1,                           w0 + (2 * D + 2) * D + 5,
        model.lay.offWOut(0) + 11,           model.lay.offWGate(0) + 7,                      model.lay.offWUp(0) + 13,                       model.lay.offWDown(0) + 19,
        model.lay.offBG(0) + 1,              model.lay.offWFir(0) + 1,                       model.lay.offWFir(0) + 2 * D + 2,               model.lay.offWFir(3) + D + 3,
        model.lay.offBHc(0) + 1,             model.lay.offBHc(0) + 5,                        model.lay.offBHc(0) + 9,                        model.lay.offBHc(0) + 12,
        model.lay.offBHc(1) + 2,             model.lay.offBHc(1) + 6,                        model.lay.offBHc(1) + 10,                       model.lay.offBHc(1) + 13,
        model.lay.offWSq(0) + 2 * D + 5,     model.lay.offWSo(0) + D + 7,                    ms_p + 1,                                       ms_p + model.lay.d_s + 2,
        w2 + 7,                              w2 + D * D + 2,                                 w2 + (2 * D + 3) * D + 3,                       model.lay.offWOut(2) + 5,
        w3 + 7,                              w3 + 10 * D + 5,                                w3 + (D + 2) * D + 4,                           w3 + (2 * D) * D + 2,
        w3 + (2 * D + hm3 / 2) * D + 3,      w3 + (2 * D + hm3 + 1) * D + 4,                 w3 + (2 * D + 2 * hm3) * D + 2,                 w3 + (2 * D + 2 * hm3 + H3 - 1) * D + 1,
        w3 + (2 * D + 2 * hm3 + H3) * D + 2, w3 + (2 * D + 2 * hm3 + wg3) * D + 2,           w3 + (2 * D + 2 * hm3 + wg3 + hm3 - 1) * D + 5, model.lay.offWOut(3) + 9,
        model.lay.offWUp(3) + 17,            model.lay.offWDown(3) + 23,                     model.lay.offBG(3),                             model.lay.offBG(3) + 2,
        model.lay.offBG(3) + H3 - 1,         model.lay.offBG(3) + H3,                        model.lay.offBG(3) + H3 + hm3 - 1,
    });

    // L=16 M=32 (H=4, m_h=8) C=8 Fractal 3:1 Multi-Head Q2D FD check on L15
    const D16 = 64;
    var m16 = try cpu.CpuModel.initRandom(gpa, D16, 16, 32, 54321);
    defer m16.deinit(gpa);
    perturbModel(&m16, true);
    const w15, const dh15, const hm15 = .{ m16.lay.offWIn(15), m16.lay.dHead(), m16.lay.nHeads() * m16.lay.mHead() };
    try evalAndCheckFd(gpa, &m16, &.{ 'a', '=', '4', ';', 'b', '=', '9', ';' }, &.{ '=', '4', ';', 'b', '=', '9', ';', 'c' }, 1, 8, &.{
        w15 + 3,                                  w15 + dh15 * D16 + 5,                 w15 + (D16 + 2) * D16 + 4,
        w15 + (2 * D16 + 1) * D16 + 3,            w15 + (2 * D16 + hm15 + 2) * D16 + 5, w15 + (2 * D16 + 2 * hm15) * D16 + 2,
        w15 + (2 * D16 + 2 * hm15 + 3) * D16 + 1, m16.lay.offWOut(15) + 9,              m16.lay.offBG(15),
        m16.lay.offBG(15) + 3,
    });
}

fn checkGpuVsCpuParity(gpa: std.mem.Allocator, D: usize, L: usize, M: usize, B: u32, C: u32, n_steps: usize, seed: u64) !void {
    if (!build_options.enable_cuda) return;
    const p = try bench.checkWyParity(gpa, D, L, M, B, C, n_steps, seed);
    const s: f64 = @as(f64, @floatFromInt(@max(@as(usize, 1), L / 2))) * @sqrt(@as(f64, @floatFromInt(n_steps)));
    if (p.mean_dloss >= 1.0e-2 * s or p.max_dloss >= 7.5e-2 * s or p.state.cos <= 1.0 - 3.0e-4 * s or p.grad.cos <= 1.0 - 3.0e-4 * s or @abs(p.state.ratio - 1.0) >= 1.5e-2 * s or @abs(p.grad.ratio - 1.0) >= 1.5e-2 * s or std.math.isNan(p.grad.cos)) {
        std.debug.print("GPU-CPU PARITY FAIL D={d} L={d} M={d} B={d} C={d} steps={d}: mean={e:.3} max={e:.3} st=({d:.6},{d:.4}) gr=({d:.6},{d:.4})\n", .{ D, L, M, B, C, n_steps, p.mean_dloss, p.max_dloss, p.state.cos, p.state.ratio, p.grad.cos, p.grad.ratio });
        return error.GpuCpuParityFailed;
    }
}

test "Part 2B: GPU C=32 Compact WY forward+backward parity vs CPU analytical BPTT" {
    if (!build_options.enable_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    try checkGpuVsCpuParity(gpa, 256, 4, 32, 4, 32, 3, 777);
    try checkGpuVsCpuParity(gpa, 512, 8, 64, 2, 32, 2, 888);
    try checkGpuVsCpuParity(gpa, 256, 16, 128, 2, 32, 1, 889);
}

test "Part 2C: GPU direct multi-chunk Compact WY (C=64, C=256) & multi-chunk Q2D parity" {
    if (!build_options.enable_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    try checkGpuVsCpuParity(gpa, 64, 4, 32, 2, 256, 1, 901);
    try checkGpuVsCpuParity(gpa, 256, 4, 128, 2, 64, 1, 902);
    // Multi-chunk Q2D (n_qch=2, 32x bank turnover): readout + grad are slot-permutation invariant under BF16 argmin tie-breaks.
    const pq = try bench.checkWyParity(gpa, 64, 16, 32, 2, 256, 1, 903);
    try std.testing.expect(pq.mean_dloss < 2.0e-2 and pq.grad.cos > 0.999 and @abs(pq.grad.ratio - 1.0) < 2.0e-2 and @abs(pq.state.ratio - 1.0) < 2.0e-2);
}

test "Part 2D: 256xL4xM32 GPU vs CPU evalBytesBpb parity" {
    if (!build_options.enable_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var t1 = try cpu.CpuModel.initRandom(gpa, 256, 4, 32, 2026);
    defer t1.deinit(gpa);
    perturbModel(&t1, false);

    const sample = "Quaternion Householder Network: exact direct multi-chunk C=32 Compact WY recurrence!";
    var logits: [256]f32 = undefined;
    const bpb_cpu = try t1.evalBytesBpb(gpa, sample, &logits);

    var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(t1.lay, 1, 1), gpu.estimateWorkBytes(t1.lay, 1, gpu.C_CHUNK, false));
    defer eng.deinit();
    var gmod = try gpu.GpuModel.initFromCpu(gpa, &eng, &t1);
    defer gmod.deinit();
    const bpb_gpu = gmod.evalBytesBpb(&eng, sample);
    try std.testing.expect(std.math.isFinite(bpb_gpu) and @abs(bpb_gpu - bpb_cpu) < 5.0e-3);
}

test "Part 2E: nonidentity FIR and nonzero output bias across multiple streaming tiles" {
    const gpa = std.testing.allocator;
    var model = try cpu.CpuModel.initRandom(gpa, 64, 4, 16, 2027);
    defer model.deinit(gpa);
    perturbModel(&model, true);
    try std.testing.expect(froSq(model.W[model.lay.offWFir(0) + model.lay.D ..][0 .. 3 * model.lay.D]) > 0.1 and froSq(model.W[model.lay.offBOut()..][0..256]) > 1.0);

    const stream = "Quaternion FIR carry + b_out!";
    var sc = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
    defer sc.deinit(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const st_step, const st_tile, const st_mid = .{ try aa.alloc(f32, model.lay.stateFloats()), try aa.alloc(f32, model.lay.stateFloats()), try aa.alloc(f32, model.lay.stateFloats()) };
    const grad, const grad_full = .{ try aa.alloc(f32, model.lay.n_total), try aa.alloc(f32, model.lay.n_total) };
    @memset(st_step, 0.0);
    @memset(st_tile, 0.0);
    @memset(grad, 0.0);
    var logits: [256]f32 = undefined;
    var losses: [8]f32 = undefined;
    var seq: [8]i16 = undefined;
    var tgt: [8]i32 = undefined;
    var ep_tile = [1]quat.EpisodicCache{try quat.EpisodicCache.init(gpa)};
    defer ep_tile[0].deinit(gpa);
    var ep_mid = [1]quat.EpisodicCache{try quat.EpisodicCache.init(gpa)};
    defer ep_mid[0].deinit(gpa);
    for (0..3) |ti| {
        if (ti == 1) {
            @memcpy(st_mid, st_tile);
            ep_mid[0].copyFrom(&ep_tile[0]);
        }
        var ref_l0: f32 = 0.0;
        for (0..8) |ci| {
            const b_in, const b_tg = .{ stream[ti * 8 + ci], stream[ti * 8 + ci + 1] };
            seq[ci] = b_in;
            tgt[ci] = b_tg;
            model.stepByte(&sc, st_step, b_in, &logits);
            if (ci == 0) {
                var sw: f64 = 0.0;
                for (logits) |v| sw += @as(f64, quat.bornCayley4(v).w);
                ref_l0 = @floatCast(@log(sw) - @log(@as(f64, quat.bornCayley4(logits[b_tg]).w)));
            }
        }
        _ = try model.backwardBatchWithEp(gpa, &seq, &tgt, st_tile, 1, 8, &losses, grad, &ep_tile);
        try std.testing.expectApproxEqAbs(ref_l0, losses[0], 1.0e-4);
    }
    const fir0, const fir_n = .{ model.lay.offFirState(0), model.lay.L * 3 * model.lay.D };
    for (st_step[fir0..][0..fir_n], st_tile[fir0..][0..fir_n]) |av, bv| try std.testing.expectApproxEqAbs(av, bv, 1.0e-5);
    try std.testing.expect(froSq(st_tile[fir0..][0..fir_n]) > 1.0 and froSq(grad[model.lay.offWFir(0)..][0 .. model.lay.L * 4 * model.lay.D]) > 1.0e-4 and froSq(grad[model.lay.offBOut()..][0..256]) > 1.0e-4);

    // Unrolled 2-tile dynamic-state FD (tile 0 masked, W perturbed BEFORE tile 0 -> dynamic fir_carry & H) vs fixed-st_mid separation
    var seq16: [16]i16 = undefined;
    var tgt16: [16]i32 = undefined;
    var losses16: [16]f32 = undefined;
    for (0..16) |ci| {
        seq16[ci] = stream[ci];
        tgt16[ci] = if (ci < 8) -1 else stream[ci + 1];
    }
    @memset(st_step, 0.0);
    @memset(grad_full, 0.0);
    _ = try model.backwardBatch(gpa, &seq16, &tgt16, st_step, 1, 16, &losses16, grad_full);
    @memcpy(st_step, st_mid);
    ep_tile[0].copyFrom(&ep_mid[0]);
    @memset(grad, 0.0);
    _ = try model.backwardBatchWithEp(gpa, seq16[8..16], tgt16[8..16], st_step, 1, 8, &losses, grad, &ep_tile);

    const D = model.lay.D;
    const p_dyn = [_]usize{
        model.lay.offWFir(0) + 1,         model.lay.offWFir(0) + D + 2,                         model.lay.offWFir(0) + 2 * D + 3, model.lay.offWFir(0) + 3 * D + 1,
        model.lay.offWFir(3) + 2 * D + 1, model.lay.offWFir(3) + 3 * D + 2,                     model.lay.offWIn(0) + 5,          model.lay.offWIn(3) + 7,
        model.lay.offBOut() + stream[9],  model.lay.offWHead() + @as(usize, stream[9]) * D + 5,
    };
    @memset(st_step, 0.0);
    try checkCentralFd(gpa, &model, &seq16, &tgt16, st_step, 1, 8, 2, grad_full, &p_dyn);
    try checkCentralFd(gpa, &model, seq16[8..16], tgt16[8..16], st_mid, 1, 8, 1, grad, p_dyn[1..4]);
    // Verify incoming-state cross-tile Jacobian is genuinely non-zero on W_fir/W_in and identically zero on b_out/W_head
    try std.testing.expect(@abs(grad_full[p_dyn[0]] - grad[p_dyn[0]]) > 1.0e-3 and @abs(grad_full[p_dyn[6]] - grad[p_dyn[6]]) > 1.0e-3 and @abs(grad_full[p_dyn[7]] - grad[p_dyn[7]]) > 1.0e-3);
    try std.testing.expectApproxEqAbs(grad_full[p_dyn[8]], grad[p_dyn[8]], 1.0e-5);
    try std.testing.expectApproxEqAbs(grad_full[p_dyn[9]], grad[p_dyn[9]], 1.0e-5);

    if (build_options.enable_cuda) {
        const p = try bench.checkWyParityModel(gpa, &model, 2, 32, 3);
        try std.testing.expect(p.mean_dloss < 2.0e-2 and p.max_dloss < 1.5e-1);
        for ([_]struct { vp: bench.VecParity, c: f64, dr: f64 }{
            .{ .vp = p.state, .c = 0.999, .dr = 1.5e-2 },    .{ .vp = p.grad, .c = 0.999, .dr = 1.5e-2 },
            .{ .vp = p.fir_st, .c = 0.9995, .dr = 1.0e-2 },  .{ .vp = p.fir_gr, .c = 0.9985, .dr = 1.5e-2 },
            .{ .vp = p.bout_gr, .c = 0.9995, .dr = 1.0e-2 }, .{ .vp = p.whead_gr, .c = 0.9995, .dr = 1.0e-2 },
            .{ .vp = p.emb_gr, .c = 0.9985, .dr = 1.5e-2 },  .{ .vp = p.s2d_gr, .c = 0.999, .dr = 2.0e-2 },
        }) |chk| try std.testing.expect(chk.vp.cos > chk.c and @abs(chk.vp.ratio - 1.0) < chk.dr);
    }
}

test "Part 3: Exact Zero-Noise 1D and 2D Quaternion RTRL cross-tile parity vs C=64 BPTT" {
    if (!build_options.enable_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const r1 = try bench.checkRtrlExactLayer(gpa, 64, 3, 16, 2, 4, 311);
    const r2 = try bench.checkRtrlExactLayer(gpa, 64, 4, 16, 3, 4, 312);
    try std.testing.expect(r1.cos > 0.999 and @abs(r1.ratio - 1.0) < 0.01 and r1.fd_rel < 2.5e-2);
    try std.testing.expect(r2.cos > 0.999 and @abs(r2.ratio - 1.0) < 0.01 and r2.fd_rel < 2.5e-2);
}

test "Part 4A: depth-geometric LR decay phi^(-age_l) and stableRank invariants" {
    var lm_t1: [4]f32 = undefined;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), optim.computeDepthLrDecay(4, &lm_t1), 1.0e-6);
    for (lm_t1) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1.0e-6);

    var lm_t2: [8]f32 = undefined;
    const emb_t2 = optim.computeDepthLrDecay(8, &lm_t2);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(optim.PHI_INV)), emb_t2, 1.0e-6);
    for (0..4) |i| try std.testing.expectApproxEqAbs(@as(f32, @floatCast(optim.PHI_INV)), lm_t2[i], 1.0e-6);
    for (4..8) |i| try std.testing.expectApproxEqAbs(@as(f32, 1.0), lm_t2[i], 1.0e-6);

    // Identity matrix has exact stable rank = D; rank-1 matrix has exact stable rank = 1.
    var eye: [16 * 16]f32 = @splat(0.0);
    for (0..16) |i| eye[i * 16 + i] = 1.0;
    try std.testing.expectApproxEqAbs(@as(f64, 16.0), optim.stableRank(&eye, 16, 16), 1.0e-2);
    var r1: [16 * 16]f32 = undefined;
    for (0..16) |r| {
        for (0..16) |c| r1[r * 16 + c] = @as(f32, @floatFromInt(r + 1)) * @as(f32, @floatFromInt(c + 1));
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), optim.stableRank(&r1, 16, 16), 1.0e-2);

    // Polar Express PE-3+1 minimax spectral response across [4e-3, 1.0] (with 1.02 Frobenius pre-scale).
    try std.testing.expectEqual(@as(f32, 0.0), optim.POLAR_EXPRESS_COEFFS[optim.NS_STEPS - 1][2]);
    for (0..1000) |i| {
        const frac = @as(f64, @floatFromInt(i)) / 999.0;
        var x: f32 = @floatCast(4.0e-3 * std.math.pow(f64, 250.0, frac) / 1.02);
        for (optim.POLAR_EXPRESS_COEFFS) |pe| {
            const x2 = x * x;
            x = x * (pe[0] + x2 * (pe[1] + x2 * pe[2]));
        }
        try std.testing.expect(std.math.isFinite(x) and x > 0.71 and x < 1.28);
    }
}

test "Part 4B: Resolvent Muon PE-3+1 + Exact RTRL zero-clamp training and CUDA Graph replay" {
    if (!build_options.enable_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const lay = ckpt.Layout.compute(64, 4, 16);
    const B: u32, const C: u32, const K: u32 = .{ 8, 32, 2 };
    var host_m = try cpu.CpuModel.initRandom(gpa, lay.D, lay.L, lay.M, 555);
    defer host_m.deinit(gpa);
    var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(lay, B, 1), gpu.estimateWorkBytes(lay, B, C, true));
    defer eng.deinit();
    var mod = try gpu.GpuModel.initFromCpu(gpa, &eng, &host_m);
    defer mod.deinit();
    mod.enableRtrl(&eng, B);
    var opt = try optim.MuonOptimizer.init(gpa, &eng, lay, B * C * K);
    defer opt.deinit();
    const d_st = mod.allocBatchState(&eng, B);
    const pattern = "Quaternion Householder Network! ";
    var seq: [K * B * C]i16 = undefined;
    var tgt: [K * B * C]i32 = undefined;
    for (0..K) |ki| for (0..B) |bi| for (0..C) |ci| {
        const p = (ki * C + ci) % pattern.len;
        seq[(ki * B + bi) * C + ci] = pattern[p];
        tgt[(ki * B + bi) * C + ci] = pattern[(p + 1) % pattern.len];
    };
    var first_bpb: f32, var last_bpb: f32 = .{ 0.0, 0.0 };
    for (0..30) |s| {
        const tel = opt.stepBatchTiles(&eng, &mod, &seq, &tgt, d_st, B, C, K, .{ .lr = 5.0e-3, .wd = 0.05 }, s == 0 or s == 29);
        if (s == 0) first_bpb = tel.step_bpb else if (s == 29) last_bpb = tel.step_bpb;
    }
    try std.testing.expectEqual(@as(u64, 30), mod.opt_step);
    try std.testing.expect(std.math.isFinite(last_bpb) and last_bpb < first_bpb - 1.5);
    mod.downloadWeights(&eng, host_m.W);
    try std.testing.expect(optim.meanWOutStableRankRatio(host_m.W, lay) > 0.20);
    // Verify trained runtime state: non-identity FIR, nonzero b_out, diverged W_head, CPU Engram updated, and GPU==CPU eval parity
    var head_diff: f64 = 0.0;
    for (host_m.W[0 .. 256 * lay.D], host_m.W[lay.offWHead()..][0 .. 256 * lay.D]) |ev, hv| head_diff += @abs(ev - hv);
    try std.testing.expect(head_diff > 1.0e-2 and froSq(host_m.W[lay.offWFir(0) + lay.D ..][0 .. 3 * lay.D]) > 1.0e-6 and froSq(host_m.W[lay.offBOut()..][0..256]) > 1.0e-5 and froSq(mod.engram.vs_f32) > 1.0e-12);
    var logits: [256]f32 = undefined;
    try std.testing.expectApproxEqAbs(try host_m.evalBytesBpb(gpa, pattern, &logits), mod.evalBytesBpb(&eng, pattern), 5.0e-3);
}

test "Part 4C: large-index optimizer addressing exceeding 2^32 via hardware-MMU CUDA VMM" {
    const gpa = std.testing.allocator;
    const lim32: usize = @as(usize, 1) << 32;
    for ([_]usize{ 2, 3, 4 }) |tier| {
        const td = ckpt.tierDims(tier);
        const lay = ckpt.Layout.compute(td.D, td.L, td.M);
        try std.testing.expect(lay.n_decay > lim32 and lay.offBG(lay.L - 1) > lim32 and lay.offWFir(lay.L - 1) > lim32 and lay.offBOut() > lim32 and lay.offMS(lay.nSparse2d() - 1) > lim32);
        var ops = try optim.collectOps(gpa, lay);
        defer ops.deinit(gpa);
        var sum_elems: usize = 0;
        var saw_hi = false;
        for (0..ops.n) |i| {
            const elems = @as(usize, ops.op_R[i]) * lay.D;
            try std.testing.expect(ops.op_off[i] >= 512 * lay.D and ops.op_off[i] + elems <= lay.n_decay);
            sum_elems += elems;
            if (ops.op_off[i] == lay.offWDown(lay.L - 1) and ops.op_off[i] > lim32) saw_hi = true;
        }
        const pad_2d = lay.n2d() * (lay.P - lay.activeWInRows(3)) * lay.D;
        const pad_q2d = lay.nQ2d() * (lay.P_q2d - lay.activeWInRows(15)) * lay.D;
        try std.testing.expect(saw_hi and 512 * lay.D + sum_elems + pad_2d + pad_q2d == lay.n_decay);
        if (build_options.enable_cuda) try std.testing.expect(gpu.estimatePermBytes(lay, 1, 1) > lay.n_dense * 8 and gpu.estimatePermBytes(lay, 1, 1) < lay.n_total * 8 and gpu.estimateWorkBytes(lay, 1, 32, true) > 0);
    }
    if (!build_options.enable_cuda) return;

    const cu = cuda;
    const D: u32 = 32;
    const L: u32 = 4;
    const n_emb: usize = 512 * D;
    const mat_n: usize = @as(usize, D) * @as(usize, D);
    const base_lay = comptime ckpt.Layout.compute(D, L, 16);
    const n_bias: usize = base_lay.n_dense - base_lay.n_decay;

    var eng = gpu.GpuEngine.init(16 * 1024 * 1024, 2 * 1024 * 1024);
    defer eng.deinit();
    const prop = cu.CUmemAllocationProp{ .location = .{ .type = 1, .id = eng.dev } };
    const acc = cu.CUmemAccessDesc{ .location = prop.location, .flags = 3 };
    var gran: usize = 0;
    cu.checkCu(cu.cuMemGetAllocationGranularity(&gran, &prop, 0), "vmm_gran");

    const SparseVmm = struct {
        base: cu.CUdeviceptr = 0,
        size: usize = 0,
        gran: usize = 0,
        offs: [2]usize = .{ 0, 0 },
        hdls: [2]cu.CUmemGenericAllocationHandle = .{ 0, 0 },
        fn init(sz: usize, g: usize, pages: [2]usize, p: *const cu.CUmemAllocationProp, a: *const cu.CUmemAccessDesc) @This() {
            var self = @This(){ .size = sz, .gran = g, .offs = pages };
            cu.checkCu(cu.cuMemAddressReserve(&self.base, sz, g, 0, 0), "vmm_res");
            for (pages, 0..) |po, i| {
                cu.checkCu(cu.cuMemCreate(&self.hdls[i], g, p, 0), "vmm_crt");
                cu.checkCu(cu.cuMemMap(self.base + po, g, 0, self.hdls[i], 0), "vmm_map");
                cu.checkCu(cu.cuMemSetAccess(self.base + po, g, a, 1), "vmm_acc");
            }
            return self;
        }
        fn deinit(self: *@This()) void {
            for (self.offs, self.hdls) |po, h| if (h != 0) {
                _ = cu.cuMemUnmap(self.base + po, self.gran);
                _ = cu.cuMemRelease(h);
            };
            if (self.base != 0) _ = cu.cuMemAddressFree(self.base, self.size);
        }
    };

    const mat_off_hi: usize = lim32 + gran / 2;
    const p4, const p2 = .{ mat_off_hi * 4, mat_off_hi * 2 };
    var vmms: [4]SparseVmm = undefined;
    for (0..4) |vi| {
        const pb = if (vi < 3) p4 else p2;
        vmms[vi] = SparseVmm.init(pb + gran, gran, .{ 0, pb }, &prop, &acc);
    }
    defer for (&vmms) |*v| v.deinit();

    const ref_n = n_emb + mat_n + n_bias;
    const d_rw, const d_rg, const d_rm, const d_rb, const d_r, const d_c, const d_im, const d_vb, const d_ps, const d_lm, const d_off = [11]cu.CUdeviceptr{
        eng.perm_arena.alloc(ref_n * 4), eng.perm_arena.alloc(ref_n * 4), eng.perm_arena.alloc(ref_n * 4), eng.perm_arena.alloc((n_emb + mat_n) * 2),
        eng.perm_arena.alloc(512 * 4),   eng.perm_arena.alloc(2 * D * 4), eng.perm_arena.alloc(8 * 4),     eng.perm_arena.alloc(n_bias * 4),
        eng.perm_arena.alloc(256 * 4),   eng.perm_arena.alloc(L * 4),     eng.perm_arena.alloc(8),
    };
    const h_lm = [4]f32{ 1.0, 1.0, 1.0, 1.0 };
    cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_lm, &h_lm, L * 4, eng.stream), "vmm_lm");
    const Out = struct { ew: [n_emb]f32, ebf: [n_emb]u16, em: [n_emb]f32, eg: [n_emb]f32, mw: [mat_n]f32, mbf: [mat_n]u16, mm: [mat_n]f32, bw: [n_bias]f32, bm: [n_bias]f32, bg: [n_bias]f32, psq_sum: f64 };
    const outs = try gpa.alloc(Out, 3);
    defer gpa.free(outs);
    const init_b = &outs[2];
    for (0..n_emb) |i| {
        init_b.ew[i] = 0.05 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4));
        init_b.eg[i] = -0.02 * @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 11)) - 5));
    }
    for (0..mat_n) |i| {
        init_b.mw[i], init_b.mm[i] = .{ 0.1 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)), 0.05 * @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 9)) - 4)) };
        init_b.bw[i], init_b.bg[i] = .{ 0.2 + 0.01 * @as(f32, @floatFromInt(i % 13)), -0.3 + 0.05 * @as(f32, @floatFromInt(i % 11)) };
    }

    for ([_]bool{ false, true }, 0..) |hi, ri| {
        const mat_off: usize = if (hi) mat_off_hi else n_emb;
        const n_dec = mat_off + mat_n;
        const w_ptr, const g_ptr, const m_ptr, const b_ptr = if (hi) .{ vmms[0].base, vmms[1].base, vmms[2].base, vmms[3].base } else .{ d_rw, d_rg, d_rm, d_rb };
        var o_val: u64 = mat_off;
        for ([_]struct { d: cu.CUdeviceptr, s: *const anyopaque, n: usize }{
            .{ .d = w_ptr, .s = &init_b.ew, .n = n_emb * 4 },               .{ .d = g_ptr, .s = &init_b.eg, .n = n_emb * 4 },
            .{ .d = w_ptr + mat_off * 4, .s = &init_b.mw, .n = mat_n * 4 }, .{ .d = g_ptr + mat_off * 4, .s = &init_b.mm, .n = mat_n * 4 },
            .{ .d = w_ptr + n_dec * 4, .s = &init_b.bw, .n = n_bias * 4 },  .{ .d = g_ptr + n_dec * 4, .s = &init_b.bg, .n = n_bias * 4 },
            .{ .d = d_off, .s = &o_val, .n = 8 },
        }) |t| cu.checkCu(cu.cuMemcpyHtoDAsync_v2(t.d, t.s, t.n, eng.stream), "vmm_h2d");
        for ([_]struct { d: cu.CUdeviceptr, n: usize }{
            .{ .d = m_ptr, .n = n_emb }, .{ .d = m_ptr + mat_off * 4, .n = mat_n + n_bias }, .{ .d = d_r, .n = 512 },
            .{ .d = d_c, .n = 2 * D },   .{ .d = d_im, .n = 8 },                             .{ .d = d_vb, .n = n_bias },
        }) |z| cu.checkCu(cu.cuMemsetD32Async(z.d, 0, z.n, eng.stream), "vmm_z32");

        cu.launch(eng.k.f32_to_bf16, .{ ((mat_n >> 2) + 255) / 256, 1, 1 }, 256, eng.stream, .{ w_ptr + mat_off * 4, b_ptr + mat_off * 2, @as(u32, 1), @as(u32, mat_n >> 2), @as(u32, mat_n >> 2) }, "vmm_bf16");
        var lay_cur = base_lay;
        lay_cur.n_decay = n_dec;
        lay_cur.n_dense = n_dec + n_bias;
        const mod = gpu.GpuModel{ .gpa = gpa, .lay = lay_cur, .d_W_f32 = w_ptr, .d_W_bf16 = b_ptr, .d_grad_f32 = g_ptr };
        var opt = optim.MuonOptimizer{ .lay = lay_cur, .d_m_f32 = m_ptr, .d_r_state = d_r, .d_c_state = d_c, .d_inv_mean_c = d_im, .d_vb_state = d_vb, .d_partial_sq = d_ps, .d_scale_norm = d_im, .n_groups = 1, .d_layer_mults = d_lm };
        opt.groups[0] = .{ .R = D, .n = 1, .d_offs = d_off, .d_mults = d_lm };
        opt.enqueueMuonUpdate(&eng, &mod, 1.0, .{ .lr = 1.0e-2, .wd = 0.05 });

        var psq: [256]f32 = undefined;
        for ([_]struct { d: *anyopaque, s: cu.CUdeviceptr, n: usize }{
            .{ .d = &outs[ri].ew, .s = w_ptr, .n = n_emb * 4 },               .{ .d = &outs[ri].ebf, .s = b_ptr, .n = n_emb * 2 },
            .{ .d = &outs[ri].em, .s = m_ptr, .n = n_emb * 4 },               .{ .d = &outs[ri].eg, .s = g_ptr, .n = n_emb * 4 },
            .{ .d = &outs[ri].mw, .s = w_ptr + mat_off * 4, .n = mat_n * 4 }, .{ .d = &outs[ri].mbf, .s = b_ptr + mat_off * 2, .n = mat_n * 2 },
            .{ .d = &outs[ri].mm, .s = m_ptr + mat_off * 4, .n = mat_n * 4 }, .{ .d = &outs[ri].bw, .s = w_ptr + n_dec * 4, .n = n_bias * 4 },
            .{ .d = &outs[ri].bm, .s = m_ptr + n_dec * 4, .n = n_bias * 4 },  .{ .d = &outs[ri].bg, .s = g_ptr + n_dec * 4, .n = n_bias * 4 },
            .{ .d = &psq, .s = d_ps, .n = 256 * 4 },
        }) |t| cu.checkCu(cu.cuMemcpyDtoHAsync_v2(t.d, t.s, t.n, eng.stream), "vmm_d2h");
        eng.sync();
        outs[ri].psq_sum = 0.0;
        for (psq) |v| outs[ri].psq_sum += v;
    }

    inline for (.{ "ew", "ebf", "em", "mw", "mbf", "mm", "bw", "bm" }) |fld| {
        try std.testing.expectEqualSlices(@typeInfo(@TypeOf(@field(outs[0], fld))).array.child, &@field(outs[0], fld), &@field(outs[1], fld));
    }
    try std.testing.expect(froSq(&outs[1].eg) == 0.0 and froSq(&outs[1].bg) == 0.0);
    try std.testing.expect(froSq(&outs[1].mw) != froSq(&init_b.mw) and froSq(&outs[1].bw) != froSq(&init_b.bw));
    try std.testing.expectApproxEqRel(outs[0].psq_sum, outs[1].psq_sum, 1.0e-5);
}

fn expectClone2xInvariance(gpa: std.mem.Allocator, src: *const cpu.CpuModel, sample: []const u8) !void {
    var log_a: [256]f32 = undefined;
    var log_2x: [256]f32 = undefined;
    const bpb_a = try src.evalBytesBpb(gpa, sample, &log_a);
    const lay_2x = ckpt.Layout.compute(2 * src.lay.D, src.lay.L, 2 * src.lay.M);
    var m_2x = cpu.CpuModel{ .lay = lay_2x, .W = try gpa.alloc(f32, lay_2x.n_total), .h_init = try gpa.alloc(f32, lay_2x.stateFloats()) };
    defer m_2x.deinit(gpa);
    @memset(m_2x.W, 0.0);
    @memset(m_2x.h_init, 0.0);
    expand.expandBlockDiag2x(src, src, &m_2x);
    const bpb_2x = try m_2x.evalBytesBpb(gpa, sample, &log_2x);
    try std.testing.expectApproxEqAbs(bpb_a, bpb_2x, 1.0e-3);
    const tol: f32 = if (src.lay.L <= 4) 2.0e-3 else 5.0e-3;
    for (log_a, log_2x) |la, l2| try std.testing.expectApproxEqAbs(la, l2, tol);
}

fn initFour(gpa: std.mem.Allocator, seed0: u64, trained: bool) ![4]cpu.CpuModel {
    var ms: [4]cpu.CpuModel = undefined;
    var n: usize = 0;
    errdefer for (ms[0..n]) |*m| m.deinit(gpa);
    for (0..4) |i| {
        ms[i] = try cpu.CpuModel.initRandom(gpa, 32, 4, 8, seed0 + i);
        if (trained) perturbModel(&ms[i], true);
        n += 1;
    }
    return ms;
}

fn expectFrobMix(scale: f64, a: []const f32, b: []const f32, dst: []const f32) !void {
    try std.testing.expectApproxEqRel(scale * (froSq(a) + froSq(b)), froSq(dst), 1.0e-5);
}

test "Part 5: residual/logit-aligned 4:1 block-diagonal dyadic expansion" {
    const gpa = std.testing.allocator;
    var ms = try initFour(gpa, 1, false);
    defer for (&ms) |*m| m.deinit(gpa);
    var dst = try expand.expandBlockDiagVH(gpa, &ms[0], &ms[1], &ms[2], &ms[3]);
    defer dst.deinit(gpa);

    try expectFrobMix(0.25, ms[0].W[0 .. 256 * 32], ms[1].W[0 .. 256 * 32], dst.W[0 .. 256 * 64]);
    try expectFrobMix(1.0, ms[0].W[ms[0].lay.offWIn(0)..][0 .. 96 * 32], ms[1].W[ms[1].lay.offWIn(0)..][0 .. 96 * 32], dst.W[dst.lay.offWIn(0)..][0 .. 192 * 64]);
    try expectFrobMix(1.0, ms[0].W[ms[0].lay.offBG(0)..][0..32], ms[1].W[ms[1].lay.offBG(0)..][0..32], dst.W[dst.lay.offBG(0)..][0..64]);
    try expectFrobMix(0.25, ms[0].W[ms[0].lay.offWOut(0)..][0 .. 32 * 32], ms[1].W[ms[1].lay.offWOut(0)..][0 .. 32 * 32], dst.W[dst.lay.offWOut(0)..][0 .. 64 * 64]);
    try expectFrobMix(0.0625, ms[2].W[ms[2].lay.offWOut(0)..][0 .. 32 * 32], ms[3].W[ms[3].lay.offWOut(0)..][0 .. 32 * 32], dst.W[dst.lay.offWOut(4)..][0 .. 64 * 64]);
    for (0..32) |r| for (32..64) |col| {
        try std.testing.expectEqual(@as(f32, 0.0), dst.W[dst.lay.offWOut(0) + r * 64 + col]);
        try std.testing.expectEqual(@as(f32, 0.0), dst.W[dst.lay.offWOut(4) + r * 64 + col]);
    };

    const sample = "Quaternion Householder";
    try expectClone2xInvariance(gpa, &ms[0], sample);

    var s1 = try cpu.CpuModel.initRandom(gpa, 256, 4, 64, 77);
    defer s1.deinit(gpa);
    var s2 = try expand.expandBlockDiagVH(gpa, &s1, &s1, &s1, &s1);
    defer s2.deinit(gpa);
    const q2_delta = s2.lay.nQ2d() * (s2.lay.P - s2.lay.P_q2d) * s2.lay.D;
    try std.testing.expectEqual(@as(usize, 14_700_544 - q2_delta + 256 * 512 + 256 + 16 * 16 + 8 * 4 * 512 + 2 * (2 * 64 * 512 + (131_072 + 1024) * 128)), s2.lay.n_total);
    var logits: [256]f32 = undefined;
    const bpb = try s2.evalBytesBpb(gpa, sample, &logits);
    try std.testing.expect(std.math.isFinite(bpb) and bpb > 0.0 and bpb < 16.0);

    // L=16 exact 2:1 clone invariance on Fractal 3:1 Multi-Head Q2D (within m_h=16 capacity)
    var m16 = try cpu.CpuModel.initRandom(gpa, 128, 16, 64, 99);
    defer m16.deinit(gpa);
    perturbModel(&m16, false);
    try expectClone2xInvariance(gpa, &m16, "Quat2D!");
}

test "Part 5B: clone expansion with trained nonidentity FIR and diverged output head" {
    const gpa = std.testing.allocator;
    var ms = try initFour(gpa, 31, true);
    defer for (&ms) |*m| m.deinit(gpa);
    var head_diff: f64 = 0.0;
    for (ms[0].W[0 .. 256 * 32], ms[0].W[ms[0].lay.offWHead()..][0 .. 256 * 32]) |ev, hv| head_diff += @abs(ev - hv);
    try std.testing.expect(head_diff > 1.0 and froSq(ms[0].W[ms[0].lay.offWFir(0) + 32 ..][0 .. 3 * 32]) > 0.1 and froSq(ms[0].W[ms[0].lay.offBOut()..][0..256]) > 1.0);
    try expectClone2xInvariance(gpa, &ms[0], "Quaternion Householder Network: non-identity k=4 FIR & untied head!");

    var vh = try expand.expandBlockDiagVH(gpa, &ms[0], &ms[1], &ms[2], &ms[3]);
    defer vh.deinit(gpa);
    try expectFrobMix(0.25, ms[0].W[ms[0].lay.offWHead()..][0 .. 256 * 32], ms[1].W[ms[1].lay.offWHead()..][0 .. 256 * 32], vh.W[vh.lay.offWHead()..][0 .. 256 * 64]);
    try expectFrobMix(1.0, ms[0].W[ms[0].lay.offWFir(0)..][0 .. 4 * 32], ms[1].W[ms[1].lay.offWFir(0)..][0 .. 4 * 32], vh.W[vh.lay.offWFir(0)..][0 .. 4 * 64]);
    try expectFrobMix(1.0, ms[2].W[ms[2].lay.offWFir(0)..][0 .. 4 * 32], ms[3].W[ms[3].lay.offWFir(0)..][0 .. 4 * 32], vh.W[vh.lay.offWFir(4)..][0 .. 4 * 64]);
    for (0..256) |v| try std.testing.expectApproxEqAbs(0.5 * (ms[0].W[ms[0].lay.offBOut() + v] + ms[1].W[ms[1].lay.offBOut() + v]), vh.W[vh.lay.offBOut() + v], 1.0e-6);
}
