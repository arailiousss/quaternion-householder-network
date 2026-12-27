//! Quaternion Householder Network (`qhn`) — canonical `k=4` Quaternion FIR + `3:1` (`1D-1D-1D-2D`) + `SO(4)` mHC + Static Engram + untied Born-Cayley `k=4`.
//!   Part 1: Master Equation + CPU reference + `.safetensors` (`quat`, `ckpt`, `cpu`).
//!   Part 2: Minimal CUDA engine + direct multi-chunk `C = 32` Compact WY (`cuda`, `gpu`).
//!   Part 3: Exact Zero-Noise `1D + 2D` Quaternion `RTRL` (`C = infinity`).
//!   Part 4: `Resolvent Muon PE-3+1` + Spectral-uP + `phi^(-age_l)` + Sparse Resolvent RMSProp (`optim`).
//!   Part 5: Lossless `4:1` block-diagonal dyadic expansion (`expand`).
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
    return .{
        .r = q.r + if (i == 0) d else 0.0,
        .x = q.x + if (i == 1) d else 0.0,
        .y = q.y + if (i == 2) d else 0.0,
        .z = q.z + if (i == 3) d else 0.0,
    };
}

test "Theorem 1A: Cayley contractivity & SU(2) unitary limit" {
    const gs = [_]f32{ -1000.0, -3.5, -0.25, 0.0, 0.1, 1.0, 17.0, 1000.0 };
    const ws = [_][3]f32{
        .{ 0.0, 0.0, 0.0 },
        .{ 0.3, -0.7, 0.2 },
        .{ 12.0, -5.0, 9.0 },
        .{ -100.0, 50.0, -20.0 },
    };
    const u = quat.Quat{ .r = 0.4, .x = -1.2, .y = 0.8, .z = -0.3 };

    for (gs) |g| {
        for (ws) |w| {
            const gate = quat.cayley(g, w[0], w[1], w[2]);
            const n2 = gate.mu.normSq();
            try std.testing.expect(std.math.isFinite(n2));
            try std.testing.expect(n2 <= 1.0 + 1.0e-6);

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
                try std.testing.expectApproxEqAbs(u.r, fp.r, 1.0e-5);
                try std.testing.expectApproxEqAbs(u.x, fp.x, 1.0e-5);
                try std.testing.expectApproxEqAbs(u.y, fp.y, 1.0e-5);
                try std.testing.expectApproxEqAbs(u.z, fp.z, 1.0e-5);
            }
        }
    }
}

test "Theorem 1B: quaternion algebra & mulBwd finite-difference check" {
    const a = quat.Quat{ .r = 0.7, .x = -0.4, .y = 0.2, .z = 0.9 };
    const b = quat.Quat{ .r = -0.5, .x = 0.3, .y = -0.8, .z = 0.1 };
    const c = quat.Quat{ .r = 0.2, .x = 0.6, .y = -0.1, .z = -0.7 };
    const dc = quat.Quat{ .r = 0.9, .x = -0.3, .y = 0.5, .z = -0.2 };

    // Associativity & norm multiplicativity.
    const ab_c = quat.Quat.mul(quat.Quat.mul(a, b), c);
    const a_bc = quat.Quat.mul(a, quat.Quat.mul(b, c));
    try std.testing.expectApproxEqAbs(ab_c.r, a_bc.r, 1.0e-6);
    try std.testing.expectApproxEqAbs(ab_c.x, a_bc.x, 1.0e-6);
    try std.testing.expectApproxEqAbs(ab_c.y, a_bc.y, 1.0e-6);
    try std.testing.expectApproxEqAbs(ab_c.z, a_bc.z, 1.0e-6);
    try std.testing.expectApproxEqAbs(a.norm() * b.norm(), quat.Quat.mul(a, b).norm(), 1.0e-5);

    // Non-commutativity (`a*b != b*a`).
    const ab = quat.Quat.mul(a, b);
    const ba = quat.Quat.mul(b, a);
    try std.testing.expect(@abs(ab.x - ba.x) + @abs(ab.y - ba.y) + @abs(ab.z - ba.z) > 0.1);

    // Central finite-difference check on `mulBwd`.
    const grads = quat.Quat.mulBwd(a, b, dc);
    const eps: f32 = 2.0e-3;
    const dot4 = struct {
        fn f(p: quat.Quat, q: quat.Quat) f32 {
            return p.r * q.r + p.x * q.x + p.y * q.y + p.z * q.z;
        }
    }.f;
    const da_arr = [4]f32{ grads.da.r, grads.da.x, grads.da.y, grads.da.z };
    const db_arr = [4]f32{ grads.db.r, grads.db.x, grads.db.y, grads.db.z };
    inline for (0..4) |i| {
        const fd_a = (dot4(quat.Quat.mul(bumpQuat(a, i, eps), b), dc) - dot4(quat.Quat.mul(bumpQuat(a, i, -eps), b), dc)) / (2.0 * eps);
        const fd_b = (dot4(quat.Quat.mul(a, bumpQuat(b, i, eps)), dc) - dot4(quat.Quat.mul(a, bumpQuat(b, i, -eps)), dc)) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(da_arr[i], fd_a, 1.0e-3);
        try std.testing.expectApproxEqAbs(db_arr[i], fd_b, 1.0e-3);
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
            const hn = quat.step1d(
                .{ .r = h1d[4 * k], .x = h1d[4 * k + 1], .y = h1d[4 * k + 2], .z = h1d[4 * k + 3] },
                .{ .r = u[4 * k], .x = u[4 * k + 1], .y = u[4 * k + 2], .z = u[4 * k + 3] },
                gate,
            );
            h1d[4 * k] = hn.r;
            h1d[4 * k + 1] = hn.x;
            h1d[4 * k + 2] = hn.y;
            h1d[4 * k + 3] = hn.z;
        }
        for (0..D) |j| {
            try std.testing.expectApproxEqAbs(h1d[j], H2d[j], 1.0e-5);
            try std.testing.expectApproxEqAbs(h1d[j], y[j], 1.0e-5);
        }
    }
}

test "Theorem 2B: 2D spectral contractivity & g=0 isometry" {
    const M = 16;
    const D = 16;
    var prng = std.Random.DefaultPrng.init(0x51a1_2026);
    const rng = prng.random();
    var H: [M * D]f32 = undefined;
    var H_u: [M * D]f32 = undefined;
    for (&H) |*v| v.* = @floatCast(rng.floatNorm(f64));
    @memcpy(&H_u, &H);
    const norm0 = @sqrt(froSq(&H));
    const zero_u: [D]f32 = @splat(0.0);
    var raw_a: [M]f32 = undefined;
    var a: [M]f32 = undefined;
    var kv: [D]f32 = undefined;
    var dlt: [D]f32 = undefined;
    var y: [D]f32 = undefined;
    var prev_c = norm0;

    const one_al: [M]f32 = @splat(1.0);
    var slot_al: [M]f32 = undefined;
    for (0..256) |_| {
        for (&raw_a) |*v| v.* = @floatCast(rng.floatNorm(f64));
        _ = quat.l2Normalize(&raw_a, &a);
        const g: f32 = @floatCast(0.2 + @abs(rng.floatNorm(f64)));

        for (&slot_al) |*v| v.* = quat.globalDecay(@floatCast(0.1 + @abs(rng.floatNorm(f64))));
        quat.step2d(&H_u, &zero_u, &a, &a, quat.realBeta(0.0), &one_al, &kv, &dlt, &y);
        quat.step2d(&H, &zero_u, &a, &a, quat.realBeta(g), &slot_al, &kv, &dlt, &y);

        const cur_c = @sqrt(froSq(&H));
        try std.testing.expect(cur_c <= prev_c + 1.0e-5);
        prev_c = cur_c;
    }
    try std.testing.expectApproxEqAbs(norm0, @sqrt(froSq(&H_u)), 1.0e-4);
}

test "Theorem 7: dyadic parameter counts, 128x512 head quantum & tier state sizes" {
    const specs = [_]struct { t: usize, dense_base: usize, engram_blk: usize, st_base: usize, h: usize }{
        .{ .t = 1, .dense_base = 931_987_456, .engram_blk = 8 * (2 * 256 * 2048 + 32_768 * 512), .st_base = 8_585_216, .h = 4 },
        .{ .t = 2, .dense_base = 7_451_443_200, .engram_blk = 16 * (2 * 512 * 4096 + 65_536 * 1024), .st_base = 34_340_864, .h = 8 },
        .{ .t = 3, .dense_base = 59_600_011_264, .engram_blk = 32 * (2 * 1024 * 8192 + 131_072 * 2048), .st_base = 137_363_456, .h = 16 },
        .{ .t = 4, .dense_base = 476_783_312_896, .engram_blk = 64 * (2 * 2048 * 16384 + 262_144 * 4096), .st_base = 549_453_824, .h = 32 },
    };
    for (specs) |s| {
        const td = ckpt.tierDims(s.t);
        const lay = ckpt.Layout.compute(td.D, td.L, td.M);
        try std.testing.expectEqual(s.dense_base + 256 * td.D + 256 + 2 * td.L * 16 + td.L * 4 * td.D + s.engram_blk, lay.n_total);
        try std.testing.expectEqual(s.st_base + 24 + td.L * 3 * td.D * 4, lay.stateFloats() * 4);
        try std.testing.expectEqual(s.h, lay.nHeads());
        try std.testing.expectEqual(@as(usize, 128), lay.mHead());
        try std.testing.expectEqual(@as(usize, 512), lay.dHead());
    }
}

test "Zero-clamp Lyapunov boundedness: 64 KiB random stream with b_g = 0" {
    const gpa = std.testing.allocator;
    var model = try cpu.CpuModel.initRandom(gpa, 32, 4, 8, 42);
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
    const rms = @sqrt(sq / @as(f64, @floatFromInt(st.len)));
    try std.testing.expect(rms < 10.0);
    for (logits) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(@abs(v) < 50.0);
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
    const tmp_path = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/roundtrip.safetensors", .{tmp.sub_path});
    try model.saveCkpt(gpa, io, tmp_path, true);

    const hdr = try ckpt.readHeader(gpa, io, tmp_path);
    try std.testing.expectEqual(@as(u32, ckpt.VERSION), hdr.version);
    try std.testing.expectEqual(@as(u64, 123), hdr.opt_step);

    var reloaded = try cpu.CpuModel.loadCkpt(gpa, io, tmp_path, false);
    defer reloaded.deinit(gpa);
    try std.testing.expectEqual(model.opt_step, reloaded.opt_step);
    try std.testing.expectEqual(model.lay.n_total, reloaded.lay.n_total);
    try std.testing.expectEqualSlices(f32, model.W, reloaded.W);
    try std.testing.expectEqualSlices(f32, model.h_init, reloaded.h_init);

    const no_h_path = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/weights_only.safetensors", .{tmp.sub_path});
    try model.saveCkpt(gpa, io, no_h_path, false);
    var reloaded_noh = try cpu.CpuModel.loadCkpt(gpa, io, no_h_path, false);
    defer reloaded_noh.deinit(gpa);
    try std.testing.expectEqualSlices(f32, model.W, reloaded_noh.W);
    try std.testing.expectEqual(@as(f32, 0.0), reloaded_noh.h_init[0]);
}

fn perturbModel(m: *cpu.CpuModel, trained: bool) void {
    const D = m.lay.D;
    const H = m.lay.nHeads();
    for (0..m.lay.L) |l| {
        if (!m.lay.is1d(l)) {
            const bg = m.W[m.lay.offBG(l)..];
            const m_h = m.lay.mHead();
            for (0..H) |h| {
                bg[h] = 0.75 + 0.15 * @as(f32, @floatFromInt(h));
                for (0..m_h) |mi| bg[H + h * m_h + mi] = 0.08 + 0.10 * @as(f32, @floatFromInt((mi + h) % 5));
            }
        }
        if (trained) {
            for (m.W[m.lay.offWFir(l)..][0 .. 4 * D], 0..) |*v, i| v.* += @as(f32, @floatFromInt(@as(i32, @intCast((i + 3 * l) % 5)) - 2)) * 0.1;
        }
    }
    if (!trained) return;
    for (0..m.lay.nSparse2d()) |s| {
        for (m.W[m.lay.offMS(s)..][0 .. m.lay.s_rows * 2 * m.lay.d_s], 0..) |*v, i| if (v.* == 0.0) {
            v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i + s) % 7)) - 3)) * 0.2;
        };
    }
    for (m.W[m.lay.offBOut()..][0..256], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;
    for (m.W[m.lay.offWHead()..][0 .. 256 * D], 0..) |*v, i| v.* += @as(f32, @floatFromInt(@as(i32, @intCast((i * 5 + 1) % 9)) - 4)) * 0.03;
    for (0..2 * m.lay.L) |k| for (m.W[m.lay.offBHc(k)..][0..14], 0..) |*v, i| {
        v.* += @as(f32, @floatFromInt(@as(i32, @intCast((k + i) % 5)) - 2)) * 0.05;
    };
}

fn checkCentralFd(gpa: std.mem.Allocator, model: *cpu.CpuModel, seq: []const i16, tgt: []const i32, st_init: []const f32, B: usize, C: usize, grad: []const f32, probe_indices: []const usize) !void {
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
        model.W[idx] = orig + eps;
        @memcpy(st, st_init);
        @memset(dummy, 0.0);
        const lp = try model.backwardBatch(gpa, seq, tgt, st, B, C, losses, dummy);
        model.W[idx] = orig - eps;
        @memcpy(st, st_init);
        @memset(dummy, 0.0);
        const lm = try model.backwardBatch(gpa, seq, tgt, st, B, C, losses, dummy);
        model.W[idx] = orig;
        const num: f64 = (lp - lm) / (@as(f64, orig + eps) - @as(f64, orig - eps));
        const rel = @abs(ana - num) / @max(@as(f64, 1.0e-1), @max(@abs(ana), @abs(num)));
        if (rel >= 1.0e-2) std.debug.print("CPU BPTT FD MISMATCH idx={d}: ana={e:.6} num={e:.6} rel={e:.3}\n", .{ idx, ana, num, rel });
        try std.testing.expect(rel < 1.0e-2);
    }
}

test "Part 2A: analytical CPU BPTT matches central finite differences" {
    const gpa = std.testing.allocator;
    const B = 2;
    const C = 6;
    const D = 32;
    var model = try cpu.CpuModel.initRandom(gpa, D, 4, 16, 12345);
    defer model.deinit(gpa);
    perturbModel(&model, true);

    const seq = [_]i16{ 'i', 'f', ' ', '(', 'a', ')', 'x', '+', 'y', '=', '1', ';' };
    const tgt = [_]i32{ 'f', ' ', '(', 'a', ')', -1, '+', 'y', '=', '1', ';', '\n' };

    const st = try gpa.alloc(f32, model.lay.stateFloats() * B);
    defer gpa.free(st);
    const grad = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(grad);
    var losses: [B * C]f32 = undefined;
    @memset(st, 0.0);
    @memset(grad, 0.0);
    _ = try model.backwardBatch(gpa, &seq, &tgt, st, B, C, &losses, grad);

    const H3 = model.lay.nHeads();
    const hm3 = H3 * model.lay.mHead();
    const wg3 = model.lay.wgRows();
    var win_probe: u64 = 0;
    for (seq[0..4]) |sb| win_probe = (win_probe << 8) | @as(u64, @intCast(sb));
    const ms_p = model.lay.offMS(0) + @as(usize, quat.hashByteSuffix(win_probe, quat.S2D_LENS[2], quat.S2D_SEEDS[2], @intCast(model.lay.s_rows - 1))) * 2 * model.lay.d_s;
    const w0 = model.lay.offWIn(0);
    const w2 = model.lay.offWIn(2);
    const w3 = model.lay.offWIn(3);
    const probe_indices = [_]usize{
        @as(usize, 'i') * D + 3,              model.lay.offWHead() + @as(usize, 's') * D + 4, model.lay.offBOut() + @as(usize, 's'), model.lay.offBOut() + @as(usize, ' '),
        w0 + 5,                               w0 + D * D + 2,                                 w0 + (D + 4) * D + 1,                  w0 + (2 * D + 2) * D + 5,
        model.lay.offWOut(0) + 11,            model.lay.offWGate(0) + 7,                      model.lay.offWUp(0) + 13,              model.lay.offWDown(0) + 19,
        model.lay.offBG(0) + 1,               model.lay.offWFir(0) + 1,                       model.lay.offWFir(0) + 2 * D + 2,      model.lay.offWFir(3) + D + 3,
        model.lay.offBHc(0) + 1,              model.lay.offBHc(0) + 5,                        model.lay.offBHc(0) + 9,               model.lay.offBHc(0) + 12,
        model.lay.offBHc(1) + 2,              model.lay.offBHc(1) + 6,                        model.lay.offBHc(1) + 10,              model.lay.offBHc(1) + 13,
        model.lay.offWSq(0) + 2 * D + 5,      model.lay.offWSo(0) + D + 7,                    ms_p + 1,                              ms_p + model.lay.d_s + 2,
        w2 + 7,                               w2 + D * D + 2,                                 w2 + (2 * D + 3) * D + 3,              model.lay.offWOut(2) + 5,
        w3 + 7,                               w3 + 10 * D + 5,                                w3 + (D + 2) * D + 4,                  w3 + (2 * D) * D + 2,
        w3 + (2 * D + hm3 / 2) * D + 3,       w3 + (2 * D + hm3 + 1) * D + 4,                 w3 + (2 * D + 2 * hm3) * D + 2,        w3 + (2 * D + 2 * hm3 + H3 - 1) * D + 1,
        w3 + (2 * D + 2 * hm3 + wg3) * D + 2, w3 + (2 * D + 2 * hm3 + wg3 + hm3 - 1) * D + 5, model.lay.offWOut(3) + 9,              model.lay.offWGate(3) + 11,
        model.lay.offWUp(3) + 17,             model.lay.offWDown(3) + 23,                     model.lay.offBG(3),                    model.lay.offBG(3) + 2,
        model.lay.offBG(3) + H3 - 1,          model.lay.offBG(3) + H3,                        model.lay.offBG(3) + H3 + hm3 - 1,
    };
    @memset(st, 0.0);
    try checkCentralFd(gpa, &model, &seq, &tgt, st, B, C, grad, &probe_indices);
}

fn checkGpuVsCpuParity(gpa: std.mem.Allocator, D: usize, L: usize, M: usize, B: u32, C: u32, n_steps: usize, seed: u64) !void {
    if (!build_options.enable_cuda) return;
    const p = try bench.checkWyParity(gpa, D, L, M, B, C, n_steps, seed);
    const tol_sc: f64 = @as(f64, @floatFromInt(@max(@as(usize, 1), L / 2))) * @sqrt(@as(f64, @floatFromInt(n_steps)));
    if (p.mean_dloss >= 1.0e-2 * tol_sc or
        p.max_dloss >= 7.5e-2 * tol_sc or
        p.state_cos <= 1.0 - 3.0e-4 * tol_sc or
        p.grad_cos <= 1.0 - 3.0e-4 * tol_sc or
        @abs(p.st_ratio - 1.0) >= 1.5e-2 * tol_sc or
        @abs(p.gr_ratio - 1.0) >= 1.5e-2 * tol_sc or
        std.math.isNan(p.grad_cos))
    {
        std.debug.print(
            "GPU-CPU PARITY FAIL D={d} L={d} M={d} B={d} C={d} steps={d}: mean={e:.3} max={e:.3} st_cos={d:.6} gr_cos={d:.6} st_r={d:.4} gr_r={d:.4}\n",
            .{ D, L, M, B, C, n_steps, p.mean_dloss, p.max_dloss, p.state_cos, p.grad_cos, p.st_ratio, p.gr_ratio },
        );
        return error.GpuCpuParityFailed;
    }
}

test "Part 2B: GPU C=32 Compact WY forward+backward parity vs CPU analytical BPTT" {
    if (!build_options.enable_cuda) return;
    const gpa = std.testing.allocator;
    try checkGpuVsCpuParity(gpa, 256, 4, 32, 4, 32, 3, 777);
    try checkGpuVsCpuParity(gpa, 512, 8, 64, 2, 32, 2, 888);
}

test "Part 2C: GPU direct multi-chunk Compact WY (C=64, C=256) & large-M parity" {
    if (!build_options.enable_cuda) return;
    const gpa = std.testing.allocator;
    try checkGpuVsCpuParity(gpa, 64, 4, 32, 2, 256, 1, 901);
    try checkGpuVsCpuParity(gpa, 256, 4, 128, 2, 64, 1, 902);
}

test "Part 2D: T1 GPU vs CPU evalBytesBpb parity" {
    if (!build_options.enable_cuda) return;
    const gpa = std.testing.allocator;
    var t1 = try cpu.CpuModel.initRandom(gpa, 256, 4, 32, 2026);
    defer t1.deinit(gpa);
    perturbModel(&t1, false);

    const sample = "Quaternion Householder Network: exact direct multi-chunk C=32 Compact WY recurrence!";
    var logits: [256]f32 = undefined;
    const bpb_cpu = try t1.evalBytesBpb(gpa, sample, &logits);

    var eng = gpu.GpuEngine.init(
        gpu.estimatePermBytes(t1.lay, 1, 1),
        gpu.estimateWorkBytes(t1.lay, 1, gpu.C_CHUNK, false),
    );
    defer eng.deinit();
    const gmod = gpu.GpuModel.initFromCpu(&eng, &t1);
    const bpb_gpu = gmod.evalBytesBpb(&eng, sample);
    const diff = @abs(bpb_gpu - bpb_cpu);
    if (diff >= 5.0e-3 or !std.math.isFinite(bpb_gpu)) {
        std.debug.print("T1 BPB MISMATCH cpu={d:.6} gpu={d:.6} diff={e:.3}\n", .{ bpb_cpu, bpb_gpu, diff });
        return error.LiveT1BpbMismatch;
    }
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
    const st_step = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st_step);
    const st_tile = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st_tile);
    const st_mid = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st_mid);
    const grad = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(grad);
    @memset(st_step, 0.0);
    @memset(st_tile, 0.0);
    @memset(grad, 0.0);
    var logits: [256]f32 = undefined;
    var losses: [8]f32 = undefined;
    var seq: [8]i16 = undefined;
    var tgt: [8]i32 = undefined;
    for (0..3) |ti| {
        if (ti == 1) @memcpy(st_mid, st_tile);
        var ref_l0: f32 = 0.0;
        for (0..8) |ci| {
            const b_in = stream[ti * 8 + ci];
            const b_tg = stream[ti * 8 + ci + 1];
            seq[ci] = b_in;
            tgt[ci] = b_tg;
            model.stepByte(&sc, st_step, b_in, &logits);
            if (ci == 0) {
                var sw: f64 = 0.0;
                for (logits) |v| sw += @as(f64, quat.bornCayley4(v).w);
                ref_l0 = @floatCast(@log(sw) - @log(@as(f64, quat.bornCayley4(logits[b_tg]).w)));
            }
        }
        _ = try model.backwardBatch(gpa, &seq, &tgt, st_tile, 1, 8, &losses, grad);
        try std.testing.expectApproxEqAbs(ref_l0, losses[0], 1.0e-4);
    }
    const fir0 = model.lay.offFirState(0);
    const fir_n = model.lay.L * 3 * model.lay.D;
    for (st_step[fir0..][0..fir_n], st_tile[fir0..][0..fir_n]) |av, bv| try std.testing.expectApproxEqAbs(av, bv, 1.0e-5);
    try std.testing.expect(froSq(st_tile[fir0..][0..fir_n]) > 1.0 and froSq(grad[model.lay.offWFir(0)..][0 .. model.lay.L * 4 * model.lay.D]) > 1.0e-4 and froSq(grad[model.lay.offBOut()..][0..256]) > 1.0e-4);

    // Carried-state tile-1 central FD check on all 4 FIR taps (reading non-zero fir_carry from tile 0), b_out, and diverged W_head.
    for (0..8) |ci| {
        seq[ci] = stream[8 + ci];
        tgt[ci] = stream[9 + ci];
    }
    @memcpy(st_step, st_mid);
    @memset(grad, 0.0);
    _ = try model.backwardBatch(gpa, &seq, &tgt, st_step, 1, 8, &losses, grad);
    const D = model.lay.D;
    try checkCentralFd(gpa, &model, &seq, &tgt, st_mid, 1, 8, grad, &[_]usize{
        model.lay.offWFir(0) + 1,         model.lay.offWFir(0) + D + 2,     model.lay.offWFir(0) + 2 * D + 3, model.lay.offWFir(0) + 3 * D + 1,
        model.lay.offWFir(3) + 2 * D + 1, model.lay.offWFir(3) + 3 * D + 2, model.lay.offBOut() + stream[9],  model.lay.offWHead() + @as(usize, stream[9]) * D + 5,
    });

    if (build_options.enable_cuda) {
        const p = try bench.checkWyParityModel(gpa, &model, 2, 32, 3);
        const ok = struct {
            fn f(vp: bench.VecParity, min_cos: f64, max_dr: f64) bool {
                return vp.cos > min_cos and @abs(vp.ratio - 1.0) < max_dr;
            }
        }.f;
        try std.testing.expect(p.mean_dloss < 2.0e-2 and p.max_dloss < 1.5e-1);
        try std.testing.expect(ok(.{ .cos = p.state_cos, .ratio = p.st_ratio }, 0.999, 1.5e-2) and ok(.{ .cos = p.grad_cos, .ratio = p.gr_ratio }, 0.999, 1.5e-2));
        try std.testing.expect(ok(p.fir_st, 0.9995, 1.0e-2) and ok(p.fir_gr, 0.9985, 1.5e-2) and ok(p.bout_gr, 0.9995, 1.0e-2));
        try std.testing.expect(ok(p.whead_gr, 0.9995, 1.0e-2) and ok(p.emb_gr, 0.9985, 1.5e-2) and ok(p.s2d_gr, 0.999, 2.0e-2));
    }
}

test "Part 3: Exact Zero-Noise 1D and 2D Quaternion RTRL cross-tile parity vs C=64 BPTT" {
    if (!build_options.enable_cuda) return;
    const gpa = std.testing.allocator;
    const r1 = try bench.checkRtrlExactLayer(gpa, 64, 3, 16, 2, 4, 311);
    const r2 = try bench.checkRtrlExactLayer(gpa, 64, 4, 16, 3, 4, 312);
    try std.testing.expect(r1.cos > 0.999 and @abs(r1.ratio - 1.0) < 0.01);
    try std.testing.expect(r2.cos > 0.999 and @abs(r2.ratio - 1.0) < 0.01);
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
    if (!build_options.enable_cuda) return;
    const gpa = std.testing.allocator;
    const lay = ckpt.Layout.compute(64, 4, 16);
    const B: u32 = 8;
    const C: u32 = 32;
    const T: usize = B * C;

    var host_m = try cpu.CpuModel.initRandom(gpa, lay.D, lay.L, lay.M, 555);
    defer host_m.deinit(gpa);
    var eng = gpu.GpuEngine.init(gpu.estimatePermBytes(lay, B, 1), gpu.estimateWorkBytes(lay, B, C, true));
    defer eng.deinit();
    var mod = gpu.GpuModel.initFromCpu(&eng, &host_m);
    mod.enableRtrl(&eng, B);
    var opt = try optim.MuonOptimizer.init(gpa, &eng, lay, T);
    defer opt.deinit();

    const d_st = mod.allocBatchState(&eng, B);
    const pattern = "Quaternion Householder Network! ";
    var seq: [8 * 32]i16 = undefined;
    var tgt: [8 * 32]i32 = undefined;
    for (0..B) |bi| {
        for (0..C) |ci| {
            seq[bi * C + ci] = pattern[ci % pattern.len];
            tgt[bi * C + ci] = pattern[(ci + 1) % pattern.len];
        }
    }
    const cfg = optim.MuonConfig{ .lr = 5.0e-3, .wd = 0.05 };
    var first_bpb: f32 = 0.0;
    var last_bpb: f32 = 0.0;
    for (0..40) |s| {
        const tel = opt.stepBatch(&eng, &mod, &seq, &tgt, d_st, B, C, cfg, s == 0 or s == 39);
        if (s == 0) first_bpb = tel.step_bpb;
        if (s == 39) last_bpb = tel.step_bpb;
    }
    try std.testing.expectEqual(@as(u64, 40), mod.opt_step);
    try std.testing.expect(std.math.isFinite(last_bpb) and last_bpb < first_bpb - 1.5);
    mod.downloadWeights(&eng, host_m.W);
    try std.testing.expect(optim.meanWOutStableRankRatio(host_m.W, lay) > 0.20);
}

test "Part 4C: large-index optimizer addressing exceeding 2^32" {
    const gpa = std.testing.allocator;
    const lim32: usize = @as(usize, 1) << 32;
    for ([_]usize{ 2, 3, 4 }) |tier| {
        const td = ckpt.tierDims(tier);
        const lay = ckpt.Layout.compute(td.D, td.L, td.M);
        try std.testing.expect(lay.n_decay > lim32 and lay.offBG(lay.L - 1) > lim32 and lay.offWFir(lay.L - 1) > lim32 and lay.offBOut() > lim32 and lay.offMS(lay.nSparse2d() - 1) > lim32);
        var ops = try optim.collectOps(gpa, lay);
        defer ops.deinit(gpa);
        var saw_hi = false;
        for (ops.op_off[0..ops.n]) |off| if (off == lay.offWDown(lay.L - 1) and off > lim32) {
            saw_hi = true;
        };
        try std.testing.expect(saw_hi);
    }
    if (!build_options.enable_cuda) return;

    const cu = cuda;
    const BIG_OFF: u64 = (@as(u64, 1) << 32) + 256;
    const D: u32 = 32;
    const L: u32 = 4;
    const n_bias: u32 = L * D + 2 * L * 16 + L * 4 * D + 256;
    const mat_n: usize = @as(usize, D) * @as(usize, D);
    const s_row: usize = (@as(usize, 1) << 20) + 1;
    const s_elems: u32 = 4096;
    try std.testing.expect(s_row * s_elems > lim32);

    var eng = gpu.GpuEngine.init(16 * 1024 * 1024, 2 * 1024 * 1024);
    defer eng.deinit();
    const h2d = struct {
        fn f(e: *const gpu.GpuEngine, dst: cu.CUdeviceptr, src: *const anyopaque, n: usize) void {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(dst, src, n, e.stream), "t_h2d");
        }
    }.f;
    const d2h = struct {
        fn f(e: *const gpu.GpuEngine, dst: *anyopaque, src: cu.CUdeviceptr, n: usize) void {
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(dst, src, n, e.stream), "t_d2h");
        }
    }.f;
    const z32 = struct {
        fn f(e: *const gpu.GpuEngine, dst: cu.CUdeviceptr, n: usize) void {
            cu.checkCu(cu.cuMemsetD32Async(dst, 0, n, e.stream), "t_z32");
        }
    }.f;
    const h_lm = [4]f32{ 1.0, 1.0, 1.0, 1.0 };
    const d_lm = eng.perm_arena.alloc(L * 4);
    const d_ps = eng.perm_arena.alloc(256 * 4);
    const d_w = eng.perm_arena.alloc(s_elems * 4);
    const d_g = eng.perm_arena.alloc(s_elems * 4);
    const d_m = eng.perm_arena.alloc(s_elems * 4);
    h2d(&eng, d_lm, &h_lm, L * 4);

    // 1. muon_radam_emb_bias at n_decay = BIG_OFF > 2^32 vs n_decay = 0 reference (W_f32, m_f32, zeroed grad_f32)
    var h_b: [6 * n_bias]f32 = undefined;
    for (0..n_bias) |i| {
        h_b[i] = 0.2 + 0.01 * @as(f32, @floatFromInt(i % 13));
        h_b[n_bias + i] = -0.3 + 0.05 * @as(f32, @floatFromInt(i % 11));
    }
    const d_vb = eng.perm_arena.alloc(n_bias * 4);
    var h_g_chk: [n_bias]f32 = undefined;
    for ([_]u64{ 0, BIG_OFF }, [_]usize{ 0, 1 }) |base_off, ri| {
        h2d(&eng, d_w, &h_b[0], n_bias * 4);
        h2d(&eng, d_g, &h_b[n_bias], n_bias * 4);
        z32(&eng, d_m, n_bias);
        z32(&eng, d_vb, n_bias);
        z32(&eng, d_ps, 256);
        const sh4 = base_off * 4;
        cu.launch(eng.k.muon_radam_emb_bias, .{ (n_bias + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_w -% sh4, d_w, d_g -% sh4, d_m -% sh4, d_lm, d_lm, d_lm, d_vb, @as(f32, 1.0), d_ps, @as(u32, 0), base_off, n_bias, D, L, @as(f32, 1.0e-2), @as(f32, 1.0e-2), @as(f32, 0.9), @as(f32, 0.999), @as(f32, 1.0e-16), @as(f32, 0.05), @as(f32, 1.0), d_lm }, "big_radam");
        d2h(&eng, &h_b[(2 + ri) * n_bias], d_w, n_bias * 4);
        d2h(&eng, &h_b[(4 + ri) * n_bias], d_m, n_bias * 4);
        d2h(&eng, &h_g_chk, d_g, n_bias * 4);
        eng.sync();
    }
    try std.testing.expectEqualSlices(f32, h_b[2 * n_bias .. 3 * n_bias], h_b[3 * n_bias .. 4 * n_bias]);
    try std.testing.expectEqualSlices(f32, h_b[4 * n_bias .. 5 * n_bias], h_b[5 * n_bias .. 6 * n_bias]);
    try std.testing.expect(froSq(&h_g_chk) == 0.0 and froSq(h_b[3 * n_bias .. 4 * n_bias]) != froSq(h_b[0..n_bias]));

    // 2. muon_nesterov_sq + muon_norm_to_f16 + muon_gemm_f16 at mat_offs[0] = BIG_OFF > 2^32 (W_f32, W_bf16, m_f32)
    var h_m: [6 * mat_n]f32 = undefined;
    var h_bf: [2 * mat_n]u16 = undefined;
    for (0..mat_n) |i| {
        h_m[i] = 0.1 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3));
        h_m[mat_n + i] = 0.05 * @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 9)) - 4));
    }
    const d_wb16 = eng.perm_arena.alloc(mat_n * 2);
    const d_x16 = eng.perm_arena.alloc(mat_n * 2);
    const d_b16 = eng.perm_arena.alloc(mat_n * 2);
    const d_psq = eng.perm_arena.alloc(32 * 4);
    const d_off = eng.perm_arena.alloc(8);
    for ([_]u64{ 0, BIG_OFF }, [_]usize{ 0, 1 }) |base_off, ri| {
        var o_val = base_off;
        h2d(&eng, d_off, &o_val, 8);
        h2d(&eng, d_w, &h_m[0], mat_n * 4);
        h2d(&eng, d_g, &h_m[mat_n], mat_n * 4);
        z32(&eng, d_m, mat_n);
        const sh4 = base_off * 4;
        const sh2 = base_off * 2;
        cu.launch(eng.k.muon_nesterov_sq, .{ 1, 1, 1 }, 256, eng.stream, .{ d_g -% sh4, d_m -% sh4, @as(f32, 1.0), d_off, d_psq, d_ps, @as(u32, mat_n), @as(f32, 0.95), @as(u32, 1) }, "big_nest");
        cu.launch(eng.k.muon_norm_to_f16, .{ 1, 1, 1 }, 256, eng.stream, .{ d_g -% sh4, d_m -% sh4, @as(f32, 1.0), d_off, d_psq, d_x16, @as(u32, mat_n), @as(f32, 0.95), @as(u32, 1) }, "big_norm");
        cu.launch(eng.k.muon_syrk_f16, .{ 1, 1, 1 }, 256, eng.stream, .{ d_x16, @as(cu.CUdeviceptr, 0), d_b16, D, D, @as(f32, -0.5), @as(f32, 0.0), @as(f32, 1.8) }, "big_syrk");
        cu.launch(eng.k.muon_gemm_f16, .{ 1, 1, 1 }, 256, eng.stream, .{ d_b16, d_x16, @as(cu.CUdeviceptr, 0), d_w -% sh4, d_wb16 -% sh2, d_off, d_lm, D, D, @as(f32, 1.0e-2), @as(f32, 5.0e-4) }, "big_gemm");
        d2h(&eng, &h_m[(2 + ri) * mat_n], d_w, mat_n * 4);
        d2h(&eng, &h_m[(4 + ri) * mat_n], d_m, mat_n * 4);
        d2h(&eng, &h_bf[ri * mat_n], d_wb16, mat_n * 2);
        eng.sync();
    }
    try std.testing.expectEqualSlices(f32, h_m[2 * mat_n .. 3 * mat_n], h_m[3 * mat_n .. 4 * mat_n]);
    try std.testing.expectEqualSlices(f32, h_m[4 * mat_n .. 5 * mat_n], h_m[5 * mat_n .. 6 * mat_n]);
    try std.testing.expectEqualSlices(u16, h_bf[0..mat_n], h_bf[mat_n .. 2 * mat_n]);
    try std.testing.expect(froSq(h_m[3 * mat_n .. 4 * mat_n]) != froSq(h_m[0..mat_n]));

    // 3. sparse_2d_resolvent_upd at row * row_elems = 2^32 + 4096 > 2^32
    const n_srows: u32 = @intCast(s_row + 1);
    const d_vs = eng.perm_arena.alloc(@as(usize, n_srows) * 4);
    const d_dirty = eng.perm_arena.alloc(n_srows);
    var h_ms: [s_elems]f32 = @splat(0.25);
    var h_gms: [s_elems]f32 = @splat(0.5);
    var one_u8: u8 = 1;
    h2d(&eng, d_w, &h_ms, s_elems * 4);
    h2d(&eng, d_g, &h_gms, s_elems * 4);
    z32(&eng, d_vs, n_srows);
    cu.checkCu(cu.cuMemsetD8Async(d_dirty, 0, n_srows, eng.stream), "z dirty");
    h2d(&eng, d_dirty + s_row, &one_u8, 1);
    const sh_s = @as(u64, s_row) * @as(u64, s_elems) * 4;
    cu.launch(eng.k.sparse_2d_resolvent_upd, .{ (n_srows + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_w -% sh_s, d_g -% sh_s, d_vs, d_dirty, @as(f32, 1.0), d_ps, n_srows, s_elems, @as(f32, 1.0e-2), @as(f32, 0.999), @as(f32, 1.0e-16) }, "big_s2d");
    d2h(&eng, &h_ms, d_w, s_elems * 4);
    d2h(&eng, &h_gms, d_g, s_elems * 4);
    d2h(&eng, &one_u8, d_dirty + s_row, 1);
    eng.sync();
    try std.testing.expect(one_u8 == 0 and h_gms[0] == 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25 - 1.0e-2), h_ms[0], 1.0e-4);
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
    expand.expandBlockDiag2x(src, src, &m_2x, 1.0);
    const bpb_2x = try m_2x.evalBytesBpb(gpa, sample, &log_2x);
    try std.testing.expectApproxEqAbs(bpb_a, bpb_2x, 1.0e-3);
    for (log_a, log_2x) |la, l2| try std.testing.expectApproxEqAbs(la, l2, 2.0e-3);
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

test "Part 5: residual/logit-aligned 4:1 block-diagonal dyadic expansion" {
    const gpa = std.testing.allocator;
    var ms = try initFour(gpa, 1, false);
    defer for (&ms) |*m| m.deinit(gpa);
    const a = &ms[0];
    const b = &ms[1];
    const c = &ms[2];
    const d = &ms[3];
    var dst = try expand.expandBlockDiagVH(gpa, a, b, c, d);
    defer dst.deinit(gpa);

    try std.testing.expectApproxEqRel(0.25 * (froSq(a.W[0 .. 256 * 32]) + froSq(b.W[0 .. 256 * 32])), froSq(dst.W[0 .. 256 * 64]), 1.0e-5);
    try std.testing.expectApproxEqRel(froSq(a.W[a.lay.offWIn(0)..][0 .. 96 * 32]) + froSq(b.W[b.lay.offWIn(0)..][0 .. 96 * 32]), froSq(dst.W[dst.lay.offWIn(0)..][0 .. 192 * 64]), 1.0e-5);
    try std.testing.expectApproxEqRel(froSq(a.W[a.lay.offBG(0)..][0..32]) + froSq(b.W[b.lay.offBG(0)..][0..32]), froSq(dst.W[dst.lay.offBG(0)..][0..64]), 1.0e-5);
    try std.testing.expectApproxEqRel(0.25 * (froSq(a.W[a.lay.offWOut(0)..][0 .. 32 * 32]) + froSq(b.W[b.lay.offWOut(0)..][0 .. 32 * 32])), froSq(dst.W[dst.lay.offWOut(0)..][0 .. 64 * 64]), 1.0e-5);
    try std.testing.expectApproxEqRel(0.0625 * (froSq(c.W[c.lay.offWOut(0)..][0 .. 32 * 32]) + froSq(d.W[d.lay.offWOut(0)..][0 .. 32 * 32])), froSq(dst.W[dst.lay.offWOut(4)..][0 .. 64 * 64]), 1.0e-5);
    for (0..32) |r| for (32..64) |col| {
        try std.testing.expectEqual(@as(f32, 0.0), dst.W[dst.lay.offWOut(0) + r * 64 + col]);
        try std.testing.expectEqual(@as(f32, 0.0), dst.W[dst.lay.offWOut(4) + r * 64 + col]);
    };

    const sample = "Quaternion Householder";
    try expectClone2xInvariance(gpa, a, sample);

    var s1 = try cpu.CpuModel.initRandom(gpa, 256, 4, 64, 77);
    defer s1.deinit(gpa);
    var s2 = try expand.expandBlockDiagVH(gpa, &s1, &s1, &s1, &s1);
    defer s2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 14_700_544 + 256 * 512 + 256 + 16 * 16 + 8 * 4 * 512 + 2 * (2 * 64 * 512 + 8_192 * 128)), s2.lay.n_total);
    var logits: [256]f32 = undefined;
    const bpb = try s2.evalBytesBpb(gpa, sample, &logits);
    try std.testing.expect(std.math.isFinite(bpb) and bpb > 0.0 and bpb < 16.0);
}

test "Part 5B: clone expansion with trained nonidentity FIR and diverged output head" {
    const gpa = std.testing.allocator;
    var ms = try initFour(gpa, 31, true);
    defer for (&ms) |*m| m.deinit(gpa);
    const a = &ms[0];
    const b = &ms[1];
    const c = &ms[2];
    const d = &ms[3];

    var head_diff: f64 = 0.0;
    for (a.W[0 .. 256 * 32], a.W[a.lay.offWHead()..][0 .. 256 * 32]) |ev, hv| head_diff += @abs(ev - hv);
    try std.testing.expect(head_diff > 1.0 and froSq(a.W[a.lay.offWFir(0) + 32 ..][0 .. 3 * 32]) > 0.1 and froSq(a.W[a.lay.offBOut()..][0..256]) > 1.0);
    try expectClone2xInvariance(gpa, a, "Quaternion Householder Network: non-identity k=4 FIR & untied head!");

    var vh = try expand.expandBlockDiagVH(gpa, a, b, c, d);
    defer vh.deinit(gpa);
    try std.testing.expectApproxEqRel(0.25 * (froSq(a.W[a.lay.offWHead()..][0 .. 256 * 32]) + froSq(b.W[b.lay.offWHead()..][0 .. 256 * 32])), froSq(vh.W[vh.lay.offWHead()..][0 .. 256 * 64]), 1.0e-5);
    try std.testing.expectApproxEqRel(froSq(a.W[a.lay.offWFir(0)..][0 .. 4 * 32]) + froSq(b.W[b.lay.offWFir(0)..][0 .. 4 * 32]), froSq(vh.W[vh.lay.offWFir(0)..][0 .. 4 * 64]), 1.0e-5);
    try std.testing.expectApproxEqRel(froSq(c.W[c.lay.offWFir(0)..][0 .. 4 * 32]) + froSq(d.W[d.lay.offWFir(0)..][0 .. 4 * 32]), froSq(vh.W[vh.lay.offWFir(4)..][0 .. 4 * 64]), 1.0e-5);
    for (0..256) |v| try std.testing.expectApproxEqAbs(0.5 * (a.W[a.lay.offBOut() + v] + b.W[b.lay.offBOut() + v]), vh.W[vh.lay.offBOut() + v], 1.0e-6);
}
