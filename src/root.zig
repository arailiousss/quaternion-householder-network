//! Quaternion Householder Network (`qhn` v0.3.0) — canonical `3:1` (`1D-1D-1D-2D`) + `SO(4)` mHC + Static Engram + Born-Cayley `k=4`.
//!   Part 1: Master Equation + CPU reference + `.safetensors` (`quat`, `ckpt`, `cpu`).
//!   Part 2: Minimal CUDA engine + direct multi-chunk `C = 32` Compact WY (`cuda`, `gpu`).
//!   Part 3: Exact Zero-Noise `1D + 2D` Quaternion `RTRL` (`C = infinity`).
//!   Part 4: `Resolvent Muon PE-3+1` + Spectral-uP + `phi^(-age_l)` + Sparse Adagrad (`optim`).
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
        var ap = a;
        var am = a;
        var bp = b;
        var bm = b;
        switch (i) {
            0 => { ap.r += eps; am.r -= eps; bp.r += eps; bm.r -= eps; },
            1 => { ap.x += eps; am.x -= eps; bp.x += eps; bm.x -= eps; },
            2 => { ap.y += eps; am.y -= eps; bp.y += eps; bm.y -= eps; },
            3 => { ap.z += eps; am.z -= eps; bp.z += eps; bm.z -= eps; },
            else => unreachable,
        }
        const fd_a = (dot4(quat.Quat.mul(ap, b), dc) - dot4(quat.Quat.mul(am, b), dc)) / (2.0 * eps);
        const fd_b = (dot4(quat.Quat.mul(a, bp), dc) - dot4(quat.Quat.mul(a, bm), dc)) / (2.0 * eps);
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
            @sin(tf * 0.7), @cos(tf * 0.5), @sin(tf * 1.1), @cos(tf * 0.3),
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

    const froSq = struct {
        fn f(buf: []const f32) f64 {
            var s: f64 = 0.0;
            for (buf) |v| s += @as(f64, v) * @as(f64, v);
            return s;
        }
    }.f;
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
    const t1 = ckpt.tierDims(1);
    const t2 = ckpt.tierDims(2);
    const t3 = ckpt.tierDims(3);
    const t4 = ckpt.tierDims(4);
    const l1 = ckpt.Layout.compute(t1.D, t1.L, t1.M);
    const l2 = ckpt.Layout.compute(t2.D, t2.L, t2.M);
    const l3 = ckpt.Layout.compute(t3.D, t3.L, t3.M);
    const l4 = ckpt.Layout.compute(t4.D, t4.L, t4.M);
    try std.testing.expectEqual(@as(usize, 931_987_456 + 64 * 16 + 8 * (2 * 256 * 2048 + 32_768 * 512)), l1.n_total);
    try std.testing.expectEqual(@as(usize, 7_451_443_200 + 128 * 16 + 16 * (2 * 512 * 4096 + 65_536 * 1024)), l2.n_total);
    try std.testing.expectEqual(@as(usize, 59_600_011_264 + 256 * 16 + 32 * (2 * 1024 * 8192 + 131_072 * 2048)), l3.n_total);
    try std.testing.expectEqual(@as(usize, 476_783_312_896 + 512 * 16 + 64 * (2 * 2048 * 16384 + 262_144 * 4096)), l4.n_total);
    try std.testing.expectEqual(@as(usize, 8_585_216 + 24), l1.stateFloats() * 4);
    try std.testing.expectEqual(@as(usize, 34_340_864 + 24), l2.stateFloats() * 4);
    try std.testing.expectEqual(@as(usize, 137_363_456 + 24), l3.stateFloats() * 4);
    try std.testing.expectEqual(@as(usize, 549_453_824 + 24), l4.stateFloats() * 4);
    for ([_]ckpt.Layout{ l1, l2, l3, l4 }, [_]usize{ 4, 8, 16, 32 }) |lay, exp_h| {
        try std.testing.expectEqual(exp_h, lay.nHeads());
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

fn activate2dRotorsForTest(m: *cpu.CpuModel) void {
    const H = m.lay.nHeads();
    for (0..m.lay.L) |l| {
        if (m.lay.is1d(l)) continue;
        const bg = m.W[m.lay.offBG(l)..];
        const m_h = m.lay.mHead();
        for (0..H) |h| {
            bg[h] = 0.75 + 0.15 * @as(f32, @floatFromInt(h));
            for (0..m_h) |mi| bg[H + h * m_h + mi] = 0.08 + 0.10 * @as(f32, @floatFromInt((mi + h) % 5));
        }
    }
}

test "Part 2A: analytical CPU BPTT matches central finite differences" {
    const gpa = std.testing.allocator;
    const B = 2;
    const C = 6;
    const D = 32;
    var model = try cpu.CpuModel.initRandom(gpa, D, 4, 16, 12345);
    defer model.deinit(gpa);
    activate2dRotorsForTest(&model);

    const seq = [_]i16{
        'i', 'f', ' ', '(', 'a', ')',
        'x', '+', 'y', '=', '1', ';',
    };
    const tgt = [_]i32{
        'f', ' ', '(', 'a', ')', -1,
        '+', 'y', '=', '1', ';', '\n',
    };

    const st = try gpa.alloc(f32, model.lay.stateFloats() * B);
    defer gpa.free(st);
    const grad = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(grad);
    var losses: [B * C]f32 = undefined;
    const dummy_grad = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(dummy_grad);

    for (model.W[model.lay.offMS(0)..][0 .. model.lay.s_rows * 2 * model.lay.d_s], 0..) |*v, i| if (v.* == 0.0) { v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.2; };
    @memset(st, 0.0);
    @memset(grad, 0.0);
    _ = try model.backwardBatch(gpa, &seq, &tgt, st, B, C, &losses, grad);

    const H3 = model.lay.nHeads();
    const hm3 = H3 * model.lay.mHead();
    const wg3 = model.lay.wgRows();
    var win_probe: u64 = 0;
    for (seq[0..4]) |sb| win_probe = (win_probe << 8) | @as(u64, @intCast(sb));
    const ms_row_probe = quat.hashByteSuffix(win_probe, quat.S2D_LENS[2], quat.S2D_SEEDS[2], @intCast(model.lay.s_rows - 1));
    const probe_indices = [_]usize{
        @as(usize, 'i') * D + 3,
        model.lay.offWIn(0) + 5,
        model.lay.offWIn(0) + D * D + 2,
        model.lay.offWIn(0) + (D + 4) * D + 1,
        model.lay.offWIn(0) + (2 * D + 2) * D + 5,
        model.lay.offWOut(0) + 11,
        model.lay.offWGate(0) + 7,
        model.lay.offWUp(0) + 13,
        model.lay.offWDown(0) + 19,
        model.lay.offBG(0) + 1,
        model.lay.offBHc(0) + 1,
        model.lay.offBHc(0) + 5,
        model.lay.offBHc(0) + 9,
        model.lay.offBHc(0) + 12,
        model.lay.offBHc(1) + 2,
        model.lay.offBHc(1) + 6,
        model.lay.offBHc(1) + 10,
        model.lay.offBHc(1) + 13,
        model.lay.offWSq(0) + 2 * D + 5,
        model.lay.offWSo(0) + 1 * D + 7,
        model.lay.offMS(0) + @as(usize, ms_row_probe) * 2 * model.lay.d_s + 1,
        model.lay.offMS(0) + @as(usize, ms_row_probe) * 2 * model.lay.d_s + model.lay.d_s + 2,
        model.lay.offWIn(2) + 7,
        model.lay.offWIn(2) + D * D + 2,
        model.lay.offWIn(2) + (2 * D + 3) * D + 3,
        model.lay.offWOut(2) + 5,
        model.lay.offWIn(3) + 7,
        model.lay.offWIn(3) + 10 * D + 5,
        model.lay.offWIn(3) + (D + 2) * D + 4,
        model.lay.offWIn(3) + (2 * D) * D + 2,
        model.lay.offWIn(3) + (2 * D + hm3 / 2) * D + 3,
        model.lay.offWIn(3) + (2 * D + hm3 + 1) * D + 4,
        model.lay.offWIn(3) + (2 * D + 2 * hm3) * D + 2,
        model.lay.offWIn(3) + (2 * D + 2 * hm3 + H3 - 1) * D + 1,
        model.lay.offWIn(3) + (2 * D + 2 * hm3 + wg3) * D + 2,
        model.lay.offWIn(3) + (2 * D + 2 * hm3 + wg3 + hm3 - 1) * D + 5,
        model.lay.offWOut(3) + 9,
        model.lay.offWGate(3) + 11,
        model.lay.offWUp(3) + 17,
        model.lay.offWDown(3) + 23,
        model.lay.offBG(3) + 0,
        model.lay.offBG(3) + 2,
        model.lay.offBG(3) + H3 - 1,
        model.lay.offBG(3) + H3,
        model.lay.offBG(3) + H3 + hm3 - 1,
    };

    const eps: f32 = 5.0e-3;
    for (probe_indices) |idx| {
        const ana: f64 = grad[idx];
        const orig = model.W[idx];
        const wp = orig + eps;
        const wm = orig - eps;
        const two_eps: f64 = @as(f64, wp) - @as(f64, wm);

        model.W[idx] = wp;
        @memset(st, 0.0);
        @memset(dummy_grad, 0.0);
        const lp = try model.backwardBatch(gpa, &seq, &tgt, st, B, C, &losses, dummy_grad);

        model.W[idx] = wm;
        @memset(st, 0.0);
        @memset(dummy_grad, 0.0);
        const lm = try model.backwardBatch(gpa, &seq, &tgt, st, B, C, &losses, dummy_grad);
        model.W[idx] = orig;

        const num: f64 = (lp - lm) / two_eps;
        const denom = @max(@as(f64, 1.0e-1), @max(@abs(ana), @abs(num)));
        const rel = @abs(ana - num) / denom;
        if (rel >= 1.0e-2) {
            std.debug.print("CPU BPTT FD MISMATCH idx={d}: ana={e:.6} num={e:.6} rel={e:.3}\n", .{ idx, ana, num, rel });
        }
        try std.testing.expect(rel < 1.0e-2);
    }
}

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

fn l2NormRatio(a: []const f32, b: []const f32) f64 {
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

fn checkGpuVsCpuParity(gpa: std.mem.Allocator, D: usize, L: usize, M: usize, B: u32, C: u32, n_steps: usize, seed: u64) !void {
    if (!build_options.enable_cuda) return;
    const b_u: usize = B;
    const c_u: usize = C;
    const T: usize = b_u * c_u;

    var host_m = try cpu.CpuModel.initRandom(gpa, D, L, M, seed);
    defer host_m.deinit(gpa);
    activate2dRotorsForTest(&host_m);

    var eng = gpu.GpuEngine.init(
        gpu.estimatePermBytes(host_m.lay, B, 0),
        gpu.estimateWorkBytes(host_m.lay, B, C, true),
    );
    defer eng.deinit();

    const gmod = gpu.GpuModel.initFromCpu(&eng, &host_m);
    const d_state = gmod.allocBatchState(&eng, B);

    const st_cpu = try gpa.alloc(f32, host_m.lay.stateFloats() * b_u);
    defer gpa.free(st_cpu);
    const st_gpu = try gpa.alloc(f32, host_m.lay.stateFloats() * b_u);
    defer gpa.free(st_gpu);
    const grad_cpu = try gpa.alloc(f32, host_m.lay.n_total);
    defer gpa.free(grad_cpu);
    const grad_gpu = try gpa.alloc(f32, host_m.lay.n_total);
    defer gpa.free(grad_gpu);
    const seq = try gpa.alloc(i16, T);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, T);
    defer gpa.free(tgt);
    const loss_cpu = try gpa.alloc(f32, T);
    defer gpa.free(loss_cpu);
    const loss_gpu = try gpa.alloc(f32, T);
    defer gpa.free(loss_gpu);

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

    const mean_dloss = sum_dloss / @as(f64, @floatFromInt(T * n_steps));
    const state_cos = cosineSim(st_cpu, st_gpu);
    const grad_cos = cosineSim(grad_cpu, grad_gpu);
    const st_ratio = l2NormRatio(st_gpu, st_cpu);
    const gr_ratio = l2NormRatio(grad_gpu, grad_cpu);
    const tol_sc: f64 = @as(f64, @floatFromInt(@max(@as(usize, 1), L / 2))) * @sqrt(@as(f64, @floatFromInt(n_steps)));
    if (mean_dloss >= 1.0e-2 * tol_sc or
        max_dloss >= 7.5e-2 * tol_sc or
        state_cos <= 1.0 - 3.0e-4 * tol_sc or
        grad_cos <= 1.0 - 3.0e-4 * tol_sc or
        @abs(st_ratio - 1.0) >= 1.5e-2 * tol_sc or
        @abs(gr_ratio - 1.0) >= 1.5e-2 * tol_sc or
        std.math.isNan(grad_cos))
    {
        std.debug.print(
            "GPU-CPU PARITY FAIL D={d} L={d} M={d} B={d} C={d} steps={d}: mean={e:.3} max={e:.3} st_cos={d:.6} gr_cos={d:.6} st_r={d:.4} gr_r={d:.4}\n",
            .{ D, L, M, B, C, n_steps, mean_dloss, max_dloss, state_cos, grad_cos, st_ratio, gr_ratio },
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
    activate2dRotorsForTest(&t1);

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

test "Part 5: residual/logit-aligned 4:1 block-diagonal dyadic expansion" {
    const gpa = std.testing.allocator;
    var a = try cpu.CpuModel.initRandom(gpa, 32, 4, 8, 1);
    defer a.deinit(gpa);
    var b = try cpu.CpuModel.initRandom(gpa, 32, 4, 8, 2);
    defer b.deinit(gpa);
    var c = try cpu.CpuModel.initRandom(gpa, 32, 4, 8, 3);
    defer c.deinit(gpa);
    var d = try cpu.CpuModel.initRandom(gpa, 32, 4, 8, 4);
    defer d.deinit(gpa);
    var dst = try expand.expandBlockDiagVH(gpa, &a, &b, &c, &d);
    defer dst.deinit(gpa);

    const froSq = struct {
        fn f(s: []const f32) f64 {
            var acc: f64 = 0.0;
            for (s) |v| acc += @as(f64, v) * @as(f64, v);
            return acc;
        }
    }.f;
    // E scaled by 0.5 (exact 1.0x logit temperature): ||E_dst||^2 = 0.25 * (||E_a||^2 + ||E_b||^2)
    try std.testing.expectApproxEqRel(
        0.25 * (froSq(a.W[0 .. 256 * 32]) + froSq(b.W[0 .. 256 * 32])),
        froSq(dst.W[0 .. 256 * 64]),
        1.0e-5,
    );
    // Lower L0 1D W_in, b_g, and W_out (0.5x residual match), plus zero off-diagonal block leakage
    try std.testing.expectApproxEqRel(
        froSq(a.W[a.lay.offWIn(0)..][0 .. 96 * 32]) + froSq(b.W[b.lay.offWIn(0)..][0 .. 96 * 32]),
        froSq(dst.W[dst.lay.offWIn(0)..][0 .. 192 * 64]),
        1.0e-5,
    );
    try std.testing.expectApproxEqRel(
        froSq(a.W[a.lay.offBG(0)..][0..32]) + froSq(b.W[b.lay.offBG(0)..][0..32]),
        froSq(dst.W[dst.lay.offBG(0)..][0..64]),
        1.0e-5,
    );
    try std.testing.expectApproxEqRel(
        0.25 * (froSq(a.W[a.lay.offWOut(0)..][0 .. 32 * 32]) + froSq(b.W[b.lay.offWOut(0)..][0 .. 32 * 32])),
        froSq(dst.W[dst.lay.offWOut(0)..][0 .. 64 * 64]),
        1.0e-5,
    );
    // Upper L4 W_out scaled by 0.25 (0.5 width x 0.5 depth): ||W_out||^2 = 0.0625 * (||c||^2 + ||d||^2)
    try std.testing.expectApproxEqRel(
        0.0625 * (froSq(c.W[c.lay.offWOut(0)..][0 .. 32 * 32]) + froSq(d.W[d.lay.offWOut(0)..][0 .. 32 * 32])),
        froSq(dst.W[dst.lay.offWOut(4)..][0 .. 64 * 64]),
        1.0e-5,
    );
    for (0..32) |r| {
        for (32..64) |col| {
            try std.testing.expectEqual(@as(f32, 0.0), dst.W[dst.lay.offWOut(0) + r * 64 + col]);
            try std.testing.expectEqual(@as(f32, 0.0), dst.W[dst.lay.offWOut(4) + r * 64 + col]);
        }
    }

    // 2:1 width doubling on identical clones is exact function-preserving (0 logit drift)
    const sample = "Quaternion Householder";
    var log_a: [256]f32 = undefined;
    var log_2x: [256]f32 = undefined;
    const bpb_a = try a.evalBytesBpb(gpa, sample, &log_a);
    const lay_2x = ckpt.Layout.compute(64, 4, 16);
    var m_2x = cpu.CpuModel{ .lay = lay_2x, .W = try gpa.alloc(f32, lay_2x.n_total), .h_init = try gpa.alloc(f32, lay_2x.stateFloats()) };
    defer m_2x.deinit(gpa);
    @memset(m_2x.W, 0.0);
    @memset(m_2x.h_init, 0.0);
    expand.expandBlockDiag2x(&a, &a, &m_2x, 1.0);
    const bpb_2x = try m_2x.evalBytesBpb(gpa, sample, &log_2x);
    try std.testing.expectApproxEqAbs(bpb_a, bpb_2x, 1.0e-3);
    for (log_a, log_2x) |la, l2| try std.testing.expectApproxEqAbs(la, l2, 2.0e-3);

    // 256xL4xM64 -> 512xL8xM128 4:1 dyadic expansion parameter & forward sanity
    var s1 = try cpu.CpuModel.initRandom(gpa, 256, 4, 64, 77);
    defer s1.deinit(gpa);
    var s2 = try expand.expandBlockDiagVH(gpa, &s1, &s1, &s1, &s1);
    defer s2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 14_700_544 + 16 * 16 + 2 * (2 * 64 * 512 + 8_192 * 128)), s2.lay.n_total);
    var logits: [256]f32 = undefined;
    const bpb = try s2.evalBytesBpb(gpa, sample, &logits);
    try std.testing.expect(std.math.isFinite(bpb) and bpb > 0.0 and bpb < 16.0);
}
