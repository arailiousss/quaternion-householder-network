//! Pure-Zig CPU reference model & zero-allocation single-byte forward engine.

const std = @import("std");
const quat = @import("quat.zig");
const ckpt = @import("ckpt.zig");

inline fn s2dGather(M_s: []const f32, win: u64, d_s: usize, mask: u32, out_kv: []f32) void {
    @memset(out_kv, 0.0);
    for (0..quat.S2D_BANKS) |bk| {
        const mr = M_s[@as(usize, quat.hashByteSuffix(win, quat.S2D_LENS[bk], quat.S2D_SEEDS[bk], mask)) * 2 * d_s ..][0 .. 2 * d_s];
        for (0..2 * d_s) |j| out_kv[j] += 0.5 * mr[j];
    }
}
inline fn ldWin6(buf: []const f32) u64 {
    var w: u64 = 0;
    for (0..6) |i| w = (w << 8) | @as(u64, @intFromFloat(@round(buf[i] * 256.0)));
    return w;
}
inline fn stWin6(buf: []f32, w: u64) void {
    for (0..6) |i| buf[i] = @as(f32, @floatFromInt((w >> @intCast((5 - i) * 8)) & 0xFF)) * (1.0 / 256.0);
}
inline fn ldQ(buf: []const f32, off: usize) quat.Quat {
    return .{ .r = buf[off], .x = buf[off + 1], .y = buf[off + 2], .z = buf[off + 3] };
}
inline fn stQ(buf: []f32, off: usize, q: quat.Quat) void {
    buf[off..][0..4].* = .{ q.r, q.x, q.y, q.z };
}

inline fn matVec(W: []const f32, x: []const f32, out: []f32, R: usize, D: usize) void {
    for (0..R) |r| out[r] = quat.dotSimd(W[r * D ..][0..D], x);
}

inline fn qfirStepRow(wfir: []const f32, hist: []f32, xn: []const f32, out: []f32, D: usize) void {
    const qd = D >> 2;
    for (0..qd) |k| {
        var acc = quat.Quat.mul(ldQ(wfir, 4 * k), ldQ(xn, 4 * k));
        acc = quat.Quat.add(acc, quat.Quat.mul(ldQ(wfir, D + 4 * k), ldQ(hist, 2 * D + 4 * k)));
        acc = quat.Quat.add(acc, quat.Quat.mul(ldQ(wfir, 2 * D + 4 * k), ldQ(hist, D + 4 * k)));
        acc = quat.Quat.add(acc, quat.Quat.mul(ldQ(wfir, 3 * D + 4 * k), ldQ(hist, 4 * k)));
        stQ(out, 4 * k, acc);
    }
    for (0..2 * D) |j| hist[j] = hist[D + j];
    @memcpy(hist[2 * D .. 3 * D], xn[0..D]);
}

inline fn step1dRow(W_in: []const f32, bg: []const f32, xn: []const f32, h_l: []f32, ug: []f32, y: []f32, D: usize) void {
    const qd = D >> 2;
    matVec(W_in, xn, ug, 3 * D, D);
    for (0..qd) |k| {
        const gate = quat.cayley(ug[D + k] + bg[k], ug[D + qd + k] + bg[qd + k], ug[D + 2 * qd + k] + bg[2 * qd + k], ug[D + 3 * qd + k] + bg[3 * qd + k]);
        const hn = quat.step1d(ldQ(h_l, 4 * k), ldQ(ug, 4 * k), gate);
        stQ(h_l, 4 * k, hn);
        stQ(y, 4 * k, hn);
    }
}

inline fn step2dHead(lay: ckpt.Layout, ug: []const f32, bg: []const f32, H_lh: []f32, a: []f32, q: []f32, al: []f32, kv: []f32, dlt: []f32, y_h: []f32, h: usize) struct { a_rs: f32, q_rs: f32 } {
    const D = lay.D;
    const H = lay.nHeads();
    const m_h = lay.mHead();
    const d_h = lay.dHead();
    const hm = H * m_h;
    const a_rs = quat.l2Normalize(ug[2 * D + h * m_h ..][0..m_h], a);
    const q_rs = quat.l2Normalize(ug[2 * D + hm + h * m_h ..][0..m_h], q);
    const beta = quat.realBeta(ug[2 * D + 2 * hm + h] + bg[h]);
    const d_off = 2 * D + 2 * hm + lay.wgRows() + h * m_h;
    for (0..m_h) |mi| al[mi] = quat.globalDecay(ug[d_off + mi] + bg[H + h * m_h + mi]);
    quat.step2d(H_lh, ug[h * d_h ..][0..d_h], a, q, beta, al, kv, dlt, y_h);
    return .{ .a_rs = a_rs, .q_rs = q_rs };
}

inline fn qgluFwdRow(gu: []const f32, out: []f32, D: usize) void {
    for (0..D >> 2) |k| stQ(out, 4 * k, quat.Quat.qgluFwd(ldQ(gu, 4 * k), ldQ(gu, D + 4 * k)));
}

inline fn readoutFwdRow(z: []const f32, y: []const f32, out: []f32, D: usize) void {
    for (0..D >> 2) |k| stQ(out, 4 * k, quat.Quat.readoutGateFwd(ldQ(z, 4 * k), ldQ(y, 4 * k)));
}

inline fn s2dAddFwd(W: []const f32, lay: ckpt.Layout, si: usize, b_win: u64, xn: []const f32, sq: []f32, skv: []f32, sv: []f32, proj: []f32) void {
    const D = lay.D;
    const d_s = lay.d_s;
    matVec(W[lay.offWSq(si)..], xn, sq, d_s, D);
    s2dGather(W[lay.offMS(si)..], b_win, d_s, @intCast(lay.s_rows - 1), skv);
    for (0..d_s >> 2) |k| stQ(sv, 4 * k, quat.sparse2dGateFwd(ldQ(sq, 4 * k), ldQ(skv, 4 * k), ldQ(skv, d_s + 4 * k)));
    const W_so = W[lay.offWSo(si)..];
    for (0..d_s) |r| {
        for (0..D) |c| proj[c] = @mulAdd(f32, sv[r], W_so[r * D + c], proj[c]);
    }
}

inline fn linearBwd(W: []const f32, gW: []f32, d_out: []const f32, x_in: []const f32, d_in: []f32, R: usize, D: usize) void {
    @memset(d_in, 0.0);
    for (0..R) |r| {
        const g = d_out[r];
        if (g == 0.0) continue;
        const wrow = W[r * D ..][0..D];
        const grow = gW[r * D ..][0..D];
        for (0..D) |c| {
            grow[c] = @mulAdd(f32, g, x_in[c], grow[c]);
            d_in[c] = @mulAdd(f32, g, wrow[c], d_in[c]);
        }
    }
}

inline fn hcPreFwd(W: []const f32, lay: ckpt.Layout, k: usize, x4: []const f32, u_out: []f32, xn_out: []f32) f32 {
    const D = lay.D;
    const bh = W[lay.offBHc(k)..][0..14];
    var hp: [4]f32 = undefined;
    for (0..4) |s| hp[s] = 0.5 * quat.sigAlg(bh[s]);
    for (0..D) |d| u_out[d] = hp[0] * x4[d] + hp[1] * x4[D + d] + hp[2] * x4[2 * D + d] + hp[3] * x4[3 * D + d];
    return quat.rmsNorm(u_out, xn_out);
}

inline fn hcPostFwd(bh: []const f32, x4: []const f32, proj: []const f32, x_out: []f32, D: usize) void {
    var ho: [4]f32 = undefined;
    for (0..4) |s| ho[s] = 2.0 * quat.sigAlg(bh[4 + s]);
    const p = quat.unitQuat1(bh[8], bh[9], bh[10]).q;
    const q = quat.unitQuat1(bh[11], bh[12], bh[13]).q;
    for (0..D) |d| {
        const y = quat.so4Fwd(p, q, .{ .r = x4[d], .x = x4[D + d], .y = x4[2 * D + d], .z = x4[3 * D + d] });
        const pd = proj[d];
        x_out[d] = y.r + ho[0] * pd;
        x_out[D + d] = y.x + ho[1] * pd;
        x_out[2 * D + d] = y.y + ho[2] * pd;
        x_out[3 * D + d] = y.z + ho[3] * pd;
    }
}

inline fn hcPostBwd(bh: []const f32, gbh: []f32, x_in: []const f32, x_out: []const f32, dx4_out: []const f32, dx4_in: []f32, d_proj: []f32, D: usize) void {
    var ho: [4]f32 = undefined;
    var ho2: f32 = 0.0;
    for (0..4) |s| {
        ho[s] = 2.0 * quat.sigAlg(bh[4 + s]);
        ho2 += ho[s] * ho[s];
    }
    const inv_ho2 = 1.0 / ho2;
    const pu = quat.unitQuat1(bh[8], bh[9], bh[10]);
    const qu = quat.unitQuat1(bh[11], bh[12], bh[13]);
    var dho = [_]f32{ 0, 0, 0, 0 };
    var w: [6]f32 = @splat(0.0);
    for (0..D) |d| {
        const xq = quat.Quat{ .r = x_in[d], .x = x_in[D + d], .y = x_in[2 * D + d], .z = x_in[3 * D + d] };
        const dyq = quat.Quat{ .r = dx4_out[d], .x = dx4_out[D + d], .y = dx4_out[2 * D + d], .z = dx4_out[3 * D + d] };
        const z = quat.so4Fwd(pu.q, qu.q, xq);
        const pd = (ho[0] * (x_out[d] - z.r) + ho[1] * (x_out[D + d] - z.x) + ho[2] * (x_out[2 * D + d] - z.y) + ho[3] * (x_out[3 * D + d] - z.z)) * inv_ho2;
        d_proj[d] = ho[0] * dyq.r + ho[1] * dyq.x + ho[2] * dyq.y + ho[3] * dyq.z;
        dho[0] += dyq.r * pd;
        dho[1] += dyq.x * pd;
        dho[2] += dyq.y * pd;
        dho[3] += dyq.z * pd;
        const dx = quat.so4Inv(pu.q, qu.q, dyq);
        dx4_in[d] = dx.r;
        dx4_in[D + d] = dx.x;
        dx4_in[2 * D + d] = dx.y;
        dx4_in[3 * D + d] = dx.z;
        quat.so4WedgeAcc(&w, z, dyq);
    }
    for (0..4) |s| gbh[4 + s] += dho[s] * 2.0 * quat.sigAlgDeriv(bh[4 + s]);
    const g6 = quat.so4WedgeGrad(pu.q, pu.r, qu.q, qu.r, w);
    for (0..6) |j| gbh[8 + j] += g6[j];
}

inline fn hcPreBwd(bh: []const f32, gbh: []f32, x_in: []const f32, rstd_u: f32, d_xn: []const f32, dx4_in: []f32, D: usize) void {
    var hp: [4]f32 = undefined;
    for (0..4) |s| hp[s] = 0.5 * quat.sigAlg(bh[s]);
    var dot: f32 = 0.0;
    for (0..D) |d| dot += d_xn[d] * (hp[0] * x_in[d] + hp[1] * x_in[D + d] + hp[2] * x_in[2 * D + d] + hp[3] * x_in[3 * D + d]);
    const coeff = dot * rstd_u * rstd_u / @as(f32, @floatFromInt(D));
    var dhp = [_]f32{ 0, 0, 0, 0 };
    for (0..D) |d| {
        const u = hp[0] * x_in[d] + hp[1] * x_in[D + d] + hp[2] * x_in[2 * D + d] + hp[3] * x_in[3 * D + d];
        const du = rstd_u * (d_xn[d] - u * coeff);
        for (0..4) |s| {
            dx4_in[s * D + d] += hp[s] * du;
            dhp[s] += du * x_in[s * D + d];
        }
    }
    for (0..4) |s| gbh[s] += dhp[s] * 0.5 * quat.sigAlgDeriv(bh[s]);
}

pub const Scratch = struct {
    buf: []f32,
    x: []f32,
    x_n: []f32,
    u: []f32,
    proj: []f32,
    ug: []f32,
    y: []f32,
    a: []f32,
    q: []f32,
    al: []f32,
    kv: []f32,
    dlt: []f32,

    pub fn init(gpa: std.mem.Allocator, D: usize, M: usize, P: usize) !Scratch {
        const ug_n = @max(3 * D, P);
        const buf = try gpa.alloc(f32, 10 * D + ug_n + 3 * M);
        var o: usize = 0;
        const tk = struct {
            fn f(b: []f32, off: *usize, n: usize) []f32 {
                const s = b[off.*..][0..n];
                off.* += n;
                return s;
            }
        }.f;
        return .{ .buf = buf, .x = tk(buf, &o, 4 * D), .x_n = tk(buf, &o, D), .u = tk(buf, &o, D), .proj = tk(buf, &o, D), .ug = tk(buf, &o, ug_n), .y = tk(buf, &o, D), .a = tk(buf, &o, M), .q = tk(buf, &o, M), .al = tk(buf, &o, M), .kv = tk(buf, &o, D), .dlt = tk(buf, &o, D) };
    }
    pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        gpa.free(self.buf);
    }
};

fn fillNorm(rng: std.Random, dst: []f32, std_dev: f64) void {
    for (dst) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_dev);
}

pub const CpuModel = struct {
    lay: ckpt.Layout,
    opt_step: u64 = 0,
    W: []f32,
    h_init: []f32,

    /// Spectral-uP random initialization (`std_u = 1/sqrt(D)`, `std_out = 1/sqrt(4*L*D)` across `2L` residual sub-blocks), zero clamps.
    pub fn initRandom(gpa: std.mem.Allocator, D: usize, L: usize, M: usize, seed: u64) !CpuModel {
        const lay = ckpt.Layout.compute(D, L, M);
        const W = try gpa.alloc(f32, lay.n_total);
        errdefer gpa.free(W);
        const h_init = try gpa.alloc(f32, lay.stateFloats());
        @memset(W, 0.0);
        @memset(h_init, 0.0);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const qd = D >> 2;
        const std_u = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
        const std_out = 1.0 / @sqrt(4.0 * @as(f64, @floatFromInt(L * D)));
        const qd_f: f64 = @floatFromInt(qd);
        const denom_qd: f64 = @floatFromInt(@max(@as(usize, 1), qd - 1));

        fillNorm(rng, W[lay.offE() .. lay.offE() + 256 * D], std_u);
        @memcpy(W[lay.offWHead()..][0 .. 256 * D], W[lay.offE()..][0 .. 256 * D]);
        for (0..L) |l| {
            const win = W[lay.offWIn(l) .. lay.offWIn(l) + lay.activeWInRows(l) * D];
            const bg = W[lay.offBG(l) .. lay.offBG(l) + D];
            if (lay.is1d(l)) {
                for (0..qd) |k| bg[k] = @floatCast(std.math.pow(f64, qd_f, -@as(f64, @floatFromInt(k)) / denom_qd));
                fillNorm(rng, win[0 .. D * D], std_u);
                for (0..qd) |k| fillNorm(rng, win[(D + k) * D ..][0..D], @as(f64, bg[k]) * std_u);
            } else {
                const H = lay.nHeads();
                const wg_r = lay.wgRows();
                const m_h = lay.mHead();
                const hm = H * m_h;
                fillNorm(rng, win[0 .. D * D], std_u);
                fillNorm(rng, win[2 * D * D .. (2 * D + 2 * hm) * D], std_u);
                for (0..H) |h| {
                    fillNorm(rng, win[(2 * D + 2 * hm + h) * D ..][0..D], std_u);
                    bg[h] = 1.0;
                    for (0..m_h) |mi| {
                        bg[H + h * m_h + mi] = @floatCast(std_u);
                        fillNorm(rng, win[(2 * D + 2 * hm + wg_r + h * m_h + mi) * D ..][0..D], std_u * std_u);
                    }
                }
            }
            fillNorm(rng, W[lay.offWOut(l) .. lay.offWOut(l) + D * D], std_out);
            fillNorm(rng, W[lay.offWGu(l) .. lay.offWGu(l) + 2 * D * D], std_u);
            fillNorm(rng, W[lay.offWDown(l) .. lay.offWDown(l) + D * D], std_out);
            const wfir = W[lay.offWFir(l)..][0 .. 4 * D];
            for (0..qd) |k| wfir[4 * k] = 1.0;
        }
        for (0..2 * L) |k| {
            const bh = W[lay.offBHc(k)..][0..14];
            const home = (k >> 1) & 3;
            for (0..4) |s| {
                const v: f32 = if (s == home) 0.30 else -0.10;
                bh[s] = v;
                bh[4 + s] = v;
            }
            const sign: f32 = if ((k & 1) == 0) 0.02 else -0.02;
            bh[8 + (home % 3)] = sign;
            bh[11 + ((home + 1) % 3)] = -sign;
        }
        const std_so = 1.0 / @sqrt(4.0 * @as(f64, @floatFromInt(L * lay.d_s)));
        for (0..lay.nSparse2d()) |s| {
            fillNorm(rng, W[lay.offWSq(s)..][0 .. lay.d_s * D], std_u);
            fillNorm(rng, W[lay.offWSo(s)..][0 .. lay.d_s * D], std_so);
            const ms = W[lay.offMS(s)..][0 .. lay.s_rows * 2 * lay.d_s];
            for (0..lay.s_rows) |r| fillNorm(rng, ms[r * 2 * lay.d_s ..][0..lay.d_s], 0.5);
        }
        return .{ .lay = lay, .W = W, .h_init = h_init };
    }

    pub fn loadCkpt(gpa: std.mem.Allocator, io: std.Io, path: []const u8, zero_h: bool) !CpuModel {
        const loaded = try ckpt.loadWeights(gpa, io, path, zero_h);
        return .{ .lay = loaded.lay, .opt_step = loaded.opt_step, .W = loaded.W, .h_init = loaded.h_init };
    }

    pub fn saveCkpt(self: *const CpuModel, gpa: std.mem.Allocator, io: std.Io, path: []const u8, include_h: bool) !void {
        try ckpt.saveWeights(gpa, io, path, self.lay, self.opt_step, self.W, if (include_h) self.h_init else null);
    }

    pub fn deinit(self: *CpuModel, gpa: std.mem.Allocator) void {
        gpa.free(self.W);
        gpa.free(self.h_init);
    }

    pub fn allocState(self: *const CpuModel, gpa: std.mem.Allocator) ![]f32 {
        const st = try gpa.alloc(f32, self.lay.stateFloats());
        @memcpy(st, self.h_init);
        return st;
    }

    /// Zero-allocation single-byte forward step on tight `h_state[lay.stateFloats()]`, writing `logits_out[256]`.
    pub fn stepByte(self: *const CpuModel, s: *Scratch, h_state: []f32, byte: u8, logits_out: *[256]f32) void {
        const D = self.lay.D;
        const H = self.lay.nHeads();
        const m_h = self.lay.mHead();
        const d_h = self.lay.dHead();

        const w_slot = h_state[self.lay.offS2dWin()..][0..6];
        const b_win = (ldWin6(w_slot) << 8) | @as(u64, byte);
        stWin6(w_slot, b_win);
        for (0..4) |si| @memcpy(s.x[si * D ..][0..D], self.W[@as(usize, byte) * D ..][0..D]);
        for (0..self.lay.L) |l| {
            _ = hcPreFwd(self.W, self.lay, 2 * l, s.x, s.u, s.x_n);
            qfirStepRow(self.W[self.lay.offWFir(l)..], h_state[self.lay.offFirState(l)..][0 .. 3 * D], s.x_n, s.u, D);
            const W_in = self.W[self.lay.offWIn(l)..];
            const W_out = self.W[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
            const bg = self.W[self.lay.offBG(l) .. self.lay.offBG(l) + D];

            if (self.lay.is1d(l)) {
                step1dRow(W_in, bg, s.u, h_state[self.lay.offState(l)..][0..D], s.ug, s.y, D);
            } else {
                const base_st = self.lay.offState(l);
                matVec(W_in, s.u, s.ug, self.lay.activeWInRows(l), D);
                for (0..H) |h| {
                    _ = step2dHead(self.lay, s.ug, bg, h_state[base_st + h * m_h * d_h ..][0 .. m_h * d_h], s.a[0..m_h], s.q[0..m_h], s.al[0..m_h], s.kv[0..d_h], s.dlt[0..d_h], s.y[h * d_h ..][0..d_h], h);
                }
            }
            readoutFwdRow(s.ug[if (self.lay.is1d(l)) 2 * D else D..], s.y, s.y, D);
            matVec(W_out, s.y, s.proj, D, D);
            hcPostFwd(self.W[self.lay.offBHc(2 * l)..][0..14], s.x, s.proj, s.x, D);

            // 0D Q-GLU sub-block (`W_gu [2D, D]`, `W_down [D, D]`)
            _ = hcPreFwd(self.W, self.lay, 2 * l + 1, s.x, s.u, s.x_n);
            matVec(self.W[self.lay.offWGu(l)..], s.x_n, s.ug, 2 * D, D);
            qgluFwdRow(s.ug, s.y, D);
            matVec(self.W[self.lay.offWDown(l)..], s.y, s.proj, D, D);
            if (self.lay.isSparse2d(l)) {
                const d_s = self.lay.d_s;
                s2dAddFwd(self.W, self.lay, self.lay.idxSparse2d(l), b_win, s.x_n, s.ug[0..d_s], s.kv[0 .. 2 * d_s], s.dlt[0..d_s], s.proj);
            }
            hcPostFwd(self.W[self.lay.offBHc(2 * l + 1)..][0..14], s.x, s.proj, s.x, D);
        }
        for (0..D) |d| s.u[d] = 0.25 * (s.x[d] + s.x[D + d] + s.x[2 * D + d] + s.x[3 * D + d]);
        _ = quat.rmsNorm(s.u, s.x_n);
        matVec(self.W[self.lay.offWHead()..], s.x_n, logits_out, 256, D);
        for (0..256) |v| logits_out[v] += self.W[self.lay.offBOut() + v];
    }

    pub fn evalBytesBpb(self: *const CpuModel, gpa: std.mem.Allocator, data: []const u8, logits_buf: *[256]f32) !f64 {
        if (data.len < 2) return 0.0;
        var s = try Scratch.init(gpa, self.lay.D, self.lay.M, self.lay.P);
        defer s.deinit(gpa);
        const st = try gpa.alloc(f32, self.lay.stateFloats());
        defer gpa.free(st);
        @memset(st, 0.0);

        var loss_sum: f64 = 0.0;
        for (0..data.len - 1) |t| {
            self.stepByte(&s, st, data[t], logits_buf);
            var sum_w: f64 = 0.0;
            for (logits_buf) |v| sum_w += @as(f64, quat.bornCayley4(v).w);
            const wy: f64 = quat.bornCayley4(logits_buf[data[t + 1]]).w;
            loss_sum += (@log(sum_w) - @log(wy)) / @log(2.0);
        }
        return loss_sum / @as(f64, @floatFromInt(data.len - 1));
    }

    /// Generate `out_bytes.len` bytes continuing from `prompt` (`temp <= 1e-4` uses greedy argmax).
    pub fn rollout(self: *const CpuModel, gpa: std.mem.Allocator, prompt: []const u8, out_bytes: []u8, temp: f32, seed: u64) !void {
        if (out_bytes.len == 0) return;
        var s = try Scratch.init(gpa, self.lay.D, self.lay.M, self.lay.P);
        defer s.deinit(gpa);
        const st = try self.allocState(gpa);
        defer gpa.free(st);

        var logits: [256]f32 = undefined;
        if (prompt.len == 0) {
            self.stepByte(&s, st, '\n', &logits);
        } else {
            for (prompt) |b| self.stepByte(&s, st, b, &logits);
        }

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..out_bytes.len) |t| {
            var chosen: u8 = 0;
            if (temp <= 1.0e-4) {
                for (1..256) |i| if (logits[i] > logits[chosen]) {
                    chosen = @intCast(i);
                };
            } else {
                const inv_t: f32 = 1.0 / temp;
                var probs: [256]f32 = undefined;
                var sum_s: f32 = 0.0;
                for (0..256) |i| {
                    probs[i] = quat.bornCayley4(logits[i] * inv_t).w;
                    sum_s += probs[i];
                }
                var rem = rng.float(f32) * sum_s;
                chosen = 255;
                for (0..256) |i| {
                    rem -= probs[i];
                    if (rem <= 0.0) {
                        chosen = @intCast(i);
                        break;
                    }
                }
            }
            out_bytes[t] = chosen;
            if (t + 1 < out_bytes.len) self.stepByte(&s, st, chosen, &logits);
        }
    }

    /// Exact analytical FP32 batch BPTT reference matching tight GPU per-layer state layout (`1D: [B, D]`, `2D: [H, B, m_h, d_h]`)
    /// and unnormalized per-valid-token Born-Cayley `k=4` (`born_cayley_ce_fwd_bwd`) scaling (`tgt < 0` masked to 0).
    pub fn backwardBatch(
        self: *const CpuModel,
        gpa: std.mem.Allocator,
        seq: []const i16,
        tgt: []const i32,
        h_batch: []f32,
        B: usize,
        C: usize,
        loss_nats_out: []f32,
        grad_accum: []f32,
    ) !f64 {
        const D = self.lay.D;
        const L = self.lay.L;
        const H = self.lay.nHeads();
        const wg_r = self.lay.wgRows();
        const m_h = self.lay.mHead();
        const d_h = self.lay.dHead();
        const hm = H * m_h;
        const mhdh = m_h * d_h;
        const st2d = H * mhdh;
        const qd = D >> 2;
        const P_max = @max(3 * D, self.lay.P);
        const n1d = self.lay.n1d();
        const n2d = self.lay.n2d();
        const n_s2d = self.lay.nSparse2d();
        const d_s = self.lay.d_s;
        const qds = d_s >> 2;
        const s_mask: u32 = @intCast(self.lay.s_rows - 1);
        std.debug.assert(seq.len == B * C and tgt.len == B * C and loss_nats_out.len == B * C);
        std.debug.assert(h_batch.len == self.lay.stateFloats() * B and grad_accum.len == self.lay.n_total);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const aa = arena.allocator();
        const xs4 = try aa.alloc(f32, C * (2 * L + 1) * 4 * D);
        const xns = try aa.alloc(f32, C * (2 * L + 1) * D);
        const rstds = try aa.alloc(f32, C * (2 * L + 1));
        const xL_avg = try aa.alloc(f32, C * D);
        const proj_tmp = try aa.alloc(f32, D);
        const ff_gu = try aa.alloc(f32, C * L * 2 * D);
        const ugs = try aa.alloc(f32, C * L * P_max);
        const ys = try aa.alloc(f32, C * L * D);
        const h1d_prev = try aa.alloc(f32, C * n1d * D);
        const a_all = try aa.alloc(f32, C * n2d * hm);
        const q_all = try aa.alloc(f32, C * n2d * hm);
        const a_rs_all = try aa.alloc(f32, C * n2d * H);
        const q_rs_all = try aa.alloc(f32, C * n2d * H);
        const kv_all = try aa.alloc(f32, C * n2d * D);
        const H2d_prev = try aa.alloc(f32, C * n2d * st2d);
        const H2d_post = try aa.alloc(f32, C * n2d * st2d);
        const d_logits = try aa.alloc(f32, C * 4 * 256);
        var total_loss: f64 = 0.0;
        const dh_1d = try aa.alloc(f32, n1d * D);
        const dH_2d = try aa.alloc(f32, n2d * st2d);
        const d_x4 = try aa.alloc(f32, 4 * D);
        const d_x4_nxt = try aa.alloc(f32, 4 * D);
        const d_proj = try aa.alloc(f32, D);
        const d_xn = try aa.alloc(f32, D);
        const d_y = try aa.alloc(f32, D);
        const y_g = try aa.alloc(f32, D);
        const d_ug = try aa.alloc(f32, P_max);
        const d_dlt = try aa.alloc(f32, d_h);
        const d_kv = try aa.alloc(f32, d_h);
        const d_a = try aa.alloc(f32, m_h);
        const d_q = try aa.alloc(f32, m_h);
        const al_buf = try aa.alloc(f32, m_h);
        const d_al = try aa.alloc(f32, m_h);
        const s_wins = try aa.alloc(u64, C);
        const s_q_all = try aa.alloc(f32, C * @max(@as(usize, 1), n_s2d) * d_s);
        const s_kv_all = try aa.alloc(f32, C * @max(@as(usize, 1), n_s2d) * 2 * d_s);
        const s_vout_all = try aa.alloc(f32, C * @max(@as(usize, 1), n_s2d) * d_s);
        const s_tmp = try aa.alloc(f32, 4 * d_s);
        const d_sv = s_tmp[0..d_s];
        const d_sq = s_tmp[d_s .. 2 * d_s];
        const d_skv = s_tmp[2 * d_s .. 4 * d_s];
        const x_fir_all = try aa.alloc(f32, C * L * D);
        const fir_prev = try aa.alloc(f32, L * 3 * D);
        const d_fir_carry = try aa.alloc(f32, L * 3 * D);

        for (0..B) |b| {
            @memset(d_logits, 0.0);
            for (0..L) |l| @memcpy(fir_prev[l * 3 * D ..][0 .. 3 * D], h_batch[self.lay.offFirState(l) * B + b * 3 * D ..][0 .. 3 * D]);
            const w_slot = h_batch[self.lay.offS2dWin() * B + b * 6 ..][0..6];
            var b_win: u64 = ldWin6(w_slot);
            for (0..C) |t| {
                const bt = b * C + t;
                const x0 = xs4[(t * (2 * L + 1)) * 4 * D ..][0 .. 4 * D];
                const s_tok = seq[bt];
                b_win = (b_win << 8) | @as(u64, if (s_tok >= 0 and s_tok < 256) @intCast(s_tok) else 0);
                s_wins[t] = b_win;
                if (s_tok >= 0 and s_tok < 256) {
                    const e_row = self.W[@as(usize, @intCast(s_tok)) * D ..][0..D];
                    for (0..4) |si| @memcpy(x0[si * D ..][0..D], e_row);
                } else {
                    @memset(x0, 0.0);
                }

                for (0..L) |l| {
                    const k0 = 2 * l;
                    const x_in = xs4[(t * (2 * L + 1) + k0) * 4 * D ..][0 .. 4 * D];
                    const xn = xns[(t * (2 * L + 1) + k0) * D ..][0..D];
                    rstds[t * (2 * L + 1) + k0] = hcPreFwd(self.W, self.lay, k0, x_in, proj_tmp, xn);
                    const xf = x_fir_all[(t * L + l) * D ..][0..D];
                    qfirStepRow(self.W[self.lay.offWFir(l)..], h_batch[self.lay.offFirState(l) * B + b * 3 * D ..][0 .. 3 * D], xn, xf, D);

                    const W_in = self.W[self.lay.offWIn(l)..];
                    const W_out = self.W[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
                    const bg = self.W[self.lay.offBG(l) .. self.lay.offBG(l) + D];
                    const ug = ugs[(t * L + l) * P_max ..][0..P_max];
                    const y = ys[(t * L + l) * D ..][0..D];
                    const base_st = self.lay.offState(l) * B;

                    if (self.lay.is1d(l)) {
                        const idx1 = self.lay.idx1d(l);
                        const h_l = h_batch[base_st + b * D ..][0..D];
                        @memcpy(h1d_prev[(t * n1d + idx1) * D ..][0..D], h_l);
                        step1dRow(W_in, bg, xf, h_l, ug, y, D);
                    } else {
                        const idx2 = self.lay.idx2d(l);
                        matVec(W_in, xf, ug, self.lay.activeWInRows(l), D);
                        const slot2 = t * n2d + idx2;
                        for (0..H) |h| {
                            const H_lh = h_batch[base_st + (h * B + b) * mhdh ..][0..mhdh];
                            @memcpy(H2d_prev[slot2 * st2d + h * mhdh ..][0..mhdh], H_lh);
                            const rs = step2dHead(self.lay, ug, bg, H_lh, a_all[slot2 * hm + h * m_h ..][0..m_h], q_all[slot2 * hm + h * m_h ..][0..m_h], al_buf, kv_all[slot2 * D + h * d_h ..][0..d_h], d_dlt, y[h * d_h ..][0..d_h], h);
                            a_rs_all[slot2 * H + h] = rs.a_rs;
                            q_rs_all[slot2 * H + h] = rs.q_rs;
                            @memcpy(H2d_post[slot2 * st2d + h * mhdh ..][0..mhdh], H_lh);
                        }
                    }
                    readoutFwdRow(ug[if (self.lay.is1d(l)) 2 * D else D..], y, y_g, D);
                    matVec(W_out, y_g, proj_tmp, D, D);
                    const x_mid = xs4[(t * (2 * L + 1) + k0 + 1) * 4 * D ..][0 .. 4 * D];
                    hcPostFwd(self.W[self.lay.offBHc(k0)..][0..14], x_in, proj_tmp, x_mid, D);

                    const k1 = k0 + 1;
                    const xn_mid = xns[(t * (2 * L + 1) + k1) * D ..][0..D];
                    rstds[t * (2 * L + 1) + k1] = hcPreFwd(self.W, self.lay, k1, x_mid, proj_tmp, xn_mid);

                    const gu = ff_gu[(t * L + l) * 2 * D ..][0 .. 2 * D];
                    matVec(self.W[self.lay.offWGu(l)..], xn_mid, gu, 2 * D, D);
                    qgluFwdRow(gu, y_g, D);
                    matVec(self.W[self.lay.offWDown(l)..], y_g, proj_tmp, D, D);
                    if (self.lay.isSparse2d(l)) {
                        const si = self.lay.idxSparse2d(l);
                        s2dAddFwd(self.W, self.lay, si, b_win, xn_mid, s_q_all[(t * n_s2d + si) * d_s ..][0..d_s], s_kv_all[(t * n_s2d + si) * 2 * d_s ..][0 .. 2 * d_s], s_vout_all[(t * n_s2d + si) * d_s ..][0..d_s], proj_tmp);
                    }
                    const x_next = xs4[(t * (2 * L + 1) + k1 + 1) * 4 * D ..][0 .. 4 * D];
                    hcPostFwd(self.W[self.lay.offBHc(k1)..][0..14], x_mid, proj_tmp, x_next, D);
                }

                const xL4 = xs4[(t * (2 * L + 1) + 2 * L) * 4 * D ..][0 .. 4 * D];
                const xLa = xL_avg[t * D ..][0..D];
                for (0..D) |d| xLa[d] = 0.25 * (xL4[d] + xL4[D + d] + xL4[2 * D + d] + xL4[3 * D + d]);
                const xnL = xns[(t * (2 * L + 1) + 2 * L) * D ..][0..D];
                rstds[t * (2 * L + 1) + 2 * L] = quat.rmsNorm(xLa, xnL);

                loss_nats_out[bt] = 0.0;
                for (0..4) |mh| {
                    const w_h = quat.MTP_WEIGHTS[mh];
                    if (w_h == 0.0 or t + mh >= C) continue;
                    var ok_span = true;
                    for (0..mh + 1) |si| {
                        const tv = tgt[bt + si];
                        if (tv < 0 or tv >= 256) {
                            ok_span = false;
                            break;
                        }
                    }
                    if (!ok_span) continue;
                    const y_idx: usize = @intCast(tgt[bt + mh]);
                    quat.hamiltonUnitMul(mh, xnL, y_g);
                    var logits: [256]f32 = undefined;
                    const wh = self.W[self.lay.offWHead()..];
                    for (0..256) |v| logits[v] = quat.dotSimd(wh[v * D ..][0..D], y_g) + self.W[self.lay.offBOut() + v];
                    var probs: [256]f32 = undefined;
                    var inv_hs: [256]f32 = undefined;
                    var sum_e: f32 = 0.0;
                    for (0..256) |v| {
                        const bc = quat.bornCayley4(logits[v]);
                        probs[v] = bc.w;
                        inv_hs[v] = bc.inv_h;
                        sum_e += bc.w;
                    }
                    const inv_s = 1.0 / sum_e;
                    const ce = @log(sum_e) - @log(probs[y_idx]);
                    if (mh == 0) loss_nats_out[bt] = ce;
                    total_loss += @as(f64, w_h) * @as(f64, ce);
                    const dl = d_logits[(t * 4 + mh) * 256 ..][0..256];
                    for (0..256) |v| {
                        const ind: f32 = if (v == y_idx) 1.0 else 0.0;
                        dl[v] = w_h * inv_hs[v] * (probs[v] * inv_s - ind);
                    }
                }
            }
            stWin6(w_slot, b_win);

            @memset(dh_1d, 0.0);
            @memset(dH_2d, 0.0);
            @memset(d_fir_carry, 0.0);
            var t_idx: usize = C;
            while (t_idx > 0) {
                t_idx -= 1;
                const t = t_idx;
                const bt = b * C + t;

                @memset(d_xn, 0.0);
                const xnL = xns[(t * (2 * L + 1) + 2 * L) * D ..][0..D];
                const wh = self.W[self.lay.offWHead()..];
                const gwh = grad_accum[self.lay.offWHead()..];
                const gbo = grad_accum[self.lay.offBOut()..][0..256];
                for (0..4) |mh| {
                    const dl = d_logits[(t * 4 + mh) * 256 ..][0..256];
                    for (0..256) |v| gbo[v] += dl[v];
                    quat.hamiltonUnitMul(mh, xnL, y_g);
                    linearBwd(wh, gwh, dl, y_g, d_y, 256, D);
                    quat.hamiltonUnitConjAdd(mh, d_y, d_xn);
                }
                @memset(d_proj, 0.0);
                quat.rmsNormBwdAdd(xL_avg[t * D ..][0..D], rstds[t * (2 * L + 1) + 2 * L], d_xn, d_proj);
                for (0..4) |si| for (0..D) |d| {
                    d_x4[si * D + d] = 0.25 * d_proj[d];
                };

                var l_idx: usize = L;
                while (l_idx > 0) {
                    l_idx -= 1;
                    const l = l_idx;
                    const k0 = 2 * l;
                    const k1 = k0 + 1;
                    const W_in = self.W[self.lay.offWIn(l)..];
                    const gW_in = grad_accum[self.lay.offWIn(l)..];
                    const W_out = self.W[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
                    const gW_out = grad_accum[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
                    const bg = self.W[self.lay.offBG(l) .. self.lay.offBG(l) + D];
                    const gbg = grad_accum[self.lay.offBG(l) .. self.lay.offBG(l) + D];
                    const ug = ugs[(t * L + l) * P_max ..][0..P_max];
                    const y = ys[(t * L + l) * D ..][0..D];

                    // 0D Q-GLU backward
                    const x_mid = xs4[(t * (2 * L + 1) + k1) * 4 * D ..][0 .. 4 * D];
                    const x_nxt = xs4[(t * (2 * L + 1) + k1 + 1) * 4 * D ..][0 .. 4 * D];
                    const xn_mid = xns[(t * (2 * L + 1) + k1) * D ..][0..D];
                    const W_gu = self.W[self.lay.offWGu(l) .. self.lay.offWGu(l) + 2 * D * D];
                    const gW_gu = grad_accum[self.lay.offWGu(l) .. self.lay.offWGu(l) + 2 * D * D];
                    const W_down = self.W[self.lay.offWDown(l) .. self.lay.offWDown(l) + D * D];
                    const gW_down = grad_accum[self.lay.offWDown(l) .. self.lay.offWDown(l) + D * D];
                    const gu = ff_gu[(t * L + l) * 2 * D ..][0 .. 2 * D];
                    hcPostBwd(self.W[self.lay.offBHc(k1)..][0..14], grad_accum[self.lay.offBHc(k1)..][0..14], x_mid, x_nxt, d_x4, d_x4_nxt, d_proj, D);
                    qgluFwdRow(gu, y_g, D);
                    linearBwd(W_down, gW_down, d_proj, y_g, d_y, D, D);
                    for (0..qd) |k| {
                        const bw = quat.Quat.qgluBwd(ldQ(gu, 4 * k), ldQ(gu, D + 4 * k), ldQ(d_y, 4 * k));
                        stQ(d_ug, 4 * k, bw.dz);
                        stQ(d_ug, D + 4 * k, bw.du);
                    }
                    linearBwd(W_gu, gW_gu, d_ug, xn_mid, d_xn, 2 * D, D);
                    if (self.lay.isSparse2d(l)) {
                        const si = self.lay.idxSparse2d(l);
                        const W_sq = self.W[self.lay.offWSq(si)..];
                        const gW_sq = grad_accum[self.lay.offWSq(si)..];
                        const W_so = self.W[self.lay.offWSo(si)..];
                        const gW_so = grad_accum[self.lay.offWSo(si)..];
                        const gM_s = grad_accum[self.lay.offMS(si)..];
                        const sq = s_q_all[(t * n_s2d + si) * d_s ..][0..d_s];
                        const skv = s_kv_all[(t * n_s2d + si) * 2 * d_s ..][0 .. 2 * d_s];
                        const sv = s_vout_all[(t * n_s2d + si) * d_s ..][0..d_s];
                        for (0..d_s) |r| {
                            d_sv[r] = quat.dotSimd(d_proj, W_so[r * D ..][0..D]);
                            for (0..D) |c| gW_so[r * D + c] = @mulAdd(f32, sv[r], d_proj[c], gW_so[r * D + c]);
                        }
                        for (0..qds) |k| {
                            const bw = quat.sparse2dGateBwd(ldQ(sq, 4 * k), ldQ(skv, 4 * k), ldQ(skv, d_s + 4 * k), ldQ(d_sv, 4 * k));
                            stQ(d_sq, 4 * k, bw.dq);
                            stQ(d_skv, 4 * k, bw.dk);
                            stQ(d_skv, d_s + 4 * k, bw.dv);
                        }
                        for (0..quat.S2D_BANKS) |bk| {
                            const gmr = gM_s[@as(usize, quat.hashByteSuffix(s_wins[t], quat.S2D_LENS[bk], quat.S2D_SEEDS[bk], s_mask)) * 2 * d_s ..][0 .. 2 * d_s];
                            for (0..2 * d_s) |j| gmr[j] += 0.5 * d_skv[j];
                        }
                        for (0..d_s) |r| for (0..D) |c| {
                            gW_sq[r * D + c] = @mulAdd(f32, d_sq[r], xn_mid[c], gW_sq[r * D + c]);
                            d_xn[c] = @mulAdd(f32, d_sq[r], W_sq[r * D + c], d_xn[c]);
                        };
                    }
                    hcPreBwd(self.W[self.lay.offBHc(k1)..][0..14], grad_accum[self.lay.offBHc(k1)..][0..14], x_mid, rstds[t * (2 * L + 1) + k1], d_xn, d_x4_nxt, D);
                    @memcpy(d_x4, d_x4_nxt);

                    const x_in = xs4[(t * (2 * L + 1) + k0) * 4 * D ..][0 .. 4 * D];
                    hcPostBwd(self.W[self.lay.offBHc(k0)..][0..14], grad_accum[self.lay.offBHc(k0)..][0..14], x_in, x_mid, d_x4, d_x4_nxt, d_proj, D);
                    const z_off: usize = if (self.lay.is1d(l)) 2 * D else D;
                    readoutFwdRow(ug[z_off..], y, y_g, D);
                    linearBwd(W_out, gW_out, d_proj, y_g, d_y, D, D);
                    const rows_act_l = self.lay.activeWInRows(l);
                    @memset(d_ug[0..rows_act_l], 0.0);
                    for (0..qd) |k| {
                        const bw = quat.Quat.readoutGateBwd(ldQ(ug, z_off + 4 * k), ldQ(y, 4 * k), ldQ(d_y, 4 * k));
                        stQ(d_ug, z_off + 4 * k, bw.dz);
                        stQ(d_y, 4 * k, bw.dy);
                    }

                    if (self.lay.is1d(l)) {
                        const idx1 = self.lay.idx1d(l);
                        const dh = dh_1d[idx1 * D ..][0..D];
                        const hp = h1d_prev[(t * n1d + idx1) * D ..][0..D];
                        for (0..qd) |k| {
                            const g = ug[D + k] + bg[k];
                            const wx = ug[D + qd + k] + bg[qd + k];
                            const wy = ug[D + 2 * qd + k] + bg[2 * qd + k];
                            const wz = ug[D + 3 * qd + k] + bg[3 * qd + k];
                            const r_v = g * g;
                            const p_v = 1.0 + r_v;
                            const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                            const gate = quat.cayley(g, wx, wy, wz);
                            const d_tot = quat.Quat{ .r = d_y[4 * k] + dh[4 * k], .x = d_y[4 * k + 1] + dh[4 * k + 1], .y = d_y[4 * k + 2] + dh[4 * k + 2], .z = d_y[4 * k + 3] + dh[4 * k + 3] };
                            const bm = quat.Quat.mulBwd(gate.mu, ldQ(hp, 4 * k), d_tot);
                            const bgm = quat.Quat.mulBwd(gate.gamma, ldQ(ug, 4 * k), d_tot);
                            stQ(dh, 4 * k, bm.db);
                            stQ(d_ug, 4 * k, bgm.db);
                            const dmu = quat.Quat{ .r = bm.da.r + r_v * bgm.da.r, .x = bm.da.x + r_v * bgm.da.x, .y = bm.da.y + r_v * bgm.da.y, .z = bm.da.z + r_v * bgm.da.z };
                            const dp_ex = bgm.da.r * (2.0 * p_v * inv) + bgm.da.x * gate.mu.x + bgm.da.y * gate.mu.y + bgm.da.z * gate.mu.z;
                            const d_den = -(2.0 * (p_v * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z)) * inv * inv;
                            const dg = 2.0 * g * (2.0 * inv * dmu.r + 2.0 * p_v * d_den + dp_ex);
                            const dwx = -2.0 * inv * dmu.x + 2.0 * wx * d_den;
                            const dwy = -2.0 * inv * dmu.y + 2.0 * wy * d_den;
                            const dwz = -2.0 * inv * dmu.z + 2.0 * wz * d_den;
                            d_ug[D + k] = dg;
                            d_ug[D + qd + k] = dwx;
                            d_ug[D + 2 * qd + k] = dwy;
                            d_ug[D + 3 * qd + k] = dwz;
                            gbg[k] += dg;
                            gbg[qd + k] += dwx;
                            gbg[2 * qd + k] += dwy;
                            gbg[3 * qd + k] += dwz;
                        }
                        linearBwd(W_in, gW_in, d_ug, x_fir_all[(t * L + l) * D ..][0..D], proj_tmp, 3 * D, D);
                    } else {
                        const rows_act = self.lay.activeWInRows(l);
                        const idx2 = self.lay.idx2d(l);
                        const slot2 = t * n2d + idx2;
                        for (0..H) |h| {
                            const dH = dH_2d[idx2 * st2d + h * mhdh ..][0..mhdh];
                            const Hp = H2d_prev[slot2 * st2d + h * mhdh ..][0..mhdh];
                            const Hpost = H2d_post[slot2 * st2d + h * mhdh ..][0..mhdh];
                            const a_buf = a_all[slot2 * hm + h * m_h ..][0..m_h];
                            const q_buf = q_all[slot2 * hm + h * m_h ..][0..m_h];
                            const kv = kv_all[slot2 * D + h * d_h ..][0..d_h];
                            const u_h = ug[h * d_h ..][0..d_h];
                            const du_h = d_ug[h * d_h ..][0..d_h];
                            const dy_h = d_y[h * d_h ..][0..d_h];
                            for (0..m_h) |mi| {
                                const hrow = Hpost[mi * d_h ..][0..d_h];
                                const dhrow = dH[mi * d_h ..][0..d_h];
                                var dq_acc: f32 = 0.0;
                                for (0..d_h) |j| {
                                    dq_acc = @mulAdd(f32, hrow[j], dy_h[j], dq_acc);
                                    dhrow[j] = @mulAdd(f32, q_buf[mi], dy_h[j], dhrow[j]);
                                }
                                d_q[mi] = dq_acc;
                            }
                            const g_off = 2 * D + 2 * hm + h;
                            const g = ug[g_off] + bg[h];
                            const r_v = g * g;
                            const p_v = 1.0 + r_v;
                            const beta = (2.0 * r_v) / p_v;
                            const d_off = 2 * D + 2 * hm + wg_r + h * m_h;
                            for (0..m_h) |mi| al_buf[mi] = quat.globalDecay(ug[d_off + mi] + bg[H + h * m_h + mi]);
                            @memset(d_dlt, 0.0);
                            for (0..d_h) |j| d_kv[j] = beta * (u_h[j] - kv[j]);
                            for (0..m_h) |mi| {
                                const am = a_buf[mi];
                                const dhrow = dH[mi * d_h ..][0..d_h];
                                const hprow = Hp[mi * d_h ..][0..d_h];
                                var da_acc: f32 = 0.0;
                                var dal_acc: f32 = 0.0;
                                for (0..d_h) |j| {
                                    da_acc = @mulAdd(f32, dhrow[j], d_kv[j], da_acc);
                                    d_dlt[j] = @mulAdd(f32, am, dhrow[j], d_dlt[j]);
                                    dal_acc = @mulAdd(f32, dhrow[j], hprow[j], dal_acc);
                                }
                                d_a[mi] = da_acc;
                                d_al[mi] = dal_acc;
                            }
                            var dbeta: f32 = 0.0;
                            for (0..d_h) |j| {
                                const ddj = d_dlt[j];
                                dbeta = @mulAdd(f32, ddj, u_h[j] - kv[j], dbeta);
                                du_h[j] = beta * ddj;
                                d_kv[j] = -beta * ddj;
                            }
                            const dg = (4.0 * g / (p_v * p_v)) * dbeta;
                            d_ug[g_off] = dg;
                            gbg[h] += dg;
                            for (0..m_h) |mi| {
                                const hprow = Hp[mi * d_h ..][0..d_h];
                                const dhrow = dH[mi * d_h ..][0..d_h];
                                const am = a_buf[mi];
                                const alm = al_buf[mi];
                                var p_m: f32 = 0.0;
                                for (0..d_h) |j| {
                                    p_m = @mulAdd(f32, hprow[j], d_kv[j], p_m);
                                    dhrow[j] = alm * @mulAdd(f32, am, d_kv[j], dhrow[j]);
                                }
                                d_a[mi] += alm * p_m;
                                const d_val = ug[d_off + mi] + bg[H + h * m_h + mi];
                                const dd_val = (-2.0 * d_val * alm * alm) * (d_al[mi] + am * p_m);
                                d_ug[d_off + mi] = dd_val;
                                gbg[H + h * m_h + mi] += dd_val;
                            }

                            var da_dot: f32 = 0.0;
                            var dq_dot: f32 = 0.0;
                            for (0..m_h) |mi| {
                                da_dot += a_buf[mi] * d_a[mi];
                                dq_dot += q_buf[mi] * d_q[mi];
                            }
                            const a_rs = a_rs_all[slot2 * H + h];
                            const q_rs = q_rs_all[slot2 * H + h];
                            for (0..m_h) |mi| {
                                d_ug[2 * D + h * m_h + mi] = a_rs * (d_a[mi] - a_buf[mi] * da_dot);
                                d_ug[2 * D + hm + h * m_h + mi] = q_rs * (d_q[mi] - q_buf[mi] * dq_dot);
                            }
                        }

                        linearBwd(W_in, gW_in, d_ug, x_fir_all[(t * L + l) * D ..][0..D], proj_tmp, rows_act, D);
                    }
                    const wfir = self.W[self.lay.offWFir(l)..][0 .. 4 * D];
                    const gwfir = grad_accum[self.lay.offWFir(l)..][0 .. 4 * D];
                    const fc = d_fir_carry[l * 3 * D ..][0 .. 3 * D];
                    for (0..qd) |k| {
                        const dyq = ldQ(proj_tmp, 4 * k);
                        stQ(d_xn, 4 * k, quat.Quat.add(quat.Quat.mul(ldQ(wfir, 4 * k).conj(), dyq), ldQ(fc, 4 * k)));
                        stQ(fc, 4 * k, quat.Quat.add(ldQ(fc, D + 4 * k), quat.Quat.mul(ldQ(wfir, D + 4 * k).conj(), dyq)));
                        stQ(fc, D + 4 * k, quat.Quat.add(ldQ(fc, 2 * D + 4 * k), quat.Quat.mul(ldQ(wfir, 2 * D + 4 * k).conj(), dyq)));
                        stQ(fc, 2 * D + 4 * k, quat.Quat.mul(ldQ(wfir, 3 * D + 4 * k).conj(), dyq));
                        for (0..4) |tau| {
                            const src = if (t >= tau) xns[((t - tau) * (2 * L + 1) + k0) * D ..][0..D] else fir_prev[l * 3 * D + (3 - tau + t) * D ..][0..D];
                            stQ(gwfir, tau * D + 4 * k, quat.Quat.add(ldQ(gwfir, tau * D + 4 * k), quat.Quat.mul(dyq, ldQ(src, 4 * k).conj())));
                        }
                    }

                    hcPreBwd(self.W[self.lay.offBHc(k0)..][0..14], grad_accum[self.lay.offBHc(k0)..][0..14], x_in, rstds[t * (2 * L + 1) + k0], d_xn, d_x4_nxt, D);
                    @memcpy(d_x4, d_x4_nxt);
                }

                const s_tok = seq[bt];
                if (s_tok >= 0 and s_tok < 256) {
                    const ge_in = grad_accum[@as(usize, @intCast(s_tok)) * D ..][0..D];
                    for (0..D) |j| ge_in[j] += d_x4[j] + d_x4[D + j] + d_x4[2 * D + j] + d_x4[3 * D + j];
                }
            }
        }
        return total_loss;
    }
};
