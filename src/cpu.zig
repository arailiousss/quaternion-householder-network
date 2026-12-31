//! Pure-Zig CPU reference model & zero-allocation single-byte forward engine.

const std = @import("std");
const quat = @import("quat.zig");
const ckpt = @import("ckpt.zig");

inline fn s2dRows(win: u64, ep_hits: [quat.EP_BANKS]u16, s_rows: usize, mask: u32) [8]?usize {
    var rows: [8]?usize = @splat(null);
    inline for (0..quat.S2D_BANKS) |bk| rows[bk] = quat.hashByteSuffix(win, quat.S2D_LENS[bk], quat.S2D_SEEDS[bk], mask);
    inline for (0..quat.EP_BANKS) |bk| if (ep_hits[bk] != 0xFFFF) {
        rows[4 + bk] = s_rows + @as(usize, ep_hits[bk]);
    };
    return rows;
}
fn allocN(aa: std.mem.Allocator, comptime T: type, comptime N: usize, len: usize) ![N][]T {
    var out: [N][]T = undefined;
    for (&out) |*s| s.* = try aa.alloc(T, len);
    return out;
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

inline fn bornCayleyLoss(logits: []const f32, target: usize) f64 {
    var sum_w: f64 = 0.0;
    for (logits) |v| sum_w += @as(f64, quat.bornCayley4(v).w);
    return @log(sum_w) - @log(@as(f64, quat.bornCayley4(logits[target]).w));
}

inline fn l2BwdWrite(dst: []f32, x_hat: []const f32, dx: []const f32, rstd: f32) void {
    const dot = quat.dotSimd(x_hat, dx);
    for (0..x_hat.len) |k| dst[k] = rstd * (dx[k] - x_hat[k] * dot);
}

inline fn realBetaGrad(g: f32, d_beta: f32) f32 {
    const pv = 1.0 + g * g;
    return (4.0 * g / (pv * pv)) * d_beta;
}

inline fn q2dHeadStep(m_h: usize, d_h: usize, bank_a: []f32, bank_u: []f32, bank_eta: []f32, ap_pool: ?[]const f32, up_pool: ?[]const f32, cs_opt: ?[]i16, pool_idx: usize, a_hat: []const f32, q_hat: []const f32, u_t: []const f32, beta: f32, yh: []f32) i16 {
    var min_m: usize = 0;
    var min_abs: f32 = @abs(bank_eta[0]);
    for (1..m_h) |m| if (@abs(bank_eta[m]) < min_abs) {
        min_abs = @abs(bank_eta[m]);
        min_m = m;
    };
    const admit = (min_abs == 0.0) or (beta >= min_abs);
    if (admit) {
        for (0..m_h) |m| if (m != min_m) {
            const active = if (cs_opt) |cs| (cs[m] >= 0) else (bank_eta[m] != 0.0);
            if (!active) continue;
            const am = if (ap_pool) |ap| ap[@as(usize, @intCast(cs_opt.?[m])) * m_h ..][0..m_h] else bank_a[m * m_h ..][0..m_h];
            const c = quat.dotSimd(a_hat, am);
            const c2 = c * c;
            bank_eta[m] *= 1.0 - beta * (c2 * c2 * c2);
        };
        @memcpy(bank_a[min_m * m_h ..][0..m_h], a_hat);
        @memcpy(bank_u[min_m * d_h ..][0..d_h], u_t);
        bank_eta[min_m] = beta;
        if (cs_opt) |cs| cs[min_m] = @intCast(pool_idx);
    }
    @memset(yh, 0.0);
    for (0..m_h) |m| if (bank_eta[m] != 0.0 and (cs_opt == null or cs_opt.?[m] >= 0)) {
        const src: usize = if (cs_opt) |cs| @intCast(cs[m]) else m;
        const am = if (ap_pool) |ap| ap[src * m_h ..][0..m_h] else bank_a[src * m_h ..][0..m_h];
        const um = if (up_pool) |up| up[src * d_h ..][0..d_h] else bank_u[src * d_h ..][0..d_h];
        const c = quat.dotSimd(q_hat, am);
        const w = (c * c * c) * bank_eta[m];
        for (0..d_h) |k| yh[k] = @mulAdd(f32, w, um[k], yh[k]);
    };
    if (!admit) {
        const c = quat.dotSimd(q_hat, a_hat);
        const w = (c * c * c) * beta;
        for (0..d_h) |k| yh[k] = @mulAdd(f32, w, u_t[k], yh[k]);
    }
    return if (admit) @intCast(min_m) else -1;
}

inline fn q2dReadSlotBwd(q_hat: []const f32, am: []const f32, um: []const f32, dy_h: []const f32, eta: f32, d_q: []f32, dam_opt: ?[]f32, dum_opt: ?[]f32) f32 {
    const c, const dw = .{ quat.dotSimd(q_hat, am), quat.dotSimd(dy_h, um) };
    const c2 = c * c;
    const c3 = c2 * c;
    const w, const dc = .{ c3 * eta, dw * (3.0 * c2 * eta) };
    for (0..q_hat.len) |k| d_q[k] = @mulAdd(f32, dc, am[k], d_q[k]);
    if (dam_opt) |dam| for (0..q_hat.len) |k| {
        dam[k] = @mulAdd(f32, dc, q_hat[k], dam[k]);
    };
    if (dum_opt) |dum| for (0..dy_h.len) |k| {
        dum[k] = @mulAdd(f32, w, dy_h[k], dum[k]);
    };
    return dw * c3;
}

fn stepQ2dRow(lay: ckpt.Layout, W_in: []const f32, bg: []const f32, xn: []const f32, st_l: []f32, ug: []f32, y: []f32) void {
    const D, const H, const d_h, const m_h, const hf = .{ lay.D, lay.nHeads(), lay.dHead(), lay.mHead(), lay.q2dHeadFloats() };
    const hm = H * m_h;
    matVec(W_in, xn, ug, lay.activeWInRows(15), D);
    var a_hat_buf: [512]f32 = undefined;
    var q_hat_buf: [512]f32 = undefined;
    for (0..H) |h| {
        const st_h = st_l[h * hf ..][0..hf];
        _ = quat.l2Normalize(ug[2 * D + h * m_h ..][0..m_h], a_hat_buf[0..m_h]);
        _ = quat.l2Normalize(ug[2 * D + hm + h * m_h ..][0..m_h], q_hat_buf[0..m_h]);
        _ = q2dHeadStep(m_h, d_h, st_h[0 .. m_h * m_h], st_h[m_h * m_h .. m_h * m_h + m_h * d_h], st_h[m_h * m_h + m_h * d_h ..][0..m_h], null, null, null, 0, a_hat_buf[0..m_h], q_hat_buf[0..m_h], ug[h * d_h ..][0..d_h], quat.realBeta(ug[2 * D + 2 * hm + h] + bg[h]), y[h * d_h ..][0..d_h]);
    }
}

inline fn step2dHead(lay: ckpt.Layout, ug: []const f32, bg: []const f32, H_lh: []f32, a: []f32, q: []f32, al: []f32, kv: []f32, dlt: []f32, y_h: []f32, h: usize) struct { a_rs: f32, q_rs: f32 } {
    const D, const H, const m_h, const d_h = .{ lay.D, lay.nHeads(), lay.mHead(), lay.dHead() };
    const hm = H * m_h;
    const a_rs = quat.l2Normalize(ug[2 * D + h * m_h ..][0..m_h], a);
    const q_rs = quat.l2Normalize(ug[2 * D + hm + h * m_h ..][0..m_h], q);
    const beta = quat.realBeta(ug[2 * D + 2 * hm + h] + bg[h]);
    const tau = ug[2 * D + 2 * hm + H + h];
    const d_off = 2 * D + 2 * hm + lay.wgRows() + h * m_h;
    for (0..m_h) |mi| al[mi] = quat.globalDecay(ug[d_off + mi] + bg[H + h * m_h + mi]);
    quat.step2dRot(H_lh, ug[h * d_h ..][0..d_h], a, q, beta, tau, al, kv, dlt, y_h);
    return .{ .a_rs = a_rs, .q_rs = q_rs };
}

inline fn qgluFwdRow(gu: []const f32, out: []f32, D: usize) void {
    for (0..D >> 2) |k| stQ(out, 4 * k, quat.Quat.qgluFwd(ldQ(gu, 4 * k), ldQ(gu, D + 4 * k)));
}

inline fn readoutFwdRow(z: []const f32, y: []const f32, out: []f32, D: usize) void {
    for (0..D >> 2) |k| stQ(out, 4 * k, quat.Quat.readoutGateFwd(ldQ(z, 4 * k), ldQ(y, 4 * k)));
}

inline fn s2dAddFwd(W: []const f32, lay: ckpt.Layout, si: usize, b_win: u64, ep_hits: [quat.EP_BANKS]u16, xn: []const f32, sq: []f32, skv: []f32, sv: []f32, proj: []f32) void {
    const D = lay.D;
    const d_s = lay.d_s;
    matVec(W[lay.offWSq(si)..], xn, sq, d_s, D);
    @memset(skv, 0.0);
    for (s2dRows(b_win, ep_hits, lay.s_rows, @intCast(lay.s_rows - 1))) |mr_opt| if (mr_opt) |r| {
        const mr = W[lay.offMS(si) + r * 2 * d_s ..][0 .. 2 * d_s];
        for (0..2 * d_s) |j| skv[j] += 0.5 * mr[j];
    };
    for (0..d_s >> 2) |k| stQ(sv, 4 * k, quat.sparse2dGateFwd(ldQ(sq, 4 * k), ldQ(skv, 4 * k), ldQ(skv, d_s + 4 * k)));
    const W_so = W[lay.offWSo(si)..];
    for (0..d_s) |r| for (0..D) |c| {
        proj[c] = @mulAdd(f32, sv[r], W_so[r * D + c], proj[c]);
    };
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

inline fn ldS4(buf: []const f32, d: usize, D: usize) quat.Quat {
    return .{ .r = buf[d], .x = buf[D + d], .y = buf[2 * D + d], .z = buf[3 * D + d] };
}
inline fn stS4(buf: []f32, d: usize, D: usize, q: quat.Quat) void {
    buf[d] = q.r;
    buf[D + d] = q.x;
    buf[2 * D + d] = q.y;
    buf[3 * D + d] = q.z;
}

inline fn sigAlgQ(bh: []const f32, sc: f32) quat.Quat {
    return .{ .r = sc * quat.sigAlg(bh[0]), .x = sc * quat.sigAlg(bh[1]), .y = sc * quat.sigAlg(bh[2]), .z = sc * quat.sigAlg(bh[3]) };
}

inline fn hcPreFwd(W: []const f32, lay: ckpt.Layout, k: usize, x4: []const f32, u_out: []f32, xn_out: []f32) f32 {
    const D = lay.D;
    const hp = sigAlgQ(W[lay.offBHc(k)..][0..4], 0.5);
    for (0..D) |d| u_out[d] = quat.Quat.dot(hp, ldS4(x4, d, D));
    return quat.rmsNorm(u_out, xn_out);
}

inline fn hcPostFwd(bh: []const f32, x4: []const f32, proj: []const f32, x_out: []f32, D: usize) void {
    const ho = sigAlgQ(bh[4..8], 2.0);
    const p = quat.unitQuat1(bh[8], bh[9], bh[10]).q;
    const q = quat.unitQuat1(bh[11], bh[12], bh[13]).q;
    for (0..D) |d| stS4(x_out, d, D, quat.Quat.add(quat.so4Fwd(p, q, ldS4(x4, d, D)), quat.Quat.scale(ho, proj[d])));
}

inline fn hcPostBwd(bh: []const f32, gbh: []f32, x_in: []const f32, x_out: []const f32, dx4_out: []const f32, dx4_in: []f32, d_proj: []f32, D: usize) void {
    const ho = sigAlgQ(bh[4..8], 2.0);
    const inv_ho2 = 1.0 / ho.normSq();
    const pu = quat.unitQuat1(bh[8], bh[9], bh[10]);
    const qu = quat.unitQuat1(bh[11], bh[12], bh[13]);
    var dho = quat.Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    var w: [6]f32 = @splat(0.0);
    for (0..D) |d| {
        const dyq = ldS4(dx4_out, d, D);
        const z = quat.so4Fwd(pu.q, qu.q, ldS4(x_in, d, D));
        const pd = quat.Quat.dot(ho, quat.Quat.sub(ldS4(x_out, d, D), z)) * inv_ho2;
        d_proj[d] = quat.Quat.dot(ho, dyq);
        dho = quat.Quat.add(dho, quat.Quat.scale(dyq, pd));
        stS4(dx4_in, d, D, quat.so4Inv(pu.q, qu.q, dyq));
        quat.so4WedgeAcc(&w, z, dyq);
    }
    const dho_a = [4]f32{ dho.r, dho.x, dho.y, dho.z };
    for (0..4) |s| gbh[4 + s] += dho_a[s] * 2.0 * quat.sigAlgDeriv(bh[4 + s]);
    const g6 = quat.so4WedgeGrad(pu.q, pu.r, qu.q, qu.r, w);
    for (0..6) |j| gbh[8 + j] += g6[j];
}

inline fn hcPreBwd(bh: []const f32, gbh: []f32, x_in: []const f32, rstd_u: f32, d_xn: []const f32, dx4_in: []f32, D: usize) void {
    const hp = sigAlgQ(bh[0..4], 0.5);
    var dot: f32 = 0.0;
    for (0..D) |d| dot += d_xn[d] * quat.Quat.dot(hp, ldS4(x_in, d, D));
    const coeff = dot * rstd_u * rstd_u / @as(f32, @floatFromInt(D));
    var dhp = quat.Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    for (0..D) |d| {
        const xq = ldS4(x_in, d, D);
        const du = rstd_u * (d_xn[d] - quat.Quat.dot(hp, xq) * coeff);
        stS4(dx4_in, d, D, quat.Quat.add(ldS4(dx4_in, d, D), quat.Quat.scale(hp, du)));
        dhp = quat.Quat.add(dhp, quat.Quat.scale(xq, du));
    }
    const dhp_a = [4]f32{ dhp.r, dhp.x, dhp.y, dhp.z };
    for (0..4) |s| gbh[s] += dhp_a[s] * 0.5 * quat.sigAlgDeriv(bh[s]);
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
    ep: quat.EpisodicCache,

    pub fn init(gpa: std.mem.Allocator, D: usize, M: usize, P: usize) !Scratch {
        const ug_n = @max(3 * D, P);
        const buf = try gpa.alloc(f32, 10 * D + ug_n + 3 * M);
        errdefer gpa.free(buf);
        const ep = try quat.EpisodicCache.init(gpa);
        var o: usize = 0;
        const tk = struct {
            fn f(b: []f32, off: *usize, n: usize) []f32 {
                const s = b[off.*..][0..n];
                off.* += n;
                return s;
            }
        }.f;
        return .{ .buf = buf, .x = tk(buf, &o, 4 * D), .x_n = tk(buf, &o, D), .u = tk(buf, &o, D), .proj = tk(buf, &o, D), .ug = tk(buf, &o, ug_n), .y = tk(buf, &o, D), .a = tk(buf, &o, M), .q = tk(buf, &o, M), .al = tk(buf, &o, M), .kv = tk(buf, &o, D), .dlt = tk(buf, &o, D), .ep = ep };
    }
    pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        self.ep.deinit(gpa);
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
        const std_u, const std_out = .{ 1.0 / @sqrt(@as(f64, @floatFromInt(D))), 1.0 / @sqrt(4.0 * @as(f64, @floatFromInt(L * D))) };
        const qd_f: f64, const denom_qd: f64 = .{ @floatFromInt(qd), @floatFromInt(@max(@as(usize, 1), qd - 1)) };

        fillNorm(rng, W[lay.offE()..][0 .. 256 * D], std_u);
        @memcpy(W[lay.offWHead()..][0 .. 256 * D], W[lay.offE()..][0 .. 256 * D]);
        for (0..L) |l| {
            const win = W[lay.offWIn(l)..][0 .. lay.activeWInRows(l) * D];
            const bg = W[lay.offBG(l)..][0..D];
            fillNorm(rng, win[0 .. D * D], std_u);
            if (lay.is1d(l)) {
                for (0..qd) |k| {
                    bg[k] = @floatCast(std.math.pow(f64, qd_f, -@as(f64, @floatFromInt(k)) / denom_qd));
                    fillNorm(rng, win[(D + k) * D ..][0..D], @as(f64, bg[k]) * std_u);
                }
            } else {
                const H, const m_h = .{ lay.nHeads(), lay.mHead() };
                const hm = H * m_h;
                fillNorm(rng, win[2 * D * D .. (2 * D + 2 * hm) * D], std_u);
                for (0..H) |h| {
                    fillNorm(rng, win[(2 * D + 2 * hm + h) * D ..][0..D], std_u);
                    bg[h] = if (lay.is2d(l)) 1.0 else 0.75;
                    if (lay.is2d(l)) for (0..m_h) |mi| {
                        bg[H + h * m_h + mi] = @floatCast(std_u);
                        fillNorm(rng, win[(2 * D + 2 * hm + lay.wgRows() + h * m_h + mi) * D ..][0..D], std_u * std_u);
                    };
                }
            }
            fillNorm(rng, W[lay.offWOut(l)..][0 .. D * D], std_out);
            fillNorm(rng, W[lay.offWGu(l)..][0 .. 2 * D * D], std_u);
            fillNorm(rng, W[lay.offWDown(l)..][0 .. D * D], std_out);
            for (0..qd) |k| W[lay.offWFir(l) + 4 * k] = 1.0;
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
            for (0..lay.sTotalRows()) |r| fillNorm(rng, W[lay.offMS(s) + r * 2 * lay.d_s ..][0..lay.d_s], 0.5);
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

        const w_slot = h_state[self.lay.offS2dWin()..][0..9];
        const prev = quat.ldWin8(w_slot);
        const b_win = (prev.win << 8) | @as(u64, byte);
        const cur_len: u8 = @min(prev.len + 1, 8);
        const ep_hits = s.ep.stepWriteRead(prev.win, prev.len, b_win, cur_len, byte);
        quat.stWin8(w_slot, b_win, cur_len);
        for (0..4) |si| @memcpy(s.x[si * D ..][0..D], self.W[@as(usize, byte) * D ..][0..D]);
        for (0..self.lay.L) |l| {
            _ = hcPreFwd(self.W, self.lay, 2 * l, s.x, s.u, s.x_n);
            qfirStepRow(self.W[self.lay.offWFir(l)..], h_state[self.lay.offFirState(l)..][0 .. 3 * D], s.x_n, s.u, D);
            const W_in = self.W[self.lay.offWIn(l)..];
            const W_out = self.W[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
            const bg = self.W[self.lay.offBG(l) .. self.lay.offBG(l) + D];

            if (self.lay.is1d(l)) {
                step1dRow(W_in, bg, s.u, h_state[self.lay.offState(l)..][0..D], s.ug, s.y, D);
            } else if (self.lay.is2d(l)) {
                const base_st = self.lay.offState(l);
                matVec(W_in, s.u, s.ug, self.lay.activeWInRows(l), D);
                for (0..H) |h| {
                    _ = step2dHead(self.lay, s.ug, bg, h_state[base_st + h * m_h * d_h ..][0 .. m_h * d_h], s.a[0..m_h], s.q[0..m_h], s.al[0..m_h], s.kv[0..d_h], s.dlt[0..d_h], s.y[h * d_h ..][0..d_h], h);
                }
            } else {
                stepQ2dRow(self.lay, W_in, bg, s.u, h_state[self.lay.offState(l)..][0..self.lay.q2dStateFloats()], s.ug, s.y);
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
                s2dAddFwd(self.W, self.lay, self.lay.idxSparse2d(l), b_win, ep_hits, s.x_n, s.ug[0..d_s], s.kv[0 .. 2 * d_s], s.dlt[0..d_s], s.proj);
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
            loss_sum += bornCayleyLoss(logits_buf, data[t + 1]) / @log(2.0);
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
        for (if (prompt.len == 0) "\n" else prompt) |b| self.stepByte(&s, st, b, &logits);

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
    pub fn backwardBatch(self: *const CpuModel, gpa: std.mem.Allocator, seq: []const i16, tgt: []const i32, h_batch: []f32, B: usize, C: usize, loss_nats_out: []f32, grad_accum: []f32) !f64 {
        return self.backwardBatchWithEp(gpa, seq, tgt, h_batch, B, C, loss_nats_out, grad_accum, null);
    }

    pub fn backwardBatchWithEp(self: *const CpuModel, gpa: std.mem.Allocator, seq: []const i16, tgt: []const i32, h_batch: []f32, B: usize, C: usize, loss_nats_out: []f32, grad_accum: []f32, ep_lanes: ?[]quat.EpisodicCache) !f64 {
        const D, const L, const H, const wg_r = .{ self.lay.D, self.lay.L, self.lay.nHeads(), self.lay.wgRows() };
        const m_h, const d_h = .{ self.lay.mHead(), self.lay.dHead() };
        const hm, const mhdh, const qd = .{ H * m_h, m_h * d_h, D >> 2 };
        const st2d = H * mhdh;
        const P_max = @max(3 * D, @max(self.lay.P, self.lay.P_q2d));
        const n1d, const n2d, const n_q2d, const n_s2d = .{ self.lay.n1d(), self.lay.n2d(), self.lay.nQ2d(), self.lay.nSparse2d() };
        const n_q2d_a, const n2d_a = .{ @max(@as(usize, 1), n_q2d), @max(@as(usize, 1), n2d) };
        const q2d_hf, const q2d_sf, const pool_cap = .{ self.lay.q2dHeadFloats(), self.lay.q2dStateFloats(), m_h + C };
        const d_s, const qds, const s_mask: u32 = .{ self.lay.d_s, self.lay.d_s >> 2, @intCast(self.lay.s_rows - 1) };
        std.debug.assert(seq.len == B * C and tgt.len == B * C and loss_nats_out.len == B * C and h_batch.len == self.lay.stateFloats() * B and grad_accum.len == self.lay.n_total);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const aa = arena.allocator();
        const xs4, const xns, const rstds, const xL_avg = .{ try aa.alloc(f32, C * (2 * L + 1) * 4 * D), try aa.alloc(f32, C * (2 * L + 1) * D), try aa.alloc(f32, C * (2 * L + 1)), try aa.alloc(f32, C * D) };
        const ff_gu, const ugs = .{ try aa.alloc(f32, C * L * 2 * D), try aa.alloc(f32, C * L * P_max) };
        const ys, const x_fir_all = try allocN(aa, f32, 2, C * L * D);
        const h1d_prev = try aa.alloc(f32, C * n1d * D);
        const a_all, const q_all = try allocN(aa, f32, 2, C * n2d_a * hm);
        const a_rs_all, const q_rs_all = try allocN(aa, f32, 2, C * n2d_a * H);
        const kv_all, const rq_all = try allocN(aa, f32, 2, C * n2d_a * D);
        const H2d_prev, const H2d_post = try allocN(aa, f32, 2, C * n2d_a * st2d);
        const q2_apool, const q2_dapool = try allocN(aa, f32, 2, n_q2d_a * H * pool_cap * m_h);
        const q2_upool, const q2_dupool = try allocN(aa, f32, 2, n_q2d_a * H * pool_cap * d_h);
        const q2_qhat, const q2_eta_pre, const q2_eta_post = try allocN(aa, f32, 3, C * n_q2d_a * hm);
        const q2_qrs, const q2_ars, const q2_beta = try allocN(aa, f32, 3, C * n_q2d_a * H);
        const q2_wrote, const q2_cur_src, const q2_deta = .{ try aa.alloc(i16, C * n_q2d_a * H), try aa.alloc(i16, n_q2d_a * hm), try aa.alloc(f32, n_q2d_a * hm) };
        const q2_src_pre, const q2_src_post = try allocN(aa, i16, 2, C * n_q2d_a * hm);
        const d_logits, const dh_1d, const dH_2d = .{ try aa.alloc(f32, C * 4 * 256), try aa.alloc(f32, n1d * D), try aa.alloc(f32, n2d_a * st2d) };
        var total_loss: f64 = 0.0;
        const d_x4, const d_x4_nxt = try allocN(aa, f32, 2, 4 * D);
        const proj_tmp, const d_proj, const d_xn, const d_y, const y_g = try allocN(aa, f32, 5, D);
        const d_ug, const d_dlt, const d_kv = .{ try aa.alloc(f32, P_max), try aa.alloc(f32, d_h), try aa.alloc(f32, d_h) };
        const d_a, const d_q, const al_buf = try allocN(aa, f32, 3, m_h);
        const s_wins, const s_ep_hits = .{ try aa.alloc(u64, C), try aa.alloc([quat.EP_BANKS]u16, C) };
        var local_ep: quat.EpisodicCache = if (ep_lanes == null) try quat.EpisodicCache.init(gpa) else .{};
        defer local_ep.deinit(gpa);
        const s_q_all, const s_vout_all = try allocN(aa, f32, 2, C * @max(@as(usize, 1), n_s2d) * d_s);
        const s_kv_all, const s_tmp = .{ try aa.alloc(f32, C * @max(@as(usize, 1), n_s2d) * 2 * d_s), try aa.alloc(f32, 4 * d_s) };
        const d_sv, const d_sq, const d_skv = .{ s_tmp[0..d_s], s_tmp[d_s .. 2 * d_s], s_tmp[2 * d_s .. 4 * d_s] };
        const fir_prev, const d_fir_carry = try allocN(aa, f32, 2, L * 3 * D);

        for (0..B) |b| {
            @memset(d_logits, 0.0);
            for (0..L) |l| @memcpy(fir_prev[l * 3 * D ..][0 .. 3 * D], h_batch[self.lay.offFirState(l) * B + b * 3 * D ..][0 .. 3 * D]);
            for (0..n_q2d) |iq| {
                const l_q = iq * 16 + 15;
                const st_q = h_batch[self.lay.offState(l_q) * B + b * q2d_sf ..][0..q2d_sf];
                for (0..H) |h| {
                    const st_h = st_q[h * q2d_hf ..][0..q2d_hf];
                    const ih = iq * H + h;
                    @memcpy(q2_apool[ih * pool_cap * m_h ..][0 .. m_h * m_h], st_h[0 .. m_h * m_h]);
                    @memcpy(q2_upool[ih * pool_cap * d_h ..][0 .. m_h * d_h], st_h[m_h * m_h .. m_h * m_h + m_h * d_h]);
                    const be = st_h[m_h * m_h + m_h * d_h ..][0..m_h];
                    for (0..m_h) |m| q2_cur_src[ih * m_h + m] = if (be[m] != 0.0) @intCast(m) else -1;
                }
            }
            const w_slot = h_batch[self.lay.offS2dWin() * B + b * 9 ..][0..9];
            const prev_w = quat.ldWin8(w_slot);
            var b_win: u64 = prev_w.win;
            var b_wlen: u8 = prev_w.len;
            const ep_ptr: *quat.EpisodicCache = if (ep_lanes) |els| &els[b] else blk: {
                local_ep.reset();
                break :blk &local_ep;
            };
            for (0..C) |t| {
                const bt = b * C + t;
                const x0 = xs4[(t * (2 * L + 1)) * 4 * D ..][0 .. 4 * D];
                const s_tok = seq[bt];
                const b_val: u8 = if (s_tok >= 0 and s_tok < 256) @intCast(s_tok) else 0;
                const prev_win_t = b_win;
                const prev_len_t = b_wlen;
                b_win = (b_win << 8) | @as(u64, b_val);
                b_wlen = @min(b_wlen + 1, 8);
                s_wins[t] = b_win;
                s_ep_hits[t] = ep_ptr.stepWriteRead(prev_win_t, prev_len_t, b_win, b_wlen, b_val);
                if (s_tok >= 0 and s_tok < 256) {
                    const e_row = self.W[@as(usize, @intCast(s_tok)) * D ..][0..D];
                    for (0..4) |si| @memcpy(x0[si * D ..][0..D], e_row);
                } else {
                    @memset(x0, 0.0);
                }

                for (0..L) |l| {
                    const k0, const k1 = .{ 2 * l, 2 * l + 1 };
                    const x_in = xs4[(t * (2 * L + 1) + k0) * 4 * D ..][0 .. 4 * D];
                    const xn = xns[(t * (2 * L + 1) + k0) * D ..][0..D];
                    rstds[t * (2 * L + 1) + k0] = hcPreFwd(self.W, self.lay, k0, x_in, proj_tmp, xn);
                    const xf = x_fir_all[(t * L + l) * D ..][0..D];
                    qfirStepRow(self.W[self.lay.offWFir(l)..], h_batch[self.lay.offFirState(l) * B + b * 3 * D ..][0 .. 3 * D], xn, xf, D);

                    const W_in, const W_out, const bg = .{ self.W[self.lay.offWIn(l)..], self.W[self.lay.offWOut(l)..][0 .. D * D], self.W[self.lay.offBG(l)..][0..D] };
                    const ug, const y, const base_st = .{ ugs[(t * L + l) * P_max ..][0..P_max], ys[(t * L + l) * D ..][0..D], self.lay.offState(l) * B };

                    if (self.lay.is1d(l)) {
                        const idx1, const h_l = .{ self.lay.idx1d(l), h_batch[base_st + b * D ..][0..D] };
                        @memcpy(h1d_prev[(t * n1d + idx1) * D ..][0..D], h_l);
                        step1dRow(W_in, bg, xf, h_l, ug, y, D);
                    } else if (self.lay.is2d(l)) {
                        const slot2 = t * n2d + self.lay.idx2d(l);
                        matVec(W_in, xf, ug, self.lay.activeWInRows(l), D);
                        for (0..H) |h| {
                            const H_lh = h_batch[base_st + (h * B + b) * mhdh ..][0..mhdh];
                            @memcpy(H2d_prev[slot2 * st2d + h * mhdh ..][0..mhdh], H_lh);
                            const rs = step2dHead(self.lay, ug, bg, H_lh, a_all[slot2 * hm + h * m_h ..][0..m_h], q_all[slot2 * hm + h * m_h ..][0..m_h], al_buf, kv_all[slot2 * D + h * d_h ..][0..d_h], rq_all[slot2 * D + h * d_h ..][0..d_h], y[h * d_h ..][0..d_h], h);
                            a_rs_all[slot2 * H + h] = rs.a_rs;
                            q_rs_all[slot2 * H + h] = rs.q_rs;
                            @memcpy(H2d_post[slot2 * st2d + h * mhdh ..][0..mhdh], H_lh);
                        }
                    } else {
                        const iq = self.lay.idxQ2d(l);
                        const st_q = h_batch[base_st + b * q2d_sf ..][0..q2d_sf];
                        matVec(W_in, xf, ug, self.lay.activeWInRows(l), D);
                        for (0..H) |h| {
                            const ih, const sh = .{ iq * H + h, (t * n_q2d_a + iq) * H + h };
                            const st_h = st_q[h * q2d_hf ..][0..q2d_hf];
                            const bank_eta, const cs_h = .{ st_h[m_h * m_h + m_h * d_h ..][0..m_h], q2_cur_src[ih * m_h ..][0..m_h] };
                            const ap_h, const up_h = .{ q2_apool[ih * pool_cap * m_h ..], q2_upool[ih * pool_cap * d_h ..] };
                            const u_t, const a_hat_t, const q_hat = .{ up_h[(m_h + t) * d_h ..][0..d_h], ap_h[(m_h + t) * m_h ..][0..m_h], q2_qhat[sh * m_h ..][0..m_h] };
                            @memcpy(u_t, ug[h * d_h ..][0..d_h]);
                            q2_ars[sh] = quat.l2Normalize(ug[2 * D + h * m_h ..][0..m_h], a_hat_t);
                            q2_qrs[sh] = quat.l2Normalize(ug[2 * D + hm + h * m_h ..][0..m_h], q_hat);
                            q2_beta[sh] = quat.realBeta(ug[2 * D + 2 * hm + h] + bg[h]);
                            @memcpy(q2_eta_pre[sh * m_h ..][0..m_h], bank_eta);
                            @memcpy(q2_src_pre[sh * m_h ..][0..m_h], cs_h);
                            q2_wrote[sh] = q2dHeadStep(m_h, d_h, st_h[0 .. m_h * m_h], st_h[m_h * m_h .. m_h * m_h + m_h * d_h], bank_eta, ap_h, up_h, cs_h, m_h + t, a_hat_t, q_hat, u_t, q2_beta[sh], y[h * d_h ..][0..d_h]);
                            @memcpy(q2_eta_post[sh * m_h ..][0..m_h], bank_eta);
                            @memcpy(q2_src_post[sh * m_h ..][0..m_h], cs_h);
                        }
                    }
                    readoutFwdRow(ug[if (self.lay.is1d(l)) 2 * D else D..], y, y_g, D);
                    matVec(W_out, y_g, proj_tmp, D, D);
                    const x_mid = xs4[(t * (2 * L + 1) + k1) * 4 * D ..][0 .. 4 * D];
                    hcPostFwd(self.W[self.lay.offBHc(k0)..][0..14], x_in, proj_tmp, x_mid, D);
                    const xn_mid = xns[(t * (2 * L + 1) + k1) * D ..][0..D];
                    rstds[t * (2 * L + 1) + k1] = hcPreFwd(self.W, self.lay, k1, x_mid, proj_tmp, xn_mid);
                    const gu = ff_gu[(t * L + l) * 2 * D ..][0 .. 2 * D];
                    matVec(self.W[self.lay.offWGu(l)..], xn_mid, gu, 2 * D, D);
                    qgluFwdRow(gu, y_g, D);
                    matVec(self.W[self.lay.offWDown(l)..], y_g, proj_tmp, D, D);
                    if (self.lay.isSparse2d(l)) {
                        const si = self.lay.idxSparse2d(l);
                        s2dAddFwd(self.W, self.lay, si, b_win, s_ep_hits[t], xn_mid, s_q_all[(t * n_s2d + si) * d_s ..][0..d_s], s_kv_all[(t * n_s2d + si) * 2 * d_s ..][0 .. 2 * d_s], s_vout_all[(t * n_s2d + si) * d_s ..][0..d_s], proj_tmp);
                    }
                    hcPostFwd(self.W[self.lay.offBHc(k1)..][0..14], x_mid, proj_tmp, xs4[(t * (2 * L + 1) + k1 + 1) * 4 * D ..][0 .. 4 * D], D);
                }

                const xL4 = xs4[(t * (2 * L + 1) + 2 * L) * 4 * D ..][0 .. 4 * D];
                const xLa = xL_avg[t * D ..][0..D];
                for (0..D) |d| xLa[d] = 0.25 * (xL4[d] + xL4[D + d] + xL4[2 * D + d] + xL4[3 * D + d]);
                const xnL = xns[(t * (2 * L + 1) + 2 * L) * D ..][0..D];
                rstds[t * (2 * L + 1) + 2 * L] = quat.rmsNorm(xLa, xnL);

                loss_nats_out[bt] = 0.0;
                mh_loop: for (0..4) |mh| {
                    const w_h = quat.MTP_WEIGHTS[mh];
                    if (w_h == 0.0 or t + mh >= C) continue;
                    for (0..mh + 1) |si| if (tgt[bt + si] < 0 or tgt[bt + si] >= 256) continue :mh_loop;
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
            quat.stWin8(w_slot, b_win, b_wlen);

            inline for (.{ dh_1d, dH_2d, d_fir_carry, q2_dapool, q2_dupool, q2_deta }) |buf| @memset(buf, 0.0);
            var t_idx: usize = C;
            while (t_idx > 0) {
                t_idx -= 1;
                const t, const bt = .{ t_idx, b * C + t_idx };

                @memset(d_xn, 0.0);
                const xnL, const wh, const gwh, const gbo = .{ xns[(t * (2 * L + 1) + 2 * L) * D ..][0..D], self.W[self.lay.offWHead()..], grad_accum[self.lay.offWHead()..], grad_accum[self.lay.offBOut()..][0..256] };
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
                    const l, const k0, const k1 = .{ l_idx, 2 * l_idx, 2 * l_idx + 1 };
                    const bg, const gbg = .{ self.W[self.lay.offBG(l)..][0..D], grad_accum[self.lay.offBG(l)..][0..D] };
                    const ug, const y = .{ ugs[(t * L + l) * P_max ..][0..P_max], ys[(t * L + l) * D ..][0..D] };

                    // 0D Q-GLU backward
                    const x_mid, const x_nxt = .{ xs4[(t * (2 * L + 1) + k1) * 4 * D ..][0 .. 4 * D], xs4[(t * (2 * L + 1) + k1 + 1) * 4 * D ..][0 .. 4 * D] };
                    const xn_mid, const gu = .{ xns[(t * (2 * L + 1) + k1) * D ..][0..D], ff_gu[(t * L + l) * 2 * D ..][0 .. 2 * D] };
                    hcPostBwd(self.W[self.lay.offBHc(k1)..][0..14], grad_accum[self.lay.offBHc(k1)..][0..14], x_mid, x_nxt, d_x4, d_x4_nxt, d_proj, D);
                    qgluFwdRow(gu, y_g, D);
                    linearBwd(self.W[self.lay.offWDown(l)..], grad_accum[self.lay.offWDown(l)..], d_proj, y_g, d_y, D, D);
                    for (0..qd) |k| {
                        const bw = quat.Quat.qgluBwd(ldQ(gu, 4 * k), ldQ(gu, D + 4 * k), ldQ(d_y, 4 * k));
                        stQ(d_ug, 4 * k, bw.dz);
                        stQ(d_ug, D + 4 * k, bw.du);
                    }
                    linearBwd(self.W[self.lay.offWGu(l)..], grad_accum[self.lay.offWGu(l)..], d_ug, xn_mid, d_xn, 2 * D, D);
                    if (self.lay.isSparse2d(l)) {
                        const si = self.lay.idxSparse2d(l);
                        const W_so, const gW_so = .{ self.W[self.lay.offWSo(si)..], grad_accum[self.lay.offWSo(si)..] };
                        const sq, const skv, const sv = .{ s_q_all[(t * n_s2d + si) * d_s ..][0..d_s], s_kv_all[(t * n_s2d + si) * 2 * d_s ..][0 .. 2 * d_s], s_vout_all[(t * n_s2d + si) * d_s ..][0..d_s] };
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
                        for (s2dRows(s_wins[t], s_ep_hits[t], self.lay.s_rows, s_mask)) |mr_opt| if (mr_opt) |r| {
                            const gmr = grad_accum[self.lay.offMS(si) + r * 2 * d_s ..][0 .. 2 * d_s];
                            for (0..2 * d_s) |j| gmr[j] += 0.5 * d_skv[j];
                        };
                        for (0..d_s) |r| for (0..D) |c| {
                            grad_accum[self.lay.offWSq(si) + r * D + c] = @mulAdd(f32, d_sq[r], xn_mid[c], grad_accum[self.lay.offWSq(si) + r * D + c]);
                            d_xn[c] = @mulAdd(f32, d_sq[r], self.W[self.lay.offWSq(si) + r * D + c], d_xn[c]);
                        };
                    }
                    hcPreBwd(self.W[self.lay.offBHc(k1)..][0..14], grad_accum[self.lay.offBHc(k1)..][0..14], x_mid, rstds[t * (2 * L + 1) + k1], d_xn, d_x4_nxt, D);
                    @memcpy(d_x4, d_x4_nxt);

                    const x_in = xs4[(t * (2 * L + 1) + k0) * 4 * D ..][0 .. 4 * D];
                    hcPostBwd(self.W[self.lay.offBHc(k0)..][0..14], grad_accum[self.lay.offBHc(k0)..][0..14], x_in, x_mid, d_x4, d_x4_nxt, d_proj, D);
                    const z_off: usize = if (self.lay.is1d(l)) 2 * D else D;
                    readoutFwdRow(ug[z_off..], y, y_g, D);
                    linearBwd(self.W[self.lay.offWOut(l)..], grad_accum[self.lay.offWOut(l)..], d_proj, y_g, d_y, D, D);
                    const rows_act_l = self.lay.activeWInRows(l);
                    @memset(d_ug[0..rows_act_l], 0.0);
                    for (0..qd) |k| {
                        const bw = quat.Quat.readoutGateBwd(ldQ(ug, z_off + 4 * k), ldQ(y, 4 * k), ldQ(d_y, 4 * k));
                        stQ(d_ug, z_off + 4 * k, bw.dz);
                        stQ(d_y, 4 * k, bw.dy);
                    }

                    if (self.lay.is1d(l)) {
                        const idx1 = self.lay.idx1d(l);
                        const dh, const hp = .{ dh_1d[idx1 * D ..][0..D], h1d_prev[(t * n1d + idx1) * D ..][0..D] };
                        for (0..qd) |k| {
                            const g, const wx, const wy, const wz = .{ ug[D + k] + bg[k], ug[D + qd + k] + bg[qd + k], ug[D + 2 * qd + k] + bg[2 * qd + k], ug[D + 3 * qd + k] + bg[3 * qd + k] };
                            const r_v, const p_v = .{ g * g, 1.0 + g * g };
                            const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                            const gate = quat.cayley(g, wx, wy, wz);
                            const d_tot = quat.Quat.add(ldQ(d_y, 4 * k), ldQ(dh, 4 * k));
                            const bm, const bgm = .{ quat.Quat.mulBwd(gate.mu, ldQ(hp, 4 * k), d_tot), quat.Quat.mulBwd(gate.gamma, ldQ(ug, 4 * k), d_tot) };
                            stQ(dh, 4 * k, bm.db);
                            stQ(d_ug, 4 * k, bgm.db);
                            const dmu = quat.Quat.add(bm.da, quat.Quat.scale(bgm.da, r_v));
                            const dp_ex = bgm.da.r * (2.0 * p_v * inv) + bgm.da.x * gate.mu.x + bgm.da.y * gate.mu.y + bgm.da.z * gate.mu.z;
                            const d_den = -(2.0 * (p_v * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z)) * inv * inv;
                            const dg4 = [4]f32{ 2.0 * g * (2.0 * inv * dmu.r + 2.0 * p_v * d_den + dp_ex), -2.0 * inv * dmu.x + 2.0 * wx * d_den, -2.0 * inv * dmu.y + 2.0 * wy * d_den, -2.0 * inv * dmu.z + 2.0 * wz * d_den };
                            for (0..4) |p| {
                                d_ug[D + p * qd + k] = dg4[p];
                                gbg[p * qd + k] += dg4[p];
                            }
                        }
                        linearBwd(self.W[self.lay.offWIn(l)..], grad_accum[self.lay.offWIn(l)..], d_ug, x_fir_all[(t * L + l) * D ..][0..D], proj_tmp, 3 * D, D);
                    } else if (self.lay.is2d(l)) {
                        const idx2, const slot2 = .{ self.lay.idx2d(l), t * n2d + self.lay.idx2d(l) };
                        for (0..H) |h| {
                            const dH, const Hp, const Hpost = .{ dH_2d[idx2 * st2d + h * mhdh ..][0..mhdh], H2d_prev[slot2 * st2d + h * mhdh ..][0..mhdh], H2d_post[slot2 * st2d + h * mhdh ..][0..mhdh] };
                            const a_buf, const q_buf = .{ a_all[slot2 * hm + h * m_h ..][0..m_h], q_all[slot2 * hm + h * m_h ..][0..m_h] };
                            const ra, const rq = .{ kv_all[slot2 * D + h * d_h ..][0..d_h], rq_all[slot2 * D + h * d_h ..][0..d_h] };
                            const u_h, const du_h, const dy_h = .{ ug[h * d_h ..][0..d_h], d_ug[h * d_h ..][0..d_h], d_y[h * d_h ..][0..d_h] };
                            for (0..m_h) |mi| {
                                d_q[mi] = quat.dotSimd(Hpost[mi * d_h ..][0..d_h], dy_h);
                                for (0..d_h) |j| dH[mi * d_h + j] = @mulAdd(f32, q_buf[mi], dy_h[j], dH[mi * d_h + j]);
                            }
                            const g_off, const tau_off, const d_off = .{ 2 * D + 2 * hm + h, 2 * D + 2 * hm + H + h, 2 * D + 2 * hm + wg_r + h * m_h };
                            const g, const tau = .{ ug[g_off] + bg[h], ug[tau_off] };
                            const beta, const c_aq = .{ quat.realBeta(g), quat.dotSimd(a_buf, q_buf) };
                            const mp = quat.skr2kMp(beta, tau, c_aq);
                            for (0..m_h) |mi| al_buf[mi] = quat.globalDecay(ug[d_off + mi] + bg[H + h * m_h + mi]);
                            @memset(d_dlt, 0.0);
                            @memset(d_kv, 0.0);
                            for (0..m_h) |mi| {
                                const dhrow = dH[mi * d_h ..][0..d_h];
                                for (0..d_h) |j| {
                                    d_dlt[j] = @mulAdd(f32, a_buf[mi], dhrow[j], d_dlt[j]);
                                    d_kv[j] = @mulAdd(f32, q_buf[mi], dhrow[j], d_kv[j]);
                                }
                            }
                            var dp0: f32, var dp1: f32, var dm: [4]f32 = .{ 0, 0, .{ 0, 0, 0, 0 } };
                            for (0..d_h) |j| {
                                const dwa, const dwq = .{ d_dlt[j], d_kv[j] };
                                du_h[j] = mp[0] * dwa + mp[1] * dwq;
                                dp0 += dwa * u_h[j];
                                dp1 += dwq * u_h[j];
                                dm = .{ dm[0] - dwa * ra[j], dm[1] - dwa * rq[j], dm[2] - dwq * ra[j], dm[3] - dwq * rq[j] };
                                d_dlt[j] = -(mp[2] * dwa + mp[4] * dwq);
                                d_kv[j] = -(mp[3] * dwa + mp[5] * dwq);
                            }
                            const sg = quat.skr2kGrad(dp0, dp1, dm, beta, tau, c_aq);
                            const dg = realBetaGrad(g, sg.d_beta);
                            d_ug[g_off], d_ug[tau_off], gbg[h] = .{ dg, sg.d_tau, gbg[h] + dg };
                            for (0..m_h) |mi| {
                                const dhrow, const hprow, const alm = .{ dH[mi * d_h ..][0..d_h], Hp[mi * d_h ..][0..d_h], al_buf[mi] };
                                var da_m: f32, var dq_m: f32, var dal_m: f32 = .{ sg.d_c * q_buf[mi], sg.d_c * a_buf[mi], 0 };
                                for (0..d_h) |j| {
                                    const wa = mp[0] * u_h[j] - mp[2] * ra[j] - mp[3] * rq[j];
                                    const wq = mp[1] * u_h[j] - mp[4] * ra[j] - mp[5] * rq[j];
                                    da_m = @mulAdd(f32, dhrow[j], wa, @mulAdd(f32, alm * hprow[j], d_dlt[j], da_m));
                                    dq_m = @mulAdd(f32, dhrow[j], wq, @mulAdd(f32, alm * hprow[j], d_kv[j], dq_m));
                                    const dh_tot = dhrow[j] + a_buf[mi] * d_dlt[j] + q_buf[mi] * d_kv[j];
                                    dal_m = @mulAdd(f32, dh_tot, hprow[j], dal_m);
                                    dhrow[j] = alm * dh_tot;
                                }
                                d_a[mi] = da_m;
                                d_q[mi] += dq_m;
                                const dd_val = (-2.0 * (ug[d_off + mi] + bg[H + h * m_h + mi]) * alm * alm) * dal_m;
                                d_ug[d_off + mi] = dd_val;
                                gbg[H + h * m_h + mi] += dd_val;
                            }
                            l2BwdWrite(d_ug[2 * D + h * m_h ..][0..m_h], a_buf, d_a, a_rs_all[slot2 * H + h]);
                            l2BwdWrite(d_ug[2 * D + hm + h * m_h ..][0..m_h], q_buf, d_q, q_rs_all[slot2 * H + h]);
                        }

                        linearBwd(self.W[self.lay.offWIn(l)..], grad_accum[self.lay.offWIn(l)..], d_ug, x_fir_all[(t * L + l) * D ..][0..D], proj_tmp, rows_act_l, D);
                    } else {
                        const iq = self.lay.idxQ2d(l);
                        for (0..H) |h| {
                            const ih, const sh = .{ iq * H + h, (t * n_q2d_a + iq) * H + h };
                            const ap_h, const dap_h = .{ q2_apool[ih * pool_cap * m_h ..], q2_dapool[ih * pool_cap * m_h ..] };
                            const up_h, const dup_h = .{ q2_upool[ih * pool_cap * d_h ..], q2_dupool[ih * pool_cap * d_h ..] };
                            const deta = q2_deta[ih * m_h ..][0..m_h];
                            const eta_pre, const eta_post = .{ q2_eta_pre[sh * m_h ..][0..m_h], q2_eta_post[sh * m_h ..][0..m_h] };
                            const src_pre, const src_post = .{ q2_src_pre[sh * m_h ..][0..m_h], q2_src_post[sh * m_h ..][0..m_h] };
                            const wrote, const beta = .{ q2_wrote[sh], q2_beta[sh] };
                            const a_hat_t, const dat = .{ ap_h[(m_h + t) * m_h ..][0..m_h], dap_h[(m_h + t) * m_h ..][0..m_h] };
                            const dy_h, const q_hat = .{ d_y[h * d_h ..][0..d_h], q2_qhat[sh * m_h ..][0..m_h] };
                            var d_beta: f32 = 0.0;

                            @memset(d_q, 0.0);
                            for (0..m_h) |m| if (src_post[m] >= 0 and eta_post[m] != 0.0) {
                                const src: usize = @intCast(src_post[m]);
                                deta[m] += q2dReadSlotBwd(q_hat, ap_h[src * m_h ..][0..m_h], up_h[src * d_h ..][0..d_h], dy_h, eta_post[m], d_q, if (src >= m_h) dap_h[src * m_h ..][0..m_h] else null, if (src >= m_h) dup_h[src * d_h ..][0..d_h] else null);
                            };
                            if (wrote < 0) d_beta += q2dReadSlotBwd(q_hat, a_hat_t, up_h[(m_h + t) * d_h ..][0..d_h], dy_h, beta, d_q, dat, dup_h[(m_h + t) * d_h ..][0..d_h]);
                            l2BwdWrite(d_ug[2 * D + hm + h * m_h ..][0..m_h], q_hat, d_q, q2_qrs[sh]);

                            if (wrote >= 0) {
                                const wm: usize = @intCast(wrote);
                                d_beta += deta[wm];
                                deta[wm] = 0.0;
                                for (0..m_h) |m| if (m != wm and src_pre[m] >= 0) {
                                    const src: usize = @intCast(src_pre[m]);
                                    const am = ap_h[src * m_h ..][0..m_h];
                                    const c = quat.dotSimd(a_hat_t, am);
                                    const c2 = c * c;
                                    const c4 = c2 * c2;
                                    const k6 = c4 * c2;
                                    const dc = deta[m] * (-beta * 6.0 * c4 * c * eta_pre[m]);
                                    d_beta += deta[m] * (-k6 * eta_pre[m]);
                                    for (0..m_h) |k| dat[k] = @mulAdd(f32, dc, am[k], dat[k]);
                                    if (src >= m_h) for (0..m_h) |k| {
                                        dap_h[src * m_h + k] = @mulAdd(f32, dc, a_hat_t[k], dap_h[src * m_h + k]);
                                    };
                                    deta[m] *= 1.0 - beta * k6;
                                };
                            }
                            @memcpy(d_ug[h * d_h ..][0..d_h], dup_h[(m_h + t) * d_h ..][0..d_h]);
                            l2BwdWrite(d_ug[2 * D + h * m_h ..][0..m_h], a_hat_t, dat, q2_ars[sh]);
                            const dg = realBetaGrad(ug[2 * D + 2 * hm + h] + bg[h], d_beta);
                            d_ug[2 * D + 2 * hm + h] = dg;
                            gbg[h] += dg;
                        }
                        linearBwd(self.W[self.lay.offWIn(l)..], grad_accum[self.lay.offWIn(l)..], d_ug, x_fir_all[(t * L + l) * D ..][0..D], proj_tmp, rows_act_l, D);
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
