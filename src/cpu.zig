//! Pure-Zig CPU reference model & zero-allocation single-byte forward engine.

const std = @import("std");
const quat = @import("quat.zig");
const ckpt = @import("ckpt.zig");

pub const Scratch = struct {
    x: []f32,
    x_n: []f32,
    ug: []f32,
    y: []f32,
    a: []f32,
    q: []f32,
    al: []f32,
    kv: []f32,
    dlt: []f32,

    pub fn init(gpa: std.mem.Allocator, D: usize, M: usize, P: usize) !Scratch {
        const x = try gpa.alloc(f32, D);
        errdefer gpa.free(x);
        const x_n = try gpa.alloc(f32, D);
        errdefer gpa.free(x_n);
        const ug = try gpa.alloc(f32, @max(3 * D, P));
        errdefer gpa.free(ug);
        const y = try gpa.alloc(f32, D);
        errdefer gpa.free(y);
        const a = try gpa.alloc(f32, M);
        errdefer gpa.free(a);
        const q = try gpa.alloc(f32, M);
        errdefer gpa.free(q);
        const al = try gpa.alloc(f32, M);
        errdefer gpa.free(al);
        const kv = try gpa.alloc(f32, D);
        errdefer gpa.free(kv);
        const dlt = try gpa.alloc(f32, D);
        return .{ .x = x, .x_n = x_n, .ug = ug, .y = y, .a = a, .q = q, .al = al, .kv = kv, .dlt = dlt };
    }

    pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        gpa.free(self.x);
        gpa.free(self.x_n);
        gpa.free(self.ug);
        gpa.free(self.y);
        gpa.free(self.a);
        gpa.free(self.q);
        gpa.free(self.al);
        gpa.free(self.kv);
        gpa.free(self.dlt);
    }
};

pub const CpuModel = struct {
    lay: ckpt.Layout,
    opt_step: u64 = 0,
    W: []f32,
    h_init: []f32,

    /// Spectral-uP random initialization (`std_u = 1/sqrt(D)`, `std_out = 1/sqrt(2*L*D)`), zero clamps.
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

        for (W[lay.offE() .. lay.offE() + 256 * D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
        for (0..L) |l| {
            const win = W[lay.offWIn(l) .. lay.offWIn(l) + lay.activeWInRows(l) * D];
            const wout = W[lay.offWOut(l) .. lay.offWOut(l) + D * D];
            const wgu = W[lay.offWGu(l) .. lay.offWGu(l) + 2 * D * D];
            const wdown = W[lay.offWDown(l) .. lay.offWDown(l) + D * D];
            const bg = W[lay.offBG(l) .. lay.offBG(l) + D];
            if (lay.is1d(l)) {
                for (0..qd) |k| {
                    const frac = @as(f64, @floatFromInt(k)) / denom_qd;
                    bg[k] = @floatCast(std.math.pow(f64, qd_f, -frac));
                }
                for (win[0 .. D * D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
                for (0..qd) |k| {
                    const std_g = @as(f64, bg[k]) * std_u;
                    for (win[(D + k) * D ..][0..D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_g);
                }
            } else {
                const H = lay.nHeads();
                const wg_r = lay.wgRows();
                const m_h = lay.mHead();
                const hm = H * m_h;
                for (win[0 .. D * D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
                for (win[2 * D * D .. (2 * D + 2 * hm) * D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
                const d_init: f64 = std_u;
                for (0..H) |h| {
                    const g_row = 2 * D + 2 * hm + h;
                    for (win[g_row * D ..][0..D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
                    bg[h] = 1.0;
                    for (0..m_h) |mi| {
                        bg[H + h * m_h + mi] = @floatCast(d_init);
                        const d_row = 2 * D + 2 * hm + wg_r + h * m_h + mi;
                        for (win[d_row * D ..][0..D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * (d_init * std_u));
                    }
                }
            }
            for (wout) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_out);
            for (wgu) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
            for (wdown) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_out);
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
        const qd = D >> 2;
        const H = self.lay.nHeads();
        const wg_r = self.lay.wgRows();
        const m_h = self.lay.mHead();
        const d_h = self.lay.dHead();
        const hm = H * m_h;

        @memcpy(s.x, self.W[@as(usize, byte) * D ..][0..D]);
        for (0..self.lay.L) |l| {
            _ = quat.rmsNorm(s.x, s.x_n);
            const W_in = self.W[self.lay.offWIn(l)..];
            const W_out = self.W[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
            const bg = self.W[self.lay.offBG(l) .. self.lay.offBG(l) + D];

            if (self.lay.is1d(l)) {
                const h_l = h_state[self.lay.offState(l)..][0..D];
                for (0..3 * D) |r| s.ug[r] = quat.dotSimd(W_in[r * D ..][0..D], s.x_n);
                for (0..qd) |k| {
                    const gate = quat.cayley(
                        s.ug[D + k] + bg[k],
                        s.ug[D + qd + k] + bg[qd + k],
                        s.ug[D + 2 * qd + k] + bg[2 * qd + k],
                        s.ug[D + 3 * qd + k] + bg[3 * qd + k],
                    );
                    const h_next = quat.step1d(
                        .{ .r = h_l[4 * k], .x = h_l[4 * k + 1], .y = h_l[4 * k + 2], .z = h_l[4 * k + 3] },
                        .{ .r = s.ug[4 * k], .x = s.ug[4 * k + 1], .y = s.ug[4 * k + 2], .z = s.ug[4 * k + 3] },
                        gate,
                    );
                    h_l[4 * k] = h_next.r;
                    h_l[4 * k + 1] = h_next.x;
                    h_l[4 * k + 2] = h_next.y;
                    h_l[4 * k + 3] = h_next.z;
                    const zq = quat.Quat{ .r = s.ug[2 * D + 4 * k], .x = s.ug[2 * D + 4 * k + 1], .y = s.ug[2 * D + 4 * k + 2], .z = s.ug[2 * D + 4 * k + 3] };
                    const yg = quat.Quat.readoutGateFwd(zq, h_next);
                    s.y[4 * k] = yg.r;
                    s.y[4 * k + 1] = yg.x;
                    s.y[4 * k + 2] = yg.y;
                    s.y[4 * k + 3] = yg.z;
                }
            } else {
                const base_st = self.lay.offState(l);
                const rows_act = self.lay.activeWInRows(l);
                for (0..rows_act) |r| s.ug[r] = quat.dotSimd(W_in[r * D ..][0..D], s.x_n);
                for (0..H) |h| {
                    const H_lh = h_state[base_st + h * m_h * d_h ..][0 .. m_h * d_h];
                    _ = quat.l2Normalize(s.ug[2 * D + h * m_h ..][0..m_h], s.a[0..m_h]);
                    _ = quat.l2Normalize(s.ug[2 * D + hm + h * m_h ..][0..m_h], s.q[0..m_h]);
                    const g_off = 2 * D + 2 * hm + h;
                    const beta = quat.realBeta(s.ug[g_off] + bg[h]);
                    const d_off = 2 * D + 2 * hm + wg_r + h * m_h;
                    for (0..m_h) |mi| s.al[mi] = quat.globalDecay(s.ug[d_off + mi] + bg[H + h * m_h + mi]);
                    quat.step2d(H_lh, s.ug[h * d_h ..][0..d_h], s.a[0..m_h], s.q[0..m_h], beta, s.al[0..m_h], s.kv[0..d_h], s.dlt[0..d_h], s.y[h * d_h ..][0..d_h]);
                }
                for (0..qd) |k| {
                    const zq = quat.Quat{ .r = s.ug[D + 4 * k], .x = s.ug[D + 4 * k + 1], .y = s.ug[D + 4 * k + 2], .z = s.ug[D + 4 * k + 3] };
                    const yq = quat.Quat{ .r = s.y[4 * k], .x = s.y[4 * k + 1], .y = s.y[4 * k + 2], .z = s.y[4 * k + 3] };
                    const yg = quat.Quat.readoutGateFwd(zq, yq);
                    s.y[4 * k] = yg.r;
                    s.y[4 * k + 1] = yg.x;
                    s.y[4 * k + 2] = yg.y;
                    s.y[4 * k + 3] = yg.z;
                }
            }
            for (0..D) |r| s.x[r] += quat.dotSimd(W_out[r * D ..][0..D], s.y);

            // 0D Q-GLU sub-block (`W_gu [2D, D]`, `W_down [D, D]`)
            _ = quat.rmsNorm(s.x, s.x_n);
            const W_gu = self.W[self.lay.offWGu(l) .. self.lay.offWGu(l) + 2 * D * D];
            const W_down = self.W[self.lay.offWDown(l) .. self.lay.offWDown(l) + D * D];
            for (0..2 * D) |r| s.ug[r] = quat.dotSimd(W_gu[r * D ..][0..D], s.x_n);
            for (0..qd) |k| {
                const zq = quat.Quat{ .r = s.ug[4 * k], .x = s.ug[4 * k + 1], .y = s.ug[4 * k + 2], .z = s.ug[4 * k + 3] };
                const uq = quat.Quat{ .r = s.ug[D + 4 * k], .x = s.ug[D + 4 * k + 1], .y = s.ug[D + 4 * k + 2], .z = s.ug[D + 4 * k + 3] };
                const hq = quat.Quat.qgluFwd(zq, uq);
                s.y[4 * k] = hq.r;
                s.y[4 * k + 1] = hq.x;
                s.y[4 * k + 2] = hq.y;
                s.y[4 * k + 3] = hq.z;
            }
            for (0..D) |r| s.x[r] += quat.dotSimd(W_down[r * D ..][0..D], s.y);
        }
        _ = quat.rmsNorm(s.x, s.x_n);
        for (0..256) |v| logits_out[v] = quat.dotSimd(self.W[v * D ..][0..D], s.x_n);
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
            var max_l: f32 = logits_buf[0];
            for (logits_buf[1..]) |v| if (v > max_l) {
                max_l = v;
            };
            var sum_e: f64 = 0.0;
            for (logits_buf) |v| sum_e += @exp(@as(f64, v - max_l));
            const log_p = @as(f64, logits_buf[data[t + 1]] - max_l) - @log(sum_e);
            loss_sum -= log_p / @log(2.0);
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
                var best_v = logits[0];
                for (1..256) |i| if (logits[i] > best_v) {
                    best_v = logits[i];
                    chosen = @intCast(i);
                };
            } else {
                const inv_t: f32 = 1.0 / temp;
                var max_s = logits[0] * inv_t;
                for (logits[1..]) |v| if (v * inv_t > max_s) {
                    max_s = v * inv_t;
                };
                var probs: [256]f32 = undefined;
                var sum_s: f32 = 0.0;
                for (0..256) |i| {
                    probs[i] = @exp(logits[i] * inv_t - max_s);
                    sum_s += probs[i];
                }
                const target_u = rng.float(f32) * sum_s;
                var cdf: f32 = 0.0;
                chosen = 255;
                for (0..256) |i| {
                    cdf += probs[i];
                    if (target_u <= cdf) {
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
    /// and unnormalized per-valid-token `softmax_ce_fwd_bwd` scaling (`tgt < 0` masked to 0).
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
    ) !void {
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
        std.debug.assert(seq.len == B * C);
        std.debug.assert(tgt.len == B * C);
        std.debug.assert(loss_nats_out.len == B * C);
        std.debug.assert(h_batch.len == self.lay.stateFloats() * B);
        std.debug.assert(grad_accum.len == self.lay.n_total);

        const xs = try gpa.alloc(f32, C * (L + 1) * D);
        defer gpa.free(xs);
        const xns = try gpa.alloc(f32, C * (L + 1) * D);
        defer gpa.free(xns);
        const rstds = try gpa.alloc(f32, C * (L + 1));
        defer gpa.free(rstds);
        const xs_mid = try gpa.alloc(f32, C * L * D);
        defer gpa.free(xs_mid);
        const xns_mid = try gpa.alloc(f32, C * L * D);
        defer gpa.free(xns_mid);
        const rstds_mid = try gpa.alloc(f32, C * L);
        defer gpa.free(rstds_mid);
        const ff_gu = try gpa.alloc(f32, C * L * 2 * D);
        defer gpa.free(ff_gu);
        const ugs = try gpa.alloc(f32, C * L * P_max);
        defer gpa.free(ugs);
        const ys = try gpa.alloc(f32, C * L * D);
        defer gpa.free(ys);
        const h1d_prev = try gpa.alloc(f32, C * n1d * D);
        defer gpa.free(h1d_prev);
        const a_all = try gpa.alloc(f32, C * n2d * hm);
        defer gpa.free(a_all);
        const q_all = try gpa.alloc(f32, C * n2d * hm);
        defer gpa.free(q_all);
        const a_rs_all = try gpa.alloc(f32, C * n2d * H);
        defer gpa.free(a_rs_all);
        const q_rs_all = try gpa.alloc(f32, C * n2d * H);
        defer gpa.free(q_rs_all);
        const kv_all = try gpa.alloc(f32, C * n2d * D);
        defer gpa.free(kv_all);
        const H2d_prev = try gpa.alloc(f32, C * n2d * st2d);
        defer gpa.free(H2d_prev);
        const H2d_post = try gpa.alloc(f32, C * n2d * st2d);
        defer gpa.free(H2d_post);
        const d_logits = try gpa.alloc(f32, C * 256);
        defer gpa.free(d_logits);

        const dh_1d = try gpa.alloc(f32, n1d * D);
        defer gpa.free(dh_1d);
        const dH_2d = try gpa.alloc(f32, n2d * st2d);
        defer gpa.free(dH_2d);
        const d_x = try gpa.alloc(f32, D);
        defer gpa.free(d_x);
        const d_xn = try gpa.alloc(f32, D);
        defer gpa.free(d_xn);
        const d_y = try gpa.alloc(f32, D);
        defer gpa.free(d_y);
        const y_g = try gpa.alloc(f32, D);
        defer gpa.free(y_g);
        const d_ug = try gpa.alloc(f32, P_max);
        defer gpa.free(d_ug);
        const d_dlt = try gpa.alloc(f32, d_h);
        defer gpa.free(d_dlt);
        const d_kv = try gpa.alloc(f32, d_h);
        defer gpa.free(d_kv);
        const d_a = try gpa.alloc(f32, m_h);
        defer gpa.free(d_a);
        const d_q = try gpa.alloc(f32, m_h);
        defer gpa.free(d_q);
        const al_buf = try gpa.alloc(f32, m_h);
        defer gpa.free(al_buf);
        const d_al = try gpa.alloc(f32, m_h);
        defer gpa.free(d_al);

        for (0..B) |b| {
            @memset(d_logits, 0.0);
            for (0..C) |t| {
                const bt = b * C + t;
                const x0 = xs[(t * (L + 1)) * D ..][0..D];
                const s_tok = seq[bt];
                if (s_tok >= 0 and s_tok < 256) {
                    @memcpy(x0, self.W[@as(usize, @intCast(s_tok)) * D ..][0..D]);
                } else {
                    @memset(x0, 0.0);
                }

                for (0..L) |l| {
                    const x_in = xs[(t * (L + 1) + l) * D ..][0..D];
                    const xn = xns[(t * (L + 1) + l) * D ..][0..D];
                    rstds[t * (L + 1) + l] = quat.rmsNorm(x_in, xn);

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
                        for (0..3 * D) |r| ug[r] = quat.dotSimd(W_in[r * D ..][0..D], xn);
                        for (0..qd) |k| {
                            const gate = quat.cayley(
                                ug[D + k] + bg[k],
                                ug[D + qd + k] + bg[qd + k],
                                ug[D + 2 * qd + k] + bg[2 * qd + k],
                                ug[D + 3 * qd + k] + bg[3 * qd + k],
                            );
                            const hn = quat.step1d(
                                .{ .r = h_l[4 * k], .x = h_l[4 * k + 1], .y = h_l[4 * k + 2], .z = h_l[4 * k + 3] },
                                .{ .r = ug[4 * k], .x = ug[4 * k + 1], .y = ug[4 * k + 2], .z = ug[4 * k + 3] },
                                gate,
                            );
                            h_l[4 * k] = hn.r;
                            h_l[4 * k + 1] = hn.x;
                            h_l[4 * k + 2] = hn.y;
                            h_l[4 * k + 3] = hn.z;
                            y[4 * k] = hn.r;
                            y[4 * k + 1] = hn.x;
                            y[4 * k + 2] = hn.y;
                            y[4 * k + 3] = hn.z;
                        }
                    } else {
                        const idx2 = self.lay.idx2d(l);
                        const rows_act = self.lay.activeWInRows(l);
                        for (0..rows_act) |r| ug[r] = quat.dotSimd(W_in[r * D ..][0..D], xn);
                        const slot2 = t * n2d + idx2;
                        for (0..H) |h| {
                            const H_lh = h_batch[base_st + (h * B + b) * mhdh ..][0..mhdh];
                            @memcpy(H2d_prev[slot2 * st2d + h * mhdh ..][0..mhdh], H_lh);
                            const a_buf = a_all[slot2 * hm + h * m_h ..][0..m_h];
                            const q_buf = q_all[slot2 * hm + h * m_h ..][0..m_h];
                            a_rs_all[slot2 * H + h] = quat.l2Normalize(ug[2 * D + h * m_h ..][0..m_h], a_buf);
                            q_rs_all[slot2 * H + h] = quat.l2Normalize(ug[2 * D + hm + h * m_h ..][0..m_h], q_buf);
                            const g_off = 2 * D + 2 * hm + h;
                            const beta = quat.realBeta(ug[g_off] + bg[h]);
                            const d_off = 2 * D + 2 * hm + wg_r + h * m_h;
                            for (0..m_h) |mi| al_buf[mi] = quat.globalDecay(ug[d_off + mi] + bg[H + h * m_h + mi]);
                            const kv = kv_all[slot2 * D + h * d_h ..][0..d_h];
                            quat.step2d(H_lh, ug[h * d_h ..][0..d_h], a_buf, q_buf, beta, al_buf, kv, d_dlt, y[h * d_h ..][0..d_h]);
                            @memcpy(H2d_post[slot2 * st2d + h * mhdh ..][0..mhdh], H_lh);
                        }
                    }
                    const z_off: usize = if (self.lay.is1d(l)) 2 * D else D;
                    for (0..qd) |k| {
                        const zq = quat.Quat{ .r = ug[z_off + 4 * k], .x = ug[z_off + 4 * k + 1], .y = ug[z_off + 4 * k + 2], .z = ug[z_off + 4 * k + 3] };
                        const yq = quat.Quat{ .r = y[4 * k], .x = y[4 * k + 1], .y = y[4 * k + 2], .z = y[4 * k + 3] };
                        const yg = quat.Quat.readoutGateFwd(zq, yq);
                        y_g[4 * k] = yg.r;
                        y_g[4 * k + 1] = yg.x;
                        y_g[4 * k + 2] = yg.y;
                        y_g[4 * k + 3] = yg.z;
                    }
                    const x_mid = xs_mid[(t * L + l) * D ..][0..D];
                    const xn_mid = xns_mid[(t * L + l) * D ..][0..D];
                    for (0..D) |r| x_mid[r] = x_in[r] + quat.dotSimd(W_out[r * D ..][0..D], y_g);
                    rstds_mid[t * L + l] = quat.rmsNorm(x_mid, xn_mid);

                    const W_gu = self.W[self.lay.offWGu(l) .. self.lay.offWGu(l) + 2 * D * D];
                    const W_down = self.W[self.lay.offWDown(l) .. self.lay.offWDown(l) + D * D];
                    const gu = ff_gu[(t * L + l) * 2 * D ..][0 .. 2 * D];
                    for (0..2 * D) |r| gu[r] = quat.dotSimd(W_gu[r * D ..][0..D], xn_mid);
                    for (0..qd) |k| {
                        const zq = quat.Quat{ .r = gu[4 * k], .x = gu[4 * k + 1], .y = gu[4 * k + 2], .z = gu[4 * k + 3] };
                        const uq = quat.Quat{ .r = gu[D + 4 * k], .x = gu[D + 4 * k + 1], .y = gu[D + 4 * k + 2], .z = gu[D + 4 * k + 3] };
                        const hq = quat.Quat.qgluFwd(zq, uq);
                        y_g[4 * k] = hq.r;
                        y_g[4 * k + 1] = hq.x;
                        y_g[4 * k + 2] = hq.y;
                        y_g[4 * k + 3] = hq.z;
                    }
                    const x_next = xs[(t * (L + 1) + l + 1) * D ..][0..D];
                    for (0..D) |r| x_next[r] = x_mid[r] + quat.dotSimd(W_down[r * D ..][0..D], y_g);
                }

                const xL = xs[(t * (L + 1) + L) * D ..][0..D];
                const xnL = xns[(t * (L + 1) + L) * D ..][0..D];
                rstds[t * (L + 1) + L] = quat.rmsNorm(xL, xnL);

                const tgt_tok = tgt[bt];
                if (tgt_tok >= 0 and tgt_tok < 256) {
                    const y_idx: usize = @intCast(tgt_tok);
                    var logits: [256]f32 = undefined;
                    for (0..256) |v| logits[v] = quat.dotSimd(self.W[v * D ..][0..D], xnL);
                    var max_l = logits[0];
                    for (logits[1..]) |v| if (v > max_l) {
                        max_l = v;
                    };
                    var probs: [256]f32 = undefined;
                    var sum_e: f32 = 0.0;
                    for (0..256) |v| {
                        probs[v] = @exp(logits[v] - max_l);
                        sum_e += probs[v];
                    }
                    const inv_s = 1.0 / sum_e;
                    loss_nats_out[bt] = (max_l - logits[y_idx]) + @log(sum_e);
                    const dl = d_logits[t * 256 ..][0..256];
                    for (0..256) |v| {
                        const ind: f32 = if (v == y_idx) 1.0 else 0.0;
                        dl[v] = probs[v] * inv_s - ind;
                    }
                } else {
                    loss_nats_out[bt] = 0.0;
                }
            }

            @memset(dh_1d, 0.0);
            @memset(dH_2d, 0.0);
            var t_idx: usize = C;
            while (t_idx > 0) {
                t_idx -= 1;
                const t = t_idx;
                const bt = b * C + t;

                @memset(d_xn, 0.0);
                const xnL = xns[(t * (L + 1) + L) * D ..][0..D];
                const dl = d_logits[t * 256 ..][0..256];
                for (0..256) |v| {
                    const g = dl[v];
                    if (g == 0.0) continue;
                    const e_row = self.W[v * D ..][0..D];
                    const ge_row = grad_accum[v * D ..][0..D];
                    for (0..D) |j| {
                        ge_row[j] = @mulAdd(f32, g, xnL[j], ge_row[j]);
                        d_xn[j] = @mulAdd(f32, g, e_row[j], d_xn[j]);
                    }
                }
                @memset(d_x, 0.0);
                quat.rmsNormBwdAdd(xs[(t * (L + 1) + L) * D ..][0..D], rstds[t * (L + 1) + L], d_xn, d_x);

                var l_idx: usize = L;
                while (l_idx > 0) {
                    l_idx -= 1;
                    const l = l_idx;
                    const W_in = self.W[self.lay.offWIn(l)..];
                    const gW_in = grad_accum[self.lay.offWIn(l)..];
                    const W_out = self.W[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
                    const gW_out = grad_accum[self.lay.offWOut(l) .. self.lay.offWOut(l) + D * D];
                    const bg = self.W[self.lay.offBG(l) .. self.lay.offBG(l) + D];
                    const gbg = grad_accum[self.lay.offBG(l) .. self.lay.offBG(l) + D];
                    const xn = xns[(t * (L + 1) + l) * D ..][0..D];
                    const ug = ugs[(t * L + l) * P_max ..][0..P_max];
                    const y = ys[(t * L + l) * D ..][0..D];

                    // 0D Q-GLU backward
                    const x_mid = xs_mid[(t * L + l) * D ..][0..D];
                    const xn_mid = xns_mid[(t * L + l) * D ..][0..D];
                    const W_gu = self.W[self.lay.offWGu(l) .. self.lay.offWGu(l) + 2 * D * D];
                    const gW_gu = grad_accum[self.lay.offWGu(l) .. self.lay.offWGu(l) + 2 * D * D];
                    const W_down = self.W[self.lay.offWDown(l) .. self.lay.offWDown(l) + D * D];
                    const gW_down = grad_accum[self.lay.offWDown(l) .. self.lay.offWDown(l) + D * D];
                    const gu = ff_gu[(t * L + l) * 2 * D ..][0 .. 2 * D];
                    for (0..qd) |k| {
                        const zq = quat.Quat{ .r = gu[4 * k], .x = gu[4 * k + 1], .y = gu[4 * k + 2], .z = gu[4 * k + 3] };
                        const uq = quat.Quat{ .r = gu[D + 4 * k], .x = gu[D + 4 * k + 1], .y = gu[D + 4 * k + 2], .z = gu[D + 4 * k + 3] };
                        const hq = quat.Quat.qgluFwd(zq, uq);
                        y_g[4 * k] = hq.r;
                        y_g[4 * k + 1] = hq.x;
                        y_g[4 * k + 2] = hq.y;
                        y_g[4 * k + 3] = hq.z;
                    }
                    @memset(d_y, 0.0);
                    for (0..D) |r| {
                        const dxr = d_x[r];
                        const wrow = W_down[r * D ..][0..D];
                        const grow = gW_down[r * D ..][0..D];
                        for (0..D) |c| {
                            grow[c] = @mulAdd(f32, dxr, y_g[c], grow[c]);
                            d_y[c] = @mulAdd(f32, dxr, wrow[c], d_y[c]);
                        }
                    }
                    for (0..qd) |k| {
                        const zq = quat.Quat{ .r = gu[4 * k], .x = gu[4 * k + 1], .y = gu[4 * k + 2], .z = gu[4 * k + 3] };
                        const uq = quat.Quat{ .r = gu[D + 4 * k], .x = gu[D + 4 * k + 1], .y = gu[D + 4 * k + 2], .z = gu[D + 4 * k + 3] };
                        const dhq = quat.Quat{ .r = d_y[4 * k], .x = d_y[4 * k + 1], .y = d_y[4 * k + 2], .z = d_y[4 * k + 3] };
                        const bw = quat.Quat.qgluBwd(zq, uq, dhq);
                        d_ug[4 * k] = bw.dz.r;
                        d_ug[4 * k + 1] = bw.dz.x;
                        d_ug[4 * k + 2] = bw.dz.y;
                        d_ug[4 * k + 3] = bw.dz.z;
                        d_ug[D + 4 * k] = bw.du.r;
                        d_ug[D + 4 * k + 1] = bw.du.x;
                        d_ug[D + 4 * k + 2] = bw.du.y;
                        d_ug[D + 4 * k + 3] = bw.du.z;
                    }
                    @memset(d_xn, 0.0);
                    for (0..2 * D) |r| {
                        const gr = d_ug[r];
                        const wrow = W_gu[r * D ..][0..D];
                        const grow = gW_gu[r * D ..][0..D];
                        for (0..D) |c| {
                            grow[c] = @mulAdd(f32, gr, xn_mid[c], grow[c]);
                            d_xn[c] = @mulAdd(f32, gr, wrow[c], d_xn[c]);
                        }
                    }
                    quat.rmsNormBwdAdd(x_mid, rstds_mid[t * L + l], d_xn, d_x);

                    const z_off: usize = if (self.lay.is1d(l)) 2 * D else D;
                    for (0..qd) |k| {
                        const zq = quat.Quat{ .r = ug[z_off + 4 * k], .x = ug[z_off + 4 * k + 1], .y = ug[z_off + 4 * k + 2], .z = ug[z_off + 4 * k + 3] };
                        const yq = quat.Quat{ .r = y[4 * k], .x = y[4 * k + 1], .y = y[4 * k + 2], .z = y[4 * k + 3] };
                        const yg = quat.Quat.readoutGateFwd(zq, yq);
                        y_g[4 * k] = yg.r;
                        y_g[4 * k + 1] = yg.x;
                        y_g[4 * k + 2] = yg.y;
                        y_g[4 * k + 3] = yg.z;
                    }
                    @memset(d_y, 0.0);
                    for (0..D) |r| {
                        const dxr = d_x[r];
                        const wrow = W_out[r * D ..][0..D];
                        const grow = gW_out[r * D ..][0..D];
                        for (0..D) |c| {
                            grow[c] = @mulAdd(f32, dxr, y_g[c], grow[c]);
                            d_y[c] = @mulAdd(f32, dxr, wrow[c], d_y[c]);
                        }
                    }
                    const rows_act_l = self.lay.activeWInRows(l);
                    @memset(d_ug[0..rows_act_l], 0.0);
                    for (0..qd) |k| {
                        const zq = quat.Quat{ .r = ug[z_off + 4 * k], .x = ug[z_off + 4 * k + 1], .y = ug[z_off + 4 * k + 2], .z = ug[z_off + 4 * k + 3] };
                        const yq = quat.Quat{ .r = y[4 * k], .x = y[4 * k + 1], .y = y[4 * k + 2], .z = y[4 * k + 3] };
                        const dyg = quat.Quat{ .r = d_y[4 * k], .x = d_y[4 * k + 1], .y = d_y[4 * k + 2], .z = d_y[4 * k + 3] };
                        const bw = quat.Quat.readoutGateBwd(zq, yq, dyg);
                        d_ug[z_off + 4 * k] = bw.dz.r;
                        d_ug[z_off + 4 * k + 1] = bw.dz.x;
                        d_ug[z_off + 4 * k + 2] = bw.dz.y;
                        d_ug[z_off + 4 * k + 3] = bw.dz.z;
                        d_y[4 * k] = bw.dy.r;
                        d_y[4 * k + 1] = bw.dy.x;
                        d_y[4 * k + 2] = bw.dy.y;
                        d_y[4 * k + 3] = bw.dy.z;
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
                            const hp_q = quat.Quat{ .r = hp[4 * k], .x = hp[4 * k + 1], .y = hp[4 * k + 2], .z = hp[4 * k + 3] };
                            const u_q = quat.Quat{ .r = ug[4 * k], .x = ug[4 * k + 1], .y = ug[4 * k + 2], .z = ug[4 * k + 3] };
                            const bm = quat.Quat.mulBwd(gate.mu, hp_q, d_tot);
                            const bgm = quat.Quat.mulBwd(gate.gamma, u_q, d_tot);
                            dh[4 * k] = bm.db.r;
                            dh[4 * k + 1] = bm.db.x;
                            dh[4 * k + 2] = bm.db.y;
                            dh[4 * k + 3] = bm.db.z;
                            d_ug[4 * k] = bgm.db.r;
                            d_ug[4 * k + 1] = bgm.db.x;
                            d_ug[4 * k + 2] = bgm.db.y;
                            d_ug[4 * k + 3] = bgm.db.z;

                            const dmu = quat.Quat{ .r = bm.da.r + r_v * bgm.da.r, .x = bm.da.x + r_v * bgm.da.x, .y = bm.da.y + r_v * bgm.da.y, .z = bm.da.z + r_v * bgm.da.z };
                            const dp_ex = bgm.da.r * (2.0 * p_v * inv) + bgm.da.x * gate.mu.x + bgm.da.y * gate.mu.y + bgm.da.z * gate.mu.z;
                            const d_inv = 2.0 * (p_v * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z);
                            const d_den = -d_inv * inv * inv;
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
                        @memset(d_xn, 0.0);
                        for (0..3 * D) |r| {
                            const gr = d_ug[r];
                            const wrow = W_in[r * D ..][0..D];
                            const grow = gW_in[r * D ..][0..D];
                            for (0..D) |c| {
                                grow[c] = @mulAdd(f32, gr, xn[c], grow[c]);
                                d_xn[c] = @mulAdd(f32, gr, wrow[c], d_xn[c]);
                            }
                        }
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
                                const qm = q_buf[mi];
                                var dq_acc: f32 = 0.0;
                                for (0..d_h) |j| {
                                    dq_acc = @mulAdd(f32, hrow[j], dy_h[j], dq_acc);
                                    dhrow[j] = @mulAdd(f32, qm, dy_h[j], dhrow[j]);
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

                        @memset(d_xn, 0.0);
                        for (0..rows_act) |r| {
                            const gr = d_ug[r];
                            const wrow = W_in[r * D ..][0..D];
                            const grow = gW_in[r * D ..][0..D];
                            for (0..D) |c| {
                                grow[c] = @mulAdd(f32, gr, xn[c], grow[c]);
                                d_xn[c] = @mulAdd(f32, gr, wrow[c], d_xn[c]);
                            }
                        }
                    }

                    quat.rmsNormBwdAdd(xs[(t * (L + 1) + l) * D ..][0..D], rstds[t * (L + 1) + l], d_xn, d_x);
                }

                const s_tok = seq[bt];
                if (s_tok >= 0 and s_tok < 256) {
                    const ge_in = grad_accum[@as(usize, @intCast(s_tok)) * D ..][0..D];
                    for (0..D) |j| ge_in[j] += d_x[j];
                }
            }
        }
    }
};
