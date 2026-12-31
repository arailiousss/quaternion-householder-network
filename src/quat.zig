//! Core Quaternion (`H`) algebra, dissipative Cayley map, `k=4` Quaternion FIR, `1D`/`L2D`/`Q2D` Householder-Cayley, `0D Q-GLU`, `SO(4)` mHC, Static+Episodic Engram, and untied Born-Cayley `k=4`.
//!
//! Master Equation (zero clamps, zero transcendental activations):
//!   x_tilde_{t,k} = sum_{tau=0}^3 c_{l,tau,k} *_{H} x_{n,t-tau,k}  (causal k=4 quaternion depthwise FIR, c_0=1, c_{1..3}=0)
//!   r = g^2,   z = r + w in H,   mu(g, w) = (1 - z)(1 + z)^{-1},   gamma = r(1 + mu),   alpha_m = 1 / (1 + d_m^2)
//!   H_t = (I_M - beta_t a_t a_t^T) Diag(alpha_t) H_{t-1} + gamma_t a_t u_t^T,   y_t = q_t^T H_t
//!   z_hat_{t,k} = (1 + (W_z x_tilde)_k) / sqrt(1 + |1 + (W_z x_tilde)_k|^2),   y_out_{t,k} = y_{t,k} *_{H} z_hat_{t,k}
//!   - `2D` layers (`l mod 4 == 3`, M = D/4, H = max(4, D/512)): H parallel real per-slot contractive Householder heads (`beta = gamma = 2g^2/(1+g^2)`, `||a||_2 = ||q||_2 = 1`).
//!   - `1D` layers (`l mod 4 != 3`, M = 1, a_t = q_t = 1, alpha_t = 1): D/4 quaternion Cayley channels (`SU(2)` at g = 0).
//!   - `0D` Q-GLU (`D_ff = D`, pure `D x D` squares): `z_tilde = z / sqrt(1 + |z|^2)`, `h = ((1 + z_tilde_r) / 4) * (u *_{H} z)`.

const std = @import("std");

pub const RMS_EPS: f32 = 1.0e-6;
pub const L2_EPS: f32 = 1.0e-6;
const SIMD_W: usize = std.simd.suggestVectorLength(f32) orelse 8;

pub const Quat = struct {
    r: f32,
    x: f32,
    y: f32,
    z: f32,

    pub inline fn conj(self: Quat) Quat {
        return .{ .r = self.r, .x = -self.x, .y = -self.y, .z = -self.z };
    }
    pub inline fn dot(a: Quat, b: Quat) f32 {
        return a.r * b.r + a.x * b.x + a.y * b.y + a.z * b.z;
    }
    pub inline fn scale(q: Quat, s: f32) Quat {
        return .{ .r = q.r * s, .x = q.x * s, .y = q.y * s, .z = q.z * s };
    }
    pub inline fn normSq(self: Quat) f32 {
        return dot(self, self);
    }
    pub inline fn norm(self: Quat) f32 {
        return @sqrt(self.normSq());
    }
    pub inline fn add(a: Quat, b: Quat) Quat {
        return .{ .r = a.r + b.r, .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
    }
    pub inline fn sub(a: Quat, b: Quat) Quat {
        return .{ .r = a.r - b.r, .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
    }
    pub inline fn mul(a: Quat, b: Quat) Quat {
        return .{
            .r = @mulAdd(f32, a.r, b.r, @mulAdd(f32, -a.x, b.x, @mulAdd(f32, -a.y, b.y, -(a.z * b.z)))),
            .x = @mulAdd(f32, a.r, b.x, @mulAdd(f32, a.x, b.r, @mulAdd(f32, a.y, b.z, -(a.z * b.y)))),
            .y = @mulAdd(f32, a.r, b.y, @mulAdd(f32, -a.x, b.z, @mulAdd(f32, a.y, b.r, a.z * b.x))),
            .z = @mulAdd(f32, a.r, b.z, @mulAdd(f32, a.x, b.y, @mulAdd(f32, -a.y, b.x, a.z * b.r))),
        };
    }
    /// Adjoint of `c = mul(a, b)`: `da = mul(dc, conj(b))`, `db = mul(conj(a), dc)`.
    pub inline fn mulBwd(a: Quat, b: Quat, dc: Quat) struct { da: Quat, db: Quat } {
        return .{ .da = mul(dc, b.conj()), .db = mul(a.conj(), dc) };
    }

    /// Identity-centered contractive right-hand quaternion readout gate: `y_out = y * z_hat` (`|z_hat| < 1`, `1/sqrt(2)` at `z = 0`).
    pub inline fn readoutGateFwd(z: Quat, y: Quat) Quat {
        const z1 = Quat{ .r = 1.0 + z.r, .x = z.x, .y = z.y, .z = z.z };
        return mul(y, scale(z1, 1.0 / @sqrt(1.0 + z1.normSq())));
    }

    /// Exact adjoint of `readoutGateFwd`.
    pub inline fn readoutGateBwd(z: Quat, y: Quat, dy_out: Quat) struct { dz: Quat, dy: Quat } {
        const z1 = Quat{ .r = 1.0 + z.r, .x = z.x, .y = z.y, .z = z.z };
        const r = 1.0 / @sqrt(1.0 + z1.normSq());
        const zh = scale(z1, r);
        const bw = mulBwd(y, zh, dy_out);
        return .{ .dz = scale(sub(bw.db, scale(zh, dot(bw.db, zh))), r), .dy = bw.da };
    }

    /// `0D` Klein-ball half-space Quaternionic GLU: `h = ((1 + z_r / sqrt(1 + |z|^2)) / 4) * (u *_{H} z)`.
    pub inline fn qgluFwd(z: Quat, u: Quat) Quat {
        const r = 1.0 / @sqrt(1.0 + z.normSq());
        return mul(u, scale(z, 0.25 * (1.0 + z.r * r)));
    }

    /// Exact adjoint of `qgluFwd`.
    pub inline fn qgluBwd(z: Quat, u: Quat, dh: Quat) struct { dz: Quat, du: Quat } {
        const r = 1.0 / @sqrt(1.0 + z.normSq());
        const s = 0.25 * (1.0 + z.r * r);
        const bw = mulBwd(u, scale(z, s), dh);
        const alpha = 0.25 * dot(bw.db, z) * r;
        const beta = -alpha * z.r * r * r;
        return .{
            .dz = .{ .r = s * bw.db.r + alpha + beta * z.r, .x = s * bw.db.x + beta * z.x, .y = s * bw.db.y + beta * z.y, .z = s * bw.db.z + beta * z.z },
            .du = bw.da,
        };
    }
};

pub const CayleyGate = struct { mu: Quat, gamma: Quat };

/// Unconditionally contractive Cayley map + unit-DC-gain bilinear Tustin drive `gamma = 2g^2 / (1 + g^2 + w)`.
pub inline fn cayley(g: f32, wx: f32, wy: f32, wz: f32) CayleyGate {
    const r = g * g;
    const p = 1.0 + r;
    const inv = 1.0 / (p * p + wx * wx + wy * wy + wz * wz);
    const opm_r = 2.0 * p * inv;
    const mx = -2.0 * wx * inv;
    const my = -2.0 * wy * inv;
    const mz = -2.0 * wz * inv;
    return .{
        .mu = .{ .r = opm_r - 1.0, .x = mx, .y = my, .z = mz },
        .gamma = .{ .r = r * opm_r, .x = r * mx, .y = r * my, .z = r * mz },
    };
}

/// `1D` recurrence: `h_t = mu * h_{t-1} + gamma * u_t` (`M = 1` case of the Master Equation).
pub inline fn step1d(h: Quat, u: Quat, gate: CayleyGate) Quat {
    return Quat.add(Quat.mul(gate.mu, h), Quat.mul(gate.gamma, u));
}

/// Real-slice Tustin Householder step size `beta(g) = gamma(g) = 2g^2 / (1 + g^2) in [0, 2)` (`mu = 1 - beta in (-1, 1]`).
pub inline fn realBeta(g: f32) f32 {
    const r = g * g;
    return (2.0 * r) / (1.0 + r);
}

/// Clamp-free per-slot Cauchy contraction `alpha(d) = 1 / (1 + d^2) in (0, 1]` (`alpha(0) = 1`).
pub inline fn globalDecay(d: f32) f32 {
    return 1.0 / (1.0 + d * d);
}

/// Exact Rank-2 Skew-Symmetric (`SKR2K`: `Omega = a q^T - q a^T`) Cayley `SO(m_h)` fused `(p, M)` coefficients `{ p0, p1, M00, M01, M10, M11 }`.
pub inline fn skr2kMp(beta: f32, tau: f32, c: f32) [6]f32 {
    const s2 = 1.0 - c * c;
    const k = (2.0 * tau) / (1.0 + tau * tau * s2);
    const p0, const p1 = .{ beta * (1.0 - k * (tau * s2 - c)), -beta * k };
    return .{ p0, p1, k * tau + p0, k * (-1.0 - tau * c), k * (1.0 - tau * c) + p1, k * tau };
}

/// Exact analytical chain rule for `skr2kMp`: `(dp0, dp1, dM[4]) -> (d_beta, d_tau, d_c)`.
pub inline fn skr2kGrad(dp0: f32, dp1: f32, dm: [4]f32, beta: f32, tau: f32, c: f32) struct { d_beta: f32, d_tau: f32, d_c: f32 } {
    const gp0, const gp1 = .{ dp0 + dm[0], dp1 + dm[2] };
    const s2 = 1.0 - c * c;
    const inv_d = 1.0 / (1.0 + tau * tau * s2);
    const kv = (2.0 * tau) * inv_d;
    const tsc = tau * s2 - c;
    const dk = (dm[0] + dm[3]) * tau + dm[1] * (-1.0 - tau * c) + dm[2] * (1.0 - tau * c) - beta * (gp0 * tsc + gp1);
    return .{
        .d_beta = gp0 * (1.0 - kv * tsc) - gp1 * kv,
        .d_tau = kv * (dm[0] + dm[3] - c * (dm[1] + dm[2]) - gp0 * beta * s2) + dk * (2.0 * inv_d * inv_d * (1.0 - tau * tau * s2)),
        .d_c = kv * (-tau * (dm[1] + dm[2]) + gp0 * beta * (2.0 * tau * c + 1.0)) + dk * (2.0 * kv * tau * tau * c * inv_d),
    };
}

pub fn step2d(H: []f32, u: []const f32, a: []const f32, q: []const f32, beta: f32, alpha: []const f32, kv: []f32, dlt: []f32, y: []f32) void {
    step2dRot(H, u, a, q, beta, 0.0, alpha, kv, dlt, y);
}

pub fn step2dRot(H: []f32, u: []const f32, a: []const f32, q: []const f32, beta: f32, tau: f32, alpha: []const f32, ra: []f32, rq: []f32, y: []f32) void {
    const M, const D = .{ a.len, u.len };
    @memset(ra, 0.0);
    @memset(rq, 0.0);
    for (0..M) |mi| {
        const aam, const qam, const row = .{ a[mi] * alpha[mi], q[mi] * alpha[mi], H[mi * D ..][0..D] };
        for (0..D) |j| {
            ra[j] = @mulAdd(f32, aam, row[j], ra[j]);
            rq[j] = @mulAdd(f32, qam, row[j], rq[j]);
        }
    }
    const mp = skr2kMp(beta, tau, dotSimd(a, q));
    @memset(y, 0.0);
    for (0..M) |mi| {
        const am, const qm, const alm, const row = .{ a[mi], q[mi], alpha[mi], H[mi * D ..][0..D] };
        for (0..D) |j| {
            const wa = mp[0] * u[j] - mp[2] * ra[j] - mp[3] * rq[j];
            const wq = mp[1] * u[j] - mp[4] * ra[j] - mp[5] * rq[j];
            const ht = alm * row[j] + am * wa + qm * wq;
            row[j] = ht;
            y[j] = @mulAdd(f32, qm, ht, y[j]);
        }
    }
}

pub inline fn dotSimd(a: []const f32, b: []const f32) f32 {
    var acc: f32 = 0.0;
    var i: usize = 0;
    if (a.len >= SIMD_W) {
        var v_acc: @Vector(SIMD_W, f32) = @splat(0.0);
        while (i + SIMD_W <= a.len) : (i += SIMD_W) {
            const va: @Vector(SIMD_W, f32) = a[i..][0..SIMD_W].*;
            const vb: @Vector(SIMD_W, f32) = b[i..][0..SIMD_W].*;
            v_acc = @mulAdd(@Vector(SIMD_W, f32), va, vb, v_acc);
        }
        acc = @reduce(.Add, v_acc);
    }
    while (i < a.len) : (i += 1) acc = @mulAdd(f32, a[i], b[i], acc);
    return acc;
}

pub inline fn rmsNorm(src: []const f32, dst: []f32) f32 {
    var sq: f32 = 0.0;
    for (src) |v| sq = @mulAdd(f32, v, v, sq);
    const inv_d = 1.0 / @as(f32, @floatFromInt(src.len));
    const rstd = 1.0 / @sqrt(sq * inv_d + RMS_EPS);
    for (src, dst) |v, *o| o.* = v * rstd;
    return rstd;
}

pub inline fn rmsNormBwdAdd(x: []const f32, rstd: f32, d_xn: []const f32, d_x: []f32) void {
    const inv_d = 1.0 / @as(f32, @floatFromInt(x.len));
    var dot: f32 = 0.0;
    for (x, d_xn) |xv, g| dot = @mulAdd(f32, xv, g, dot);
    const coeff = dot * rstd * rstd * inv_d;
    for (x, d_xn, d_x) |xv, g, *dx| dx.* += rstd * (g - xv * coeff);
}

pub inline fn l2Normalize(src: []const f32, dst: []f32) f32 {
    var sq: f32 = 0.0;
    for (src) |v| sq = @mulAdd(f32, v, v, sq);
    const rstd = 1.0 / @sqrt(sq + L2_EPS);
    for (src, dst) |v, *o| o.* = v * rstd;
    return rstd;
}

/// Born-Cayley `k = 4` algebraic probability weight `psi_4(s) = (s/4 + sqrt(1 + (s/4)^2))^4 = |C(s/sqrt(16+s^2))|^2` (zero `exp`).
pub inline fn bornCayley4(s: f32) struct { w: f32, inv_h: f32 } {
    const z = 0.25 * s;
    const h = @sqrt(1.0 + z * z);
    const phi = if (z >= 0.0) (z + h) else (1.0 / (h - z));
    const p2 = phi * phi;
    return .{ .w = p2 * p2, .inv_h = 1.0 / h };
}

/// Hamilton-4 Native MTP horizon weights `phi^(-3h)` for orthonormal basis `{1, i, j, k}` (0 extra params).
pub const MTP_WEIGHTS: [4]f32 = .{ 1.0, 0.23606798, 0.05572809, 0.01315562 };

inline fn hamiltonUnitQ(comptime conj: bool, h: usize, a: f32, b: f32, c: f32, d: f32) [4]f32 {
    const s: f32 = if (conj) -1.0 else 1.0;
    return switch (h) {
        0 => .{ a, b, c, d },
        1 => .{ -s * b, s * a, -s * d, s * c },
        2 => .{ -s * c, s * d, s * a, -s * b },
        else => .{ -s * d, -s * c, s * b, s * a },
    };
}

/// Left-multiplies quaternion vector `src` (`[D]`) by Hamilton unit `e_h` (`0=1, 1=i, 2=j, 3=k`) into `dst`.
pub inline fn hamiltonUnitMul(h: usize, src: []const f32, dst: []f32) void {
    for (0..src.len >> 2) |k| dst[4 * k ..][0..4].* = hamiltonUnitQ(false, h, src[4 * k], src[4 * k + 1], src[4 * k + 2], src[4 * k + 3]);
}

/// Exact transpose of `hamiltonUnitMul`: accumulates `e_h^* * src` into `dst`.
pub inline fn hamiltonUnitConjAdd(h: usize, src: []const f32, dst: []f32) void {
    for (0..src.len >> 2) |k| {
        const out = hamiltonUnitQ(true, h, src[4 * k], src[4 * k + 1], src[4 * k + 2], src[4 * k + 3]);
        for (0..4) |j| dst[4 * k + j] += out[j];
    }
}

pub inline fn sigAlg(z: f32) f32 {
    return 0.5 * (1.0 + z / @sqrt(1.0 + z * z));
}
pub inline fn sigAlgDeriv(z: f32) f32 {
    const r = 1.0 / @sqrt(1.0 + z * z);
    return 0.5 * r * r * r;
}
pub inline fn unitQuat1(vx: f32, vy: f32, vz: f32) struct { q: Quat, r: f32 } {
    const r = 1.0 / @sqrt(1.0 + vx * vx + vy * vy + vz * vz);
    return .{ .q = .{ .r = r, .x = vx * r, .y = vy * r, .z = vz * r }, .r = r };
}
pub inline fn so4Fwd(p: Quat, q: Quat, x: Quat) Quat {
    return Quat.mul(Quat.mul(p, x), q);
}
pub inline fn so4Inv(p: Quat, q: Quat, z: Quat) Quat {
    return Quat.mul(Quat.mul(p.conj(), z), q.conj());
}
pub inline fn so4WedgeAcc(w: *[6]f32, z: Quat, dy: Quat) void {
    w[0] += dy.x * z.r - dy.r * z.x;
    w[1] += dy.y * z.z - dy.z * z.y;
    w[2] += dy.y * z.r - dy.r * z.y;
    w[3] += dy.z * z.x - dy.x * z.z;
    w[4] += dy.z * z.r - dy.r * z.z;
    w[5] += dy.x * z.y - dy.y * z.x;
}
pub inline fn so4WedgeGrad(pu: Quat, rp: f32, qu: Quat, rq: f32, w: [6]f32) [6]f32 {
    const dp = Quat.mul(.{ .r = 0, .x = w[0] - w[1], .y = w[2] - w[3], .z = w[4] - w[5] }, pu);
    const dq = Quat.mul(qu, .{ .r = 0, .x = w[0] + w[1], .y = w[2] + w[3], .z = w[4] + w[5] });
    return .{ rp * dp.x, rp * dp.y, rp * dp.z, rq * dq.x, rq * dq.y, rq * dq.z };
}

pub const S2D_BANKS: usize = 4;
pub const S2D_LENS: [S2D_BANKS]u32 = .{ 2, 3, 4, 6 };
pub const S2D_SEEDS: [S2D_BANKS]u64 = .{ 0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB, 0xD6E8_FEB8_6659_FD93 };
pub const EP_BANKS: usize = 4;
pub const EP_LENS: [EP_BANKS]u32 = .{ 3, 4, 6, 8 };
pub const EP_SEEDS: [EP_BANKS]u64 = .{ 0xA24B_AED4_963E_E407, 0x9FB2_1C65_1E98_DF25, 0xC6A4_A793_5BD1_E995, 0xE703_7ED1_A0B4_28DB };
pub const EP_SETS: [EP_BANKS]u32 = .{ 4096, 4096, 65536, 65536 };
pub const EP_OFFS: [EP_BANKS]usize = .{ 0, 16384, 32768, 294912 };
pub const EP_SLOTS_TOTAL: usize = 557056;
pub const EP_ROWS: usize = EP_BANKS * 256;

inline fn mix64(x: u64) u64 {
    var h = x *% 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 30;
    h *%= 0xBF58_476D_1CE4_E5B9;
    return h ^ (h >> 27);
}
pub inline fn hashByteSuffix(win: u64, n_bytes: u32, seed: u64, mask: u32) u32 {
    return @as(u32, @truncate(mix64((win << @intCast((8 - n_bytes) * 8)) ^ seed))) & mask;
}
pub inline fn ldWin8(buf: []const f32) struct { win: u64, len: u8 } {
    var w: u64 = 0;
    for (0..8) |i| w = (w << 8) | @as(u64, @intFromFloat(@round(buf[i] * 256.0)));
    return .{ .win = w, .len = @intFromFloat(@round(buf[8] * 16.0)) };
}
pub inline fn stWin8(buf: []f32, w: u64, len: u8) void {
    for (0..8) |i| buf[i] = @as(f32, @floatFromInt((w >> @intCast((7 - i) * 8)) & 0xFF)) * (1.0 / 256.0);
    buf[8] = @as(f32, @floatFromInt(len)) * (1.0 / 16.0);
}

/// Pure-algebraic per-lane 4-way LRU exact-tag episodic suffix cache (`4.25 MiB/lane` CPU RAM, `O(1)` epoch reset, `0` GPU VRAM).
pub const EpisodicCache = struct {
    slots: []u64 = &.{},
    epoch: u16 = 1,

    pub fn init(gpa: std.mem.Allocator) !EpisodicCache {
        const s = try gpa.alloc(u64, EP_SLOTS_TOTAL);
        @memset(s, 0);
        return .{ .slots = s, .epoch = 1 };
    }
    pub fn deinit(self: *EpisodicCache, gpa: std.mem.Allocator) void {
        if (self.slots.len > 0) gpa.free(self.slots);
        self.slots = &.{};
    }
    pub fn reset(self: *EpisodicCache) void {
        if (self.slots.len == 0) return;
        self.epoch +%= 1;
        if (self.epoch == 0) {
            self.epoch = 1;
            @memset(self.slots, 0);
        }
    }
    pub fn copyFrom(self: *EpisodicCache, src: *const EpisodicCache) void {
        @memcpy(self.slots, src.slots);
        self.epoch = src.epoch;
    }
    inline fn lookup(self: *EpisodicCache, win: u64, comptime bk: usize) struct { way: *[4]u64, tag: u64 } {
        const sh: u6 = @intCast((8 - EP_LENS[bk]) * 8);
        const shifted = win << sh;
        const h = mix64(shifted ^ EP_SEEDS[bk]);
        const raw: u64 = if (EP_LENS[bk] <= 4) (shifted >> sh) else (h >> 16);
        const set = @as(usize, @truncate(h)) & (EP_SETS[bk] - 1);
        return .{ .way = self.slots[EP_OFFS[bk] + set * 4 ..][0..4], .tag = (@as(u64, self.epoch) << 40) | (raw & 0x0000_00FF_FFFF_FFFF) };
    }
    pub inline fn stepWriteRead(self: *EpisodicCache, prev_win: u64, prev_len: u8, cur_win: u64, cur_len: u8, cur_byte: u8) [EP_BANKS]u16 {
        var hits: [EP_BANKS]u16 = @splat(0xFFFF);
        inline for (0..EP_BANKS) |bk| {
            if (prev_len >= EP_LENS[bk]) {
                const l = self.lookup(prev_win, bk);
                var pos: usize = 3;
                for (0..4) |w| if ((l.way[w] >> 8) == l.tag) {
                    pos = w;
                    break;
                };
                while (pos > 0) : (pos -= 1) l.way[pos] = l.way[pos - 1];
                l.way[0] = (l.tag << 8) | @as(u64, cur_byte);
            }
            if (cur_len >= EP_LENS[bk]) {
                const l = self.lookup(cur_win, bk);
                for (l.way) |e| if ((e >> 8) == l.tag) {
                    hits[bk] = @intCast(bk * 256 + @as(usize, @truncate(e & 0xFF)));
                    break;
                };
            }
        }
        return hits;
    }
};
pub inline fn sparse2dGateFwd(q: Quat, k: Quat, v: Quat) Quat {
    return Quat.qgluFwd(Quat.mul(q.conj(), k), v);
}
pub inline fn sparse2dGateBwd(q: Quat, k: Quat, v: Quat, dout: Quat) struct { dq: Quat, dk: Quat, dv: Quat } {
    const gb = Quat.qgluBwd(Quat.mul(q.conj(), k), v, dout);
    return .{ .dq = Quat.mul(k, gb.dz.conj()), .dk = Quat.mul(q, gb.dz), .dv = gb.du };
}
