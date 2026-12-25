//! Core Quaternion (`H`) algebra, dissipative Cayley map, `2D`/`1D` Householder-Cayley, `0D Q-GLU`, `SO(4)` mHC, Static Engram, and Born-Cayley `k=4`.
//!
//! Master Equation (zero clamps, zero transcendental activations):
//!   r = g^2,   z = r + w in H,   mu(g, w) = (1 - z)(1 + z)^{-1},   beta = 1 - mu,   gamma = r(1 + mu),   alpha_m = 1 / (1 + d_m^2)
//!   H_t = (I_M - beta_t a_t a_t^T) Diag(alpha_t) H_{t-1} + gamma_t a_t u_t^T,   y_t = q_t^T H_t
//!   z_hat_{t,k} = (1 + (W_z x_n)_k) / sqrt(1 + |1 + (W_z x_n)_k|^2),   y_out_{t,k} = y_{t,k} *_{H} z_hat_{t,k}  (contractive right-H gate, |z_hat| < 1)
//!   - `2D` layers (`l mod 4 == 3`, M = D/4, H = max(4, D/512)): H parallel real per-slot contractive Householder heads (`beta = gamma = 2g^2/(1+g^2)`, `||a||_2 = ||q||_2 = 1`).
//!   - `1D` layers (`l mod 4 != 3`, M = 1, a_t = q_t = 1, alpha_t = 1): D/4 quaternion Cayley channels (`SU(2)` at g = 0).
//!   - `0D` Q-GLU (`D_ff = D`, pure `D x D` squares): `z_tilde = z / sqrt(1 + |z|^2)`, `h = ((1 + z_tilde_r) / (2*sqrt(4))) * (u *_{H} z)`.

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

    pub inline fn normSq(self: Quat) f32 {
        return self.r * self.r + self.x * self.x + self.y * self.y + self.z * self.z;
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
        return .{
            .da = mul(dc, b.conj()),
            .db = mul(a.conj(), dc),
        };
    }

    /// Identity-centered contractive right-hand quaternion readout gate: `y_out = y * z_hat` (`|z_hat| < 1`, `1/sqrt(2)` at `z = 0`).
    pub inline fn readoutGateFwd(z: Quat, y: Quat) Quat {
        const z1 = Quat{ .r = 1.0 + z.r, .x = z.x, .y = z.y, .z = z.z };
        const r = 1.0 / @sqrt(1.0 + z1.normSq());
        return mul(y, .{ .r = z1.r * r, .x = z1.x * r, .y = z1.y * r, .z = z1.z * r });
    }

    /// Exact adjoint of `readoutGateFwd`.
    pub inline fn readoutGateBwd(z: Quat, y: Quat, dy_out: Quat) struct { dz: Quat, dy: Quat } {
        const z1 = Quat{ .r = 1.0 + z.r, .x = z.x, .y = z.y, .z = z.z };
        const r = 1.0 / @sqrt(1.0 + z1.normSq());
        const zh = Quat{ .r = z1.r * r, .x = z1.x * r, .y = z1.y * r, .z = z1.z * r };
        const bw = mulBwd(y, zh, dy_out);
        const dot = bw.db.r * zh.r + bw.db.x * zh.x + bw.db.y * zh.y + bw.db.z * zh.z;
        return .{
            .dz = .{
                .r = r * (bw.db.r - dot * zh.r),
                .x = r * (bw.db.x - dot * zh.x),
                .y = r * (bw.db.y - dot * zh.y),
                .z = r * (bw.db.z - dot * zh.z),
            },
            .dy = bw.da,
        };
    }

    /// `0D` Klein-ball half-space Quaternionic GLU: `h = ((1 + z_r / sqrt(1 + |z|^2)) / 4) * (u *_{H} z)`.
    pub inline fn qgluFwd(z: Quat, u: Quat) Quat {
        const r = 1.0 / @sqrt(1.0 + z.normSq());
        const s = 0.25 * (1.0 + z.r * r);
        return mul(u, .{ .r = z.r * s, .x = z.x * s, .y = z.y * s, .z = z.z * s });
    }

    /// Exact adjoint of `qgluFwd`.
    pub inline fn qgluBwd(z: Quat, u: Quat, dh: Quat) struct { dz: Quat, du: Quat } {
        const r = 1.0 / @sqrt(1.0 + z.normSq());
        const s = 0.25 * (1.0 + z.r * r);
        const bw = mulBwd(u, .{ .r = z.r * s, .x = z.x * s, .y = z.y * s, .z = z.z * s }, dh);
        const ds = bw.db.r * z.r + bw.db.x * z.x + bw.db.y * z.y + bw.db.z * z.z;
        const alpha = 0.25 * ds * r;
        const beta = -alpha * z.r * r * r;
        return .{
            .dz = .{
                .r = s * bw.db.r + alpha + beta * z.r,
                .x = s * bw.db.x + beta * z.x,
                .y = s * bw.db.y + beta * z.y,
                .z = s * bw.db.z + beta * z.z,
            },
            .du = bw.da,
        };
    }
};

pub const CayleyGate = struct { mu: Quat, beta: Quat, gamma: Quat };

/// Unconditionally contractive Cayley map + unit-DC-gain bilinear Tustin drive `gamma = 2g^2 / (1 + g^2 + w)`.
pub inline fn cayley(g: f32, wx: f32, wy: f32, wz: f32) CayleyGate {
    const r = g * g;
    const p = 1.0 + r;
    const inv = 1.0 / (p * p + wx * wx + wy * wy + wz * wz);
    const opm_r = 2.0 * p * inv;
    const mx = -2.0 * wx * inv;
    const my = -2.0 * wy * inv;
    const mz = -2.0 * wz * inv;
    const mr = opm_r - 1.0;
    return .{
        .mu = .{ .r = mr, .x = mx, .y = my, .z = mz },
        .beta = .{ .r = 1.0 - mr, .x = -mx, .y = -my, .z = -mz },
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

/// Per-head `2D` Real Slot-Gated Householder recurrence: `H = (I - beta a a^T) Diag(alpha) H + beta a u^T`, `y = q^T H`.
pub fn step2d(
    H: []f32,
    u: []const f32,
    a: []const f32,
    q: []const f32,
    beta: f32,
    alpha: []const f32,
    kv: []f32,
    dlt: []f32,
    y: []f32,
) void {
    const M = a.len;
    const D = u.len;
    @memset(kv, 0.0);
    for (0..M) |mi| {
        const aam = a[mi] * alpha[mi];
        const row = H[mi * D ..][0..D];
        for (0..D) |j| kv[j] = @mulAdd(f32, aam, row[j], kv[j]);
    }
    for (0..D) |j| dlt[j] = beta * (u[j] - kv[j]);
    @memset(y, 0.0);
    for (0..M) |mi| {
        const am = a[mi];
        const alm = alpha[mi];
        const qm = q[mi];
        const row = H[mi * D ..][0..D];
        for (0..D) |j| {
            row[j] = @mulAdd(f32, am, dlt[j], alm * row[j]);
            y[j] = @mulAdd(f32, qm, row[j], y[j]);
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

/// Left-multiplies quaternion vector `src` (`[D]`) by Hamilton unit `e_h` (`0=1, 1=i, 2=j, 3=k`) into `dst`.
pub inline fn hamiltonUnitMul(h: usize, src: []const f32, dst: []f32) void {
    const qd = src.len >> 2;
    for (0..qd) |k| {
        const a = src[4 * k];
        const b = src[4 * k + 1];
        const c = src[4 * k + 2];
        const d = src[4 * k + 3];
        const out: [4]f32 = switch (h) {
            0 => .{ a, b, c, d },
            1 => .{ -b, a, -d, c },
            2 => .{ -c, d, a, -b },
            else => .{ -d, -c, b, a },
        };
        dst[4 * k ..][0..4].* = out;
    }
}

/// Exact transpose of `hamiltonUnitMul`: accumulates `e_h^* * src` into `dst`.
pub inline fn hamiltonUnitConjAdd(h: usize, src: []const f32, dst: []f32) void {
    const qd = src.len >> 2;
    for (0..qd) |k| {
        const a = src[4 * k];
        const b = src[4 * k + 1];
        const c = src[4 * k + 2];
        const d = src[4 * k + 3];
        const out: [4]f32 = switch (h) {
            0 => .{ a, b, c, d },
            1 => .{ b, -a, d, -c },
            2 => .{ c, -d, -a, b },
            else => .{ d, c, -b, -a },
        };
        for (0..4) |j| dst[4 * k + j] += out[j];
    }
}

pub inline fn sigAlg(z: f32) f32 { return 0.5 * (1.0 + z / @sqrt(1.0 + z * z)); }
pub inline fn sigAlgDeriv(z: f32) f32 { const r = 1.0 / @sqrt(1.0 + z * z); return 0.5 * r * r * r; }
pub inline fn unitQuat1(vx: f32, vy: f32, vz: f32) struct { q: Quat, r: f32 } {
    const r = 1.0 / @sqrt(1.0 + vx * vx + vy * vy + vz * vz);
    return .{ .q = .{ .r = r, .x = vx * r, .y = vy * r, .z = vz * r }, .r = r };
}
pub inline fn unitQuat1Bwd(qh: Quat, r: f32, dqh: Quat) [3]f32 {
    const dot = dqh.r * qh.r + dqh.x * qh.x + dqh.y * qh.y + dqh.z * qh.z;
    return .{ r * (dqh.x - dot * qh.x), r * (dqh.y - dot * qh.y), r * (dqh.z - dot * qh.z) };
}
pub inline fn so4Fwd(p: Quat, q: Quat, x: Quat) Quat { return Quat.mul(Quat.mul(p, x), q); }
pub inline fn so4Bwd(p: Quat, q: Quat, x: Quat, dy: Quat) struct { dx: Quat, dp: Quat, dq: Quat } {
    const b2 = Quat.mulBwd(Quat.mul(p, x), q, dy);
    const b1 = Quat.mulBwd(p, x, b2.da);
    return .{ .dx = b1.db, .dp = b1.da, .dq = b2.db };
}

pub const S2D_BANKS: usize = 4;
pub const S2D_LENS: [S2D_BANKS]u32 = .{ 2, 3, 4, 6 };
pub const S2D_SEEDS: [S2D_BANKS]u64 = .{ 0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB, 0xD6E8_FEB8_6659_FD93 };
pub inline fn hashByteSuffix(win: u64, n_bytes: u32, seed: u64, mask: u32) u32 {
    var h: u64 = ((win << @intCast((8 - n_bytes) * 8)) ^ seed) *% 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 30;
    h *%= 0xBF58_476D_1CE4_E5B9;
    return @as(u32, @truncate(h ^ (h >> 27))) & mask;
}
pub inline fn sparse2dGateFwd(q: Quat, k: Quat, v: Quat) Quat { return Quat.qgluFwd(Quat.mul(q.conj(), k), v); }
pub inline fn sparse2dGateBwd(q: Quat, k: Quat, v: Quat, dout: Quat) struct { dq: Quat, dk: Quat, dv: Quat } {
    const qc = q.conj();
    const gb = Quat.qgluBwd(Quat.mul(qc, k), v, dout);
    const mb = Quat.mulBwd(qc, k, gb.dz);
    return .{ .dq = mb.da.conj(), .dk = mb.db, .dv = gb.du };
}
