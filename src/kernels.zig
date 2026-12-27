//! Canonical Pure-Zig `nvptx64-cuda` Kernel Suite (`40` kernels — zero `exp()`, zero dead ablations).
//!
//!   - Common + mHC + Engram + FIR (18): f32_to_bf16, mhc_{embed_pre0_fwd_bf16,post_pre_fwd_bf16,top_bwd_f32,pre_post_bwd,pre0_embed_bwd_f32},
//!                     embed_grad_tile_f32, reduce_rows_add_f32, born_cayley_ce_fwd_bwd (Born-Cayley k=4), hamilton_{e_expand_bf16,de_fold_f32},
//!                     qglu_{fwd,bwd}_bf16, sparse_2d_{advance_win,fwd_bf16,bwd_f32}, qfir_{fwd_bf16,bwd_f32}.
//!   - 1D Cayley (2):  quat_1d_{fwd,bwd}_fused.
//!   - 2D WY (8):      q2d_prep_fwd_wy, q2d_build_T_inv_L_and_QA, q2d_wy_{fwd,bwd}_fused,
//!                     q2d_readout_{fwd,bwd}, q2d_bwd_slot_decay, q2d_chunk_prep_bwd.
//!   - RTRL (2):       rtrl_q1d_fused_update, rtrl_q2d_chunk_fused.
//!   - Optimizer (10): finalize_step_telemetry, resolvent_adam_*, muon_*, sparse_2d_resolvent_upd.

const LOG2_E: f32 = 1.4426950408889634;
const LN_2: f32 = 0.6931471805599453;
const L2_EPS: f32 = 1.0e-6;
const C1D_CH: u32 = 32;

// =============================================================================
// 0. PTX Intrinsics & Exact Quaternion Math
// =============================================================================

inline fn ptxU32(comptime reg: []const u8) u32 {
    return asm ("mov.u32 %[ret], " ++ reg ++ ";"
        : [ret] "=r" (-> u32),
    );
}
inline fn tidX() u32 {
    return ptxU32("%%tid.x");
}
inline fn ctaidX() u32 {
    return ptxU32("%%ctaid.x");
}
inline fn ctaidY() u32 {
    return ptxU32("%%ctaid.y");
}
inline fn ctaidZ() u32 {
    return ptxU32("%%ctaid.z");
}
inline fn blockDimX() u32 {
    return ptxU32("%%ntid.x");
}
inline fn gridDimZ() u32 {
    return ptxU32("%%nctaid.z");
}
extern fn @"llvm.nvvm.barrier0"() void;
inline fn barSync() void {
    @"llvm.nvvm.barrier0"();
}
inline fn smemPtrU32(ptr: anytype) u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];"
        : [ret] "=r" (-> u32),
        : [p] "l" (@intFromPtr(ptr)),
    );
}
inline fn ldSharedF32(base: u32, idx: u32) f32 {
    return asm volatile ("ld.shared.f32 %[ret], [%[addr]];"
        : [ret] "=f" (-> f32),
        : [addr] "r" (base + (idx << 2)),
    );
}
inline fn stSharedF32(base: u32, idx: u32, val: f32) void {
    asm volatile ("st.shared.f32 [%[addr]], %[v];"
        :
        : [addr] "r" (base + (idx << 2)),
          [v] "f" (val),
    );
}
inline fn shflF32(comptime mode: []const u8, comptime clamp: []const u8, val: f32, arg: u32) f32 {
    return asm volatile ("shfl.sync." ++ mode ++ ".b32 %[ret], %[v], %[a], " ++ clamp ++ ", 0xffffffff;"
        : [ret] "=f" (-> f32),
        : [v] "f" (val),
          [a] "r" (arg),
    );
}
inline fn shflIdxF32(val: f32, src_lane: u32) f32 {
    return shflF32("idx", "31", val, src_lane);
}
inline fn shflUpF32(val: f32, delta: u32) f32 {
    return shflF32("up", "0", val, delta);
}
inline fn shflDownF32(val: f32, delta: u32) f32 {
    return shflF32("down", "31", val, delta);
}
inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}
inline fn f32ToBf16Bits(x: f32) u16 {
    return asm ("cvt.rn.bf16.f32 %[ret], %[x];"
        : [ret] "=h" (-> u16),
        : [x] "f" (x),
    );
}
inline fn ptxUnaryF32(comptime op: []const u8, x: f32) f32 {
    return asm (op ++ ".f32 %[ret], %[x];"
        : [ret] "=f" (-> f32),
        : [x] "f" (x),
    );
}
inline fn rsqrtExactF32(x: f32) f32 {
    return ptxUnaryF32("rcp.rn", ptxUnaryF32("sqrt.rn", x));
}
inline fn rcpExactF32(x: f32) f32 {
    return ptxUnaryF32("rcp.rn", x);
}
inline fn sqrtExactF32(x: f32) f32 {
    return ptxUnaryF32("sqrt.rn", x);
}
inline fn log2ApproxF32(x: f32) f32 {
    return ptxUnaryF32("lg2.approx.ftz", x);
}
inline fn warpSumF32(val: f32) f32 {
    var v = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |m| v += shflF32("bfly", "31", v, m);
    return v;
}
inline fn warpPrefixProd(al: f32, lane: u32) f32 {
    var p = al;
    inline for (.{ 1, 2, 4, 8, 16 }) |d| {
        const t = shflUpF32(p, d);
        if (lane >= d) p *= t;
    }
    return p;
}
inline fn warpSuffixProdExcl(al: f32, lane: u32) f32 {
    var p = al;
    inline for (.{ 1, 2, 4, 8, 16 }) |d| {
        const t = shflDownF32(p, d);
        if (lane + d < 32) p *= t;
    }
    const dn = shflDownF32(p, 1);
    return if (lane < 31) dn else 1.0;
}
inline fn warpAffineScanUp(init_v: f32, up: [5]f32) f32 {
    var v = init_v;
    inline for (0..5) |i| v = fmaF32(up[i], shflUpF32(v, @as(u32, 1) << @intCast(i)), v);
    return v;
}
inline fn warpAffineScanDn(init_v: f32, dn: [5]f32) f32 {
    var v = init_v;
    inline for (0..5) |i| v = fmaF32(dn[i], shflDownF32(v, @as(u32, 1) << @intCast(i)), v);
    return v;
}

const Quat = struct { r: f32, x: f32, y: f32, z: f32 };

inline fn qMul(a: Quat, b: Quat) Quat {
    return .{
        .r = fmaF32(a.r, b.r, fmaF32(-a.x, b.x, fmaF32(-a.y, b.y, -(a.z * b.z)))),
        .x = fmaF32(a.r, b.x, fmaF32(a.x, b.r, fmaF32(a.y, b.z, -(a.z * b.y)))),
        .y = fmaF32(a.r, b.y, fmaF32(-a.x, b.z, fmaF32(a.y, b.r, a.z * b.x))),
        .z = fmaF32(a.r, b.z, fmaF32(a.x, b.y, fmaF32(-a.y, b.x, a.z * b.r))),
    };
}
inline fn qMulAdd(a: Quat, b: Quat, c: Quat) Quat {
    return .{
        .r = fmaF32(a.r, b.r, fmaF32(-a.x, b.x, fmaF32(-a.y, b.y, fmaF32(-a.z, b.z, c.r)))),
        .x = fmaF32(a.r, b.x, fmaF32(a.x, b.r, fmaF32(a.y, b.z, fmaF32(-a.z, b.y, c.x)))),
        .y = fmaF32(a.r, b.y, fmaF32(-a.x, b.z, fmaF32(a.y, b.r, fmaF32(a.z, b.x, c.y)))),
        .z = fmaF32(a.r, b.z, fmaF32(a.x, b.y, fmaF32(-a.y, b.x, fmaF32(a.z, b.r, c.z)))),
    };
}
inline fn qConj(a: Quat) Quat {
    return .{ .r = a.r, .x = -a.x, .y = -a.y, .z = -a.z };
}
inline fn qAdd(a: Quat, b: Quat) Quat {
    return .{ .r = a.r + b.r, .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
}
inline fn qSub(a: Quat, b: Quat) Quat {
    return .{ .r = a.r - b.r, .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
}
inline fn quatNormSq(q: Quat) f32 {
    return fmaF32(q.r, q.r, fmaF32(q.x, q.x, fmaF32(q.y, q.y, q.z * q.z)));
}
inline fn qScale(q: Quat, s: f32) Quat {
    return .{ .r = q.r * s, .x = q.x * s, .y = q.y * s, .z = q.z * s };
}
inline fn qDot(a: Quat, b: Quat) f32 {
    return fmaF32(a.r, b.r, fmaF32(a.x, b.x, fmaF32(a.y, b.y, a.z * b.z)));
}
inline fn packHalf2(comptime fmt: []const u8, lo: f32, hi: f32) u32 {
    return asm ("cvt.rn." ++ fmt ++ ".f32 %[ret], %[hi], %[lo];"
        : [ret] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}
inline fn packBf16x2(lo: f32, hi: f32) u32 {
    return packHalf2("bf16x2", lo, hi);
}
inline fn packF16x2(lo: f32, hi: f32) u32 {
    return packHalf2("f16x2", lo, hi);
}
inline fn ldQuatMode(comptime cs: bool, ptr: [*]addrspace(.global) const f32, off: usize) Quat {
    var r: f32 = undefined;
    var x: f32 = undefined;
    var y: f32 = undefined;
    var z: f32 = undefined;
    asm volatile ((if (cs) "ld.global.cs.v4.f32" else "ld.global.v4.f32") ++ " {%[r], %[x], %[y], %[z]}, [%[a]];"
        : [r] "=f" (r),
          [x] "=f" (x),
          [y] "=f" (y),
          [z] "=f" (z),
        : [a] "l" (@intFromPtr(ptr + off)),
    );
    return .{ .r = r, .x = x, .y = y, .z = z };
}
inline fn stQuatMode(comptime cs: bool, ptr: [*]addrspace(.global) f32, off: usize, q: Quat) void {
    asm volatile ((if (cs) "st.global.cs.v4.f32" else "st.global.v4.f32") ++ " [%[a]], {%[r], %[x], %[y], %[z]};"
        :
        : [a] "l" (@intFromPtr(ptr + off)),
          [r] "f" (q.r),
          [x] "f" (q.x),
          [y] "f" (q.y),
          [z] "f" (q.z),
    );
}
inline fn ldQuat(ptr: [*]addrspace(.global) const f32, off: usize) Quat {
    return ldQuatMode(false, ptr, off);
}
inline fn stQuat(ptr: [*]addrspace(.global) f32, off: usize, q: Quat) void {
    stQuatMode(false, ptr, off, q);
}
inline fn ldQuatBf16(ptr: [*]addrspace(.global) const u16, off: usize) Quat {
    var p0: u32 = undefined;
    var p1: u32 = undefined;
    asm volatile ("ld.global.v2.u32 {%[p0], %[p1]}, [%[a]];"
        : [p0] "=r" (p0),
          [p1] "=r" (p1),
        : [a] "l" (@intFromPtr(ptr + off)),
    );
    return .{ .r = @bitCast(p0 << 16), .x = @bitCast(p0 & 0xFFFF_0000), .y = @bitCast(p1 << 16), .z = @bitCast(p1 & 0xFFFF_0000) };
}
inline fn stQuatBf16(ptr: [*]addrspace(.global) u16, off: usize, q: Quat) void {
    asm volatile ("st.global.v2.u32 [%[a]], {%[p0], %[p1]};"
        :
        : [a] "l" (@intFromPtr(ptr + off)),
          [p0] "r" (packBf16x2(q.r, q.x)),
          [p1] "r" (packBf16x2(q.y, q.z)),
    );
}
inline fn quatCayleyMu(g: f32, wx: f32, wy: f32, wz: f32) struct { mu: Quat, gamma: Quat, r: f32, inv: f32, p: f32 } {
    const r = g * g;
    const p = 1.0 + r;
    const w2 = fmaF32(wx, wx, fmaF32(wy, wy, wz * wz));
    const inv = rcpExactF32(fmaF32(p, p, w2));
    const opm_r = 2.0 * p * inv;
    const neg_2inv = -2.0 * inv;
    const mx = wx * neg_2inv;
    const my = wy * neg_2inv;
    const mz = wz * neg_2inv;
    return .{
        .mu = .{ .r = opm_r - 1.0, .x = mx, .y = my, .z = mz },
        .gamma = .{ .r = r * opm_r, .x = r * mx, .y = r * my, .z = r * mz },
        .r = r,
        .inv = inv,
        .p = p,
    };
}

// =============================================================================
// 1. Common, mHC, Engram, k=4 Quaternion FIR & 2D Readout Kernels (18 + 2 = 20)
// =============================================================================

export fn f32_to_bf16(src_f32: [*]addrspace(.global) const f32, dst_bf16: [*]addrspace(.global) u16, n: u32) callconv(.nvptx_kernel) void {
    const idx: usize = @as(usize, ctaidX()) * @as(usize, blockDimX()) + @as(usize, tidX());
    if (idx < @as(usize, n)) dst_bf16[idx] = f32ToBf16Bits(src_f32[idx]);
}

inline fn sigAlgF32(z: f32) f32 {
    return 0.5 * (1.0 + z * rsqrtExactF32(fmaF32(z, z, 1.0)));
}
inline fn sigAlgDerivF32(z: f32) f32 {
    const r = rsqrtExactF32(fmaF32(z, z, 1.0));
    return 0.5 * r * r * r;
}
inline fn unitQuat1F32(vx: f32, vy: f32, vz: f32) struct { q: Quat, r: f32 } {
    const r = rsqrtExactF32(fmaF32(vx, vx, fmaF32(vy, vy, fmaF32(vz, vz, 1.0))));
    return .{ .q = .{ .r = r, .x = vx * r, .y = vy * r, .z = vz * r }, .r = r };
}
inline fn basisQuat(comptime j: usize) Quat {
    return .{ .r = if (j == 0) 1 else 0, .x = if (j == 1) 1 else 0, .y = if (j == 2) 1 else 0, .z = if (j == 3) 1 else 0 };
}
inline fn so4Cols(p: Quat, q: Quat) [4]Quat {
    return .{ qMul(qMul(p, basisQuat(0)), q), qMul(qMul(p, basisQuat(1)), q), qMul(qMul(p, basisQuat(2)), q), qMul(qMul(p, basisQuat(3)), q) };
}
inline fn qLin4(c0: f32, c1: f32, c2: f32, c3: f32, x0: Quat, x1: Quat, x2: Quat, x3: Quat) Quat {
    return .{ .r = fmaF32(c0, x0.r, fmaF32(c1, x1.r, fmaF32(c2, x2.r, c3 * x3.r))), .x = fmaF32(c0, x0.x, fmaF32(c1, x1.x, fmaF32(c2, x2.x, c3 * x3.x))), .y = fmaF32(c0, x0.y, fmaF32(c1, x1.y, fmaF32(c2, x2.y, c3 * x3.y))), .z = fmaF32(c0, x0.z, fmaF32(c1, x1.z, fmaF32(c2, x2.z, c3 * x3.z))) };
}
inline fn ldQuat4(ptr: [*]addrspace(.global) const f32, idx: usize, td: usize) [4]Quat {
    return .{ ldQuat(ptr, idx), ldQuat(ptr, td + idx), ldQuat(ptr, 2 * td + idx), ldQuat(ptr, 3 * td + idx) };
}
inline fn stQuat4(ptr: [*]addrspace(.global) f32, idx: usize, td: usize, qs: [4]Quat) void {
    inline for (0..4) |s| stQuat(ptr, s * td + idx, qs[s]);
}
inline fn qLin4Arr(c: [4]f32, x: [4]Quat) Quat {
    return qLin4(c[0], c[1], c[2], c[3], x[0], x[1], x[2], x[3]);
}
inline fn qRmsNormBwd(g: Quat, u: Quat, rstd: f32, mgx: f32) Quat {
    return .{
        .r = rstd * fmaF32(-u.r, mgx, g.r),
        .x = rstd * fmaF32(-u.x, mgx, g.x),
        .y = rstd * fmaF32(-u.y, mgx, g.y),
        .z = rstd * fmaF32(-u.z, mgx, g.z),
    };
}

var sm_hc_red: [4 * 16]f32 align(16) addrspace(.shared) = undefined;

inline fn smSum4(sm_ptr: u32, col: u32, stride: u32) f32 {
    var acc: f32 = 0.0;
    inline for (0..4) |w| acc += ldSharedF32(sm_ptr, @as(u32, @intCast(w)) * stride + col);
    return acc;
}

export fn mhc_embed_pre0_fwd_bf16(
    E_f32: [*]addrspace(.global) const f32,
    seq_i16: [*]addrspace(.global) const i16,
    b_hc0_f32: [*]addrspace(.global) const f32,
    out_X4_f32: [*]addrspace(.global) f32,
    out_Xn0_bf16: [*]addrspace(.global) u16,
    out_rstd0_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const bt = ctaidX() * 4 + warp;
    if (bt >= T) return;
    const td: usize = @as(usize, T) * @as(usize, D);
    const row_off = @as(usize, bt) * @as(usize, D);
    const s = seq_i16[bt];
    const valid = (s >= 0 and s < 256);
    const e_off: usize = if (valid) (@as(usize, @intCast(s)) * @as(usize, D)) else 0;
    const s_hp = 0.5 * (sigAlgF32(b_hc0_f32[0]) + sigAlgF32(b_hc0_f32[1]) + sigAlgF32(b_hc0_f32[2]) + sigAlgF32(b_hc0_f32[3]));
    const qd = D >> 2;
    var sq_sum: f32 = 0.0;
    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const d4: usize = @as(usize, k) * 4;
        const q: Quat = if (valid) ldQuat(E_f32, e_off + d4) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
        inline for (0..4) |si| stQuat(out_X4_f32, si * td + row_off + d4, q);
        sq_sum += quatNormSq(qScale(q, s_hp));
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
    if (lane == 0) out_rstd0_f32[bt] = rstd;
    const sc = s_hp * rstd;
    k = lane;
    while (k < qd) : (k += 32) {
        const d4: usize = @as(usize, k) * 4;
        const q: Quat = if (valid) ldQuat(E_f32, e_off + d4) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
        stQuatBf16(out_Xn0_bf16, row_off + d4, qScale(q, sc));
    }
}

inline fn mhcStep4(
    inout_X4_f32: [*]addrspace(.global) f32,
    proj_f32: [*]addrspace(.global) const f32,
    out_Xf_f32: ?[*]addrspace(.global) f32,
    idx: usize,
    td: usize,
    cols: [4]Quat,
    ho: [4]f32,
    hp: [4]f32,
    is_last: u32,
) Quat {
    const x = ldQuat4(inout_X4_f32, idx, td);
    const pv = ldQuat(proj_f32, idx);
    const y = [4]Quat{
        qAdd(qLin4Arr(.{ cols[0].r, cols[1].r, cols[2].r, cols[3].r }, x), qScale(pv, ho[0])),
        qAdd(qLin4Arr(.{ cols[0].x, cols[1].x, cols[2].x, cols[3].x }, x), qScale(pv, ho[1])),
        qAdd(qLin4Arr(.{ cols[0].y, cols[1].y, cols[2].y, cols[3].y }, x), qScale(pv, ho[2])),
        qAdd(qLin4Arr(.{ cols[0].z, cols[1].z, cols[2].z, cols[3].z }, x), qScale(pv, ho[3])),
    };
    stQuat4(inout_X4_f32, idx, td, y);
    const u = qLin4Arr(hp, y);
    if (is_last != 0) stQuat(out_Xf_f32.?, idx, u);
    return u;
}

inline fn mhcPostPreVec(
    comptime KQ: usize,
    inout_X4_f32: [*]addrspace(.global) f32,
    proj_f32: [*]addrspace(.global) const f32,
    out_Xn_bf16: [*]addrspace(.global) u16,
    out_rstd_f32: [*]addrspace(.global) f32,
    out_Xf_f32: ?[*]addrspace(.global) f32,
    bt: u32,
    lane: u32,
    td: usize,
    row_off: usize,
    cols: [4]Quat,
    ho: [4]f32,
    hp: [4]f32,
    is_last: u32,
) void {
    @setEvalBranchQuota(10000);
    var ru: [KQ]Quat = undefined;
    var sq_sum: f32 = 0.0;
    inline for (0..KQ) |k| {
        const u = mhcStep4(inout_X4_f32, proj_f32, out_Xf_f32, row_off + (@as(usize, lane) + k * 32) * 4, td, cols, ho, hp, is_last);
        ru[k] = u;
        sq_sum += quatNormSq(u);
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / @as(f32, @floatFromInt(KQ * 128)), 1.0e-6));
    if (lane == 0) out_rstd_f32[bt] = rstd;
    inline for (0..KQ) |k| stQuatBf16(out_Xn_bf16, row_off + (@as(usize, lane) + k * 32) * 4, qScale(ru[k], rstd));
}

export fn mhc_post_pre_fwd_bf16(
    inout_X4_f32: [*]addrspace(.global) f32,
    proj_f32: [*]addrspace(.global) const f32,
    b_cur_f32: [*]addrspace(.global) const f32,
    b_nxt_f32: ?[*]addrspace(.global) const f32,
    out_Xn_bf16: [*]addrspace(.global) u16,
    out_rstd_f32: [*]addrspace(.global) f32,
    out_Xf_f32: ?[*]addrspace(.global) f32,
    T: u32,
    D: u32,
    is_last: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane = tid & 31;
    const bt = ctaidX() * 4 + (tid >> 5);
    if (bt >= T) return;
    const td: usize = @as(usize, T) * @as(usize, D);
    const row_off = @as(usize, bt) * @as(usize, D);
    const ho = [4]f32{ 2.0 * sigAlgF32(b_cur_f32[4]), 2.0 * sigAlgF32(b_cur_f32[5]), 2.0 * sigAlgF32(b_cur_f32[6]), 2.0 * sigAlgF32(b_cur_f32[7]) };
    const hp: [4]f32 = if (is_last != 0) .{ 0.25, 0.25, 0.25, 0.25 } else .{ 0.5 * sigAlgF32(b_nxt_f32.?[0]), 0.5 * sigAlgF32(b_nxt_f32.?[1]), 0.5 * sigAlgF32(b_nxt_f32.?[2]), 0.5 * sigAlgF32(b_nxt_f32.?[3]) };
    const cols = so4Cols(unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]).q, unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]).q);
    inline for (.{ 256, 512, 1024 }) |d_spec| {
        if (D == d_spec) {
            mhcPostPreVec(d_spec >> 7, inout_X4_f32, proj_f32, out_Xn_bf16, out_rstd_f32, out_Xf_f32, bt, lane, td, row_off, cols, ho, hp, is_last);
            return;
        }
    }
    const qd = D >> 2;
    var sq_sum: f32 = 0.0;
    var k: u32 = lane;
    while (k < qd) : (k += 32) sq_sum += quatNormSq(mhcStep4(inout_X4_f32, proj_f32, out_Xf_f32, row_off + @as(usize, k) * 4, td, cols, ho, hp, is_last));
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
    if (lane == 0) out_rstd_f32[bt] = rstd;
    k = lane;
    while (k < qd) : (k += 32) {
        const idx = row_off + @as(usize, k) * 4;
        const u = if (is_last != 0) ldQuat(out_Xf_f32.?, idx) else qLin4Arr(hp, ldQuat4(inout_X4_f32, idx, td));
        stQuatBf16(out_Xn_bf16, idx, qScale(u, rstd));
    }
}

export fn mhc_top_bwd_f32(
    dXn_f32: [*]addrspace(.global) const f32,
    Xf_f32: [*]addrspace(.global) const f32,
    rstd_f: [*]addrspace(.global) const f32,
    out_dX4_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane = tid & 31;
    const bt = ctaidX() * 4 + (tid >> 5);
    if (bt >= T) return;
    const td: usize = @as(usize, T) * @as(usize, D);
    const row_off = @as(usize, bt) * @as(usize, D);
    const rstd = rstd_f[bt];
    const qd = D >> 2;
    var gx_sum: f32 = 0.0;
    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const idx = row_off + @as(usize, k) * 4;
        gx_sum += qDot(ldQuat(dXn_f32, idx), ldQuat(Xf_f32, idx));
    }
    const mgx = warpSumF32(gx_sum) * rstd * rstd * rcpExactF32(@as(f32, @floatFromInt(D)));
    k = lane;
    while (k < qd) : (k += 32) {
        const idx = row_off + @as(usize, k) * 4;
        const dx = qScale(qRmsNormBwd(ldQuat(dXn_f32, idx), ldQuat(Xf_f32, idx), rstd, mgx), 0.25);
        stQuat4(out_dX4_f32, idx, td, .{ dx, dx, dx, dx });
    }
}

export fn mhc_pre_post_bwd(
    inout_X4_f32: [*]addrspace(.global) f32,
    proj_f32: [*]addrspace(.global) const f32,
    b_cur_f32: [*]addrspace(.global) const f32,
    b_nxt_f32: ?[*]addrspace(.global) const f32,
    dXn_nxt_f32: ?[*]addrspace(.global) const f32,
    rstd_nxt_f32: ?[*]addrspace(.global) const f32,
    inout_dX4_f32: [*]addrspace(.global) f32,
    out_dproj_bf16: [*]addrspace(.global) u16,
    out_gb_cur_f32: [*]addrspace(.global) f32,
    out_gb_nxt_f32: ?[*]addrspace(.global) f32,
    T: u32,
    D: u32,
    has_pre_nxt: u32,
) callconv(.nvptx_kernel) void {
    @setEvalBranchQuota(10000);
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const bt = ctaidX() * 4 + warp;
    const active = bt < T;
    const td: usize = @as(usize, T) * @as(usize, D);
    const row_off = @as(usize, bt) * @as(usize, D);
    const qd = D >> 2;
    const has_nxt = has_pre_nxt != 0;
    var hp_n = [_]f32{ 0, 0, 0, 0 };
    var c_n = [_]f32{ 0, 0, 0, 0 };
    var rstd_n: f32 = 0.0;
    var mgx_n: f32 = 0.0;
    if (has_nxt) {
        inline for (0..4) |s| {
            c_n[s] = b_nxt_f32.?[s];
            hp_n[s] = 0.5 * sigAlgF32(c_n[s]);
        }
        if (active) {
            rstd_n = rstd_nxt_f32.?[bt];
            var gx: f32 = 0.0;
            var k0: u32 = lane;
            while (k0 < qd) : (k0 += 32) {
                const idx = row_off + @as(usize, k0) * 4;
                gx += qDot(ldQuat(dXn_nxt_f32.?, idx), qLin4Arr(hp_n, ldQuat4(inout_X4_f32, idx, td)));
            }
            mgx_n = warpSumF32(gx) * rstd_n * rstd_n * rcpExactF32(@as(f32, @floatFromInt(D)));
        }
    }
    const cs_o = [4]f32{ b_cur_f32[4], b_cur_f32[5], b_cur_f32[6], b_cur_f32[7] };
    const ho = [4]f32{ 2.0 * sigAlgF32(cs_o[0]), 2.0 * sigAlgF32(cs_o[1]), 2.0 * sigAlgF32(cs_o[2]), 2.0 * sigAlgF32(cs_o[3]) };
    const pu = unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]);
    const qu = unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]);
    const cols = so4Cols(pu.q, qu.q);
    var dhp = [_]f32{ 0, 0, 0, 0 };
    var dho = [_]f32{ 0, 0, 0, 0 };
    var w: [6]f32 = @splat(0.0);
    if (active) {
        var k: u32 = lane;
        while (k < qd) : (k += 32) {
            const idx = row_off + @as(usize, k) * 4;
            const y = ldQuat4(inout_X4_f32, idx, td);
            var dy = ldQuat4(inout_dX4_f32, idx, td);
            if (has_nxt) {
                const du = qRmsNormBwd(ldQuat(dXn_nxt_f32.?, idx), qLin4Arr(hp_n, y), rstd_n, mgx_n);
                inline for (0..4) |s| {
                    dy[s] = qAdd(dy[s], qScale(du, hp_n[s]));
                    dhp[s] += qDot(du, y[s]);
                }
            }
            const pv = ldQuat(proj_f32, idx);
            var z: [4]Quat = undefined;
            inline for (0..4) |s| {
                z[s] = qSub(y[s], qScale(pv, ho[s]));
                dho[s] += qDot(dy[s], pv);
            }
            stQuatBf16(out_dproj_bf16, idx, qLin4Arr(ho, dy));
            inline for (0..4) |j| {
                const c = [4]f32{ cols[j].r, cols[j].x, cols[j].y, cols[j].z };
                stQuat(inout_X4_f32, j * td + idx, qLin4Arr(c, z));
                stQuat(inout_dX4_f32, j * td + idx, qLin4Arr(c, dy));
            }
            w[0] += qDot(dy[1], z[0]) - qDot(dy[0], z[1]);
            w[1] += qDot(dy[2], z[3]) - qDot(dy[3], z[2]);
            w[2] += qDot(dy[2], z[0]) - qDot(dy[0], z[2]);
            w[3] += qDot(dy[3], z[1]) - qDot(dy[1], z[3]);
            w[4] += qDot(dy[3], z[0]) - qDot(dy[0], z[3]);
            w[5] += qDot(dy[1], z[2]) - qDot(dy[2], z[1]);
        }
    }
    const sm_ptr = smemPtrU32(&sm_hc_red);
    const acc14 = [14]f32{ dhp[0], dhp[1], dhp[2], dhp[3], dho[0], dho[1], dho[2], dho[3], w[0], w[1], w[2], w[3], w[4], w[5] };
    inline for (0..14) |i| {
        const vs = warpSumF32(acc14[i]);
        if (lane == 0) stSharedF32(sm_ptr, warp * 16 + @as(u32, @intCast(i)), vs);
    }
    barSync();
    if (tid == 0) {
        if (has_nxt) inline for (0..4) |s| redAddGlobalF32(@intFromPtr(out_gb_nxt_f32.? + s), smSum4(sm_ptr, @intCast(s), 16) * 0.5 * sigAlgDerivF32(c_n[s]));
        inline for (0..4) |s| redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 4 + s), smSum4(sm_ptr, @intCast(4 + s), 16) * 2.0 * sigAlgDerivF32(cs_o[s]));
        const w01 = smSum4(sm_ptr, 8, 16);
        const w23 = smSum4(sm_ptr, 9, 16);
        const w02 = smSum4(sm_ptr, 10, 16);
        const w31 = smSum4(sm_ptr, 11, 16);
        const w03 = smSum4(sm_ptr, 12, 16);
        const w12 = smSum4(sm_ptr, 13, 16);
        const dp_p = qMul(.{ .r = 0.0, .x = w01 - w23, .y = w02 - w31, .z = w03 - w12 }, pu.q);
        const dq_p = qMul(qu.q, .{ .r = 0.0, .x = w01 + w23, .y = w02 + w31, .z = w03 + w12 });
        redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 8), pu.r * dp_p.x);
        redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 9), pu.r * dp_p.y);
        redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 10), pu.r * dp_p.z);
        redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 11), qu.r * dq_p.x);
        redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 12), qu.r * dq_p.y);
        redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 13), qu.r * dq_p.z);
    }
}

export fn mhc_pre0_embed_bwd_f32(
    dXn_f32: [*]addrspace(.global) const f32,
    X4_0_f32: [*]addrspace(.global) const f32,
    b_hc0_f32: [*]addrspace(.global) const f32,
    rstd0_f32: [*]addrspace(.global) const f32,
    dX4_0_f32: [*]addrspace(.global) const f32,
    out_dX_emb_f32: [*]addrspace(.global) f32,
    out_gb0_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    @setEvalBranchQuota(10000);
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const bt = ctaidX() * 4 + warp;
    const td: usize = @as(usize, T) * @as(usize, D);
    const row_off = @as(usize, bt) * @as(usize, D);
    const c0 = [4]f32{ b_hc0_f32[0], b_hc0_f32[1], b_hc0_f32[2], b_hc0_f32[3] };
    const s_hp = 0.5 * (sigAlgF32(c0[0]) + sigAlgF32(c0[1]) + sigAlgF32(c0[2]) + sigAlgF32(c0[3]));
    const qd = D >> 2;
    var dhp_s: f32 = 0.0;
    if (bt < T) {
        const rstd = rstd0_f32[bt];
        var gx: f32 = 0.0;
        var k: u32 = lane;
        while (k < qd) : (k += 32) {
            const idx = row_off + @as(usize, k) * 4;
            gx += qDot(ldQuat(dXn_f32, idx), qScale(ldQuat(X4_0_f32, idx), s_hp));
        }
        const mgx = warpSumF32(gx) * rstd * rstd * rcpExactF32(@as(f32, @floatFromInt(D)));
        k = lane;
        while (k < qd) : (k += 32) {
            const idx = row_off + @as(usize, k) * 4;
            const x = ldQuat(X4_0_f32, idx);
            const du = qRmsNormBwd(ldQuat(dXn_f32, idx), qScale(x, s_hp), rstd, mgx);
            dhp_s += qDot(du, x);
            const dx4 = ldQuat4(dX4_0_f32, idx, td);
            stQuat(out_dX_emb_f32, idx, qAdd(qAdd(qAdd(dx4[0], dx4[1]), qAdd(dx4[2], dx4[3])), qScale(du, s_hp)));
        }
    }
    const sm_ptr = smemPtrU32(&sm_hc_red);
    const ws = warpSumF32(dhp_s);
    if (lane == 0) stSharedF32(sm_ptr, warp, ws);
    barSync();
    if (tid == 0) {
        const acc = smSum4(sm_ptr, 0, 1);
        inline for (0..4) |s| redAddGlobalF32(@intFromPtr(out_gb0_f32 + s), acc * 0.5 * sigAlgDerivF32(c0[s]));
    }
}

var sm_de_tile: [32 * 256]f32 align(16) addrspace(.shared) = undefined;

export fn embed_grad_tile_f32(
    dX0_f32: [*]addrspace(.global) const f32,
    seq_i16: [*]addrspace(.global) const i16,
    out_partial_dE_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    chunk_toks: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const d_col = ctaidX() * 256 + tid;
    if (d_col >= D) return;
    const ec = ctaidY();
    const v_base: i32 = @intCast(ctaidZ() * 32);
    const t_start = ec * chunk_toks;
    if (t_start >= T) return;
    const t_end = @min(T, t_start + chunk_toks);

    const sm_ptr = smemPtrU32(&sm_de_tile);
    inline for (0..32) |vr| stSharedF32(sm_ptr, @as(u32, @intCast(vr)) * 256 + tid, 0.0);

    const d_usz: usize = D;
    var t: u32 = t_start;
    while (t < t_end) : (t += 1) {
        const v_rel: i32 = @as(i32, seq_i16[t]) - v_base;
        if (v_rel >= 0 and v_rel < 32) {
            const idx = @as(u32, @intCast(v_rel)) * 256 + tid;
            stSharedF32(sm_ptr, idx, ldSharedF32(sm_ptr, idx) + dX0_f32[@as(usize, t) * d_usz + @as(usize, d_col)]);
        }
    }

    const part_base = (@as(usize, ec) * 256 + @as(usize, @intCast(v_base))) * d_usz + @as(usize, d_col);
    inline for (0..32) |vr| {
        out_partial_dE_f32[part_base + vr * d_usz] = ldSharedF32(sm_ptr, @as(u32, @intCast(vr)) * 256 + tid);
    }
}

export fn reduce_rows_add_f32(partial_f32: [*]addrspace(.global) const f32, inout_dst_f32: [*]addrspace(.global) f32, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
    const col = ctaidX() * blockDimX() + tidX();
    if (col >= cols) return;
    var acc: f32 = 0.0;
    var r: u32 = 0;
    while (r < rows) : (r += 1) acc += partial_f32[@as(usize, r) * @as(usize, cols) + @as(usize, col)];
    inout_dst_f32[col] += acc;
}

var sm_bout_red: [4 * 256]f32 align(16) addrspace(.shared) = undefined;

export fn born_cayley_ce_fwd_bwd(scores_f32: [*]addrspace(.global) f32, b_out_f32: [*]addrspace(.global) const f32, tgt_i32: [*]addrspace(.global) const i32, out_loss_nats_f32: [*]addrspace(.global) f32, out_dScores_bf16: ?[*]addrspace(.global) u16, out_gb_out_f32: ?[*]addrspace(.global) f32, T: u32, C: u32, n_heads: u32, compute_grad: u32, w1: f32, w2: f32, w3: f32) callconv(.nvptx_kernel) void {
    const warp = tidX() >> 5;
    const lane = tidX() & 31;
    const idx = ctaidX() * 4 + warp;
    const bt: u32 = if (n_heads == 4) (idx >> 2) else idx;
    const h: u32 = if (n_heads == 4) (idx & 3) else 0;
    const base = (@as(usize, bt) * @as(usize, n_heads) + @as(usize, h)) * 256 + @as(usize, lane) * 8;
    var g: [8]f32 = @splat(0.0);

    if (idx < T * n_heads) {
        const s0 = qAdd(ldQuat(scores_f32, base), ldQuat(b_out_f32, @as(usize, lane) * 8));
        const s1 = qAdd(ldQuat(scores_f32, base + 4), ldQuat(b_out_f32, @as(usize, lane) * 8 + 4));
        if (compute_grad == 0) {
            stQuat(scores_f32, base, s0);
            stQuat(scores_f32, base + 4, s1);
        }
        var y: i32 = if ((bt % C) + h < C) tgt_i32[bt + h] else -1;
        if (y >= 0) {
            var s_i: u32 = 0;
            while (s_i <= h) : (s_i += 1) if (tgt_i32[bt + s_i] < 0 or tgt_i32[bt + s_i] >= 256) {
                y = -1;
                break;
            };
        }
        const w_h: f32 = if (h == 0) 1.0 else if (h == 1) w1 else if (h == 2) w2 else w3;
        if (y < 0 or y >= 256 or w_h == 0.0) {
            if (h == 0 and lane == 0) out_loss_nats_f32[bt] = 0.0;
            if (compute_grad != 0) if (out_dScores_bf16) |ds| {
                const zq = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
                stQuatBf16(ds, base, zq);
                stQuatBf16(ds, base + 4, zq);
            };
        } else {
            const sc8 = [8]f32{ s0.r, s0.x, s0.y, s0.z, s1.r, s1.x, s1.y, s1.z };
            var e: [8]f32 = undefined;
            var ih: [8]f32 = undefined;
            var local_sum: f32 = 0.0;
            inline for (0..8) |k| {
                const z = 0.25 * sc8[k];
                const hv = sqrtExactF32(fmaF32(z, z, 1.0));
                const phi = if (z >= 0.0) (z + hv) else rcpExactF32(hv - z);
                const p2 = phi * phi;
                e[k] = p2 * p2;
                ih[k] = rcpExactF32(hv);
                local_sum += e[k];
            }
            const row_sum = warpSumF32(local_sum);
            const y_u32: u32 = @intCast(y);
            if (h == 0 and (y_u32 >> 3) == lane) {
                var ey: f32 = 0.0;
                inline for (0..8) |k| if ((y_u32 & 7) == k) {
                    ey = e[k];
                };
                out_loss_nats_f32[bt] = LN_2 * (log2ApproxF32(row_sum) - log2ApproxF32(ey));
            }
            if (compute_grad != 0) if (out_dScores_bf16) |ds| {
                const inv_sum = rcpExactF32(row_sum);
                inline for (0..8) |k| g[k] = w_h * ih[k] * fmaF32(e[k], inv_sum, if (lane * 8 + @as(u32, @intCast(k)) == y_u32) -1.0 else 0.0);
                stQuatBf16(ds, base, .{ .r = g[0], .x = g[1], .y = g[2], .z = g[3] });
                stQuatBf16(ds, base + 4, .{ .r = g[4], .x = g[5], .y = g[6], .z = g[7] });
            };
        }
    }
    if (compute_grad != 0) if (out_gb_out_f32) |gbo| {
        const sm_ptr = smemPtrU32(&sm_bout_red);
        inline for (0..8) |k| stSharedF32(sm_ptr, warp * 256 + lane * 8 + @as(u32, @intCast(k)), g[k]);
        barSync();
        if (warp == 0) {
            var acc: [8]f32 = undefined;
            inline for (0..8) |k| acc[k] = smSum4(sm_ptr, lane * 8 + @as(u32, @intCast(k)), 256);
            redAddQuat(@intFromPtr(gbo + @as(usize, lane) * 8), .{ .r = acc[0], .x = acc[1], .y = acc[2], .z = acc[3] });
            redAddQuat(@intFromPtr(gbo + @as(usize, lane) * 8 + 4), .{ .r = acc[4], .x = acc[5], .y = acc[6], .z = acc[7] });
        }
    };
}

/// Expands `E_bf16[256, D]` into 4 orthonormal Hamilton frames `[1, -i, -j, -k] * E` (`[1024, D]`, 0 extra params).
export fn hamilton_e_expand_bf16(E_bf16: [*]addrspace(.global) const u16, out_E4_bf16: [*]addrspace(.global) u16, D: u32) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= 256 * qd) return;
    const v = idx / qd;
    const k = idx - v * qd;
    const d_u: usize = D;
    const off: usize = @as(usize, v) * d_u + 4 * @as(usize, k);
    const s256: usize = 256 * d_u;
    const q = ldQuatBf16(E_bf16, off);
    stQuatBf16(out_E4_bf16, off, q);
    stQuatBf16(out_E4_bf16, s256 + off, .{ .r = q.x, .x = -q.r, .y = q.z, .z = -q.y });
    stQuatBf16(out_E4_bf16, 2 * s256 + off, .{ .r = q.y, .x = -q.z, .y = -q.r, .z = q.x });
    stQuatBf16(out_E4_bf16, 3 * s256 + off, .{ .r = q.z, .x = q.y, .y = -q.x, .z = -q.r });
}

/// Exact adjoint of `hamilton_e_expand_bf16`: folds `dE4_f32[1024, D]` into `inout_dE_f32[256, D]`.
export fn hamilton_de_fold_f32(dE4_f32: [*]addrspace(.global) const f32, inout_dE_f32: [*]addrspace(.global) f32, D: u32) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= 256 * qd) return;
    const v = idx / qd;
    const k = idx - v * qd;
    const d_u: usize = D;
    const off: usize = @as(usize, v) * d_u + 4 * @as(usize, k);
    const s256: usize = 256 * d_u;
    const g1 = ldQuat(dE4_f32, s256 + off);
    const g2 = ldQuat(dE4_f32, 2 * s256 + off);
    const g3 = ldQuat(dE4_f32, 3 * s256 + off);
    const acc = qAdd(qAdd(ldQuat(inout_dE_f32, off), ldQuat(dE4_f32, off)), .{
        .r = -g1.x - g2.y - g3.z,
        .x = g1.r + g2.z - g3.y,
        .y = -g1.z + g2.r + g3.x,
        .z = g1.y - g2.x + g3.r,
    });
    stQuat(inout_dE_f32, off, acc);
}

inline fn readoutZHat(z0: Quat) struct { zh: Quat, r: f32 } {
    const z = Quat{ .r = 1.0 + z0.r, .x = z0.x, .y = z0.y, .z = z0.z };
    const r = rsqrtExactF32(fmaF32(z.r, z.r, fmaF32(z.x, z.x, fmaF32(z.y, z.y, fmaF32(z.z, z.z, 1.0)))));
    return .{ .zh = .{ .r = z.r * r, .x = z.x * r, .y = z.y * r, .z = z.z * r }, .r = r };
}

inline fn readoutGateBwd(z0: Quat, y: Quat, dyg: Quat) struct { dy: Quat, dz: Quat } {
    const z = readoutZHat(z0);
    const dzh = qMul(qConj(y), dyg);
    return .{ .dy = qMul(dyg, qConj(z.zh)), .dz = qRmsNormBwd(dzh, z.zh, z.r, qDot(dzh, z.zh)) };
}

inline fn qgluFwdQ(z: Quat, u: Quat) Quat {
    return qMul(u, qScale(z, 0.25 * (1.0 + z.r * rsqrtExactF32(1.0 + quatNormSq(z)))));
}

inline fn qgluBwdQ(z: Quat, u: Quat, dh: Quat) struct { h: Quat, dz: Quat, du: Quat } {
    const r = rsqrtExactF32(1.0 + quatNormSq(z));
    const s = 0.25 * (1.0 + z.r * r);
    const psi = qScale(z, s);
    const dpsi = qMul(qConj(u), dh);
    const alpha = 0.25 * qDot(dpsi, z) * r;
    const beta = -alpha * z.r * r * r;
    return .{
        .h = qMul(u, psi),
        .du = qMul(dh, qConj(psi)),
        .dz = .{
            .r = fmaF32(s, dpsi.r, fmaF32(beta, z.r, alpha)),
            .x = fmaF32(s, dpsi.x, beta * z.x),
            .y = fmaF32(s, dpsi.y, beta * z.y),
            .z = fmaF32(s, dpsi.z, beta * z.z),
        },
    };
}

/// `0D` Klein-ball half-space Quaternionic GLU on fused `GU_bf16[T, 2D]`: `out_H = bf16(((1 + z_r / sqrt(1 + |z|^2)) / 4) * (u *_{H} z))`.
export fn qglu_fwd_bf16(GU_bf16: [*]addrspace(.global) const u16, out_H_bf16: [*]addrspace(.global) u16, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const d_u: usize = D;
    const gu_off: usize = @as(usize, t) * (2 * d_u) + 4 * @as(usize, k);
    stQuatBf16(out_H_bf16, @as(usize, t) * d_u + 4 * @as(usize, k), qgluFwdQ(ldQuatBf16(GU_bf16, gu_off), ldQuatBf16(GU_bf16, gu_off + d_u)));
}

/// Exact adjoint of `qglu_fwd_bf16`: writes fused `dGU_bf16[T, 2D]` and rematerializes `out_H_bf16[T, D]`.
export fn qglu_bwd_bf16(
    dH_f32: [*]addrspace(.global) const f32,
    GU_bf16: [*]addrspace(.global) const u16,
    out_dGU_bf16: [*]addrspace(.global) u16,
    out_H_bf16: [*]addrspace(.global) u16,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const d_u: usize = D;
    const h_off: usize = @as(usize, t) * d_u + 4 * @as(usize, k);
    const gu_off: usize = @as(usize, t) * (2 * d_u) + 4 * @as(usize, k);
    const bw = qgluBwdQ(ldQuatBf16(GU_bf16, gu_off), ldQuatBf16(GU_bf16, gu_off + d_u), ldQuat(dH_f32, h_off));
    stQuatBf16(out_H_bf16, h_off, bw.h);
    stQuatBf16(out_dGU_bf16, gu_off, bw.dz);
    stQuatBf16(out_dGU_bf16, gu_off + d_u, bw.du);
}

inline fn ldWin6Gpu(win_f32: [*]addrspace(.global) const f32, b: u32) u64 {
    var w: u64 = 0;
    inline for (0..6) |i| w = (w << 8) | @as(u64, @as(u32, @intFromFloat(fmaF32(win_f32[@as(usize, b) * 6 + i], 256.0, 0.5))) & 0xFF);
    return w;
}
inline fn s2dWindow(seq_i16: [*]addrspace(.global) const i16, win_f32: [*]addrspace(.global) const f32, t_idx: u32, C: u32) u64 {
    const b = t_idx / C;
    const pos = t_idx - b * C;
    var win: u64 = if (pos < 6) ldWin6Gpu(win_f32, b) else 0;
    var p: u32 = if (pos >= 5) pos - 5 else 0;
    while (p <= pos) : (p += 1) {
        const s = seq_i16[b * C + p];
        win = (win << 8) | @as(u64, if (s >= 0 and s < 256) @intCast(s) else 0);
    }
    return win;
}
export fn sparse_2d_advance_win(seq_i16: [*]addrspace(.global) const i16, win_f32: [*]addrspace(.global) f32, B: u32, C: u32) callconv(.nvptx_kernel) void {
    const b = ctaidX() * 256 + tidX();
    if (b >= B) return;
    const w = s2dWindow(seq_i16, win_f32, b * C + C - 1, C);
    inline for (0..6) |i| win_f32[@as(usize, b) * 6 + i] = @as(f32, @floatFromInt((w >> @intCast((5 - i) * 8)) & 0xFF)) * (1.0 / 256.0);
}
inline fn s2dHash(win: u64, bk: u32, mask: u32) u32 {
    const n_b: u32 = switch (bk) {
        0 => 2,
        1 => 3,
        2 => 4,
        else => 6,
    };
    const seed: u64 = switch (bk) {
        0 => 0x9E37_79B9_7F4A_7C15,
        1 => 0xBF58_476D_1CE4_E5B9,
        2 => 0x94D0_49BB_1331_11EB,
        else => 0xD6E8_FEB8_6659_FD93,
    };
    var h: u64 = ((win << @intCast((8 - n_b) * 8)) ^ seed) *% 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 30;
    h *%= 0xBF58_476D_1CE4_E5B9;
    return @as(u32, @truncate(h ^ (h >> 27))) & mask;
}
inline fn s2dRows(seq_i16: [*]addrspace(.global) const i16, win_f32: [*]addrspace(.global) const f32, idx: u32, T: u32, C: u32, qds: u32, mask: u32) [4]u32 {
    const lane = tidX() & 31;
    const grp: u32 = if ((qds & 31) == 0) 32 else if ((qds & (qds - 1)) == 0) qds else 1;
    var r: [4]u32 = .{ 0, 0, 0, 0 };
    if ((lane & (grp - 1)) == 0) {
        const t = idx / qds;
        if (t < T) {
            const win = s2dWindow(seq_i16, win_f32, t, C);
            inline for (0..4) |bk| r[bk] = s2dHash(win, bk, mask);
        }
    }
    if (grp > 1) {
        const src = lane & ~(grp - 1);
        inline for (0..4) |bk| r[bk] = @bitCast(shflIdxF32(@bitCast(r[bk]), src));
    }
    return r;
}
inline fn s2dGatherRows(M_s: [*]addrspace(.global) const f32, rows: [4]u32, ds_u: usize, k: u32) struct { k: Quat, v: Quat } {
    var kv_k = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    var kv_v = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    inline for (0..4) |bk| {
        const roff = @as(usize, rows[bk]) * (2 * ds_u) + 4 * @as(usize, k);
        kv_k = qAdd(kv_k, qScale(ldQuat(M_s, roff), 0.5));
        kv_v = qAdd(kv_v, qScale(ldQuat(M_s, roff + ds_u), 0.5));
    }
    return .{ .k = kv_k, .v = kv_v };
}
inline fn redAddQuat(base: u64, q: Quat) void {
    redAddGlobalF32(base, q.r);
    redAddGlobalF32(base + 4, q.x);
    redAddGlobalF32(base + 8, q.y);
    redAddGlobalF32(base + 12, q.z);
}
export fn sparse_2d_fwd_bf16(seq_i16: [*]addrspace(.global) const i16, win_f32: [*]addrspace(.global) const f32, Q_bf16: [*]addrspace(.global) const u16, M_s_f32: [*]addrspace(.global) const f32, out_V_bf16: [*]addrspace(.global) u16, T: u32, C: u32, d_s: u32, s_mask: u32) callconv(.nvptx_kernel) void {
    const qds = d_s >> 2;
    if (qds == 0) return;
    const idx = ctaidX() * 256 + tidX();
    const rows = s2dRows(seq_i16, win_f32, idx, T, C, qds, s_mask);
    if (idx >= T * qds) return;
    const t = idx / qds;
    const k = idx - t * qds;
    const ds_u: usize = d_s;
    const g = s2dGatherRows(M_s_f32, rows, ds_u, k);
    const off = @as(usize, t) * ds_u + 4 * @as(usize, k);
    stQuatBf16(out_V_bf16, off, qgluFwdQ(qMul(qConj(ldQuatBf16(Q_bf16, off)), g.k), g.v));
}
export fn sparse_2d_bwd_f32(seq_i16: [*]addrspace(.global) const i16, win_f32: [*]addrspace(.global) const f32, Q_bf16: [*]addrspace(.global) const u16, M_s_f32: [*]addrspace(.global) const f32, dV_f32: [*]addrspace(.global) const f32, out_dQ_bf16: [*]addrspace(.global) u16, out_V_bf16: [*]addrspace(.global) u16, gM_s_f32: [*]addrspace(.global) f32, out_dirty_u8: [*]addrspace(.global) u8, T: u32, C: u32, d_s: u32, s_mask: u32) callconv(.nvptx_kernel) void {
    const qds = d_s >> 2;
    if (qds == 0) return;
    const idx = ctaidX() * 256 + tidX();
    const rows = s2dRows(seq_i16, win_f32, idx, T, C, qds, s_mask);
    if (idx >= T * qds) return;
    const t = idx / qds;
    const k = idx - t * qds;
    const ds_u: usize = d_s;
    const g = s2dGatherRows(M_s_f32, rows, ds_u, k);
    const off = @as(usize, t) * ds_u + 4 * @as(usize, k);
    const q = ldQuatBf16(Q_bf16, off);
    const bw = qgluBwdQ(qMul(qConj(q), g.k), g.v, ldQuat(dV_f32, off));
    stQuatBf16(out_V_bf16, off, bw.h);
    stQuatBf16(out_dQ_bf16, off, qMul(g.k, qConj(bw.dz)));
    const dv = qScale(bw.du, 0.5);
    const dk = qScale(qMul(q, bw.dz), 0.5);
    if (k == 0) inline for (0..4) |bk| {
        out_dirty_u8[rows[bk]] = 1;
    };
    inline for (0..4) |bk| {
        const roff = @as(usize, rows[bk]) * (2 * ds_u) + 4 * @as(usize, k);
        redAddQuat(@intFromPtr(gM_s_f32 + roff), dk);
        redAddQuat(@intFromPtr(gM_s_f32 + roff + ds_u), dv);
    }
}

inline fn qfirLoadHist(Xn_bf16: [*]addrspace(.global) const u16, H_prev_f32: [*]addrspace(.global) const f32, base_t: usize, hbase: usize, pos0: u32, d_u: usize, k4: usize) [3]Quat {
    return if (pos0 == 0)
        .{ ldQuat(H_prev_f32, hbase), ldQuat(H_prev_f32, hbase + d_u), ldQuat(H_prev_f32, hbase + 2 * d_u) }
    else
        .{ ldQuatBf16(Xn_bf16, (base_t + @as(usize, pos0 - 3)) * d_u + k4), ldQuatBf16(Xn_bf16, (base_t + @as(usize, pos0 - 2)) * d_u + k4), ldQuatBf16(Xn_bf16, (base_t + @as(usize, pos0 - 1)) * d_u + k4) };
}

export fn qfir_fwd_bf16(Xn_bf16: [*]addrspace(.global) const u16, H_prev_f32: [*]addrspace(.global) const f32, H_out_f32: [*]addrspace(.global) f32, W_fir_f32: [*]addrspace(.global) const f32, out_Xfir_bf16: [*]addrspace(.global) u16, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const k = ctaidX() * 32 + tidX();
    const b = ctaidY();
    const pos0 = ctaidZ() * 16;
    if (k >= (D >> 2) or b >= B or pos0 >= C) return;
    const d_u: usize = D;
    const k4: usize = 4 * @as(usize, k);
    var c: [4]Quat = undefined;
    inline for (0..4) |tau| c[tau] = ldQuat(W_fir_f32, tau * d_u + k4);
    const hbase = @as(usize, b) * 3 * d_u + k4;
    const base_t: usize = @as(usize, b) * @as(usize, C);
    var h = qfirLoadHist(Xn_bf16, H_prev_f32, base_t, hbase, pos0, d_u, k4);
    const pos_end: u32 = @min(C, pos0 + 16);
    for (pos0..pos_end) |pos| {
        const off = (base_t + pos) * d_u + k4;
        const xn = ldQuatBf16(Xn_bf16, off);
        stQuatBf16(out_Xfir_bf16, off, qAdd(qAdd(qMul(c[0], xn), qMul(c[1], h[2])), qAdd(qMul(c[2], h[1]), qMul(c[3], h[0]))));
        h = .{ h[1], h[2], xn };
    }
    if (pos_end == C) inline for (0..3) |j| stQuat(H_out_f32, hbase + j * d_u, h[j]);
}

export fn qfir_bwd_f32(dXfir_f32: [*]addrspace(.global) const f32, Xn_bf16: [*]addrspace(.global) const u16, H_prev_f32: [*]addrspace(.global) const f32, W_fir_f32: [*]addrspace(.global) const f32, out_dXn_f32: [*]addrspace(.global) f32, gW_fir_f32: [*]addrspace(.global) f32, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const k = ctaidX() * 32 + tidX();
    const b = ctaidY();
    const pos0 = ctaidZ() * 16;
    if (k >= (D >> 2) or b >= B or pos0 >= C) return;
    const d_u: usize = D;
    const k4: usize = 4 * @as(usize, k);
    var cc: [4]Quat = undefined;
    inline for (0..4) |tau| cc[tau] = qConj(ldQuat(W_fir_f32, tau * d_u + k4));
    const hbase = @as(usize, b) * 3 * d_u + k4;
    const base_t: usize = @as(usize, b) * @as(usize, C);
    var h = qfirLoadHist(Xn_bf16, H_prev_f32, base_t, hbase, pos0, d_u, k4);
    const zq = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    var dy: [3]Quat = .{
        ldQuat(dXfir_f32, (base_t + @as(usize, pos0)) * d_u + k4),
        if (pos0 + 1 < C) ldQuat(dXfir_f32, (base_t + @as(usize, pos0 + 1)) * d_u + k4) else zq,
        if (pos0 + 2 < C) ldQuat(dXfir_f32, (base_t + @as(usize, pos0 + 2)) * d_u + k4) else zq,
    };
    var dc: [4]Quat = @splat(zq);
    for (pos0..@min(C, pos0 + 16)) |pos| {
        const off = (base_t + pos) * d_u + k4;
        const dy3 = if (pos + 3 < C) ldQuat(dXfir_f32, (base_t + pos + 3) * d_u + k4) else zq;
        const xn = ldQuatBf16(Xn_bf16, off);
        stQuat(out_dXn_f32, off, qAdd(qAdd(qMul(cc[0], dy[0]), qMul(cc[1], dy[1])), qAdd(qMul(cc[2], dy[2]), qMul(cc[3], dy3))));
        dc[0] = qAdd(dc[0], qMul(dy[0], qConj(xn)));
        dc[1] = qAdd(dc[1], qMul(dy[0], qConj(h[2])));
        dc[2] = qAdd(dc[2], qMul(dy[0], qConj(h[1])));
        dc[3] = qAdd(dc[3], qMul(dy[0], qConj(h[0])));
        h = .{ h[1], h[2], xn };
        dy = .{ dy[1], dy[2], dy3 };
    }
    inline for (0..4) |tau| redAddQuat(@intFromPtr(gW_fir_f32 + tau * d_u + k4), dc[tau]);
}

inline fn q2dTokCoords(th: u32, B: u32, C: u32) struct { h: u32, t_tok: u32 } {
    const bh: u32 = th / C;
    const h: u32 = bh / B;
    return .{ .h = h, .t_tok = (bh - h * B) * C + (th - bh * C) };
}

inline fn q2dProjOffs(th: u32, B: u32, C: u32, H: u32, D_h: u32, M_h: u32, P_stride: u32) struct {
    h_u: usize,
    t_tok: usize,
    D: u32,
    hm: u32,
    wg_rows: u32,
    dh_off: usize,
    a_off: usize,
    q_off: usize,
    g_off: usize,
    d_off: usize,
    p_base: usize,
    u_base: usize,
    m_base: usize,
} {
    const tc = q2dTokCoords(th, B, C);
    const D: u32 = H * D_h;
    const hm: u32 = H * M_h;
    const h_u: usize = tc.h;
    const m_u: usize = M_h;
    const wg_rows: u32 = ((H + 7) / 8) * 8;
    const p2d: usize = 2 * @as(usize, D);
    return .{
        .h_u = h_u,
        .t_tok = tc.t_tok,
        .D = D,
        .hm = hm,
        .wg_rows = wg_rows,
        .dh_off = h_u * @as(usize, D_h),
        .a_off = p2d + h_u * m_u,
        .q_off = p2d + @as(usize, hm) + h_u * m_u,
        .g_off = p2d + 2 * @as(usize, hm) + h_u,
        .d_off = p2d + 2 * @as(usize, hm) + @as(usize, wg_rows) + h_u * m_u,
        .p_base = @as(usize, tc.t_tok) * @as(usize, P_stride),
        .u_base = @as(usize, th) * @as(usize, D_h),
        .m_base = @as(usize, th) * m_u,
    };
}

/// Fused 2D head-major -> token-major gather + right-hand quaternion readout `Y * z_hat` (`128-bit` coalesced).
export fn q2d_readout_fwd(
    Y_head_f32: [*]addrspace(.global) const f32,
    Z_f32: [*]addrspace(.global) const f32,
    out_Y_raw_f32: [*]addrspace(.global) f32,
    out_Y_bf16: [*]addrspace(.global) u16,
    T_h: u32,
    D_h: u32,
    H: u32,
    B: u32,
    C: u32,
) callconv(.nvptx_kernel) void {
    const qd_h: u32 = D_h >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T_h * qd_h) return;
    const th = idx / qd_h;
    const k = idx - th * qd_h;
    const tc = q2dTokCoords(th, B, C);
    const i_base: usize = @as(usize, tc.t_tok) * @as(usize, H * D_h) + @as(usize, tc.h) * @as(usize, D_h) + 4 * @as(usize, k);
    const yq = ldQuat(Y_head_f32, @as(usize, th) * @as(usize, D_h) + 4 * @as(usize, k));
    stQuat(out_Y_raw_f32, i_base, yq);
    stQuatBf16(out_Y_bf16, i_base, qMul(yq, readoutZHat(ldQuat(Z_f32, i_base)).zh));
}

/// Fused 2D right-hand quaternion readout backward + token-major -> head-major scatter (`128-bit` coalesced).
export fn q2d_readout_bwd(
    dY_f32: [*]addrspace(.global) const f32,
    Y_raw_f32: [*]addrspace(.global) const f32,
    Z_f32: [*]addrspace(.global) const f32,
    out_dY_head: [*]addrspace(.global) f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    T_h: u32,
    D_h: u32,
    H: u32,
    B: u32,
    C: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const qd_h: u32 = D_h >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T_h * qd_h) return;
    const th = idx / qd_h;
    const k = idx - th * qd_h;
    const tc = q2dTokCoords(th, B, C);
    const D: usize = @as(usize, H) * @as(usize, D_h);
    const h_off: usize = @as(usize, tc.h) * @as(usize, D_h) + 4 * @as(usize, k);
    const i_base: usize = @as(usize, tc.t_tok) * D + h_off;
    const rg = readoutGateBwd(ldQuat(Z_f32, i_base), ldQuat(Y_raw_f32, i_base), ldQuat(dY_f32, i_base));
    stQuatBf16(out_dP_bf16, @as(usize, tc.t_tok) * @as(usize, P_stride) + D + h_off, rg.dz);
    const th_pair: usize = @as(usize, ((th & ~@as(u32, 31)) << 1) | (th & 31));
    stQuat(out_dY_head, th_pair * @as(usize, D_h) + 4 * @as(usize, k), rg.dy);
}

// =============================================================================
// 2. 1D Quaternion Cayley CTA-Fused Kernels (2) — `SU(2)` at `g = 0`
// =============================================================================

var sm_q1d: [8 * 2 * 4 * 32]f32 align(16) addrspace(.shared) = undefined;

inline fn stSm1dQ(sm: u32, w: u32, slot: u32, lane: u32, q: Quat) void {
    const base = ((w * 2 + slot) * 4) * 32 + lane;
    stSharedF32(sm, base, q.r);
    stSharedF32(sm, base + 32, q.x);
    stSharedF32(sm, base + 64, q.y);
    stSharedF32(sm, base + 96, q.z);
}
inline fn ldSm1dQ(sm: u32, w: u32, slot: u32, lane: u32) Quat {
    const base = ((w * 2 + slot) * 4) * 32 + lane;
    return .{ .r = ldSharedF32(sm, base), .x = ldSharedF32(sm, base + 32), .y = ldSharedF32(sm, base + 64), .z = ldSharedF32(sm, base + 96) };
}
inline fn ld1dBg(bg_f32: [*]addrspace(.global) const f32, qd: u32, k: u32) Quat {
    return .{ .r = bg_f32[k], .x = bg_f32[qd + k], .y = bg_f32[2 * qd + k], .z = bg_f32[3 * qd + k] };
}
inline fn ld1dGate(UG_f32: [*]addrspace(.global) const f32, ug: usize, d_usz: usize, qd: u32, k: u32, bg: Quat) Quat {
    return .{
        .r = UG_f32[ug + d_usz + k] + bg.r,
        .x = UG_f32[ug + d_usz + qd + k] + bg.x,
        .y = UG_f32[ug + d_usz + 2 * qd + k] + bg.y,
        .z = UG_f32[ug + d_usz + 3 * qd + k] + bg.z,
    };
}
export fn quat_1d_fwd_fused(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    out_H_f32: [*]addrspace(.global) f32,
    out_Yb_bf16: [*]addrspace(.global) u16,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const qd = D >> 2;
    const k = ctaidX() * 32 + lane;
    const b = ctaidY();
    const active = k < qd;
    const d_usz: usize = D;
    const bg: Quat = if (active) ld1dBg(bg_f32, qd, k) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
    const h_off = @as(usize, b) * d_usz + 4 * @as(usize, k);
    const t0_b = @as(usize, b) * @as(usize, C);
    const sm = smemPtrU32(&sm_q1d);
    var h_carry: Quat = if (warp == 0 and active) ldQuat(h_state, h_off) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };

    var tc0: u32 = 0;
    while (tc0 < n_tc) : (tc0 += 8) {
        const tc = tc0 + warp;
        const cnt = @min(@as(u32, 8), n_tc - tc0);
        const t_start = tc * C1D_CH;
        const t_end = @min(t_start + C1D_CH, C);
        if (n_tc > 1) {
            if (active and tc < n_tc) {
                var a = Quat{ .r = 1, .x = 0, .y = 0, .z = 0 };
                var bb = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
                var t_loc = t_start;
                while (t_loc < t_end) : (t_loc += 1) {
                    const ug = (t0_b + t_loc) * 3 * d_usz;
                    const gv = ld1dGate(UG_f32, ug, d_usz, qd, k, bg);
                    const m = quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                    a = qMul(m.mu, a);
                    bb = qMulAdd(m.mu, bb, qMul(m.gamma, ldQuat(UG_f32, ug + 4 * k)));
                }
                stSm1dQ(sm, warp, 0, lane, a);
                stSm1dQ(sm, warp, 1, lane, bb);
            }
            barSync();
            if (warp == 0 and active) {
                var w: u32 = 0;
                while (w < cnt) : (w += 1) {
                    const a = ldSm1dQ(sm, w, 0, lane);
                    const bb = ldSm1dQ(sm, w, 1, lane);
                    stSm1dQ(sm, w, 0, lane, h_carry);
                    h_carry = qMulAdd(a, h_carry, bb);
                }
            }
            barSync();
        }
        if (active and tc < n_tc) {
            var h = if (n_tc > 1) ldSm1dQ(sm, warp, 0, lane) else h_carry;
            var t_loc = t_start;
            while (t_loc < t_end) : (t_loc += 1) {
                const t = t0_b + t_loc;
                const ug = t * 3 * d_usz;
                const gv = ld1dGate(UG_f32, ug, d_usz, qd, k, bg);
                const m = quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                h = qMulAdd(m.mu, h, qMul(m.gamma, ldQuat(UG_f32, ug + 4 * k)));
                const o_t = t * d_usz + 4 * @as(usize, k);
                stQuat(out_H_f32, o_t, h);
                stQuatBf16(out_Yb_bf16, o_t, qMul(h, readoutZHat(ldQuat(UG_f32, ug + 2 * d_usz + 4 * k)).zh));
            }
            if (n_tc == 1) h_carry = h;
        }
        if (tc0 + 8 < n_tc) barSync();
    }
    if (warp == 0 and active) stQuat(h_state, h_off, h_carry);
}

export fn quat_1d_bwd_fused(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) const f32,
    h_init: [*]addrspace(.global) const f32,
    inout_dY_f32: [*]addrspace(.global) f32,
    out_dUG_bf16: [*]addrspace(.global) u16,
    inout_grad_bg: [*]addrspace(.global) f32,
    out_dh0: ?[*]addrspace(.global) f32,
    out_K_bf16: ?[*]addrspace(.global) u16,
    out_P_f32: ?[*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const qd = D >> 2;
    const k = ctaidX() * 32 + lane;
    const b = ctaidY();
    const active = k < qd;
    const d_usz: usize = D;
    const bg: Quat = if (active) ld1dBg(bg_f32, qd, k) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
    const b_off = @as(usize, b) * d_usz + 4 * @as(usize, k);
    const t0_b = @as(usize, b) * @as(usize, C);
    const sm = smemPtrU32(&sm_q1d);
    const n_warps = blockDimX() >> 5;
    var c_carry = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    var s_carry = Quat{ .r = 1, .x = 0, .y = 0, .z = 0 };
    var sum_db = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };

    var m_tile: u32 = (n_tc + 7) >> 3;
    while (m_tile > 0) {
        m_tile -= 1;
        const tc0 = m_tile * 8;
        const tc = tc0 + warp;
        const cnt = @min(@as(u32, 8), n_tc - tc0);
        const t_start = tc * C1D_CH;
        const t_end = @min(t_start + C1D_CH, C);
        if (n_tc > 1) {
            if (active and tc < n_tc) {
                var a = Quat{ .r = 1, .x = 0, .y = 0, .z = 0 };
                var bb = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
                var t_loc = t_end;
                while (t_loc > t_start) {
                    t_loc -= 1;
                    const t = t0_b + t_loc;
                    const ug = t * 3 * d_usz;
                    const y_off = t * d_usz + 4 * @as(usize, k);
                    const z_off = ug + 2 * d_usz + 4 * @as(usize, k);
                    const rg = readoutGateBwd(ldQuat(UG_f32, z_off), ldQuat(H_f32, y_off), ldQuat(inout_dY_f32, y_off));
                    stQuat(inout_dY_f32, y_off, rg.dy);
                    stQuatBf16(out_dUG_bf16, z_off, rg.dz);
                    const gv = ld1dGate(UG_f32, ug, d_usz, qd, k, bg);
                    const cmu = qConj(quatCayleyMu(gv.r, gv.x, gv.y, gv.z).mu);
                    a = qMul(cmu, a);
                    bb = qMul(cmu, qAdd(bb, rg.dy));
                }
                stSm1dQ(sm, warp, 0, lane, a);
                stSm1dQ(sm, warp, 1, lane, bb);
            }
            barSync();
            if (warp == 0 and active) {
                var w = cnt;
                while (w > 0) {
                    w -= 1;
                    const a = ldSm1dQ(sm, w, 0, lane);
                    const bb = ldSm1dQ(sm, w, 1, lane);
                    stSm1dQ(sm, w, 0, lane, c_carry);
                    c_carry = qMulAdd(a, c_carry, bb);
                    if (out_P_f32 != null) {
                        stSm1dQ(sm, w, 1, lane, s_carry);
                        s_carry = qMul(s_carry, qConj(a));
                    }
                }
            }
            barSync();
        }
        if (active and tc < n_tc) {
            var carry = if (n_tc > 1) ldSm1dQ(sm, warp, 0, lane) else c_carry;
            var s_rtrl: Quat = if (n_tc > 1 and out_K_bf16 != null) ldSm1dQ(sm, warp, 1, lane) else s_carry;
            var t_loc = t_end;
            while (t_loc > t_start) {
                t_loc -= 1;
                const t = t0_b + t_loc;
                const ug = t * 3 * d_usz;
                const y_off = t * d_usz + 4 * @as(usize, k);
                const z_off = ug + 2 * d_usz + 4 * @as(usize, k);
                const dy_raw: Quat = if (n_tc > 1) ldQuat(inout_dY_f32, y_off) else blk: {
                    const rg = readoutGateBwd(ldQuat(UG_f32, z_off), ldQuat(H_f32, y_off), ldQuat(inout_dY_f32, y_off));
                    stQuatBf16(out_dUG_bf16, z_off, rg.dz);
                    break :blk rg.dy;
                };
                const u = ldQuat(UG_f32, ug + 4 * k);
                const gv = ld1dGate(UG_f32, ug, d_usz, qd, k, bg);
                const m = quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                if (out_K_bf16) |ok| {
                    stQuatBf16(ok, y_off, qMul(s_rtrl, m.gamma));
                    s_rtrl = qMul(s_rtrl, m.mu);
                }
                const gh = qAdd(dy_raw, carry);
                carry = qMul(qConj(m.mu), gh);
                stQuatBf16(out_dUG_bf16, ug + 4 * k, qMul(qConj(m.gamma), gh));
                const hp: Quat = if (t_loc > 0) ldQuat(H_f32, (t - 1) * d_usz + 4 * @as(usize, k)) else ldQuat(h_init, b_off);
                const dgm = qMul(gh, qConj(u));
                const dmu = qAdd(qMul(gh, qConj(hp)), qScale(dgm, m.r));
                const two_inv = 2.0 * m.inv;
                const dp_ex = fmaF32(dgm.r, two_inv * m.p, fmaF32(dgm.x, m.mu.x, fmaF32(dgm.y, m.mu.y, dgm.z * m.mu.z)));
                const d_inv = 2.0 * fmaF32(m.p, dmu.r, fmaF32(-gv.x, dmu.x, fmaF32(-gv.y, dmu.y, -(gv.z * dmu.z))));
                const two_den = -2.0 * (m.inv * m.inv) * d_inv;
                const db = Quat{
                    .r = 2.0 * gv.r * (fmaF32(two_inv, dmu.r, m.p * two_den) + dp_ex),
                    .x = fmaF32(-two_inv, dmu.x, gv.x * two_den),
                    .y = fmaF32(-two_inv, dmu.y, gv.y * two_den),
                    .z = fmaF32(-two_inv, dmu.z, gv.z * two_den),
                };
                out_dUG_bf16[ug + d_usz + k] = f32ToBf16Bits(db.r);
                out_dUG_bf16[ug + d_usz + qd + k] = f32ToBf16Bits(db.x);
                out_dUG_bf16[ug + d_usz + 2 * qd + k] = f32ToBf16Bits(db.y);
                out_dUG_bf16[ug + d_usz + 3 * qd + k] = f32ToBf16Bits(db.z);
                sum_db = qAdd(sum_db, db);
            }
            if (tc == 0) if (out_dh0) |dhp| stQuat(dhp, b_off, carry);
            if (n_tc == 1) s_carry = s_rtrl;
        }
        if (n_tc > 1) barSync();
    }
    var tot = sum_db;
    if (n_tc > 1) {
        if (active) stSm1dQ(sm, warp, 0, lane, sum_db);
        barSync();
        if (warp == 0 and active) {
            tot = ldSm1dQ(sm, 0, 0, lane);
            var w: u32 = 1;
            while (w < n_warps) : (w += 1) tot = qAdd(tot, ldSm1dQ(sm, w, 0, lane));
        }
    }
    if (warp == 0 and active) {
        if (out_P_f32) |op| stQuat(op, b_off, s_carry);
        redAddGlobalF32(@intFromPtr(inout_grad_bg + k), tot.r);
        redAddGlobalF32(@intFromPtr(inout_grad_bg + qd + k), tot.x);
        redAddGlobalF32(@intFromPtr(inout_grad_bg + 2 * qd + k), tot.y);
        redAddGlobalF32(@intFromPtr(inout_grad_bg + 3 * qd + k), tot.z);
    }
}

// =============================================================================
// 3. 2D Real Per-Slot Rational Householder Compact WY (`C = 32`) Kernels (4 + 2 readout above + 2 fused below = 8)
// =============================================================================

var sm_q2d_ti: [8192]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_bqa: [1056]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_baa: [1056]f32 align(16) addrspace(.shared) = undefined;

export fn q2d_prep_fwd_wy(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U: [*]addrspace(.global) f32,
    out_Z: [*]addrspace(.global) f32,
    out_A: [*]addrspace(.global) f32,
    out_Q: [*]addrspace(.global) f32,
    out_a_rstd: [*]addrspace(.global) f32,
    out_q_rstd: [*]addrspace(.global) f32,
    out_g: [*]addrspace(.global) f32,
    out_beta: [*]addrspace(.global) f32,
    out_d: [*]addrspace(.global) f32,
    B: u32,
    C: u32,
    H: u32,
    D_h: u32,
    M_h: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane = tid & 31;
    const th = ctaidX() * 4 + (tid >> 5);
    if (th >= B * H * C) return;

    const po = q2dProjOffs(th, B, C, H, D_h, M_h, P_stride);
    const g_val = P_f32[po.p_base + po.g_off] + b_g_f32[po.h_u];
    const r_val = g_val * g_val;
    const beta = (2.0 * r_val) * rcpExactF32(1.0 + r_val);

    const z_base: usize = po.t_tok * @as(usize, po.D) + po.dh_off;
    var k: u32 = lane;
    while (k < (D_h >> 2)) : (k += 32) {
        stQuat(out_U, po.u_base + 4 * k, ldQuat(P_f32, po.p_base + po.dh_off + 4 * k));
        stQuat(out_Z, z_base + 4 * k, ldQuat(P_f32, po.p_base + @as(usize, po.D) + po.dh_off + 4 * k));
    }

    var a_sq: f32 = 0.0;
    var q_sq: f32 = 0.0;
    var m: u32 = lane;
    while (m < M_h) : (m += 32) {
        const av = P_f32[po.p_base + po.a_off + m];
        const qv = P_f32[po.p_base + po.q_off + m];
        a_sq = fmaF32(av, av, a_sq);
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const a_rstd = rsqrtExactF32(warpSumF32(a_sq) + L2_EPS);
    const q_rstd = rsqrtExactF32(warpSumF32(q_sq) + L2_EPS);
    m = lane;
    while (m < M_h) : (m += 32) {
        out_A[po.m_base + m] = P_f32[po.p_base + po.a_off + m] * a_rstd;
        out_Q[po.m_base + m] = P_f32[po.p_base + po.q_off + m] * q_rstd;
        out_d[po.m_base + m] = P_f32[po.p_base + po.d_off + m] + b_g_f32[@as(usize, H) + po.h_u * @as(usize, M_h) + m];
    }

    if (lane == 0) {
        out_a_rstd[th] = a_rstd;
        out_q_rstd[th] = q_rstd;
        out_g[th] = g_val;
        out_beta[th] = beta;
    }
}

export fn q2d_build_T_inv_L_and_QA(
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    d_f32: [*]addrspace(.global) const f32,
    out_Tinv_L: [*]addrspace(.global) f32,
    out_QA_tril_f32: [*]addrspace(.global) f32,
    out_QA_init: [*]addrspace(.global) f32,
    out_A_end: [*]addrspace(.global) f32,
    out_G_end: [*]addrspace(.global) f32,
    NC: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;

    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t0: usize = @as(usize, ch) * 32;
    const m_usz: usize = M;
    const sm = smemPtrU32(&sm_q2d_ti);
    const t_off: u32 = 0;
    const ti_off: u32 = 1056;

    // Phase 1: warps 0..3 accumulate QA and emit A_init/Q_init/A_end/G_end; warps 4..7 accumulate AA
    {
        var i: u32 = 0;
        while (i < 32) : (i += 1) stSharedF32(sm, warp * 1024 + i * 32 + lane, 0.0);
    }
    const is_aa = warp >= 4;
    const g_idx: u32 = warp & 3;
    var m_it: u32 = g_idx;
    while (m_it < M) : (m_it += 4) {
        const o_l = (t0 + @as(usize, lane)) * m_usz + @as(usize, m_it);
        const dv = d_f32[o_l];
        const al = rcpExactF32(fmaF32(dv, dv, 1.0));
        const aj = A_f32[o_l];
        const xv = if (is_aa) aj else Q_f32[o_l];
        if (!is_aa) {
            const gs = warpPrefixProd(al, lane);
            const es = warpSuffixProdExcl(al, lane);
            const o_q = (@as(usize, ch) * 64 + @as(usize, lane)) * m_usz + @as(usize, m_it);
            out_QA_init[o_q] = gs * xv;
            out_QA_init[o_q + 32 * m_usz] = gs * aj;
            out_A_end[o_l] = es * aj;
            if (lane == 31) out_G_end[@as(usize, ch) * m_usz + @as(usize, m_it)] = gs;
        }
        var p: f32 = 1.0;
        var i: u32 = 0;
        while (i < 32) : (i += 1) {
            const ali = shflIdxF32(al, i);
            const xvi = shflIdxF32(xv, i);
            if (i > lane) p *= ali;
            if (i > lane or (!is_aa and i == lane)) {
                const idx = warp * 1024 + i * 32 + lane;
                stSharedF32(sm, idx, fmaF32(xvi, p * aj, ldSharedF32(sm, idx)));
            }
        }
    }
    barSync();

    var qa_r: [4]f32 = undefined;
    var aa_r: [4]f32 = undefined;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const ij = i * 32 + j;
        qa_r[r] = if (i >= j) ldSharedF32(sm, ij) + ldSharedF32(sm, 1024 + ij) + ldSharedF32(sm, 2048 + ij) + ldSharedF32(sm, 3072 + ij) else 0.0;
        aa_r[r] = if (i > j) ldSharedF32(sm, 4096 + ij) + ldSharedF32(sm, 5120 + ij) + ldSharedF32(sm, 6144 + ij) + ldSharedF32(sm, 7168 + ij) else 0.0;
    }
    barSync();

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const qa = qa_r[r];
        const aa = aa_r[r];
        const out_idx = @as(usize, ch) * 1024 + @as(usize, i) * 32 + @as(usize, j);
        out_QA_tril_f32[out_idx] = qa;

        const sm_ij = i * 33 + j;
        stSharedF32(sm, t_off + sm_ij, if (i == j) 1.0 else if (i > j) beta_f32[t0 + @as(usize, i)] * aa else 0.0);
        stSharedF32(sm, ti_off + sm_ij, if (i == j) 1.0 else 0.0);
    }
    barSync();

    if (tid < 32) {
        const j = tid;
        var i: u32 = 1;
        while (i < 32) : (i += 1) {
            if (j < i) {
                var acc: f32 = 0.0;
                var k: u32 = j;
                while (k < i) : (k += 1) {
                    acc = fmaF32(ldSharedF32(sm, t_off + i * 33 + k), ldSharedF32(sm, ti_off + k * 33 + j), acc);
                }
                stSharedF32(sm, ti_off + i * 33 + j, -acc);
            }
        }
    }
    barSync();

    const ch_base: usize = @as(usize, ch) * 1024;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        out_Tinv_L[ch_base + @as(usize, i) * 32 + @as(usize, j)] = ldSharedF32(sm, ti_off + i * 33 + j);
    }
}

inline fn mmaM16N8K16Bf16(d: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = d[0];
    var d1 = d[1];
    var d2 = d[2];
    var d3 = d[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (d0),
          [c1] "f" (d1),
          [c2] "f" (d2),
          [c3] "f" (d3),
    );
    d.* = .{ d0, d1, d2, d3 };
}

/// Fused O(32^2) zero-division per-slot backward for `dQ`, `dA`, and `dd[t, m]`.
export fn q2d_bwd_slot_decay(
    dQAA_f32: [*]addrspace(.global) const f32,
    inout_dQA_i: [*]addrspace(.global) f32,
    inout_dA: [*]addrspace(.global) f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    H_h_f32: [*]addrspace(.global) const f32,
    dH_hist_f32: ?[*]addrspace(.global) const f32,
    d_f32: [*]addrspace(.global) const f32,
    out_dd_f32: [*]addrspace(.global) f32,
    NC: u32,
    M: u32,
    D_h: u32,
    n_ch: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t0: usize = @as(usize, ch) * 32;
    const m_u: usize = M;
    const m_base: usize = @as(usize, ch) * 2048;
    const sm_qa = smemPtrU32(&sm_q2d_bqa);
    const sm_aa = smemPtrU32(&sm_q2d_baa);
    const has_dH = (dH_hist_f32 != null) and ((ch % n_ch) + 1 < n_ch);

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const g_ij = i * 32 + j;
        const s_ij = i * 33 + j;
        stSharedF32(sm_qa, s_ij, if (i >= j) dQAA_f32[m_base + @as(usize, g_ij)] else 0.0);
        stSharedF32(sm_aa, s_ij, if (i > j) dQAA_f32[m_base + 1024 + @as(usize, g_ij)] else 0.0);
    }
    barSync();

    const m_blk: u32 = ctaidY() * 16;
    const m_end: u32 = @min(m_blk + 16, M);
    const qd_h: u32 = D_h >> 2;
    var m: u32 = m_blk + warp;
    while (m < m_end) : (m += 8) {
        var gh_loc: f32 = 0.0;
        if (has_dH) {
            const dhh = dH_hist_f32.?;
            const h_row: usize = (@as(usize, ch) * m_u + @as(usize, m)) * @as(usize, D_h);
            var c: u32 = lane;
            while (c < qd_h) : (c += 32) gh_loc += qDot(ldQuat(dhh, h_row + 4 * @as(usize, c)), ldQuat(H_h_f32, h_row + 4 * @as(usize, c)));
        }
        const gh_dot = warpSumF32(gh_loc);

        const o = (t0 + @as(usize, lane)) * m_u + @as(usize, m);
        const o_q = (@as(usize, ch) * 64 + @as(usize, lane)) * m_u + @as(usize, m);
        const a_s = A_f32[o];
        const q_s = Q_f32[o];
        const dv = d_f32[o];
        const al = rcpExactF32(fmaF32(dv, dv, 1.0));
        const dq0 = inout_dQA_i[o_q];
        const dai = inout_dQA_i[o_q + 32 * m_u];
        const dae: f32 = if (has_dH) inout_dA[o] else 0.0;

        const gs = warpPrefixProd(al, lane);
        const gs_up = shflUpF32(gs, 1);
        const gm1: f32 = if (lane > 0) gs_up else 1.0;
        const es = warpSuffixProdExcl(al, lane);

        var up: [5]f32 = undefined;
        up[0] = if (lane > 0) al else 0.0;
        inline for (1..5) |i| up[i] = up[i - 1] * shflUpF32(up[i - 1], @as(u32, 1) << @intCast(i - 1));
        var end_sum: f32 = 0.0;
        if (has_dH) {
            const ev_up = shflUpF32(warpAffineScanUp(dae * a_s, up), 1);
            end_sum = if (lane > 0) ev_up else 0.0;
        }
        const al_dn = shflDownF32(al, 1);
        var dn: [5]f32 = undefined;
        dn[0] = if (lane < 31) al_dn else 0.0;
        inline for (1..5) |i| dn[i] = dn[i - 1] * shflDownF32(dn[i - 1], @as(u32, 1) << @intCast(i - 1));
        const init_sum = warpAffineScanDn(fmaF32(dq0, q_s, dai * a_s), dn);

        // Downward recurrence R(s, j) = W[s, j] + al[s+1] * R(s+1, j) yields da_hi[s] = R(s, s) and gram_sum[s]
        var r_col: f32 = 0.0;
        var da_hi: f32 = 0.0;
        var gs_prev: f32 = 0.0;
        var al_next: f32 = 0.0;
        var s: u32 = 32;
        while (s > 0) {
            s -= 1;
            const qs = shflIdxF32(q_s, s);
            const as_v = shflIdxF32(a_s, s);
            const s_row = s * 33 + lane;
            const w_sj = fmaF32(ldSharedF32(sm_qa, s_row), qs, ldSharedF32(sm_aa, s_row) * as_v);
            r_col = fmaF32(al_next, r_col, w_sj);
            if (lane == s) da_hi = r_col;
            if (s > 0) {
                const gv = warpAffineScanUp(a_s * r_col, up);
                if (lane == s - 1) gs_prev = gv;
            }
            al_next = shflIdxF32(al, s);
        }
        const gs_up2 = shflUpF32(gs_prev, 1);
        const gram_sum: f32 = if (lane > 0) gs_up2 else 0.0;

        var lq: f32 = 0.0;
        var la: f32 = 0.0;
        var j: u32 = 0;
        while (j < 31) : (j += 1) {
            const aj = shflIdxF32(a_s, j);
            const alj = shflIdxF32(al, j);
            if (lane > j) {
                const ij = lane * 33 + j;
                lq = fmaF32(alj, lq, ldSharedF32(sm_qa, ij) * aj);
                la = fmaF32(alj, la, ldSharedF32(sm_aa, ij) * aj);
            }
        }
        const dq_sum = fmaF32(al, lq, ldSharedF32(sm_qa, lane * 33 + lane) * a_s);
        const da_low = al * la;

        inout_dQA_i[o_q] = fmaF32(gs, dq0, dq_sum);
        const da_bnd = if (has_dH) fmaF32(es, dae, gs * dai) else gs * dai;
        inout_dA[o] = da_bnd + da_low + da_hi;
        var d_al = fmaF32(gm1, init_sum, gram_sum);
        if (has_dH) d_al = fmaF32(es, fmaF32(gm1, gh_dot, end_sum), d_al);
        out_dd_f32[o] = (-2.0 * dv * al * al) * d_al;
    }
}

inline fn q2dL2BwdWrite(
    dX: [*]addrspace(.global) const f32,
    X: [*]addrspace(.global) const f32,
    rstd: f32,
    dx_base: usize,
    x_base: usize,
    out_dP: [*]addrspace(.global) u16,
    dst_base: usize,
    M_h: u32,
    lane: u32,
) void {
    var dot_s: f32 = 0.0;
    var m: u32 = lane;
    while (m < M_h) : (m += 32) dot_s = fmaF32(dX[dx_base + m], X[x_base + m], dot_s);
    const dot = warpSumF32(dot_s);
    m = lane;
    while (m < M_h) : (m += 32) out_dP[dst_base + m] = f32ToBf16Bits(rstd * fmaF32(-X[x_base + m], dot, dX[dx_base + m]));
}

export fn q2d_chunk_prep_bwd(
    dA_f32: [*]addrspace(.global) const f32,
    dQA_i_f32: [*]addrspace(.global) const f32,
    dB_f32: [*]addrspace(.global) const f32,
    W_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    a_rstd_f32: [*]addrspace(.global) const f32,
    q_rstd_f32: [*]addrspace(.global) const f32,
    g_f32: [*]addrspace(.global) const f32,
    dd_f32: [*]addrspace(.global) const f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dg: [*]addrspace(.global) f32,
    B: u32,
    C: u32,
    H: u32,
    D_h: u32,
    M_h: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane = tid & 31;
    const th = ctaidX() * 4 + (tid >> 5);
    if (th >= B * H * C) return;

    const po = q2dProjOffs(th, B, C, H, D_h, M_h, P_stride);
    const m_u: usize = M_h;
    const g_val = g_f32[th];
    const r_val = g_val * g_val;
    const inv_p = rcpExactF32(1.0 + r_val);
    const bt = (2.0 * r_val) * inv_p;
    var acc_b: f32 = 0.0;
    var k: u32 = lane;
    while (k < (D_h >> 2)) : (k += 32) {
        const idx = po.u_base + 4 * @as(usize, k);
        const db = ldQuat(dB_f32, idx);
        stQuatBf16(out_dP_bf16, po.p_base + po.dh_off + 4 * k, qScale(db, bt));
        acc_b += qDot(db, ldQuat(W_f32, idx));
    }
    if (po.h_u == 0) {
        if (H + lane < po.wg_rows) out_dP_bf16[po.p_base + 2 * @as(usize, po.D) + 2 * @as(usize, po.hm) + H + lane] = 0;
        var zp: u32 = 2 * po.D + 3 * po.hm + po.wg_rows + lane;
        while (zp < P_stride) : (zp += 32) out_dP_bf16[po.p_base + zp] = 0;
    }

    const dg_base: usize = po.t_tok * (@as(usize, H) + @as(usize, po.hm));
    q2dL2BwdWrite(dA_f32, A_f32, a_rstd_f32[th], po.m_base, po.m_base, out_dP_bf16, po.p_base + po.a_off, M_h, lane);
    const dq_base: usize = @as(usize, ((th & ~@as(u32, 31)) << 1) | (th & 31)) * m_u;
    q2dL2BwdWrite(dQA_i_f32, Q_f32, q_rstd_f32[th], dq_base, po.m_base, out_dP_bf16, po.p_base + po.q_off, M_h, lane);
    var m_idx: u32 = lane;
    while (m_idx < M_h) : (m_idx += 32) {
        const ddv = dd_f32[po.m_base + m_idx];
        out_dP_bf16[po.p_base + po.d_off + m_idx] = f32ToBf16Bits(ddv);
        out_dg[dg_base + @as(usize, H) + po.h_u * m_u + m_idx] = ddv;
    }

    const dbeta = warpSumF32(acc_b);
    if (lane == 0) {
        const dg: f32 = if (@abs(g_val) > 1.0e-12) (2.0 * inv_p / g_val) * dbeta else 0.0;
        out_dP_bf16[po.p_base + po.g_off] = f32ToBf16Bits(dg);
        out_dg[dg_base + po.h_u] = dg;
    }
}

// =============================================================================
// 4. Shared Helpers for Exact Quaternion RTRL & Resolvent Muon / Adam
// =============================================================================

inline fn f16BitsToF32(bits: u16) f32 {
    return asm ("cvt.f32.f16 %[ret], %[x];"
        : [ret] "=f" (-> f32),
        : [x] "h" (bits),
    );
}
inline fn unpackF16x2(v: u32) [2]f32 {
    return .{ f16BitsToF32(@truncate(v)), f16BitsToF32(@truncate(v >> 16)) };
}
inline fn unpackBf16x2(v: u32) [2]f32 {
    return .{ @bitCast(v << 16), @bitCast(v & 0xffff0000) };
}
inline fn cpAsync16(smem_addr: u32, gmem_addr: u64, src_bytes: u32) void {
    asm volatile ("cp.async.cg.shared.global [%[dst]], [%[src]], 16, %[sz];"
        :
        : [dst] "r" (smem_addr),
          [src] "l" (gmem_addr),
          [sz] "r" (src_bytes),
    );
}
inline fn cpAsync16Full(smem_addr: u32, gmem_addr: u64) void {
    asm volatile ("cp.async.cg.shared.global [%[dst]], [%[src]], 16;"
        :
        : [dst] "r" (smem_addr),
          [src] "l" (gmem_addr),
    );
}
inline fn cpAsyncCommit() void {
    asm volatile ("cp.async.commit_group;");
}
inline fn cpAsyncWait(comptime n: comptime_int) void {
    asm volatile (switch (n) {
            0 => "cp.async.wait_group 0;",
            1 => "cp.async.wait_group 1;",
            else => "cp.async.wait_group 2;",
        });
}
inline fn ldMatrixX4(comptime trans: bool, smem_addr: u32) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    const op = if (trans) "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];" else "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];";
    asm volatile (op
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [a] "r" (smem_addr),
    );
    return .{ r0, r1, r2, r3 };
}
inline fn mmaM16N8K16F16(d: *[2]u32, a: [4]u32, b0: u32, b1: u32) void {
    var d0 = d[0];
    var d1 = d[1];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%[d0], %[d1]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
        : [a0] "r" (a[0]),
          [a1] "r" (a[1]),
          [a2] "r" (a[2]),
          [a3] "r" (a[3]),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "r" (d0),
          [c1] "r" (d1),
    );
    d.* = .{ d0, d1 };
}
inline fn ldGlobalU32(addr: u64) u32 {
    return asm volatile ("ld.global.u32 %[ret], [%[a]];"
        : [ret] "=r" (-> u32),
        : [a] "l" (addr),
    );
}
inline fn stGlobalV4U32Mode(comptime cs: bool, addr: u64, v: [4]u32) void {
    asm volatile ((if (cs) "st.global.cs.v4.u32" else "st.global.v4.u32") ++ " [%[a]], {%[v0], %[v1], %[v2], %[v3]};"
        :
        : [a] "l" (addr),
          [v0] "r" (v[0]),
          [v1] "r" (v[1]),
          [v2] "r" (v[2]),
          [v3] "r" (v[3]),
    );
}
inline fn stGlobalV4U32(addr: u64, v: [4]u32) void {
    stGlobalV4U32Mode(false, addr, v);
}
inline fn ldSharedU32Byte(addr: u32) u32 {
    return asm volatile ("ld.shared.u32 %[ret], [%[a]];"
        : [ret] "=r" (-> u32),
        : [a] "r" (addr),
    );
}
inline fn stSharedU32Byte(addr: u32, val: u32) void {
    asm volatile ("st.shared.u32 [%[a]], %[v];"
        :
        : [a] "r" (addr),
          [v] "r" (val),
    );
}
inline fn stSharedV4U32(addr: u32, v: [4]u32) void {
    asm volatile ("st.shared.v4.u32 [%[a]], {%[v0], %[v1], %[v2], %[v3]};"
        :
        : [a] "r" (addr),
          [v0] "r" (v[0]),
          [v1] "r" (v[1]),
          [v2] "r" (v[2]),
          [v3] "r" (v[3]),
    );
}
inline fn ldSharedV4U32(addr: u32) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.shared.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [a] "r" (addr),
    );
    return .{ r0, r1, r2, r3 };
}
inline fn ldSharedU16(addr: u32) u16 {
    return asm volatile ("ld.shared.u16 %[ret], [%[a]];"
        : [ret] "=h" (-> u16),
        : [a] "r" (addr),
    );
}
inline fn redAddGlobalF32(addr: u64, val: f32) void {
    asm volatile ("red.relaxed.gpu.global.add.f32 [%[a]], %[v];"
        :
        : [a] "l" (addr),
          [v] "f" (val),
    );
}

var sm_rms_warps: [16]f32 align(16) addrspace(.shared) = undefined;
var sm_radam_cols: [8 * 32]f32 align(16) addrspace(.shared) = undefined;
var sm_muon_sq: [8]f32 align(16) addrspace(.shared) = undefined;
var sm_rtrl1d_buf: [8192]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl2d_buf: [11264]u16 align(128) addrspace(.shared) = undefined;
var sm_tc_buf: [24576]u16 align(128) addrspace(.shared) = undefined;

inline fn smZAddrU32(sm_z: u32, r_loc: u32, c_u32: u32) u32 {
    return sm_z + r_loc * 128 + ((c_u32 >> 2) ^ (r_loc & 7)) * 16 + (c_u32 & 3) * 4;
}
inline fn loadZTileAsync(sm_z: u32, z_base: u64, row_blk: u32, col_blk: u32, rows_lim: u32, cols_lim: u32, stride_u64: u64, tid: u32) void {
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const zr: u32 = idx >> 3;
        const zc: u32 = idx & 7;
        const rg: u32 = row_blk + zr;
        const cg: u32 = col_blk + zc * 8;
        const valid = rg < rows_lim and cg < cols_lim;
        cpAsync16(sm_z + zr * 128 + (zc ^ (zr & 7)) * 16, z_base + (@as(u64, if (valid) rg else 0) * stride_u64 + @as(u64, if (valid) cg else 0)) * 2, if (valid) 16 else 0);
    }
}
inline fn storeZTileV4(sm_z: u32, z_base: u64, row_blk: u32, col_blk: u32, rows_lim: u32, cols_lim: u32, stride_u64: u64, tid: u32) void {
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const zr: u32 = idx >> 3;
        const zc: u32 = idx & 7;
        const rg: u32 = row_blk + zr;
        const cg: u32 = col_blk + zc * 8;
        if (rg < rows_lim and cg < cols_lim) stGlobalV4U32(z_base + (@as(u64, rg) * stride_u64 + @as(u64, cg)) * 2, ldSharedV4U32(sm_z + zr * 128 + (zc ^ (zr & 7)) * 16));
    }
}

/// Shared `32 x 64 x 32` BF16 Tensor-Core accumulation (`4` warps = `2 M x 2 N`; `trans_a=true`: `A^T @ B`, `false`: `A @ B`).
inline fn tileMma32x64Bf16(comptime trans_a: bool, delta: *[4][4]f32, smA: u32, smB: u32, wm: u32, wn: u32, lane: u32) void {
    const a_k_l: u32 = ((lane >> 4) << 3) | (lane & 7);
    const a_c_l: u32 = (lane >> 3) & 1;
    const b_k_l: u32 = lane & 15;
    const b_c_l: u32 = lane >> 4;
    inline for (0..2) |ks| {
        const k_off: u32 = @as(u32, @intCast(ks)) * 16;
        const af = if (trans_a) blk: {
            const ak = k_off + a_k_l;
            break :blk ldMatrixX4(true, smA + ak * 64 + (((wm >> 3) + a_c_l) ^ ((ak >> 1) & 3)) * 16);
        } else blk: {
            const ar = wm + b_k_l;
            break :blk ldMatrixX4(false, smA + ar * 64 + (((k_off >> 3) + b_c_l) ^ ((ar >> 1) & 3)) * 16);
        };
        const bk = k_off + b_k_l;
        inline for (0..2) |np| {
            const bf = ldMatrixX4(true, smB + bk * 128 + (((wn >> 3) + @as(u32, @intCast(np)) * 2 + b_c_l) ^ (bk & 7)) * 16);
            mmaM16N8K16Bf16(&delta[np * 2], af[0], af[1], af[2], af[3], bf[0], bf[1]);
            mmaM16N8K16Bf16(&delta[np * 2 + 1], af[0], af[1], af[2], af[3], bf[2], bf[3]);
        }
    }
}

inline fn shflQuat4(v: f32, lane_base: u32) [4]f32 {
    return .{ shflIdxF32(v, lane_base), shflIdxF32(v, lane_base | 4), shflIdxF32(v, lane_base | 8), shflIdxF32(v, lane_base | 12) };
}
inline fn dot4F32(a: [4]f32, b: [4]f32) f32 {
    return fmaF32(a[0], b[0], fmaF32(a[1], b[1], fmaF32(a[2], b[2], a[3] * b[3])));
}
inline fn loadRtrl1dStage(sm_stage: u32, K_ptr: u64, X_ptr: u64, b_u: u64, c_u: u64, d_u: u64, kt: u32, row_blk: u32, col_blk: u32, D: u32, tid: u32) void {
    const kr: u32 = tid >> 2;
    const kc: u32 = tid & 3;
    const gk_m: u32 = row_blk + kc * 8;
    const valid_k = gk_m < D;
    cpAsync16(sm_stage + kr * 64 + (kc ^ ((kr >> 1) & 3)) * 16, K_ptr + ((b_u * c_u + @as(u64, kt + kr)) * d_u + @as(u64, if (valid_k) gk_m else 0)) * 2, if (valid_k) 16 else 0);
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const xr: u32 = idx >> 3;
        const xc: u32 = idx & 7;
        const gx: u32 = col_blk + xc * 8;
        const valid_x = gx < D;
        cpAsync16(sm_stage + 2048 + xr * 128 + (xc ^ (xr & 7)) * 16, X_ptr + ((b_u * c_u + @as(u64, kt + xr)) * d_u + @as(u64, if (valid_x) gx else 0)) * 2, if (valid_x) 16 else 0);
    }
    cpAsyncCommit();
}

// =============================================================================
// 5. Exact Zero-Noise Quaternion RTRL (2) & Fused Tensor-Core 2D WY (2) (`BF16` Tensor-Core, C = infinity)
// =============================================================================

inline fn rtrl1dAccumRow(
    comptime half: usize,
    dh0_f32: [*]addrspace(.global) const f32,
    P_f32: [*]addrspace(.global) const f32,
    b_d: usize,
    q_off: u32,
    D: u32,
    comp: u32,
    sm_z: u32,
    r_loc: u32,
    wn: u32,
    tid_g: u32,
    lane_base: u32,
    delta: [4][4]f32,
    g_acc: *[4][4]f32,
) void {
    const d0 = if (q_off < D) ldQuat(dh0_f32, b_d + q_off) else Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    const p0 = if (q_off < D) ldQuat(P_f32, b_d + q_off) else Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    const dr: [4]f32 = switch (comp) {
        0 => .{ d0.r, d0.x, d0.y, d0.z },
        1 => .{ d0.x, -d0.r, -d0.z, d0.y },
        2 => .{ d0.y, d0.z, -d0.r, -d0.x },
        else => .{ d0.z, -d0.y, d0.x, -d0.r },
    };
    const pr: [4]f32 = switch (comp) {
        0 => .{ p0.r, -p0.x, -p0.y, -p0.z },
        1 => .{ p0.x, p0.r, -p0.z, p0.y },
        2 => .{ p0.y, p0.z, p0.r, -p0.x },
        else => .{ p0.z, -p0.y, p0.x, p0.r },
    };
    inline for (0..4) |ns| {
        const sz_a = smZAddrU32(sm_z, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g);
        const z = unpackBf16x2(ldSharedU32Byte(sz_a));
        const zv0 = shflQuat4(z[0], lane_base);
        const zv1 = shflQuat4(z[1], lane_base);
        g_acc[ns][half * 2] += dot4F32(dr, zv0);
        g_acc[ns][half * 2 + 1] += dot4F32(dr, zv1);
        stSharedU32Byte(sz_a, packBf16x2(dot4F32(pr, zv0) + delta[ns][half * 2], dot4F32(pr, zv1) + delta[ns][half * 2 + 1]));
    }
}

inline fn accGrad2(dst: [*]addrspace(.global) f32, ptr: u64, off: u64, v0: f32, v1: f32, atomic: bool) void {
    if (atomic) {
        redAddGlobalF32(ptr + off * 4, v0);
        redAddGlobalF32(ptr + (off + 1) * 4, v1);
    } else {
        dst[@as(usize, @intCast(off))] += v0;
        dst[@as(usize, @intCast(off)) + 1] += v1;
    }
}

/// Single-pass double-buffered Tensor-Core 1D RTRL: `grad_wu += sum_b conj(Z_old)*dh0` and `Z1d <- bf16(P*Z1d + K^T @ Xn)`.
export fn rtrl_q1d_fused_update(
    noalias dh0_f32: [*]addrspace(.global) const f32,
    noalias P_f32: [*]addrspace(.global) const f32,
    noalias K_bf16: [*]addrspace(.global) const u16,
    noalias Xn_bf16: [*]addrspace(.global) const u16,
    noalias z1d_bf16: [*]addrspace(.global) u16,
    noalias grad_wu_f32: [*]addrspace(.global) f32,
    B: u32,
    C: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const col_blk: u32 = ctaidX() * 64;
    const row_blk: u32 = ctaidY() * 32;
    const bz: u32 = ctaidZ();
    if (bz >= B) return;
    const n_bz: u32 = gridDimZ();
    const tid: u32 = tidX();
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const wm: u32 = (warp >> 1) * 16;
    const wn: u32 = (warp & 1) * 32;
    const grp: u32 = lane >> 2;
    const tid_g: u32 = lane & 3;
    const lane_base: u32 = lane & ~@as(u32, 12);
    const comp: u32 = grp & 3;
    const r0_g: u32 = row_blk + wm + grp;
    const r1_g: u32 = r0_g + 8;
    const q0_off: u32 = r0_g & ~@as(u32, 3);
    const q1_off: u32 = r1_g & ~@as(u32, 3);

    const d_u: u64 = D;
    const c_u: u64 = C;
    const dd: u64 = d_u * d_u;
    const K_ptr: u64 = @intFromPtr(K_bf16);
    const X_ptr: u64 = @intFromPtr(Xn_bf16);
    const Z_ptr: u64 = @intFromPtr(z1d_bf16);
    const sm_root: u32 = smemPtrU32(&sm_rtrl1d_buf);
    const sm_z: u32 = sm_root + 12288;
    const r0_loc: u32 = wm + grp;
    const r1_loc: u32 = r0_loc + 8;
    var g_acc: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    var stage: u32 = 0;
    loadRtrl1dStage(sm_root, K_ptr, X_ptr, bz, c_u, d_u, 0, row_blk, col_blk, D, tid);

    var b: u32 = bz;
    while (b < B) : (b += n_bz) {
        const b_u: u64 = b;
        const z_base: u64 = Z_ptr + b_u * dd * 2;
        loadZTileAsync(sm_z, z_base, row_blk, col_blk, D, D, d_u, tid);
        cpAsyncCommit();
        var delta: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
        var kt: u32 = 0;
        while (kt < C) : (kt += 32) {
            const has_next_kt = (kt + 32 < C);
            const has_next = has_next_kt or (b + n_bz < B);
            if (has_next) {
                const nb: u64 = if (has_next_kt) b_u else @as(u64, b + n_bz);
                const nkt: u32 = if (has_next_kt) (kt + 32) else 0;
                loadRtrl1dStage(sm_root + (stage ^ 1) * 6144, K_ptr, X_ptr, nb, c_u, d_u, nkt, row_blk, col_blk, D, tid);
                if (kt == 0) cpAsyncWait(2) else cpAsyncWait(1);
            } else {
                if (kt == 0) cpAsyncWait(1) else cpAsyncWait(0);
            }
            barSync();
            const sm_cur = sm_root + stage * 6144;
            tileMma32x64Bf16(true, &delta, sm_cur, sm_cur + 2048, wm, wn, lane);
            barSync();
            stage ^= 1;
        }
        if (b + n_bz < B) cpAsyncWait(1) else cpAsyncWait(0);
        barSync();
        const b_d: usize = @as(usize, b) * @as(usize, D);
        rtrl1dAccumRow(0, dh0_f32, P_f32, b_d, q0_off, D, comp, sm_z, r0_loc, wn, tid_g, lane_base, delta, &g_acc);
        rtrl1dAccumRow(1, dh0_f32, P_f32, b_d, q1_off, D, comp, sm_z, r1_loc, wn, tid_g, lane_base, delta, &g_acc);
        barSync();
        storeZTileV4(sm_z, z_base, row_blk, col_blk, D, D, d_u, tid);
        if (b + n_bz < B) barSync();
    }
    const gw_ptr: u64 = @intFromPtr(grad_wu_f32);
    const gw0: u64 = @as(u64, r0_g) * d_u;
    const gw1: u64 = @as(u64, r1_g) * d_u;
    inline for (0..4) |ns| {
        const c0: u32 = col_blk + wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        if (c0 < D) {
            if (r0_g < D) accGrad2(grad_wu_f32, gw_ptr, gw0 + c0, g_acc[ns][0], g_acc[ns][1], n_bz != 1);
            if (r1_g < D) accGrad2(grad_wu_f32, gw_ptr, gw1 + c0, g_acc[ns][2], g_acc[ns][3], n_bz != 1);
        }
    }
}

inline fn smHIdx(r: u32, c: u32) u32 {
    return (r << 6) | (c ^ ((r & 7) << 3));
}
inline fn wyLoadH(sm_root: u32, src: [*]addrspace(.global) const f32, base: usize, col_blk: u32, M_h: u32, D_h: u32, tid: u32) void {
    const q_col = (tid & 15) * 4;
    const cg = col_blk + q_col;
    var r: u32 = tid >> 4;
    while (r < M_h) : (r += 8) {
        const q = if (cg < D_h) ldQuat(src, base + @as(usize, r) * @as(usize, D_h) + cg) else Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
        const si = smHIdx(r, q_col);
        stSharedF32(sm_root, si, q.r);
        stSharedF32(sm_root, si + 1, q.x);
        stSharedF32(sm_root, si + 2, q.y);
        stSharedF32(sm_root, si + 3, q.z);
    }
}
inline fn wyStoreH(sm_root: u32, dst: [*]addrspace(.global) f32, base: usize, col_blk: u32, M_h: u32, D_h: u32, tid: u32) void {
    const q_col = (tid & 15) * 4;
    const cg = col_blk + q_col;
    if (cg >= D_h) return;
    var r: u32 = tid >> 4;
    while (r < M_h) : (r += 8) {
        const si = smHIdx(r, q_col);
        stQuat(dst, base + @as(usize, r) * @as(usize, D_h) + cg, .{ .r = ldSharedF32(sm_root, si), .x = ldSharedF32(sm_root, si + 1), .y = ldSharedF32(sm_root, si + 2), .z = ldSharedF32(sm_root, si + 3) });
    }
}
inline fn wyGeom(M_h: u32) struct { col_blk: u32, bh: u32, tid: u32, lane: u32, wm: u32, wn: u32, grp: u32, tid_g: u32, r0: u32, m_blks: u32 } {
    const tid = tidX();
    const lane = tid & 31;
    const wm = (tid >> 6) * 16;
    const grp = lane >> 2;
    return .{ .col_blk = ctaidX() * 64, .bh = ctaidY(), .tid = tid, .lane = lane, .wm = wm, .wn = ((tid >> 5) & 1) * 32, .grp = grp, .tid_g = lane & 3, .r0 = wm + grp, .m_blks = (M_h + 31) >> 5 };
}
inline fn packQuatPairBf16(src: [*]addrspace(.global) const f32, off: usize, col: u32, col_lim: u32) [4]u32 {
    var v: [4]u32 = .{ 0, 0, 0, 0 };
    if (col < col_lim) {
        const q0 = ldQuat(src, off);
        v[0] = packBf16x2(q0.r, q0.x);
        v[1] = packBf16x2(q0.y, q0.z);
        if (col + 4 < col_lim) {
            const q1 = ldQuat(src, off + 4);
            v[2] = packBf16x2(q1.r, q1.x);
            v[3] = packBf16x2(q1.y, q1.z);
        }
    }
    return v;
}
inline fn wyLoadA32x32(smA: u32, src: [*]addrspace(.global) const f32, row_base: usize, col_off: u32, col_stride: u32, col_lim: u32, tid: u32) void {
    const ar = tid >> 2;
    const ac = tid & 3;
    const rb = row_base + @as(usize, ar) * @as(usize, col_stride);
    const c_base = col_off + ac * 8;
    var av: [4]u32 = undefined;
    if ((col_lim & 3) == 0) {
        av = packQuatPairBf16(src, rb + c_base, c_base, col_lim);
    } else {
        inline for (0..4) |p| {
            const c0 = c_base + @as(u32, @intCast(p)) * 2;
            av[p] = packBf16x2(if (c0 < col_lim) src[rb + c0] else 0.0, if (c0 + 1 < col_lim) src[rb + c0 + 1] else 0.0);
        }
    }
    stSharedV4U32(smA + ar * 64 + (ac ^ ((ar >> 1) & 3)) * 16, av);
}
inline fn wyPackH32x64(sm_root: u32, smB: u32, m0: u32, M_h: u32, tid: u32) void {
    inline for (0..2) |it| {
        const idx = tid + @as(u32, @intCast(it)) * 128;
        const r = idx >> 3;
        const c8 = idx & 7;
        const gm = m0 + r;
        var v4: [4]u32 = .{ 0, 0, 0, 0 };
        if (gm < M_h) {
            const si = smHIdx(gm, c8 * 8);
            inline for (0..4) |p| v4[p] = packBf16x2(ldSharedF32(sm_root, si + @as(u32, @intCast(p)) * 2), ldSharedF32(sm_root, si + @as(u32, @intCast(p)) * 2 + 1));
        }
        stSharedV4U32(smB + r * 128 + (c8 ^ (r & 7)) * 16, v4);
    }
}
inline fn wyLoadF32ToSmem(smB: u32, src: [*]addrspace(.global) const f32, row_base: usize, col_blk: u32, D_h: u32, tid: u32) void {
    inline for (0..2) |it| {
        const idx = tid + @as(u32, @intCast(it)) * 128;
        const r = idx >> 3;
        const c8 = idx & 7;
        const cg = col_blk + c8 * 8;
        stSharedV4U32(smB + r * 128 + (c8 ^ (r & 7)) * 16, packQuatPairBf16(src, (row_base + r) * @as(usize, D_h) + cg, cg, D_h));
    }
}
inline fn wyPackAcc(smB: u32, acc: [4][4]f32, wm: u32, wn: u32, grp: u32, tid_g: u32) void {
    inline for (0..4) |ns| {
        const cu = (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g;
        stSharedU32Byte(smZAddrU32(smB, wm + grp, cu), packBf16x2(acc[ns][0], acc[ns][1]));
        stSharedU32Byte(smZAddrU32(smB, wm + grp + 8, cu), packBf16x2(acc[ns][2], acc[ns][3]));
    }
}
inline fn wyStoreAcc(dst: [*]addrspace(.global) f32, row_base: usize, col_blk: u32, D_h: u32, acc: [4][4]f32, wm: u32, wn: u32, grp: u32, tid_g: u32) void {
    const r0 = wm + grp;
    inline for (0..4) |ns| {
        const cg = col_blk + wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        if (cg < D_h) {
            const o0 = (row_base + r0) * @as(usize, D_h) + cg;
            const o1 = (row_base + r0 + 8) * @as(usize, D_h) + cg;
            dst[o0] = acc[ns][0];
            dst[o0 + 1] = acc[ns][1];
            dst[o1] = acc[ns][2];
            dst[o1 + 1] = acc[ns][3];
        }
    }
}
inline fn wyUpdateH(sm_root: u32, G_end_f32: [*]addrspace(.global) const f32, gch: usize, m0: u32, M_h: u32, r0: u32, wn: u32, tid_g: u32, add_acc: [4][4]f32, scale_prev: bool) void {
    const gm0 = m0 + r0;
    const gm1 = gm0 + 8;
    const g0: f32 = if (scale_prev and gm0 < M_h) G_end_f32[gch * @as(usize, M_h) + gm0] else 0.0;
    const g1: f32 = if (scale_prev and gm1 < M_h) G_end_f32[gch * @as(usize, M_h) + gm1] else 0.0;
    inline for (0..4) |ns| {
        const c0 = wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        if (gm0 < M_h) {
            const s0 = smHIdx(gm0, c0);
            stSharedF32(sm_root, s0, if (scale_prev) fmaF32(g0, ldSharedF32(sm_root, s0), add_acc[ns][0]) else add_acc[ns][0]);
            stSharedF32(sm_root, s0 + 1, if (scale_prev) fmaF32(g0, ldSharedF32(sm_root, s0 + 1), add_acc[ns][1]) else add_acc[ns][1]);
        }
        if (gm1 < M_h) {
            const s1 = smHIdx(gm1, c0);
            stSharedF32(sm_root, s1, if (scale_prev) fmaF32(g1, ldSharedF32(sm_root, s1), add_acc[ns][2]) else add_acc[ns][2]);
            stSharedF32(sm_root, s1 + 1, if (scale_prev) fmaF32(g1, ldSharedF32(sm_root, s1 + 1), add_acc[ns][3]) else add_acc[ns][3]);
        }
    }
}

/// Single-launch multi-chunk Tensor-Core 2D Compact WY forward: keeps `H[M_h, 64]` in FP32 smem across all `C/32` chunks.
export fn q2d_wy_fwd_fused(
    noalias U_f32: [*]addrspace(.global) const f32,
    noalias QA_init_f32: [*]addrspace(.global) const f32,
    noalias A_end_f32: [*]addrspace(.global) const f32,
    noalias G_end_f32: [*]addrspace(.global) const f32,
    noalias TiL_f32: [*]addrspace(.global) const f32,
    noalias QA_f32: [*]addrspace(.global) const f32,
    noalias beta_f32: [*]addrspace(.global) const f32,
    noalias inout_H_st: [*]addrspace(.global) f32,
    noalias out_Hh: ?[*]addrspace(.global) f32,
    noalias out_W: ?[*]addrspace(.global) f32,
    noalias out_Y_head: [*]addrspace(.global) f32,
    n_ch: u32,
    M_h: u32,
    D_h: u32,
) callconv(.nvptx_kernel) void {
    const g = wyGeom(M_h);
    const sm_root = smemPtrU32(&sm_tc_buf);
    const smA = sm_root + 32768;
    const smB = sm_root + 34816;
    const smW = sm_root + 38912;
    const smA2 = sm_root + 43008;
    const md: usize = @as(usize, M_h) * @as(usize, D_h);

    wyLoadH(sm_root, inout_H_st, @as(usize, g.bh) * md, g.col_blk, M_h, D_h, g.tid);
    barSync();
    var ch: u32 = 0;
    while (ch < n_ch) : (ch += 1) {
        const gch: usize = @as(usize, g.bh) * @as(usize, n_ch) + @as(usize, ch);
        if (out_Hh) |hh| wyStoreH(sm_root, hh, gch * md, g.col_blk, M_h, D_h, g.tid);
        var ks_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        var yq_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        var mb: u32 = 0;
        while (mb < g.m_blks) : (mb += 1) {
            const m0 = mb * 32;
            wyPackH32x64(sm_root, smB, m0, M_h, g.tid);
            wyLoadA32x32(smA, QA_init_f32, (gch * 64 + 32) * @as(usize, M_h), m0, M_h, M_h, g.tid);
            wyLoadA32x32(smA2, QA_init_f32, gch * 64 * @as(usize, M_h), m0, M_h, M_h, g.tid);
            barSync();
            tileMma32x64Bf16(false, &ks_acc, smA, smB, g.wm, g.wn, g.lane);
            tileMma32x64Bf16(false, &yq_acc, smA2, smB, g.wm, g.wn, g.lane);
            barSync();
        }
        const t0: usize = gch * 32;
        const bt0 = beta_f32[t0 + g.r0];
        const bt1 = beta_f32[t0 + g.r0 + 8];
        inline for (0..4) |ns| {
            const cg = g.col_blk + g.wn + @as(u32, @intCast(ns)) * 8 + g.tid_g * 2;
            const cu = (g.wn >> 1) + @as(u32, @intCast(ns)) * 4 + g.tid_g;
            var bv: [4]f32 = .{ 0, 0, 0, 0 };
            if (cg < D_h) {
                const o0 = (t0 + g.r0) * @as(usize, D_h) + cg;
                const o1 = (t0 + g.r0 + 8) * @as(usize, D_h) + cg;
                bv = .{ bt0 * (U_f32[o0] - ks_acc[ns][0]), bt0 * (U_f32[o0 + 1] - ks_acc[ns][1]), bt1 * (U_f32[o1] - ks_acc[ns][2]), bt1 * (U_f32[o1 + 1] - ks_acc[ns][3]) };
            }
            stSharedU32Byte(smZAddrU32(smB, g.r0, cu), packBf16x2(bv[0], bv[1]));
            stSharedU32Byte(smZAddrU32(smB, g.r0 + 8, cu), packBf16x2(bv[2], bv[3]));
        }
        wyLoadA32x32(smA, TiL_f32, gch * 1024, 0, 32, 32, g.tid);
        wyLoadA32x32(smA2, QA_f32, gch * 1024, 0, 32, 32, g.tid);
        barSync();
        var w_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(false, &w_acc, smA, smB, g.wm, g.wn, g.lane);
        if (out_W) |wp| wyStoreAcc(wp, t0, g.col_blk, D_h, w_acc, g.wm, g.wn, g.grp, g.tid_g);
        wyPackAcc(smW, w_acc, g.wm, g.wn, g.grp, g.tid_g);
        barSync();
        tileMma32x64Bf16(false, &yq_acc, smA2, smW, g.wm, g.wn, g.lane);
        wyStoreAcc(out_Y_head, t0, g.col_blk, D_h, yq_acc, g.wm, g.wn, g.grp, g.tid_g);
        mb = 0;
        while (mb < g.m_blks) : (mb += 1) {
            const m0 = mb * 32;
            wyLoadA32x32(smA, A_end_f32, gch * 32 * @as(usize, M_h), m0, M_h, M_h, g.tid);
            barSync();
            var dh_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
            tileMma32x64Bf16(true, &dh_acc, smA, smW, g.wm, g.wn, g.lane);
            wyUpdateH(sm_root, G_end_f32, gch, m0, M_h, g.r0, g.wn, g.tid_g, dh_acc, true);
            barSync();
        }
    }
    wyStoreH(sm_root, inout_H_st, @as(usize, g.bh) * md, g.col_blk, M_h, D_h, g.tid);
}

/// Single-launch multi-chunk Tensor-Core 2D Compact WY backward: keeps `dH[M_h, 64]` in FP32 smem across all `C/32` chunks.
export fn q2d_wy_bwd_fused(
    noalias QA_init_f32: [*]addrspace(.global) const f32,
    noalias A_end_f32: [*]addrspace(.global) const f32,
    noalias G_end_f32: [*]addrspace(.global) const f32,
    noalias TiL_f32: [*]addrspace(.global) const f32,
    noalias QA_f32: [*]addrspace(.global) const f32,
    noalias beta_f32: [*]addrspace(.global) const f32,
    noalias inout_DU_pair: [*]addrspace(.global) f32,
    noalias out_dB: [*]addrspace(.global) f32,
    noalias out_dH_hist: ?[*]addrspace(.global) f32,
    noalias out_dH0: ?[*]addrspace(.global) f32,
    n_ch: u32,
    M_h: u32,
    D_h: u32,
) callconv(.nvptx_kernel) void {
    const g = wyGeom(M_h);
    const sm_root = smemPtrU32(&sm_tc_buf);
    const smA = sm_root + 32768;
    const smB = sm_root + 34816;
    const smW = sm_root + 38912;
    const smA2 = sm_root + 43008;
    const md: usize = @as(usize, M_h) * @as(usize, D_h);

    var ch: u32 = n_ch;
    while (ch > 0) {
        ch -= 1;
        const has_next = (ch + 1 < n_ch);
        const gch: usize = @as(usize, g.bh) * @as(usize, n_ch) + @as(usize, ch);
        wyLoadF32ToSmem(smB, inout_DU_pair, gch * 64, g.col_blk, D_h, g.tid);
        wyLoadA32x32(smA, QA_f32, gch * 1024, 0, 32, 32, g.tid);
        wyLoadA32x32(smA2, TiL_f32, gch * 1024, 0, 32, 32, g.tid);
        barSync();
        var dw_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(true, &dw_acc, smA, smB, g.wm, g.wn, g.lane);
        barSync();
        if (has_next) {
            var mb: u32 = 0;
            while (mb < g.m_blks) : (mb += 1) {
                const m0 = mb * 32;
                wyPackH32x64(sm_root, smW, m0, M_h, g.tid);
                wyLoadA32x32(smA, A_end_f32, gch * 32 * @as(usize, M_h), m0, M_h, M_h, g.tid);
                barSync();
                tileMma32x64Bf16(false, &dw_acc, smA, smW, g.wm, g.wn, g.lane);
                barSync();
            }
        }
        wyPackAcc(smW, dw_acc, g.wm, g.wn, g.grp, g.tid_g);
        barSync();
        var db_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(true, &db_acc, smA2, smW, g.wm, g.wn, g.lane);
        const t0: usize = gch * 32;
        wyStoreAcc(out_dB, t0, g.col_blk, D_h, db_acc, g.wm, g.wn, g.grp, g.tid_g);
        const bt0 = -beta_f32[t0 + g.r0];
        const bt1 = -beta_f32[t0 + g.r0 + 8];
        var du_bot: [4][4]f32 = undefined;
        inline for (0..4) |ns| du_bot[ns] = .{ bt0 * db_acc[ns][0], bt0 * db_acc[ns][1], bt1 * db_acc[ns][2], bt1 * db_acc[ns][3] };
        wyStoreAcc(inout_DU_pair, gch * 64 + 32, g.col_blk, D_h, du_bot, g.wm, g.wn, g.grp, g.tid_g);
        if (ch > 0 or out_dH0 != null) {
            barSync();
            wyPackAcc(smW, du_bot, g.wm, g.wn, g.grp, g.tid_g);
            var mb: u32 = 0;
            while (mb < g.m_blks) : (mb += 1) {
                const m0 = mb * 32;
                wyLoadA32x32(smA, QA_init_f32, gch * 64 * @as(usize, M_h), m0, M_h, M_h, g.tid);
                wyLoadA32x32(smA2, QA_init_f32, (gch * 64 + 32) * @as(usize, M_h), m0, M_h, M_h, g.tid);
                barSync();
                var dh_add: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
                tileMma32x64Bf16(true, &dh_add, smA, smB, g.wm, g.wn, g.lane);
                tileMma32x64Bf16(true, &dh_add, smA2, smW, g.wm, g.wn, g.lane);
                wyUpdateH(sm_root, G_end_f32, gch, m0, M_h, g.r0, g.wn, g.tid_g, dh_add, has_next);
                barSync();
            }
            if (ch > 0) wyStoreH(sm_root, out_dH_hist.?, (gch - 1) * md, g.col_blk, M_h, D_h, g.tid) else if (out_dH0) |dh0| wyStoreH(sm_root, dh0, @as(usize, g.bh) * md, g.col_blk, M_h, D_h, g.tid);
        }
    }
}

/// Single-launch SRAM-resident multi-chunk Tensor-Core real 2D RTRL update: keeps `Z_2D[M_h, 64]` (`BF16`, `<=16 KiB`) in SRAM across all `C/32` chunks.
export fn rtrl_q2d_chunk_fused(
    noalias QA_init_f32: [*]addrspace(.global) const f32,
    noalias A_end_f32: [*]addrspace(.global) const f32,
    noalias G_end_f32: [*]addrspace(.global) const f32,
    noalias TiL_f32: [*]addrspace(.global) const f32,
    noalias beta_f32: [*]addrspace(.global) const f32,
    noalias Xn_bf16: [*]addrspace(.global) const u16,
    noalias z2d_bf16: [*]addrspace(.global) u16,
    B: u32,
    n_ch: u32,
    M_h: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const g = wyGeom(M_h);
    const b: u32 = g.bh % B;
    const C: u32 = n_ch * 32;
    const d_u: u64 = D;
    const Z_ptr: u64 = @intFromPtr(z2d_bf16) + @as(u64, g.bh) * @as(u64, M_h) * d_u * 2;
    const sm_z: u32 = smemPtrU32(&sm_rtrl2d_buf);
    const smA: u32 = sm_z + 16384;
    const smW: u32 = sm_z + 18432;

    var mb: u32 = 0;
    while (mb < g.m_blks) : (mb += 1) loadZTileAsync(sm_z + mb * 4096, Z_ptr, mb * 32, g.col_blk, M_h, D, d_u, g.tid);
    cpAsyncCommit();
    cpAsyncWait(0);
    barSync();

    var ch: u32 = 0;
    while (ch < n_ch) : (ch += 1) {
        const gch: usize = @as(usize, g.bh) * @as(usize, n_ch) + @as(usize, ch);
        var az_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        mb = 0;
        while (mb < g.m_blks) : (mb += 1) {
            wyLoadA32x32(smA, QA_init_f32, (gch * 64 + 32) * @as(usize, M_h), mb * 32, M_h, M_h, g.tid);
            barSync();
            tileMma32x64Bf16(false, &az_acc, smA, sm_z + mb * 4096, g.wm, g.wn, g.lane);
            barSync();
        }
        const t0: usize = gch * 32;
        const bt0 = beta_f32[t0 + g.r0];
        const bt1 = beta_f32[t0 + g.r0 + 8];
        const xn_base: usize = (@as(usize, b) * @as(usize, C) + @as(usize, ch) * 32) * @as(usize, D);
        inline for (0..4) |ns| {
            const cg = g.col_blk + g.wn + @as(u32, @intCast(ns)) * 8 + g.tid_g * 2;
            const cu = (g.wn >> 1) + @as(u32, @intCast(ns)) * 4 + g.tid_g;
            var bv: [4]f32 = .{ 0, 0, 0, 0 };
            if (cg < D) {
                const x0 = unpackBf16x2(ldGlobalU32(@intFromPtr(Xn_bf16 + xn_base + @as(usize, g.r0) * @as(usize, D) + cg)));
                const x1 = unpackBf16x2(ldGlobalU32(@intFromPtr(Xn_bf16 + xn_base + @as(usize, g.r0 + 8) * @as(usize, D) + cg)));
                bv = .{ bt0 * (x0[0] - az_acc[ns][0]), bt0 * (x0[1] - az_acc[ns][1]), bt1 * (x1[0] - az_acc[ns][2]), bt1 * (x1[1] - az_acc[ns][3]) };
            }
            stSharedU32Byte(smZAddrU32(smW, g.r0, cu), packBf16x2(bv[0], bv[1]));
            stSharedU32Byte(smZAddrU32(smW, g.r0 + 8, cu), packBf16x2(bv[2], bv[3]));
        }
        wyLoadA32x32(smA, TiL_f32, gch * 1024, 0, 32, 32, g.tid);
        barSync();
        var w_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(false, &w_acc, smA, smW, g.wm, g.wn, g.lane);
        barSync();
        wyPackAcc(smW, w_acc, g.wm, g.wn, g.grp, g.tid_g);
        mb = 0;
        while (mb < g.m_blks) : (mb += 1) {
            const m0 = mb * 32;
            wyLoadA32x32(smA, A_end_f32, gch * 32 * @as(usize, M_h), m0, M_h, M_h, g.tid);
            barSync();
            var delta: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
            tileMma32x64Bf16(true, &delta, smA, smW, g.wm, g.wn, g.lane);
            const r0_g = m0 + g.r0;
            const r1_g = r0_g + 8;
            const g0: f32 = if (r0_g < M_h) G_end_f32[gch * @as(usize, M_h) + r0_g] else 0.0;
            const g1: f32 = if (r1_g < M_h) G_end_f32[gch * @as(usize, M_h) + r1_g] else 0.0;
            inline for (0..4) |ns| {
                const cu: u32 = (g.wn >> 1) + @as(u32, @intCast(ns)) * 4 + g.tid_g;
                const sz0 = smZAddrU32(sm_z + mb * 4096, g.r0, cu);
                const sz1 = smZAddrU32(sm_z + mb * 4096, g.r0 + 8, cu);
                const z0 = unpackBf16x2(ldSharedU32Byte(sz0));
                const z1 = unpackBf16x2(ldSharedU32Byte(sz1));
                stSharedU32Byte(sz0, packBf16x2(fmaF32(g0, z0[0], delta[ns][0]), fmaF32(g0, z0[1], delta[ns][1])));
                stSharedU32Byte(sz1, packBf16x2(fmaF32(g1, z1[0], delta[ns][2]), fmaF32(g1, z1[1], delta[ns][3])));
            }
            barSync();
        }
    }
    mb = 0;
    while (mb < g.m_blks) : (mb += 1) storeZTileV4(sm_z + mb * 4096, Z_ptr, mb * 32, g.col_blk, M_h, D, d_u, g.tid);
}

// =============================================================================
// 6. Resolvent Muon PE-3+1, Factored Resolvent Adam & Sparse Resolvent RMSProp (10 kernels, zero clamps)
// =============================================================================

export fn finalize_step_telemetry(
    partial_sq_f32: [*]addrspace(.global) const f32,
    loss_nats_f32: ?[*]addrspace(.global) const f32,
    inout_scale_norm_bpb_f32: [*]addrspace(.global) f32,
    n_blocks: u32,
    loss_T: u32,
    inv_tokens: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const sm_ptr = smemPtrU32(&sm_rms_warps);

    const w_sum = warpSumF32(if (tid < n_blocks) partial_sq_f32[tid] else 0.0);
    var loss_acc: f32 = 0.0;
    if (loss_T > 0) {
        if (loss_nats_f32) |ln| {
            var i: u32 = tid;
            while (i < loss_T) : (i += 256) loss_acc += ln[i];
        }
    }
    const w_loss = warpSumF32(loss_acc);
    if (lane == 0) {
        stSharedF32(sm_ptr, warp, w_sum);
        stSharedF32(sm_ptr, 8 + warp, w_loss);
    }
    barSync();
    if (warp == 0) {
        const tot_sq = warpSumF32(if (lane < 8) ldSharedF32(sm_ptr, lane) else 0.0);
        const tot_loss = warpSumF32(if (lane < 8) ldSharedF32(sm_ptr, 8 + lane) else 0.0);
        if (lane == 0) {
            inout_scale_norm_bpb_f32[0] = inv_tokens;
            inout_scale_norm_bpb_f32[1] = sqrtExactF32(tot_sq);
            if (loss_T > 0) {
                const step_bpb = (tot_loss * inv_tokens) * LOG2_E;
                const prev_ema = inout_scale_norm_bpb_f32[3];
                const has_ema = inout_scale_norm_bpb_f32[4];
                const new_ema = if (has_ema == 0.0) step_bpb else fmaF32(0.95, prev_ema, 0.05 * step_bpb);
                inout_scale_norm_bpb_f32[2] = step_bpb;
                inout_scale_norm_bpb_f32[3] = new_ema;
                inout_scale_norm_bpb_f32[4] = 1.0;
            }
        }
    }
}

export fn resolvent_adam_row_stats(
    grad_f32: [*]addrspace(.global) const f32,
    s: f32,
    r_state: [*]addrspace(.global) f32,
    n_rows: u32,
    D: u32,
    inv_D: f32,
    beta2: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const row = ctaidX() * 4 + warp;
    if (row >= n_rows) return;
    const base: usize = @as(usize, row) * @as(usize, D);
    var sq: f32 = 0.0;
    var j: u32 = lane;
    while (j < D) : (j += 32) {
        const g = grad_f32[base + j] * s;
        sq = fmaF32(g, g, sq);
    }
    const tot = warpSumF32(sq);
    if (lane == 0) r_state[row] = fmaF32(beta2, r_state[row], (1.0 - beta2) * (tot * inv_D));
}

export fn resolvent_adam_col_stats(grad_f32: [*]addrspace(.global) const f32, s: f32, c_state: [*]addrspace(.global) f32, D: u32, beta2: f32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const j = ctaidX() * 32 + lane;
    const d_usz: usize = D;

    var sq: f32 = 0.0;
    if (j < D) {
        var r: u32 = warp;
        while (r < 256) : (r += 8) {
            const g = grad_f32[@as(usize, r) * d_usz + @as(usize, j)] * s;
            sq = fmaF32(g, g, sq);
        }
    }
    const sm_ptr = smemPtrU32(&sm_radam_cols);
    stSharedF32(sm_ptr, warp * 32 + lane, sq);
    barSync();
    if (warp == 0 and j < D) {
        var tot: f32 = 0.0;
        inline for (0..8) |w| tot += ldSharedF32(sm_ptr, @as(u32, @intCast(w)) * 32 + lane);
        c_state[j] = fmaF32(beta2, c_state[j], (1.0 - beta2) * (tot * (1.0 / 256.0)));
    }
}

export fn resolvent_adam_col_mean(c_state: [*]addrspace(.global) const f32, out_inv_mean_c: [*]addrspace(.global) f32, D: u32, inv_D: f32, sigma0_sq: f32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    var acc: f32 = 0.0;
    var j: u32 = tid;
    while (j < D) : (j += 256) acc += c_state[j];
    const sm_ptr = smemPtrU32(&sm_rms_warps);
    const w_sum = warpSumF32(acc);
    if (lane == 0) stSharedF32(sm_ptr, warp, w_sum);
    barSync();
    if (warp == 0) {
        const tot = warpSumF32(if (lane < 8) ldSharedF32(sm_ptr, lane) else 0.0);
        if (lane == 0) out_inv_mean_c[0] = rcpExactF32(fmaF32(tot, inv_D, sigma0_sq));
    }
}

export fn muon_nesterov_sq(
    noalias grad_f32: [*]addrspace(.global) const f32,
    noalias m_f32: [*]addrspace(.global) f32,
    s: f32,
    noalias mat_offs: [*]addrspace(.global) const u64,
    noalias out_part_sq: [*]addrspace(.global) f32,
    noalias out_g_sq: [*]addrspace(.global) f32,
    mat_elems: u32,
    beta1: f32,
    n_by: u32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const src_base: usize = @intCast(mat_offs[mat]);
    const n4: u32 = mat_elems >> 2;
    const stride: u32 = n_by * 256;
    const one_m_b: f32 = 1.0 - beta1;
    var iv: u32 = blk * 256 + tid;
    var acc: f32 = 0.0;
    var gsq: f32 = 0.0;
    while (iv < n4) : (iv += stride) {
        const sidx = src_base + @as(usize, iv) * 4;
        const gq = qScale(ldQuat(grad_f32, sidx), s);
        const mq = ldQuat(m_f32, sidx);
        gsq += quatNormSq(gq);
        const m_new = qAdd(qScale(mq, beta1), qScale(gq, one_m_b));
        const b_new = qAdd(qScale(m_new, beta1), qScale(gq, one_m_b));
        stQuat(m_f32, sidx, m_new);
        acc += quatNormSq(b_new);
    }
    const sm = smemPtrU32(&sm_muon_sq);
    const ws = warpSumF32(acc);
    const wgs = warpSumF32(gsq);
    if (lane == 0) {
        stSharedF32(sm, warp, ws);
        if (wgs != 0.0) redAddGlobalF32(@intFromPtr(out_g_sq + ((mat * n_by + blk) & 255)), wgs);
    }
    barSync();
    if (tid == 0) {
        var tot: f32 = 0.0;
        inline for (0..8) |w| tot += ldSharedF32(sm, @as(u32, @intCast(w)));
        out_part_sq[@as(usize, mat) * @as(usize, n_by) + @as(usize, blk)] = tot;
    }
}

export fn muon_norm_to_f16(
    noalias grad_f32: [*]addrspace(.global) const f32,
    noalias m_f32: [*]addrspace(.global) const f32,
    s: f32,
    noalias mat_offs: [*]addrspace(.global) const u64,
    noalias part_sq: [*]addrspace(.global) const f32,
    noalias out_X_f16: [*]addrspace(.global) u16,
    mat_elems: u32,
    beta1: f32,
    n_by: u32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    const lane = tid & 31;
    var p_loc: f32 = 0.0;
    const pbase: usize = @as(usize, mat) * @as(usize, n_by);
    var pi: u32 = lane;
    while (pi < n_by) : (pi += 32) p_loc += part_sq[pbase + pi];
    const tot = warpSumF32(p_loc);
    const inv_n = rsqrtExactF32(tot * (1.02 * 1.02) + 1.0e-12);
    const src_base: usize = @intCast(mat_offs[mat]);
    const dst_base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const n8: u32 = mat_elems >> 3;
    const stride: u32 = n_by * 256;
    const one_m_b: f32 = 1.0 - beta1;
    var iv: u32 = blk * 256 + tid;
    while (iv < n8) : (iv += stride) {
        const off = @as(usize, iv) * 8;
        const b0 = qScale(qAdd(qScale(ldQuatMode(true, m_f32, src_base + off), beta1), qScale(ldQuatMode(true, grad_f32, src_base + off), one_m_b * s)), inv_n);
        const b1 = qScale(qAdd(qScale(ldQuatMode(true, m_f32, src_base + off + 4), beta1), qScale(ldQuatMode(true, grad_f32, src_base + off + 4), one_m_b * s)), inv_n);
        stGlobalV4U32Mode(true, @intFromPtr(out_X_f16 + dst_base + off), .{ packF16x2(b0.r, b0.x), packF16x2(b0.y, b0.z), packF16x2(b1.r, b1.x), packF16x2(b1.y, b1.z) });
    }
}

inline fn muonLoadTile(comptime is_x: bool, sm_base: u32, base: u64, r_blk: u32, c_blk: u32, R: u32, C: u32, tid: u32, aligned: bool) void {
    const c_u: u64 = C;
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 256;
        const r: u32 = if (is_x) (idx >> 4) else (idx >> 2);
        const c: u32 = if (is_x) (idx & 15) else (idx & 3);
        const gr: u32 = r_blk + r;
        const gc: u32 = c_blk + c * 8;
        const sm_a = if (is_x) (sm_base + r * 256 + (c ^ (r & 7)) * 16) else (sm_base + r * 64 + (c ^ ((r >> 1) & 3)) * 16);
        if (aligned) {
            cpAsync16Full(sm_a, base + (@as(u64, gr) * c_u + @as(u64, gc)) * 2);
        } else {
            const valid = (gr < R) and (gc < C);
            cpAsync16(sm_a, base + (@as(u64, if (valid) gr else 0) * c_u + @as(u64, if (valid) gc else 0)) * 2, if (valid) 16 else 0);
        }
    }
}

inline fn muonTcLoadStage(comptime is_syrk: bool, sm_base: u32, A_base: u64, B_base: u64, row_blk: u32, col_blk: u32, k_blk: u32, R: u32, C: u32, K: u32, tid: u32, is_diag: bool, aligned_a: bool, aligned_b: bool) void {
    muonLoadTile(false, sm_base, A_base, row_blk, k_blk, R, K, tid, aligned_a);
    if (is_syrk) {
        if (!is_diag) muonLoadTile(false, sm_base + 8192, A_base, col_blk, k_blk, R, K, tid, aligned_a);
    } else muonLoadTile(true, sm_base + 8192, B_base, k_blk, col_blk, K, C, tid, aligned_b);
    cpAsyncCommit();
}

inline fn muonLoadBFrag(comptime is_syrk: bool, smB_cur: u32, wn: u32, np: u32, ks: u32, a_row_l: u32, a_c_l: u32, b_row_l: u32, b_c_l: u32) [4]u32 {
    if (is_syrk) {
        const br = wn + np * 16 + b_row_l;
        return ldMatrixX4(false, smB_cur + br * 64 + ((ks * 2 + b_c_l) ^ ((br >> 1) & 3)) * 16);
    }
    const rk = ks * 16 + a_row_l;
    const ch = ((wn + np * 16) >> 3) + a_c_l;
    return ldMatrixX4(true, smB_cur + rk * 256 + (ch ^ (rk & 7)) * 16);
}

inline fn muonTcLoop(comptime is_syrk: bool, sm_root: u32, A_base: u64, B_base: u64, row_blk: u32, col_blk: u32, R: u32, C: u32, K: u32, tid: u32, wm: u32, wn: u32, lane: u32, is_diag: bool, aligned_a: bool, aligned_b: bool) [2][8][2]u32 {
    var acc: [2][8][2]u32 = @splat(@splat(.{ 0, 0 }));
    const n_k_tiles: u32 = (K + 31) >> 5;
    if (n_k_tiles > 0) {
        muonTcLoadStage(is_syrk, sm_root, A_base, B_base, row_blk, col_blk, 0, R, C, K, tid, is_diag, aligned_a, aligned_b);
        if (n_k_tiles > 1) {
            muonTcLoadStage(is_syrk, sm_root + 16384, A_base, B_base, row_blk, col_blk, 32, R, C, K, tid, is_diag, aligned_a, aligned_b);
            cpAsyncWait(1);
        } else cpAsyncWait(0);
        barSync();
    }
    const a_row_l: u32 = lane & 15;
    const a_c_l: u32 = lane >> 4;
    const b_row_l: u32 = ((lane >> 4) << 3) | (lane & 7);
    const b_c_l: u32 = (lane >> 3) & 1;

    var stg_cur: u32 = 0;
    var stg_ld: u32 = 2;
    var kt: u32 = 0;
    while (kt < n_k_tiles) : (kt += 1) {
        const smA_cur: u32 = sm_root + stg_cur * 16384;
        const smB_cur: u32 = if (is_syrk and is_diag) smA_cur else (smA_cur + 8192);
        if (kt + 2 < n_k_tiles) muonTcLoadStage(is_syrk, sm_root + stg_ld * 16384, A_base, B_base, row_blk, col_blk, (kt + 2) * 32, R, C, K, tid, is_diag, aligned_a, aligned_b);
        var af: [2][2][4]u32 = undefined;
        var bf: [4][4]u32 = undefined;
        inline for (0..2) |ks| inline for (0..2) |ms| {
            const ar = wm + @as(u32, @intCast(ms)) * 16 + a_row_l;
            af[ks][ms] = ldMatrixX4(false, smA_cur + ar * 64 + ((@as(u32, @intCast(ks)) * 2 + a_c_l) ^ ((ar >> 1) & 3)) * 16);
        };
        inline for (0..4) |np| bf[np] = muonLoadBFrag(is_syrk, smB_cur, wn, @intCast(np), 0, a_row_l, a_c_l, b_row_l, b_c_l);
        inline for (0..2) |ks| inline for (0..4) |np| {
            inline for (0..2) |ms| {
                mmaM16N8K16F16(&acc[ms][np * 2], af[ks][ms], bf[np][0], bf[np][1]);
                mmaM16N8K16F16(&acc[ms][np * 2 + 1], af[ks][ms], bf[np][2], bf[np][3]);
            }
            if (ks == 0) bf[np] = muonLoadBFrag(is_syrk, smB_cur, wn, @intCast(np), 1, a_row_l, a_c_l, b_row_l, b_c_l);
        };
        if (kt + 1 < n_k_tiles) {
            if (kt + 2 < n_k_tiles) cpAsyncWait(1) else cpAsyncWait(0);
            barSync();
            stg_cur = if (stg_cur == 2) 0 else stg_cur + 1;
            stg_ld = if (stg_ld == 2) 0 else stg_ld + 1;
        }
    }
    barSync();
    return acc;
}

inline fn smMuonU32Addr(sm_root: u32, rl: u32, c0_l: u32) u32 {
    return sm_root + rl * 256 + ((c0_l >> 3) ^ (rl & 7)) * 16 + (c0_l & 7) * 2;
}

inline fn muonStoreTile(sm_root: u32, base: u64, row_blk: u32, col_blk: u32, R: u32, C: u32, tid: u32) void {
    const c_u: u64 = C;
    inline for (0..8) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 256;
        const r: u32 = idx >> 4;
        const ch: u32 = idx & 15;
        const gr: u32 = row_blk + r;
        const gc: u32 = col_blk + ch * 8;
        if (gr < R and gc < C) stGlobalV4U32(base + (@as(u64, gr) * c_u + @as(u64, gc)) * 2, ldSharedV4U32(sm_root + r * 256 + (ch ^ (r & 7)) * 16));
    }
}

/// Batched FP16-FP16 symmetric SYRK (3-stage cp.async, 1 barSync/tile): `C[m] = alpha*(U[m]*U[m]^T) + beta*D_sym[m] + diag_add*I`.
export fn muon_syrk_f16(
    noalias U_f16: [*]addrspace(.global) const u16,
    noalias D_f16: ?[*]addrspace(.global) const u16,
    noalias C_f16: [*]addrspace(.global) u16,
    R: u32,
    K: u32,
    alpha: f32,
    beta: f32,
    diag_add: f32,
) callconv(.nvptx_kernel) void {
    const n_blk: u32 = (R + 127) >> 7;
    var bi: u32 = 0;
    var rem: u32 = ctaidX();
    while (rem >= n_blk - bi) {
        rem -= n_blk - bi;
        bi += 1;
    }
    const bj: u32 = bi + rem;
    const mat: u64 = ctaidY();
    const tid: u32 = tidX();
    const lane: u32 = tid & 31;
    const r_u: u64 = R;
    const U_base: u64 = @intFromPtr(U_f16) + mat * r_u * @as(u64, K) * 2;
    const C_base: u64 = @intFromPtr(C_f16) + mat * r_u * r_u * 2;
    const row_blk: u32 = bi * 128;
    const col_blk: u32 = bj * 128;
    const is_diag: bool = (bi == bj);
    const aligned: bool = ((R & 127) == 0) and ((K & 31) == 0);
    const wm: u32 = (tid >> 6) * 32;
    const wn: u32 = ((tid >> 5) & 1) * 64;
    const sm_root: u32 = smemPtrU32(&sm_tc_buf);
    const acc = muonTcLoop(true, sm_root, U_base, 0, row_blk, col_blk, R, R, K, tid, wm, wn, lane, is_diag, aligned, aligned);

    const grp: u32 = lane >> 2;
    const tid_g: u32 = lane & 3;
    const has_d = (beta != 0.0) and (D_f16 != null);
    const D_base: u64 = if (D_f16) |dp| @intFromPtr(dp) + mat * r_u * r_u * 2 else 0;
    inline for (0..2) |ms| {
        const r0_l = wm + @as(u32, @intCast(ms)) * 16 + grp;
        inline for (0..8) |ns| {
            const c0_l = wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
            const gc0 = col_blk + c0_l;
            inline for (0..2) |half| {
                const rl = r0_l + @as(u32, @intCast(half)) * 8;
                const gr = row_blk + rl;
                var v = unpackF16x2(acc[ms][ns][half]);
                v[0] *= alpha;
                v[1] *= alpha;
                if (has_d and gr < R and gc0 < R) {
                    const dv = unpackF16x2(ldGlobalU32(D_base + (@as(u64, gr) * r_u + @as(u64, gc0)) * 2));
                    v[0] = fmaF32(beta, dv[0], v[0]);
                    v[1] = fmaF32(beta, dv[1], v[1]);
                }
                if (is_diag and diag_add != 0.0) {
                    if (gr == gc0) v[0] += diag_add;
                    if (gr == gc0 + 1) v[1] += diag_add;
                }
                stSharedU32Byte(smMuonU32Addr(sm_root, rl, c0_l), packF16x2(v[0], v[1]));
            }
        }
    }
    barSync();
    muonStoreTile(sm_root, C_base, row_blk, col_blk, R, R, tid);
    if (!is_diag) {
        inline for (0..8) |it| {
            const idx: u32 = tid + @as(u32, @intCast(it)) * 256;
            const rd: u32 = idx >> 4;
            const chd: u32 = idx & 15;
            const gr: u32 = col_blk + rd;
            const gc: u32 = row_blk + chd * 8;
            if (gr < R and gc < R) {
                var v4: [4]u32 = undefined;
                const chs = rd >> 3;
                const ins = rd & 7;
                inline for (0..4) |p| {
                    const sr0 = chd * 8 + @as(u32, @intCast(p)) * 2;
                    const sr1 = sr0 + 1;
                    v4[p] = @as(u32, ldSharedU16(sm_root + sr0 * 256 + (chs ^ (sr0 & 7)) * 16 + ins * 2)) | (@as(u32, ldSharedU16(sm_root + sr1 * 256 + (chs ^ (sr1 & 7)) * 16 + ins * 2)) << 16);
                }
                stGlobalV4U32(C_base + (@as(u64, gr) * r_u + @as(u64, gc)) * 2, v4);
            }
        }
    }
}

/// Batched FP16-FP16 GEMM (`128x128` 3-stage cp.async, `Y[m] = B[m] @ X[m]`) with optional fused final-step weight update.
export fn muon_gemm_f16(
    noalias B_f16: [*]addrspace(.global) const u16,
    noalias X_f16: [*]addrspace(.global) const u16,
    noalias Y_f16: ?[*]addrspace(.global) u16,
    noalias W_f32: ?[*]addrspace(.global) f32,
    noalias W_bf16: ?[*]addrspace(.global) u16,
    noalias mat_offs: ?[*]addrspace(.global) const u64,
    noalias mat_mults: ?[*]addrspace(.global) const f32,
    R: u32,
    C: u32,
    lr_muon: f32,
    lr_wd: f32,
) callconv(.nvptx_kernel) void {
    const n_r: u32 = (R + 127) >> 7;
    const n_c: u32 = (C + 127) >> 7;
    const blk_id: u32 = ctaidX();
    const g_id: u32 = blk_id / (4 * n_c);
    const r0: u32 = g_id * 4;
    const g_r: u32 = @min(@as(u32, 4), n_r - r0);
    const rem: u32 = blk_id - g_id * 4 * n_c;
    const bj: u32 = rem / g_r;
    const bi: u32 = r0 + (rem - bj * g_r);
    const mat: u64 = ctaidY();
    const tid: u32 = tidX();
    const lane: u32 = tid & 31;
    const r_u: u64 = R;
    const c_u: u64 = C;
    const row_blk: u32 = bi * 128;
    const col_blk: u32 = bj * 128;
    const wm: u32 = (tid >> 6) * 32;
    const wn: u32 = ((tid >> 5) & 1) * 64;
    const sm_root: u32 = smemPtrU32(&sm_tc_buf);
    const acc = muonTcLoop(false, sm_root, @intFromPtr(B_f16) + mat * r_u * r_u * 2, @intFromPtr(X_f16) + mat * r_u * c_u * 2, row_blk, col_blk, R, C, R, tid, wm, wn, lane, false, (R & 127) == 0, ((R & 31) == 0) and ((C & 127) == 0));

    const grp: u32 = lane >> 2;
    const tid_g: u32 = lane & 3;
    inline for (0..2) |ms| {
        const r0_l = wm + @as(u32, @intCast(ms)) * 16 + grp;
        inline for (0..8) |ns| {
            const c0_l = wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
            inline for (0..2) |half| {
                const rl = r0_l + @as(u32, @intCast(half)) * 8;
                stSharedU32Byte(smMuonU32Addr(sm_root, rl, c0_l), acc[ms][ns][half]);
            }
        }
    }
    barSync();
    if (W_f32) |wf| {
        const wb = W_bf16.?;
        const w_base: usize = @intCast(mat_offs.?[mat]);
        const mult = mat_mults.?[mat];
        const lm = lr_muon * mult;
        const lw = lr_wd * mult;
        inline for (0..8) |it| {
            const idx: u32 = tid + @as(u32, @intCast(it)) * 256;
            const r: u32 = idx >> 4;
            const ch: u32 = idx & 15;
            const gr: u32 = row_blk + r;
            const gc: u32 = col_blk + ch * 8;
            if (gr < R and gc < C) {
                const v4 = ldSharedV4U32(sm_root + r * 256 + (ch ^ (r & 7)) * 16);
                const didx = w_base + @as(usize, gr) * @as(usize, C) + @as(usize, gc);
                const w0 = ldQuatMode(true, wf, didx);
                const w1 = ldQuatMode(true, wf, didx + 4);
                inline for (0..2) |p| {
                    const w = if (p == 0) w0 else w1;
                    const x01 = unpackF16x2(v4[p * 2]);
                    const x23 = unpackF16x2(v4[p * 2 + 1]);
                    const wn_q = Quat{ .r = fmaF32(-lm, x01[0], fmaF32(-lw, w.r, w.r)), .x = fmaF32(-lm, x01[1], fmaF32(-lw, w.x, w.x)), .y = fmaF32(-lm, x23[0], fmaF32(-lw, w.y, w.y)), .z = fmaF32(-lm, x23[1], fmaF32(-lw, w.z, w.z)) };
                    stQuatMode(true, wf, didx + p * 4, wn_q);
                    stQuatBf16(wb, didx + p * 4, wn_q);
                }
            }
        }
    } else {
        muonStoreTile(sm_root, @intFromPtr(Y_f16.?) + mat * r_u * c_u * 2, row_blk, col_blk, R, C, tid);
    }
}

inline fn radamStep(grad_f32: [*]addrspace(.global) f32, m_f32: [*]addrspace(.global) f32, idx: u32, s: f32, beta1: f32) struct { m_new: f32, g_sq: f32 } {
    const g = grad_f32[idx] * s;
    grad_f32[idx] = 0.0;
    const m_new = fmaF32(beta1, m_f32[idx], (1.0 - beta1) * g);
    m_f32[idx] = m_new;
    return .{ .m_new = m_new, .g_sq = g * g };
}

export fn muon_radam_emb_bias(
    W_f32: [*]addrspace(.global) f32,
    W_bf16: [*]addrspace(.global) u16,
    grad_f32: [*]addrspace(.global) f32,
    m_f32: [*]addrspace(.global) f32,
    r_state: [*]addrspace(.global) const f32,
    c_state: [*]addrspace(.global) const f32,
    inv_mean_c: [*]addrspace(.global) const f32,
    vb_state: [*]addrspace(.global) f32,
    s: f32,
    out_g_sq: [*]addrspace(.global) f32,
    n_emb: u32,
    n_decay: u32,
    n_bias: u32,
    D: u32,
    L: u32,
    lr_e: f32,
    lr_b: f32,
    beta1: f32,
    beta2: f32,
    sigma0_sq: f32,
    wd: f32,
    emb_mult: f32,
    layer_mults: [*]addrspace(.global) const f32,
) callconv(.nvptx_kernel) void {
    const tid_g = ctaidX() * 256 + tidX();
    var g_sq: f32 = 0.0;
    if (tid_g < n_emb) {
        const st = radamStep(grad_f32, m_f32, tid_g, s, beta1);
        g_sq = st.g_sq;
        const half = tid_g / (256 * D);
        const row = tid_g / D;
        const v = r_state[row] * (c_state[half * D + (tid_g - row * D)] * inv_mean_c[half * 4]);
        const step = st.m_new * rsqrtExactF32(fmaF32(st.m_new, st.m_new, v + sigma0_sq));
        const lr_e_eff = lr_e * emb_mult;
        const w = fmaF32(-lr_e_eff, step, fmaF32(-lr_e_eff * wd, W_f32[tid_g], W_f32[tid_g]));
        W_f32[tid_g] = w;
        W_bf16[tid_g] = f32ToBf16Bits(w);
    } else if (tid_g < n_emb + n_bias) {
        const b = tid_g - n_emb;
        const idx = n_decay + b;
        const st = radamStep(grad_f32, m_f32, idx, s, beta1);
        g_sq = st.g_sq;
        const v = fmaF32(beta2, vb_state[b], (1.0 - beta2) * g_sq);
        vb_state[b] = v;
        const step = st.m_new * rsqrtExactF32(fmaF32(st.m_new, st.m_new, v + sigma0_sq));
        const n_bg = L * D;
        const off_fir = n_bg + 2 * L * 16;
        const off_bout = off_fir + L * 4 * D;
        const is_fir = b >= off_fir and b < off_bout;
        const l_idx = if (b < n_bg) (b / D) else if (b < off_fir) ((b - n_bg) >> 5) else if (is_fir) ((b - off_fir) / (4 * D)) else (L - 1);
        const lr_eff = lr_b * layer_mults[l_idx];
        var w = W_f32[idx];
        if (is_fir) {
            const loc = (b - off_fir) % (4 * D);
            const w_id: f32 = if (loc < D and (loc & 3) == 0) 1.0 else 0.0;
            w = fmaF32(-lr_eff * wd, w - w_id, w);
        }
        W_f32[idx] = fmaF32(-lr_eff, step, w);
    }
    const ws = warpSumF32(g_sq);
    if ((tidX() & 31) == 0 and ws != 0.0) redAddGlobalF32(@intFromPtr(out_g_sq + (ctaidX() & 255)), ws);
}

export fn sparse_2d_resolvent_upd(M_f32: [*]addrspace(.global) f32, gM_f32: [*]addrspace(.global) f32, v_row_f32: [*]addrspace(.global) f32, inout_dirty_u8: [*]addrspace(.global) u8, inv_toks: f32, out_g_sq: [*]addrspace(.global) f32, n_rows: u32, row_elems: u32, lr_s: f32, beta2: f32, sigma0_sq: f32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const row = ctaidX() * 4 + (tid >> 5);
    if (row >= n_rows or inout_dirty_u8[row] == 0) return;
    const lane = tid & 31;
    if (lane == 0) inout_dirty_u8[row] = 0;
    const base = @as(usize, row) * @as(usize, row_elems);
    const row_q = row_elems >> 2;
    var sq: f32 = 0.0;
    var jq = lane;
    while (jq < row_q) : (jq += 32) sq += quatNormSq(qScale(ldQuat(gM_f32, base + 4 * jq), inv_toks));
    const row_sq = warpSumF32(sq);
    const zq = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    if (row_sq == 0.0) {
        jq = lane;
        while (jq < row_q) : (jq += 32) stQuat(gM_f32, base + 4 * jq, zq);
        return;
    }
    const g_ms = row_sq * rcpExactF32(@as(f32, @floatFromInt(row_elems)));
    const v_new = fmaF32(beta2, v_row_f32[row], (1.0 - beta2) * g_ms);
    if (lane == 0) {
        v_row_f32[row] = v_new;
        redAddGlobalF32(@intFromPtr(out_g_sq + (ctaidX() & 255)), row_sq);
    }
    const step = -lr_s * rsqrtExactF32(g_ms + v_new + sigma0_sq) * inv_toks;
    jq = lane;
    while (jq < row_q) : (jq += 32) {
        const off = base + 4 * jq;
        const g = ldQuat(gM_f32, off);
        const m = ldQuat(M_f32, off);
        stQuat(gM_f32, off, zq);
        stQuat(M_f32, off, .{ .r = fmaF32(step, g.r, m.r), .x = fmaF32(step, g.x, m.x), .y = fmaF32(step, g.y, m.y), .z = fmaF32(step, g.z, m.z) });
    }
}
