//! Canonical Pure-Zig `nvptx64-cuda` Kernel Suite (`45` kernels — zero `exp()`, zero dead ablations).
//!
//!   - Common + mHC + Engram + FIR (17): f32_to_bf16, mhc_{embed_pre0_fwd_bf16,post_pre_fwd_bf16,top_bwd_f32,pre_post_bwd,pre0_embed_bwd_f32},
//!                     embed_grad_tile_f32, reduce_rows_add_f32, born_cayley_ce_fwd_bwd (Born-Cayley k=4), hamilton_{e_expand_bf16,de_fold_f32},
//!                     qglu_{fwd,bwd}_bf16, sparse_2d_{fwd_bf16,bwd_f32}, qfir_{fwd_bf16,bwd_f32}.
//!   - 1D Cayley (2):  quat_1d_{fwd,bwd}_fused.
//!   - 2D WY (8):      q2d_prep_fwd_wy, q2d_build_T_inv_L_and_QA, q2d_wy_{fwd,bwd}_fused,
//!                     q2d_readout_{fwd,bwd}, q2d_bwd_slot_decay, q2d_chunk_prep_bwd.
//!   - Q2D Bank (7):   hq2d_{prep_fwd,bank_sim_fwd,build_Wr_fwd,read_bwd,bank_sim_bwd,prep_bwd,rtrl_update_x}.
//!   - RTRL (2):       rtrl_q1d_fused_update, rtrl_q2d_chunk_fused.
//!   - Optimizer (9):  finalize_step_telemetry, resolvent_adam_*, muon_*.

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
inline fn gridDimX() u32 {
    return ptxU32("%%nctaid.x");
}
extern fn @"llvm.nvvm.barrier0"() void;
inline fn barSync() void {
    @"llvm.nvvm.barrier0"();
}
inline fn warpSync() void {
    asm volatile ("bar.warp.sync 0xffffffff;");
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
inline fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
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
inline fn shflXorF32(val: f32, mask: u32) f32 {
    return shflF32("bfly", "31", val, mask);
}
inline fn warpSumF32(val: f32) f32 {
    var v = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |m| v += shflXorF32(v, m);
    return v;
}
inline fn warpScanProd2(comptime up: bool, al: f32, lane: u32) f32 {
    var p = al;
    inline for (.{ 2, 4, 8, 16 }) |d| {
        const t = if (up) shflUpF32(p, d) else shflDownF32(p, d);
        if (if (up) lane >= d else lane + d < 32) p *= t;
    }
    if (up) return p;
    const dn = shflDownF32(p, 2);
    return if (lane < 30) dn else 1.0;
}
inline fn warpAffineScan2(comptime up: bool, init_v: f32, pw: [4]f32) f32 {
    var v = init_v;
    inline for (0..4) |i| v = fmaF32(pw[i], if (up) shflUpF32(v, @as(u32, 2) << @intCast(i)) else shflDownF32(v, @as(u32, 2) << @intCast(i)), v);
    return v;
}

const Quat = struct { r: f32, x: f32, y: f32, z: f32 };

inline fn qMul(a: Quat, b: Quat) Quat {
    return qMulAdd(a, b, .{ .r = 0, .x = 0, .y = 0, .z = 0 });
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
    var r: f32, var x: f32, var y: f32, var z: f32 = .{ undefined, undefined, undefined, undefined };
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
    var p0: u32, var p1: u32 = .{ undefined, undefined };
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
    const p, const w2 = .{ 1.0 + r, fmaF32(wx, wx, fmaF32(wy, wy, wz * wz)) };
    const inv = rcpExactF32(fmaF32(p, p, w2));
    const opm_r, const neg_2inv = .{ 2.0 * p * inv, -2.0 * inv };
    const mx, const my, const mz = .{ wx * neg_2inv, wy * neg_2inv, wz * neg_2inv };
    return .{ .mu = .{ .r = opm_r - 1.0, .x = mx, .y = my, .z = mz }, .gamma = .{ .r = r * opm_r, .x = r * mx, .y = r * my, .z = r * mz }, .r = r, .inv = inv, .p = p };
}

// =============================================================================
// 1. Common, mHC, Engram, k=4 Quaternion FIR & 2D Readout Kernels (18 + 2 = 20)
// =============================================================================

/// Vectorized `128-bit` FP32 -> `64-bit` BF16 converter (`n_rows` contiguous or strided rows of `row_q * 4` floats).
export fn f32_to_bf16(src_f32: [*]addrspace(.global) const f32, dst_bf16: [*]addrspace(.global) u16, n_rows: u32, row_q: u32, src_stride_q: u32) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n_rows * row_q) return;
    const r, const q = .{ idx / row_q, idx % row_q };
    stQuatBf16(dst_bf16, @as(usize, idx) * 4, ldQuat(src_f32, (@as(usize, r) * @as(usize, src_stride_q) + @as(usize, q)) * 4));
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
inline fn qLin4Arr(c: [4]f32, x: [4]Quat) Quat {
    return .{ .r = fmaF32(c[0], x[0].r, fmaF32(c[1], x[1].r, fmaF32(c[2], x[2].r, c[3] * x[3].r))), .x = fmaF32(c[0], x[0].x, fmaF32(c[1], x[1].x, fmaF32(c[2], x[2].x, c[3] * x[3].x))), .y = fmaF32(c[0], x[0].y, fmaF32(c[1], x[1].y, fmaF32(c[2], x[2].y, c[3] * x[3].y))), .z = fmaF32(c[0], x[0].z, fmaF32(c[1], x[1].z, fmaF32(c[2], x[2].z, c[3] * x[3].z))) };
}
inline fn ldQuat4Mode(comptime cs: bool, ptr: [*]addrspace(.global) const f32, idx: usize, td: usize) [4]Quat {
    return .{ ldQuatMode(cs, ptr, idx), ldQuatMode(cs, ptr, td + idx), ldQuatMode(cs, ptr, 2 * td + idx), ldQuatMode(cs, ptr, 3 * td + idx) };
}
inline fn stQuat4Mode(comptime cs: bool, ptr: [*]addrspace(.global) f32, idx: usize, td: usize, qs: [4]Quat) void {
    inline for (0..4) |s| stQuatMode(cs, ptr, s * td + idx, qs[s]);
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

inline fn mhcTokGeom(D: u32) struct { warp: u32, lane: u32, bt: u32, d_u: usize, row_off: usize, row4_off: usize, qd: u32 } {
    const tid = tidX();
    const warp, const lane = .{ tid >> 5, tid & 31 };
    const bt = ctaidX() * 4 + warp;
    const d_u: usize = D;
    const row_off = @as(usize, bt) * d_u;
    return .{ .warp = warp, .lane = lane, .bt = bt, .d_u = d_u, .row_off = row_off, .row4_off = row_off * 4, .qd = D >> 2 };
}

export fn mhc_embed_pre0_fwd_bf16(E_f32: [*]addrspace(.global) const f32, seq_i16: [*]addrspace(.global) const i16, b_hc0_f32: [*]addrspace(.global) const f32, out_X4_f32: [*]addrspace(.global) f32, out_Xn0_bf16: [*]addrspace(.global) u16, out_rstd0_f32: [*]addrspace(.global) f32, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const g = mhcTokGeom(D);
    if (g.bt >= T) return;
    const s = seq_i16[g.bt];
    const valid = (s >= 0 and s < 256);
    const e_off: usize = if (valid) (@as(usize, @intCast(s)) * g.d_u) else 0;
    const s_hp = 0.5 * (sigAlgF32(b_hc0_f32[0]) + sigAlgF32(b_hc0_f32[1]) + sigAlgF32(b_hc0_f32[2]) + sigAlgF32(b_hc0_f32[3]));
    var sq_sum: f32 = 0.0;
    var k: u32 = g.lane;
    while (k < g.qd) : (k += 32) {
        const d4: usize = @as(usize, k) * 4;
        const q: Quat = if (valid) ldQuat(E_f32, e_off + d4) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
        stQuat4Mode(true, out_X4_f32, g.row4_off + d4, g.d_u, .{ q, q, q, q });
        sq_sum += quatNormSq(qScale(q, s_hp));
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
    if (g.lane == 0) out_rstd0_f32[g.bt] = rstd;
    const sc = s_hp * rstd;
    k = g.lane;
    while (k < g.qd) : (k += 32) {
        const d4: usize = @as(usize, k) * 4;
        const q: Quat = if (valid) ldQuat(E_f32, e_off + d4) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
        stQuatBf16(out_Xn0_bf16, g.row_off + d4, qScale(q, sc));
    }
}

inline fn mhcStep4(inout_X4_f32: [*]addrspace(.global) f32, proj_bf16: [*]addrspace(.global) const u16, out_Xf_f32: ?[*]addrspace(.global) f32, idx4: usize, idx1: usize, d_u: usize, cols: [4]Quat, ho: [4]f32, hp: [4]f32, is_last: u32) Quat {
    const x = ldQuat4Mode(true, inout_X4_f32, idx4, d_u);
    const pv = ldQuatBf16(proj_bf16, idx1);
    const y = [4]Quat{
        qAdd(qLin4Arr(.{ cols[0].r, cols[1].r, cols[2].r, cols[3].r }, x), qScale(pv, ho[0])),
        qAdd(qLin4Arr(.{ cols[0].x, cols[1].x, cols[2].x, cols[3].x }, x), qScale(pv, ho[1])),
        qAdd(qLin4Arr(.{ cols[0].y, cols[1].y, cols[2].y, cols[3].y }, x), qScale(pv, ho[2])),
        qAdd(qLin4Arr(.{ cols[0].z, cols[1].z, cols[2].z, cols[3].z }, x), qScale(pv, ho[3])),
    };
    stQuat4Mode(true, inout_X4_f32, idx4, d_u, y);
    const u = qLin4Arr(hp, y);
    if (is_last != 0) stQuat(out_Xf_f32.?, idx1, u);
    return u;
}

var sm_mhc_u: [4 * 2048]f32 align(16) addrspace(.shared) = undefined;

export fn mhc_post_pre_fwd_bf16(inout_X4_f32: [*]addrspace(.global) f32, proj_bf16: [*]addrspace(.global) const u16, b_cur_f32: [*]addrspace(.global) const f32, b_nxt_f32: ?[*]addrspace(.global) const f32, out_Xn_bf16: [*]addrspace(.global) u16, out_rstd_f32: [*]addrspace(.global) f32, out_Xf_f32: ?[*]addrspace(.global) f32, T: u32, D: u32, is_last: u32) callconv(.nvptx_kernel) void {
    const g = mhcTokGeom(D);
    if (g.bt >= T) return;
    const ho = [4]f32{ 2.0 * sigAlgF32(b_cur_f32[4]), 2.0 * sigAlgF32(b_cur_f32[5]), 2.0 * sigAlgF32(b_cur_f32[6]), 2.0 * sigAlgF32(b_cur_f32[7]) };
    const hp: [4]f32 = if (is_last != 0) .{ 0.25, 0.25, 0.25, 0.25 } else .{ 0.5 * sigAlgF32(b_nxt_f32.?[0]), 0.5 * sigAlgF32(b_nxt_f32.?[1]), 0.5 * sigAlgF32(b_nxt_f32.?[2]), 0.5 * sigAlgF32(b_nxt_f32.?[3]) };
    const cols = so4Cols(unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]).q, unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]).q);
    const use_sm = D <= 2048;
    const sm_w: usize = @as(usize, g.warp) * 2048 + @as(usize, g.lane);
    var sq_sum: f32 = 0.0;
    var k: u32 = g.lane;
    while (k < g.qd) : (k += 32) {
        const d4 = @as(usize, k) * 4;
        const u = mhcStep4(inout_X4_f32, proj_bf16, out_Xf_f32, g.row4_off + d4, g.row_off + d4, g.d_u, cols, ho, hp, is_last);
        if (use_sm) {
            const sb = sm_w + @as(usize, k & ~@as(u32, 31)) * 4;
            sm_mhc_u[sb], sm_mhc_u[sb + 32], sm_mhc_u[sb + 64], sm_mhc_u[sb + 96] = .{ u.r, u.x, u.y, u.z };
        }
        sq_sum += quatNormSq(u);
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
    if (g.lane == 0) out_rstd_f32[g.bt] = rstd;
    k = g.lane;
    while (k < g.qd) : (k += 32) {
        const d4 = @as(usize, k) * 4;
        const u: Quat = if (use_sm) blk: {
            const sb = sm_w + @as(usize, k & ~@as(u32, 31)) * 4;
            break :blk .{ .r = sm_mhc_u[sb], .x = sm_mhc_u[sb + 32], .y = sm_mhc_u[sb + 64], .z = sm_mhc_u[sb + 96] };
        } else if (is_last != 0) ldQuat(out_Xf_f32.?, g.row_off + d4) else qLin4Arr(hp, ldQuat4Mode(true, inout_X4_f32, g.row4_off + d4, g.d_u));
        stQuatBf16(out_Xn_bf16, g.row_off + d4, qScale(u, rstd));
    }
}

export fn mhc_top_bwd_f32(dXn_f32: [*]addrspace(.global) const f32, Xf_f32: [*]addrspace(.global) const f32, rstd_f: [*]addrspace(.global) const f32, out_dX4_f32: [*]addrspace(.global) f32, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const g = mhcTokGeom(D);
    if (g.bt >= T) return;
    const rstd = rstd_f[g.bt];
    var gx_sum: f32 = 0.0;
    var k: u32 = g.lane;
    while (k < g.qd) : (k += 32) {
        const idx = g.row_off + @as(usize, k) * 4;
        gx_sum += qDot(ldQuat(dXn_f32, idx), ldQuat(Xf_f32, idx));
    }
    const mgx = warpSumF32(gx_sum) * rstd * rstd * rcpExactF32(@as(f32, @floatFromInt(D)));
    k = g.lane;
    while (k < g.qd) : (k += 32) {
        const d4 = @as(usize, k) * 4;
        const dx = qScale(qRmsNormBwd(ldQuat(dXn_f32, g.row_off + d4), ldQuat(Xf_f32, g.row_off + d4), rstd, mgx), 0.25);
        stQuat4Mode(true, out_dX4_f32, g.row4_off + d4, g.d_u, .{ dx, dx, dx, dx });
    }
}

inline fn ldSm4(sm_ptr: u32, off: u32) [4]f32 {
    return .{ ldSharedF32(sm_ptr, off), ldSharedF32(sm_ptr, off + 1), ldSharedF32(sm_ptr, off + 2), ldSharedF32(sm_ptr, off + 3) };
}
inline fn stSmQuat(sm_ptr: u32, off: u32, q: Quat) void {
    stSharedF32(sm_ptr, off, q.r);
    stSharedF32(sm_ptr, off + 1, q.x);
    stSharedF32(sm_ptr, off + 2, q.y);
    stSharedF32(sm_ptr, off + 3, q.z);
}

export fn mhc_pre_post_bwd(inout_X4_f32: [*]addrspace(.global) f32, proj_bf16: [*]addrspace(.global) const u16, b_cur_f32: [*]addrspace(.global) const f32, b_nxt_f32: ?[*]addrspace(.global) const f32, dXn_nxt_f32: ?[*]addrspace(.global) const f32, Xn_nxt_bf16: ?[*]addrspace(.global) const u16, rstd_nxt_f32: ?[*]addrspace(.global) const f32, inout_dX4_f32: [*]addrspace(.global) f32, out_dproj_bf16: [*]addrspace(.global) u16, out_gb_cur_f32: [*]addrspace(.global) f32, out_gb_nxt_f32: ?[*]addrspace(.global) f32, T: u32, D: u32, has_pre_nxt: u32) callconv(.nvptx_kernel) void {
    @setEvalBranchQuota(10000);
    const tid = tidX();
    const warp, const lane, const d_u: usize, const qd = .{ tid >> 5, tid & 31, D, D >> 2 };
    const inv_d, const has_nxt, const sm_ptr = .{ rcpExactF32(@as(f32, @floatFromInt(D))), has_pre_nxt != 0, smemPtrU32(&sm_hc_red) };
    if (tid == 0) {
        const cols = so4Cols(unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]).q, unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]).q);
        inline for (0..4) |j| stSmQuat(sm_ptr, @intCast(j * 4), cols[j]);
        inline for (0..4) |s| stSharedF32(sm_ptr, @intCast(16 + s), 2.0 * sigAlgF32(b_cur_f32[4 + s]));
        inline for (0..4) |s| stSharedF32(sm_ptr, @intCast(20 + s), if (has_nxt) 0.5 * sigAlgF32(b_nxt_f32.?[s]) else 0.0);
    }
    barSync();
    var dhp, var dho, var w = .{ [_]f32{ 0, 0, 0, 0 }, [_]f32{ 0, 0, 0, 0 }, [_]f32{ 0, 0, 0, 0, 0, 0 } };
    const bt_stride = gridDimX() * 4;
    var bt = ctaidX() * 4 + warp;
    while (bt < T) : (bt += bt_stride) {
        const row_off = @as(usize, bt) * d_u;
        const row4_off = row_off * 4;
        var rstd_n: f32, var mdot_n: f32 = .{ 0.0, 0.0 };
        if (has_nxt) {
            rstd_n = rstd_nxt_f32.?[bt];
            var gx: f32 = 0.0;
            var k0: u32 = lane;
            while (k0 < qd) : (k0 += 32) gx += qDot(ldQuat(dXn_nxt_f32.?, row_off + @as(usize, k0) * 4), ldQuatBf16(Xn_nxt_bf16.?, row_off + @as(usize, k0) * 4));
            mdot_n = warpSumF32(gx) * inv_d;
        }
        var k: u32 = lane;
        while (k < qd) : (k += 32) {
            const d4 = @as(usize, k) * 4;
            const idx, const idx4 = .{ row_off + d4, row4_off + d4 };
            var y, var dy = .{ ldQuat4Mode(true, inout_X4_f32, idx4, d_u), ldQuat4Mode(true, inout_dX4_f32, idx4, d_u) };
            if (has_nxt) {
                const du = qScale(qSub(ldQuat(dXn_nxt_f32.?, idx), qScale(ldQuatBf16(Xn_nxt_bf16.?, idx), mdot_n)), rstd_n);
                inline for (0..4) |s| {
                    dy[s] = qAdd(dy[s], qScale(du, ldSharedF32(sm_ptr, @intCast(20 + s))));
                    dhp[s] += qDot(du, y[s]);
                }
            }
            const pv = ldQuatBf16(proj_bf16, idx);
            const ho = ldSm4(sm_ptr, 16);
            inline for (0..4) |s| {
                y[s] = qSub(y[s], qScale(pv, ho[s]));
                dho[s] += qDot(dy[s], pv);
            }
            stQuatBf16(out_dproj_bf16, idx, qLin4Arr(ho, dy));
            w[0] += qDot(dy[1], y[0]) - qDot(dy[0], y[1]);
            w[1] += qDot(dy[2], y[3]) - qDot(dy[3], y[2]);
            w[2] += qDot(dy[2], y[0]) - qDot(dy[0], y[2]);
            w[3] += qDot(dy[3], y[1]) - qDot(dy[1], y[3]);
            w[4] += qDot(dy[3], y[0]) - qDot(dy[0], y[3]);
            w[5] += qDot(dy[1], y[2]) - qDot(dy[2], y[1]);
            inline for (0..4) |j| stQuatMode(true, inout_X4_f32, idx4 + j * d_u, qLin4Arr(ldSm4(sm_ptr, @intCast(j * 4)), y));
            inline for (0..4) |j| stQuatMode(true, inout_dX4_f32, idx4 + j * d_u, qLin4Arr(ldSm4(sm_ptr, @intCast(j * 4)), dy));
        }
    }
    barSync();
    const acc14 = [14]f32{ dhp[0], dhp[1], dhp[2], dhp[3], dho[0], dho[1], dho[2], dho[3], w[0], w[1], w[2], w[3], w[4], w[5] };
    inline for (0..14) |i| {
        const vs = warpSumF32(acc14[i]);
        if (lane == 0) stSharedF32(sm_ptr, warp * 16 + @as(u32, @intCast(i)), vs);
    }
    barSync();
    if (tid == 0) {
        if (has_nxt) inline for (0..4) |s| redAddGlobalF32(@intFromPtr(out_gb_nxt_f32.? + s), smSum4(sm_ptr, @intCast(s), 16) * 0.5 * sigAlgDerivF32(b_nxt_f32.?[s]));
        inline for (0..4) |s| redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 4 + s), smSum4(sm_ptr, @intCast(4 + s), 16) * 2.0 * sigAlgDerivF32(b_cur_f32[4 + s]));
        const pu = unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]);
        const qu = unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]);
        const ws = [6]f32{ smSum4(sm_ptr, 8, 16), smSum4(sm_ptr, 9, 16), smSum4(sm_ptr, 10, 16), smSum4(sm_ptr, 11, 16), smSum4(sm_ptr, 12, 16), smSum4(sm_ptr, 13, 16) };
        const dp_p = qMul(.{ .r = 0.0, .x = ws[0] - ws[1], .y = ws[2] - ws[3], .z = ws[4] - ws[5] }, pu.q);
        const dq_p = qMul(qu.q, .{ .r = 0.0, .x = ws[0] + ws[1], .y = ws[2] + ws[3], .z = ws[4] + ws[5] });
        const g6 = [6]f32{ pu.r * dp_p.x, pu.r * dp_p.y, pu.r * dp_p.z, qu.r * dq_p.x, qu.r * dq_p.y, qu.r * dq_p.z };
        inline for (0..6) |j| redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 8 + j), g6[j]);
    }
}

export fn mhc_pre0_embed_bwd_f32(dXn_f32: [*]addrspace(.global) const f32, X4_0_f32: [*]addrspace(.global) const f32, b_hc0_f32: [*]addrspace(.global) const f32, rstd0_f32: [*]addrspace(.global) const f32, dX4_0_f32: [*]addrspace(.global) const f32, out_dX_emb_f32: [*]addrspace(.global) f32, out_gb0_f32: [*]addrspace(.global) f32, T: u32, D: u32) callconv(.nvptx_kernel) void {
    @setEvalBranchQuota(10000);
    const g = mhcTokGeom(D);
    const c0 = [4]f32{ b_hc0_f32[0], b_hc0_f32[1], b_hc0_f32[2], b_hc0_f32[3] };
    const s_hp = 0.5 * (sigAlgF32(c0[0]) + sigAlgF32(c0[1]) + sigAlgF32(c0[2]) + sigAlgF32(c0[3]));
    var dhp_s: f32 = 0.0;
    if (g.bt < T) {
        const rstd = rstd0_f32[g.bt];
        var gx: f32 = 0.0;
        var k: u32 = g.lane;
        while (k < g.qd) : (k += 32) {
            const d4 = @as(usize, k) * 4;
            gx += qDot(ldQuat(dXn_f32, g.row_off + d4), qScale(ldQuat(X4_0_f32, g.row4_off + d4), s_hp));
        }
        const mgx = warpSumF32(gx) * rstd * rstd * rcpExactF32(@as(f32, @floatFromInt(D)));
        k = g.lane;
        while (k < g.qd) : (k += 32) {
            const d4 = @as(usize, k) * 4;
            const x = ldQuat(X4_0_f32, g.row4_off + d4);
            const du = qRmsNormBwd(ldQuat(dXn_f32, g.row_off + d4), qScale(x, s_hp), rstd, mgx);
            dhp_s += qDot(du, x);
            const dx4 = ldQuat4Mode(true, dX4_0_f32, g.row4_off + d4, g.d_u);
            stQuat(out_dX_emb_f32, g.row_off + d4, qAdd(qAdd(qAdd(dx4[0], dx4[1]), qAdd(dx4[2], dx4[3])), qScale(du, s_hp)));
        }
    }
    const sm_ptr = smemPtrU32(&sm_hc_red);
    const ws = warpSumF32(dhp_s);
    if (g.lane == 0) stSharedF32(sm_ptr, g.warp, ws);
    barSync();
    if (tidX() == 0) {
        const acc = smSum4(sm_ptr, 0, 1);
        inline for (0..4) |s| redAddGlobalF32(@intFromPtr(out_gb0_f32 + s), acc * 0.5 * sigAlgDerivF32(c0[s]));
    }
}

var sm_de_tile: [32 * 256]f32 align(16) addrspace(.shared) = undefined;

export fn embed_grad_tile_f32(dX0_f32: [*]addrspace(.global) const f32, seq_i16: [*]addrspace(.global) const i16, out_partial_dE_f32: [*]addrspace(.global) f32, T: u32, D: u32, chunk_toks: u32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const d_col, const ec, const v_base: i32 = .{ ctaidX() * 256 + tid, ctaidY(), @intCast(ctaidZ() * 32) };
    const t_start = ec * chunk_toks;
    if (d_col >= D or t_start >= T) return;
    const t_end, const sm_ptr = .{ @min(T, t_start + chunk_toks), smemPtrU32(&sm_de_tile) };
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
    const warp, const lane, const n_tot, const idx_stride = .{ tidX() >> 5, tidX() & 31, T * n_heads, gridDimX() * 4 };
    const b0, const b1 = .{ ldQuat(b_out_f32, @as(usize, lane) * 8), ldQuat(b_out_f32, @as(usize, lane) * 8 + 4) };
    var g_acc: [8]f32 = @splat(0.0);
    var idx = ctaidX() * 4 + warp;
    while (idx < n_tot) : (idx += idx_stride) {
        const bt: u32 = if (n_heads == 4) (idx >> 2) else idx;
        const h: u32 = if (n_heads == 4) (idx & 3) else 0;
        const base = (@as(usize, bt) * @as(usize, n_heads) + @as(usize, h)) * 256 + @as(usize, lane) * 8;
        const s0 = qAdd(ldQuat(scores_f32, base), b0);
        const s1 = qAdd(ldQuat(scores_f32, base + 4), b1);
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
                out_loss_nats_f32[bt] = LN_2 * (ptxUnaryF32("lg2.approx.ftz", row_sum) - ptxUnaryF32("lg2.approx.ftz", ey));
            }
            if (compute_grad != 0) if (out_dScores_bf16) |ds| {
                const inv_sum = rcpExactF32(row_sum);
                var g: [8]f32 = undefined;
                inline for (0..8) |k| {
                    g[k] = w_h * ih[k] * fmaF32(e[k], inv_sum, if (lane * 8 + @as(u32, @intCast(k)) == y_u32) -1.0 else 0.0);
                    g_acc[k] += g[k];
                }
                stQuatBf16(ds, base, .{ .r = g[0], .x = g[1], .y = g[2], .z = g[3] });
                stQuatBf16(ds, base + 4, .{ .r = g[4], .x = g[5], .y = g[6], .z = g[7] });
            };
        }
    }
    if (compute_grad != 0) if (out_gb_out_f32) |gbo| {
        const sm_ptr = smemPtrU32(&sm_bout_red);
        inline for (0..8) |k| stSharedF32(sm_ptr, warp * 256 + lane * 8 + @as(u32, @intCast(k)), g_acc[k]);
        barSync();
        if (warp == 0) {
            var acc: [8]f32 = undefined;
            inline for (0..8) |k| acc[k] = smSum4(sm_ptr, lane * 8 + @as(u32, @intCast(k)), 256);
            redAddQuat(@intFromPtr(gbo + @as(usize, lane) * 8), .{ .r = acc[0], .x = acc[1], .y = acc[2], .z = acc[3] });
            redAddQuat(@intFromPtr(gbo + @as(usize, lane) * 8 + 4), .{ .r = acc[4], .x = acc[5], .y = acc[6], .z = acc[7] });
        }
    };
}

/// Expands `W_head_bf16[256, D]` into 4 orthonormal Hamilton frames `[1, -i, -j, -k] * W_head` (`[1024, D]`, 0 extra params).
export fn hamilton_e_expand_bf16(E_bf16: [*]addrspace(.global) const u16, out_E4_bf16: [*]addrspace(.global) u16, D: u32) callconv(.nvptx_kernel) void {
    const qd: u32, const idx = .{ D >> 2, ctaidX() * 256 + tidX() };
    if (idx >= 256 * qd) return;
    const v, const d_u: usize = .{ idx / qd, D };
    const off: usize, const s256: usize = .{ @as(usize, v) * d_u + 4 * @as(usize, idx - v * qd), 256 * d_u };
    const q = ldQuatBf16(E_bf16, off);
    stQuatBf16(out_E4_bf16, off, q);
    stQuatBf16(out_E4_bf16, s256 + off, .{ .r = q.x, .x = -q.r, .y = q.z, .z = -q.y });
    stQuatBf16(out_E4_bf16, 2 * s256 + off, .{ .r = q.y, .x = -q.z, .y = -q.r, .z = q.x });
    stQuatBf16(out_E4_bf16, 3 * s256 + off, .{ .r = q.z, .x = q.y, .y = -q.x, .z = -q.r });
}

/// Exact adjoint of `hamilton_e_expand_bf16`: folds `dW_head4_f32[1024, D]` into `inout_dW_head_f32[256, D]`.
export fn hamilton_de_fold_f32(dE4_f32: [*]addrspace(.global) const f32, inout_dE_f32: [*]addrspace(.global) f32, D: u32) callconv(.nvptx_kernel) void {
    const qd: u32, const idx = .{ D >> 2, ctaidX() * 256 + tidX() };
    if (idx >= 256 * qd) return;
    const v, const d_u: usize = .{ idx / qd, D };
    const off: usize, const s256: usize = .{ @as(usize, v) * d_u + 4 * @as(usize, idx - v * qd), 256 * d_u };
    const g1, const g2, const g3 = .{ ldQuat(dE4_f32, s256 + off), ldQuat(dE4_f32, 2 * s256 + off), ldQuat(dE4_f32, 3 * s256 + off) };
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

inline fn quatTileIdx(T: u32, D: u32) ?struct { off: usize, off2: usize } {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (qd == 0 or idx >= T * qd) return null;
    const t = idx / qd;
    const k4: usize = 4 * @as(usize, idx - t * qd);
    const d_u: usize = D;
    return .{ .off = @as(usize, t) * d_u + k4, .off2 = @as(usize, t) * (2 * d_u) + k4 };
}

/// `0D` Klein-ball half-space Quaternionic GLU on fused `GU_bf16[T, 2D]`: `out_H = bf16(((1 + z_r / sqrt(1 + |z|^2)) / 4) * (u *_{H} z))`.
export fn qglu_fwd_bf16(GU_bf16: [*]addrspace(.global) const u16, out_H_bf16: [*]addrspace(.global) u16, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const ix = quatTileIdx(T, D) orelse return;
    stQuatBf16(out_H_bf16, ix.off, qgluFwdQ(ldQuatBf16(GU_bf16, ix.off2), ldQuatBf16(GU_bf16, ix.off2 + D)));
}

/// Exact adjoint of `qglu_fwd_bf16`: writes fused `dGU_bf16[T, 2D]` and rematerializes `out_H_bf16[T, D]`.
export fn qglu_bwd_bf16(dH_f32: [*]addrspace(.global) const f32, GU_bf16: [*]addrspace(.global) const u16, out_dGU_bf16: [*]addrspace(.global) u16, out_H_bf16: [*]addrspace(.global) u16, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const ix = quatTileIdx(T, D) orelse return;
    const bw = qgluBwdQ(ldQuatBf16(GU_bf16, ix.off2), ldQuatBf16(GU_bf16, ix.off2 + D), ldQuat(dH_f32, ix.off));
    stQuatBf16(out_H_bf16, ix.off, bw.h);
    stQuatBf16(out_dGU_bf16, ix.off2, bw.dz);
    stQuatBf16(out_dGU_bf16, ix.off2 + D, bw.du);
}

inline fn redAddQuat(base: u64, q: Quat) void {
    inline for (.{ q.r, q.x, q.y, q.z }, 0..) |v, j| redAddGlobalF32(base + @as(u64, @intCast(j)) * 4, v);
}
export fn sparse_2d_fwd_bf16(Q_bf16: [*]addrspace(.global) const u16, KV_bf16: [*]addrspace(.global) const u16, out_V_bf16: [*]addrspace(.global) u16, T: u32, d_s: u32) callconv(.nvptx_kernel) void {
    const ix = quatTileIdx(T, d_s) orelse return;
    stQuatBf16(out_V_bf16, ix.off, qgluFwdQ(qMul(qConj(ldQuatBf16(Q_bf16, ix.off)), ldQuatBf16(KV_bf16, ix.off2)), ldQuatBf16(KV_bf16, ix.off2 + d_s)));
}
export fn sparse_2d_bwd_f32(Q_bf16: [*]addrspace(.global) const u16, KV_bf16: [*]addrspace(.global) const u16, dV_f32: [*]addrspace(.global) const f32, out_dQ_bf16: [*]addrspace(.global) u16, out_V_bf16: [*]addrspace(.global) u16, out_dKV_bf16: [*]addrspace(.global) u16, T: u32, d_s: u32) callconv(.nvptx_kernel) void {
    const ix = quatTileIdx(T, d_s) orelse return;
    const q, const gk = .{ ldQuatBf16(Q_bf16, ix.off), ldQuatBf16(KV_bf16, ix.off2) };
    const bw = qgluBwdQ(qMul(qConj(q), gk), ldQuatBf16(KV_bf16, ix.off2 + d_s), ldQuat(dV_f32, ix.off));
    stQuatBf16(out_V_bf16, ix.off, bw.h);
    stQuatBf16(out_dQ_bf16, ix.off, qMul(gk, qConj(bw.dz)));
    stQuatBf16(out_dKV_bf16, ix.off2, qScale(qMul(q, bw.dz), 0.5));
    stQuatBf16(out_dKV_bf16, ix.off2 + d_s, qScale(bw.du, 0.5));
}

inline fn qfirLoadHist(Xn_bf16: [*]addrspace(.global) const u16, H_prev_f32: [*]addrspace(.global) const f32, base_t: usize, hbase: usize, pos0: u32, d_u: usize, k4: usize) [3]Quat {
    return if (pos0 == 0)
        .{ ldQuat(H_prev_f32, hbase), ldQuat(H_prev_f32, hbase + d_u), ldQuat(H_prev_f32, hbase + 2 * d_u) }
    else
        .{ ldQuatBf16(Xn_bf16, (base_t + @as(usize, pos0 - 3)) * d_u + k4), ldQuatBf16(Xn_bf16, (base_t + @as(usize, pos0 - 2)) * d_u + k4), ldQuatBf16(Xn_bf16, (base_t + @as(usize, pos0 - 1)) * d_u + k4) };
}

inline fn qfirGeom(comptime blk_k: u32, comptime blk_c: u32, B: u32, C: u32, D: u32) ?struct { pos0: u32, d_u: usize, k4: usize, hbase: usize, base_t: usize } {
    const k, const b, const pos0 = .{ ctaidX() * blk_k + tidX(), ctaidY(), ctaidZ() * blk_c };
    if (k >= (D >> 2) or b >= B or pos0 >= C) return null;
    const d_u: usize, const k4: usize = .{ D, 4 * @as(usize, k) };
    return .{ .pos0 = pos0, .d_u = d_u, .k4 = k4, .hbase = @as(usize, b) * 3 * d_u + k4, .base_t = @as(usize, b) * @as(usize, C) };
}

export fn qfir_fwd_bf16(Xn_bf16: [*]addrspace(.global) const u16, H_prev_f32: [*]addrspace(.global) const f32, H_out_f32: [*]addrspace(.global) f32, W_fir_f32: [*]addrspace(.global) const f32, out_Xfir_bf16: [*]addrspace(.global) u16, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const g = qfirGeom(32, 16, B, C, D) orelse return;
    var c: [4]Quat = undefined;
    inline for (0..4) |tau| c[tau] = ldQuat(W_fir_f32, tau * g.d_u + g.k4);
    var h = qfirLoadHist(Xn_bf16, H_prev_f32, g.base_t, g.hbase, g.pos0, g.d_u, g.k4);
    const pos_end: u32 = @min(C, g.pos0 + 16);
    for (g.pos0..pos_end) |pos| {
        const off = (g.base_t + pos) * g.d_u + g.k4;
        const xn = ldQuatBf16(Xn_bf16, off);
        stQuatBf16(out_Xfir_bf16, off, qAdd(qAdd(qMul(c[0], xn), qMul(c[1], h[2])), qAdd(qMul(c[2], h[1]), qMul(c[3], h[0]))));
        h = .{ h[1], h[2], xn };
    }
    if (pos_end == C) inline for (0..3) |j| stQuat(H_out_f32, g.hbase + j * g.d_u, h[j]);
}

export fn qfir_bwd_f32(dXfir_f32: [*]addrspace(.global) const f32, Xn_bf16: [*]addrspace(.global) const u16, H_prev_f32: [*]addrspace(.global) const f32, W_fir_f32: [*]addrspace(.global) const f32, out_dXn_f32: [*]addrspace(.global) f32, gW_fir_f32: [*]addrspace(.global) f32, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const g = qfirGeom(64, 32, B, C, D) orelse return;
    var cc: [4]Quat = undefined;
    inline for (0..4) |tau| cc[tau] = qConj(ldQuat(W_fir_f32, tau * g.d_u + g.k4));
    var h = qfirLoadHist(Xn_bf16, H_prev_f32, g.base_t, g.hbase, g.pos0, g.d_u, g.k4);
    const zq = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    var dy0 = ldQuat(dXfir_f32, (g.base_t + @as(usize, g.pos0)) * g.d_u + g.k4);
    var dy1 = zq;
    var dy2 = zq;
    if (g.pos0 + 1 < C) dy1 = ldQuat(dXfir_f32, (g.base_t + @as(usize, g.pos0 + 1)) * g.d_u + g.k4);
    if (g.pos0 + 2 < C) dy2 = ldQuat(dXfir_f32, (g.base_t + @as(usize, g.pos0 + 2)) * g.d_u + g.k4);
    var dc: [4]Quat = @splat(zq);
    for (g.pos0..@min(C, g.pos0 + 32)) |pos| {
        const off = (g.base_t + pos) * g.d_u + g.k4;
        var dy3 = zq;
        if (pos + 3 < C) dy3 = ldQuat(dXfir_f32, (g.base_t + pos + 3) * g.d_u + g.k4);
        const xn = ldQuatBf16(Xn_bf16, off);
        stQuat(out_dXn_f32, off, qAdd(qAdd(qMul(cc[0], dy0), qMul(cc[1], dy1)), qAdd(qMul(cc[2], dy2), qMul(cc[3], dy3))));
        dc[0] = qAdd(dc[0], qMul(dy0, qConj(xn)));
        dc[1] = qAdd(dc[1], qMul(dy0, qConj(h[2])));
        dc[2] = qAdd(dc[2], qMul(dy0, qConj(h[1])));
        dc[3] = qAdd(dc[3], qMul(dy0, qConj(h[0])));
        h = .{ h[1], h[2], xn };
        dy0 = dy1;
        dy1 = dy2;
        dy2 = dy3;
    }
    inline for (0..4) |tau| redAddQuat(@intFromPtr(gW_fir_f32 + tau * g.d_u + g.k4), dc[tau]);
}

inline fn q2dTokCoords(th: u32, B: u32, C: u32) struct { bh: u32, h: u32, b: u32, t: u32, t_tok: u32 } {
    const bh: u32 = th / C;
    const h: u32 = bh / B;
    const b: u32 = bh - h * B;
    const t: u32 = th - bh * C;
    return .{ .bh = bh, .h = h, .b = b, .t = t, .t_tok = b * C + t };
}

const Q2dOffs = struct {
    h_u: usize,
    t_tok: usize,
    D: u32,
    hm: u32,
    wg_rows: u32,
    dh_off: usize,
    p2d: usize,
    p_base: usize,
    m_base: usize,
};

inline fn q2dProjOffs(th: u32, B: u32, C: u32, H: u32, D_h: u32, M_h: u32, P_stride: u32) Q2dOffs {
    const tc = q2dTokCoords(th, B, C);
    const D: u32 = H * D_h;
    return .{
        .h_u = tc.h,
        .t_tok = tc.t_tok,
        .D = D,
        .hm = H * M_h,
        .wg_rows = ((2 * H + 7) / 8) * 8,
        .dh_off = @as(usize, tc.h) * @as(usize, D_h),
        .p2d = 2 * @as(usize, D),
        .p_base = @as(usize, tc.t_tok) * @as(usize, P_stride),
        .m_base = @as(usize, th) * @as(usize, M_h),
    };
}

/// Fused 2D head-major -> token-major gather + right-hand quaternion readout `Y * z_hat` (unified BF16 `Z`/`Y_raw`).
export fn q2d_readout_fwd(Y_head_f32: [*]addrspace(.global) const f32, Z_bf16: [*]addrspace(.global) const u16, out_Y_raw_bf16: [*]addrspace(.global) u16, out_Y_bf16: [*]addrspace(.global) u16, T_h: u32, D_h: u32, H: u32, B: u32, C: u32) callconv(.nvptx_kernel) void {
    const qd_h: u32 = D_h >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T_h * qd_h) return;
    const th = idx / qd_h;
    const k = idx - th * qd_h;
    const tc = q2dTokCoords(th, B, C);
    const i_base: usize = @as(usize, tc.t_tok) * @as(usize, H * D_h) + @as(usize, tc.h) * @as(usize, D_h) + 4 * @as(usize, k);
    const yq = ldQuat(Y_head_f32, @as(usize, th) * @as(usize, D_h) + 4 * @as(usize, k));
    stQuatBf16(out_Y_raw_bf16, i_base, yq);
    stQuatBf16(out_Y_bf16, i_base, qMul(yq, readoutZHat(ldQuatBf16(Z_bf16, i_base)).zh));
}

/// Unified 2D right-hand quaternion readout backward (compact BF16 `dY_head[T_h, D_h]` for both `L2D` and `Q2D`).
export fn q2d_readout_bwd(dY_f32: [*]addrspace(.global) const f32, Y_raw_bf16: [*]addrspace(.global) const u16, Z_bf16: [*]addrspace(.global) const u16, out_dY_head_bf16: [*]addrspace(.global) u16, out_dP_bf16: [*]addrspace(.global) u16, T_h: u32, D_h: u32, H: u32, B: u32, C: u32, P_stride: u32) callconv(.nvptx_kernel) void {
    const qd_h: u32 = D_h >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T_h * qd_h) return;
    const th = idx / qd_h;
    const k = idx - th * qd_h;
    const tc = q2dTokCoords(th, B, C);
    const D: usize = @as(usize, H) * @as(usize, D_h);
    const h_off: usize = @as(usize, tc.h) * @as(usize, D_h) + 4 * @as(usize, k);
    const i_base: usize = @as(usize, tc.t_tok) * D + h_off;
    const rg = readoutGateBwd(ldQuatBf16(Z_bf16, i_base), ldQuatBf16(Y_raw_bf16, i_base), ldQuat(dY_f32, i_base));
    stQuatBf16(out_dP_bf16, @as(usize, tc.t_tok) * @as(usize, P_stride) + D + h_off, rg.dz);
    stQuatBf16(out_dY_head_bf16, @as(usize, th) * @as(usize, D_h) + 4 * @as(usize, k), rg.dy);
}

// =============================================================================
// 2. 1D Quaternion Cayley CTA-Fused Kernels (2) — `SU(2)` at `g = 0`
// =============================================================================

var sm_q1d: [8 * 2 * 4 * 32]f32 align(16) addrspace(.shared) = undefined;

inline fn stSm1dQ(sm: u32, w: u32, slot: u32, lane: u32, q: Quat) void {
    const base = ((w * 2 + slot) * 4) * 32 + lane;
    inline for (.{ q.r, q.x, q.y, q.z }, 0..) |v, j| stSharedF32(sm, base + @as(u32, @intCast(j)) * 32, v);
}
inline fn ldSm1dQ(sm: u32, w: u32, slot: u32, lane: u32) Quat {
    const base = ((w * 2 + slot) * 4) * 32 + lane;
    return .{ .r = ldSharedF32(sm, base), .x = ldSharedF32(sm, base + 32), .y = ldSharedF32(sm, base + 64), .z = ldSharedF32(sm, base + 96) };
}
inline fn ld1dBg(bg_f32: [*]addrspace(.global) const f32, qd: u32, k: u32) Quat {
    return .{ .r = bg_f32[k], .x = bg_f32[qd + k], .y = bg_f32[2 * qd + k], .z = bg_f32[3 * qd + k] };
}
inline fn ld1dGate(UG_bf16: [*]addrspace(.global) const u16, ug: usize, d_usz: usize, qd: u32, k: u32, bg: Quat) Quat {
    return .{
        .r = bf16BitsToF32(UG_bf16[ug + d_usz + k]) + bg.r,
        .x = bf16BitsToF32(UG_bf16[ug + d_usz + qd + k]) + bg.x,
        .y = bf16BitsToF32(UG_bf16[ug + d_usz + 2 * qd + k]) + bg.y,
        .z = bf16BitsToF32(UG_bf16[ug + d_usz + 3 * qd + k]) + bg.z,
    };
}
inline fn q1dGeom(bg_f32: [*]addrspace(.global) const f32, C: u32, D: u32) struct { warp: u32, lane: u32, qd: u32, k: u32, active: bool, d_usz: usize, bg: Quat, b_off: usize, t0_b: usize, sm: u32 } {
    const tid = tidX();
    const warp, const lane, const qd = .{ tid >> 5, tid & 31, D >> 2 };
    const k, const b = .{ ctaidX() * 32 + lane, ctaidY() };
    const active, const d_usz: usize = .{ k < qd, D };
    return .{ .warp = warp, .lane = lane, .qd = qd, .k = k, .active = active, .d_usz = d_usz, .bg = if (active) ld1dBg(bg_f32, qd, k) else .{ .r = 0, .x = 0, .y = 0, .z = 0 }, .b_off = @as(usize, b) * d_usz + 4 * @as(usize, k), .t0_b = @as(usize, b) * @as(usize, C), .sm = smemPtrU32(&sm_q1d) };
}
export fn quat_1d_fwd_fused(UG_bf16: [*]addrspace(.global) const u16, bg_f32: [*]addrspace(.global) const f32, h_state: [*]addrspace(.global) f32, out_H_f32: [*]addrspace(.global) f32, out_Yb_bf16: [*]addrspace(.global) u16, C: u32, D: u32, n_tc: u32) callconv(.nvptx_kernel) void {
    const g = q1dGeom(bg_f32, C, D);
    var h_carry: Quat = if (g.warp == 0 and g.active) ldQuat(h_state, g.b_off) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };

    var tc0: u32 = 0;
    while (tc0 < n_tc) : (tc0 += 8) {
        const tc, const cnt = .{ tc0 + g.warp, @min(@as(u32, 8), n_tc - tc0) };
        const t_start, const t_end = .{ tc * C1D_CH, @min(tc * C1D_CH + C1D_CH, C) };
        if (n_tc > 1) {
            if (g.active and tc < n_tc) {
                var a, var bb = .{ Quat{ .r = 1, .x = 0, .y = 0, .z = 0 }, Quat{ .r = 0, .x = 0, .y = 0, .z = 0 } };
                var t_loc = t_start;
                while (t_loc < t_end) : (t_loc += 1) {
                    const ug = (g.t0_b + t_loc) * 3 * g.d_usz;
                    const gv = ld1dGate(UG_bf16, ug, g.d_usz, g.qd, g.k, g.bg);
                    const m = quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                    a = qMul(m.mu, a);
                    bb = qMulAdd(m.mu, bb, qMul(m.gamma, ldQuatBf16(UG_bf16, ug + 4 * g.k)));
                }
                stSm1dQ(g.sm, g.warp, 0, g.lane, a);
                stSm1dQ(g.sm, g.warp, 1, g.lane, bb);
            }
            barSync();
            if (g.warp == 0 and g.active) {
                var w: u32 = 0;
                while (w < cnt) : (w += 1) {
                    const a, const bb = .{ ldSm1dQ(g.sm, w, 0, g.lane), ldSm1dQ(g.sm, w, 1, g.lane) };
                    stSm1dQ(g.sm, w, 0, g.lane, h_carry);
                    h_carry = qMulAdd(a, h_carry, bb);
                }
            }
            barSync();
        }
        if (g.active and tc < n_tc) {
            var h = if (n_tc > 1) ldSm1dQ(g.sm, g.warp, 0, g.lane) else h_carry;
            var t_loc = t_start;
            while (t_loc < t_end) : (t_loc += 1) {
                const t = g.t0_b + t_loc;
                const ug = t * 3 * g.d_usz;
                const gv = ld1dGate(UG_bf16, ug, g.d_usz, g.qd, g.k, g.bg);
                const m = quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                h = qMulAdd(m.mu, h, qMul(m.gamma, ldQuatBf16(UG_bf16, ug + 4 * g.k)));
                const o_t = t * g.d_usz + 4 * @as(usize, g.k);
                stQuat(out_H_f32, o_t, h);
                stQuatBf16(out_Yb_bf16, o_t, qMul(h, readoutZHat(ldQuatBf16(UG_bf16, ug + 2 * g.d_usz + 4 * g.k)).zh));
            }
            if (n_tc == 1) h_carry = h;
        }
        if (tc0 + 8 < n_tc) barSync();
    }
    if (g.warp == 0 and g.active) stQuat(h_state, g.b_off, h_carry);
}

export fn quat_1d_bwd_fused(UG_bf16: [*]addrspace(.global) const u16, bg_f32: [*]addrspace(.global) const f32, H_f32: [*]addrspace(.global) const f32, h_init: [*]addrspace(.global) const f32, inout_dY_f32: [*]addrspace(.global) f32, out_dUG_bf16: [*]addrspace(.global) u16, inout_grad_bg: [*]addrspace(.global) f32, out_dh0: ?[*]addrspace(.global) f32, out_K_bf16: ?[*]addrspace(.global) u16, out_P_f32: ?[*]addrspace(.global) f32, C: u32, D: u32, n_tc: u32) callconv(.nvptx_kernel) void {
    const g = q1dGeom(bg_f32, C, D);
    const n_warps = blockDimX() >> 5;
    var c_carry, var s_carry, var sum_db = .{ Quat{ .r = 0, .x = 0, .y = 0, .z = 0 }, Quat{ .r = 1, .x = 0, .y = 0, .z = 0 }, Quat{ .r = 0, .x = 0, .y = 0, .z = 0 } };

    var m_tile: u32 = (n_tc + 7) >> 3;
    while (m_tile > 0) {
        m_tile -= 1;
        const tc0 = m_tile * 8;
        const tc, const cnt = .{ tc0 + g.warp, @min(@as(u32, 8), n_tc - tc0) };
        const t_start, const t_end = .{ tc * C1D_CH, @min(tc * C1D_CH + C1D_CH, C) };
        if (n_tc > 1) {
            if (g.active and tc < n_tc) {
                var a, var bb = .{ Quat{ .r = 1, .x = 0, .y = 0, .z = 0 }, Quat{ .r = 0, .x = 0, .y = 0, .z = 0 } };
                var t_loc = t_end;
                while (t_loc > t_start) {
                    t_loc -= 1;
                    const t = g.t0_b + t_loc;
                    const ug = t * 3 * g.d_usz;
                    const y_off, const z_off = .{ t * g.d_usz + 4 * @as(usize, g.k), ug + 2 * g.d_usz + 4 * @as(usize, g.k) };
                    const rg = readoutGateBwd(ldQuatBf16(UG_bf16, z_off), ldQuat(H_f32, y_off), ldQuat(inout_dY_f32, y_off));
                    stQuat(inout_dY_f32, y_off, rg.dy);
                    stQuatBf16(out_dUG_bf16, z_off, rg.dz);
                    const gv = ld1dGate(UG_bf16, ug, g.d_usz, g.qd, g.k, g.bg);
                    const cmu = qConj(quatCayleyMu(gv.r, gv.x, gv.y, gv.z).mu);
                    a = qMul(cmu, a);
                    bb = qMul(cmu, qAdd(bb, rg.dy));
                }
                stSm1dQ(g.sm, g.warp, 0, g.lane, a);
                stSm1dQ(g.sm, g.warp, 1, g.lane, bb);
            }
            barSync();
            if (g.warp == 0 and g.active) {
                var w = cnt;
                while (w > 0) {
                    w -= 1;
                    const a, const bb = .{ ldSm1dQ(g.sm, w, 0, g.lane), ldSm1dQ(g.sm, w, 1, g.lane) };
                    stSm1dQ(g.sm, w, 0, g.lane, c_carry);
                    c_carry = qMulAdd(a, c_carry, bb);
                    if (out_P_f32 != null) {
                        stSm1dQ(g.sm, w, 1, g.lane, s_carry);
                        s_carry = qMul(s_carry, qConj(a));
                    }
                }
            }
            barSync();
        }
        if (g.active and tc < n_tc) {
            var carry = if (n_tc > 1) ldSm1dQ(g.sm, g.warp, 0, g.lane) else c_carry;
            var s_rtrl: Quat = if (n_tc > 1 and out_K_bf16 != null) ldSm1dQ(g.sm, g.warp, 1, g.lane) else s_carry;
            var t_loc = t_end;
            while (t_loc > t_start) {
                t_loc -= 1;
                const t = g.t0_b + t_loc;
                const ug = t * 3 * g.d_usz;
                const y_off, const z_off = .{ t * g.d_usz + 4 * @as(usize, g.k), ug + 2 * g.d_usz + 4 * @as(usize, g.k) };
                var dy_raw: Quat = undefined;
                if (n_tc > 1) dy_raw = ldQuat(inout_dY_f32, y_off) else {
                    const rg = readoutGateBwd(ldQuatBf16(UG_bf16, z_off), ldQuat(H_f32, y_off), ldQuat(inout_dY_f32, y_off));
                    stQuatBf16(out_dUG_bf16, z_off, rg.dz);
                    dy_raw = rg.dy;
                }
                const u = ldQuatBf16(UG_bf16, ug + 4 * g.k);
                const gv = ld1dGate(UG_bf16, ug, g.d_usz, g.qd, g.k, g.bg);
                const m = quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                if (out_K_bf16) |ok| {
                    stQuatBf16(ok, y_off, qMul(s_rtrl, m.gamma));
                    s_rtrl = qMul(s_rtrl, m.mu);
                }
                const gh = qAdd(dy_raw, carry);
                carry = qMul(qConj(m.mu), gh);
                stQuatBf16(out_dUG_bf16, ug + 4 * g.k, qMul(qConj(m.gamma), gh));
                var hp: Quat = undefined;
                if (t_loc > 0) hp = ldQuat(H_f32, (t - 1) * g.d_usz + 4 * @as(usize, g.k)) else hp = ldQuat(h_init, g.b_off);
                const dgm = qMul(gh, qConj(u));
                const dmu = qAdd(qMul(gh, qConj(hp)), qScale(dgm, m.r));
                const two_inv = 2.0 * m.inv;
                const dp_ex = fmaF32(dgm.r, two_inv * m.p, fmaF32(dgm.x, m.mu.x, fmaF32(dgm.y, m.mu.y, dgm.z * m.mu.z)));
                const two_den = -4.0 * (m.inv * m.inv) * fmaF32(m.p, dmu.r, fmaF32(-gv.x, dmu.x, fmaF32(-gv.y, dmu.y, -(gv.z * dmu.z))));
                const db = Quat{ .r = 2.0 * gv.r * (fmaF32(two_inv, dmu.r, m.p * two_den) + dp_ex), .x = fmaF32(-two_inv, dmu.x, gv.x * two_den), .y = fmaF32(-two_inv, dmu.y, gv.y * two_den), .z = fmaF32(-two_inv, dmu.z, gv.z * two_den) };
                inline for (.{ db.r, db.x, db.y, db.z }, 0..) |v, j| out_dUG_bf16[ug + g.d_usz + @as(usize, @intCast(j)) * g.qd + g.k] = f32ToBf16Bits(v);
                sum_db = qAdd(sum_db, db);
            }
            if (tc == 0) if (out_dh0) |dhp| stQuat(dhp, g.b_off, carry);
            if (n_tc == 1) s_carry = s_rtrl;
        }
        if (n_tc > 1) barSync();
    }
    var tot = sum_db;
    if (n_tc > 1) {
        if (g.active) stSm1dQ(g.sm, g.warp, 0, g.lane, sum_db);
        barSync();
        if (g.warp == 0 and g.active) {
            tot = ldSm1dQ(g.sm, 0, 0, g.lane);
            var w: u32 = 1;
            while (w < n_warps) : (w += 1) tot = qAdd(tot, ldSm1dQ(g.sm, w, 0, g.lane));
        }
    }
    if (g.warp == 0 and g.active) {
        if (out_P_f32) |op| stQuat(op, g.b_off, s_carry);
        inline for (.{ tot.r, tot.x, tot.y, tot.z }, 0..) |v, j| redAddGlobalF32(@intFromPtr(inout_grad_bg + @as(usize, @intCast(j)) * g.qd + g.k), v);
    }
}

// =============================================================================
// 3. 2D Real Per-Slot Rational Householder Compact WY (`C = 32`) Kernels (4 + 2 readout above + 2 fused below = 8)
// =============================================================================

var sm_q2d_ti: [8192]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_bqa: [1056]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_baa: [16]f32 align(16) addrspace(.shared) = undefined;

export fn q2d_prep_fwd_wy(P_f32: [*]addrspace(.global) const f32, b_g_f32: [*]addrspace(.global) const f32, out_U_f32: [*]addrspace(.global) f32, out_U_bf16: [*]addrspace(.global) u16, out_Z_bf16: [*]addrspace(.global) u16, out_A: [*]addrspace(.global) f32, out_Q: [*]addrspace(.global) f32, out_a_rstd: [*]addrspace(.global) f32, out_q_rstd: [*]addrspace(.global) f32, out_g: [*]addrspace(.global) f32, out_tau: [*]addrspace(.global) f32, out_beta: [*]addrspace(.global) f32, out_d: [*]addrspace(.global) f32, B: u32, C: u32, H: u32, D_h: u32, M_h: u32, P_stride: u32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane, const th = .{ tid & 31, ctaidX() * 4 + (tid >> 5) };
    if (th >= B * H * C) return;

    const po = q2dProjOffs(th, B, C, H, D_h, M_h, P_stride);
    const hm_u: usize, const m_off = .{ po.hm, po.h_u * @as(usize, M_h) };
    const g_val, const tau_val = .{ P_f32[po.p_base + po.p2d + 2 * hm_u + po.h_u] + b_g_f32[po.h_u], P_f32[po.p_base + po.p2d + 2 * hm_u + @as(usize, H) + po.h_u] };
    const r_val = g_val * g_val;
    const beta, const z_base: usize = .{ (2.0 * r_val) * rcpExactF32(1.0 + r_val), po.t_tok * @as(usize, po.D) + po.dh_off };
    var k: u32 = lane;
    while (k < (D_h >> 2)) : (k += 32) {
        const uq = ldQuat(P_f32, po.p_base + po.dh_off + 4 * k);
        stQuat(out_U_f32, @as(usize, th) * @as(usize, D_h) + 4 * k, uq);
        stQuatBf16(out_U_bf16, @as(usize, th) * @as(usize, D_h) + 4 * k, uq);
        stQuatBf16(out_Z_bf16, z_base + 4 * k, ldQuat(P_f32, po.p_base + @as(usize, po.D) + po.dh_off + 4 * k));
    }

    var a_sq: f32, var q_sq: f32, var m: u32 = .{ 0.0, 0.0, lane };
    while (m < M_h) : (m += 32) {
        const av, const qv = .{ P_f32[po.p_base + po.p2d + m_off + m], P_f32[po.p_base + po.p2d + hm_u + m_off + m] };
        a_sq = fmaF32(av, av, a_sq);
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const a_rstd, const q_rstd = .{ rsqrtExactF32(warpSumF32(a_sq) + L2_EPS), rsqrtExactF32(warpSumF32(q_sq) + L2_EPS) };
    m = lane;
    while (m < M_h) : (m += 32) {
        out_A[po.m_base + m] = P_f32[po.p_base + po.p2d + m_off + m] * a_rstd;
        out_Q[po.m_base + m] = P_f32[po.p_base + po.p2d + hm_u + m_off + m] * q_rstd;
        out_d[po.m_base + m] = P_f32[po.p_base + po.p2d + 2 * hm_u + @as(usize, po.wg_rows) + m_off + m] + b_g_f32[@as(usize, H) + m_off + m];
    }
    if (lane == 0) out_a_rstd[th], out_q_rstd[th], out_g[th], out_tau[th], out_beta[th] = .{ a_rstd, q_rstd, g_val, tau_val, beta };
}

export fn q2d_build_T_inv_L_and_QA(A_f32: [*]addrspace(.global) const f32, Q_f32: [*]addrspace(.global) const f32, beta_f32: [*]addrspace(.global) const f32, tau_f32: [*]addrspace(.global) const f32, d_f32: [*]addrspace(.global) const f32, out_Tinv_L_bf16: [*]addrspace(.global) u16, out_C_f32: [*]addrspace(.global) f32, out_Mp_f32: [*]addrspace(.global) f32, out_V_init_bf16: [*]addrspace(.global) u16, out_V_end_bf16: [*]addrspace(.global) u16, out_G_end: [*]addrspace(.global) f32, NC: u32, M: u32) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const tid = tidX();
    const warp, const lane, const t0: usize, const m_usz: usize = .{ tid >> 5, tid & 31, @as(usize, ch) * 16, M };
    const t_l: u32, const is_q_l: u32 = .{ lane >> 1, lane & 1 };
    const sm, const c_off: u32, const t_off: u32, const ti_off: u32, const mp_off: u32 = .{ smemPtrU32(&sm_q2d_ti), 0, 1024, 2080, 3136 };

    {
        var i: u32 = 0;
        while (i < 32) : (i += 1) stSharedF32(sm, warp * 1024 + i * 32 + lane, 0.0);
    }
    var m_it: u32 = warp;
    while (m_it < M) : (m_it += 8) {
        const o_l = (t0 + @as(usize, t_l)) * m_usz + @as(usize, m_it);
        const dv = d_f32[o_l];
        const al = rcpExactF32(fmaF32(dv, dv, 1.0));
        const vj = if (is_q_l == 0) A_f32[o_l] else Q_f32[o_l];
        const gs = warpScanProd2(true, al, lane);
        const es = warpScanProd2(false, al, lane);
        const ov = (@as(usize, ch) * 32 + @as(usize, lane)) * m_usz + @as(usize, m_it);
        out_V_init_bf16[ov] = f32ToBf16Bits(gs * vj);
        out_V_end_bf16[ov] = f32ToBf16Bits(es * vj);
        if (lane == 30) out_G_end[@as(usize, ch) * m_usz + @as(usize, m_it)] = gs;
        var p: f32 = 1.0;
        var i: u32 = 0;
        while (i < 32) : (i += 1) {
            const ti = i >> 1;
            const al_i = shflIdxF32(al, i);
            const vi = shflIdxF32(vj, i);
            if ((i & 1) == 0 and ti > t_l) p *= al_i;
            if (ti > t_l or (ti == t_l and i == lane + 1 and is_q_l == 0)) {
                const idx = warp * 1024 + i * 32 + lane;
                stSharedF32(sm, idx, fmaF32(vi, p * vj, ldSharedF32(sm, idx)));
            }
        }
    }
    barSync();

    var c_r: [4]f32 = undefined;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const ij = i * 32 + lane;
        var acc: f32 = 0.0;
        inline for (0..8) |w| acc += ldSharedF32(sm, @as(u32, @intCast(w)) * 1024 + ij);
        c_r[r] = acc;
    }
    barSync();

    const ch_base: usize = @as(usize, ch) * 1024;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const ij = i * 32 + lane;
        stSharedF32(sm, c_off + ij, c_r[r]);
        out_C_f32[ch_base + @as(usize, ij)] = c_r[r];
    }
    barSync();

    if (tid < 16) {
        const c_v = ldSharedF32(sm, c_off + (2 * tid + 1) * 32 + 2 * tid);
        const bt, const tau = .{ beta_f32[t0 + @as(usize, tid)], tau_f32[t0 + @as(usize, tid)] };
        const s2 = fmaF32(-c_v, c_v, 1.0);
        const k = (2.0 * tau) * rcpExactF32(fmaF32(tau * tau, s2, 1.0));
        const p0, const p1 = .{ bt * (1.0 - k * fmaF32(tau, s2, -c_v)), -bt * k };
        const vals = [8]f32{ p0, p1, k * tau + p0, k * (-1.0 - tau * c_v), k * (1.0 - tau * c_v) + p1, k * tau, c_v, 0.0 };
        const mo = (t0 + @as(usize, tid)) * 8;
        inline for (0..8) |q| out_Mp_f32[mo + q] = vals[q];
        inline for (0..4) |q| stSharedF32(sm, mp_off + tid * 4 + @as(u32, @intCast(q)), vals[2 + q]);
    }
    barSync();

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const ti, const tj = .{ i >> 1, j >> 1 };
        var t_v: f32 = 0.0;
        if (i == j) {
            t_v = 1.0;
        } else if (ti > tj) {
            const c0 = ldSharedF32(sm, c_off + (2 * ti) * 32 + j);
            const c1 = ldSharedF32(sm, c_off + (2 * ti + 1) * 32 + j);
            const mb = mp_off + ti * 4 + (i & 1) * 2;
            t_v = fmaF32(ldSharedF32(sm, mb), c0, ldSharedF32(sm, mb + 1) * c1);
        }
        const sm_ij = i * 33 + j;
        stSharedF32(sm, t_off + sm_ij, t_v);
        stSharedF32(sm, ti_off + sm_ij, if (i == j) 1.0 else 0.0);
    }
    barSync();

    inline for (.{ 1, 2, 4, 8, 16 }) |s| {
        const sh = @ctz(@as(u32, s));
        const blk, const rem = .{ tid >> (2 * sh), tid & (s * s - 1) };
        const r, const c, const row0, const col0 = .{ rem >> sh, rem & (s - 1), (2 * blk + 1) * s, (2 * blk) * s };
        const row, const col = .{ row0 + r, col0 + c };
        if (tid < 16 * s) {
            if (s == 1) stSharedF32(sm, ti_off + row * 33 + col, -ldSharedF32(sm, t_off + row * 33 + col)) else {
                var acc: f32, var k: u32 = .{ 0.0, c };
                while (k < s) : (k += 1) acc = fmaF32(ldSharedF32(sm, t_off + row * 33 + col0 + k), ldSharedF32(sm, ti_off + (col0 + k) * 33 + col), acc);
                stSharedF32(sm, 3200 + row * 33 + col, acc);
            }
        }
        barSync();
        if (s > 1) {
            if (tid < 16 * s) {
                var acc: f32, var k: u32 = .{ 0.0, 0 };
                while (k <= r) : (k += 1) acc = fmaF32(ldSharedF32(sm, ti_off + row * 33 + row0 + k), ldSharedF32(sm, 3200 + (row0 + k) * 33 + col), acc);
                stSharedF32(sm, ti_off + row * 33 + col, -acc);
            }
            barSync();
        }
    }

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        out_Tinv_L_bf16[ch_base + @as(usize, i) * 32 + @as(usize, lane)] = f32ToBf16Bits(ldSharedF32(sm, ti_off + i * 33 + lane));
    }
}

inline fn mmaM16N8K16Bf16(d: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0, var d1, var d2, var d3 = .{ d[0], d[1], d[2], d[3] };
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

inline fn warpScanPow2(comptime is_up: bool, init_p: f32) [4]f32 {
    var pw: [4]f32 = undefined;
    pw[0] = init_p;
    inline for (1..4) |i| pw[i] = pw[i - 1] * (if (is_up) shflUpF32(pw[i - 1], @as(u32, 2) << @intCast(i - 1)) else shflDownF32(pw[i - 1], @as(u32, 2) << @intCast(i - 1)));
    return pw;
}

/// Fused O(16^2) zero-division per-slot backward for `dA`, `dQ`, `dd[t, m]`, and `dM[t]` (`C_CHUNK = 16`, `SKR2K`).
export fn q2d_bwd_slot_decay(dQA_f32: [*]addrspace(.global) const f32, dBW_f32: [*]addrspace(.global) const f32, C_f32: [*]addrspace(.global) const f32, Mp_f32: [*]addrspace(.global) const f32, V_init_bf16: [*]addrspace(.global) const u16, dV_init_BH_f32: [*]addrspace(.global) const f32, dV_end_f32: [*]addrspace(.global) const f32, A_f32: [*]addrspace(.global) const f32, Q_f32: [*]addrspace(.global) const f32, H_h_bf16: [*]addrspace(.global) const u16, dH_hist_bf16: ?[*]addrspace(.global) const u16, d_f32: [*]addrspace(.global) const f32, out_dA: [*]addrspace(.global) f32, out_dQ: [*]addrspace(.global) f32, out_dd_f32: [*]addrspace(.global) f32, out_dM_f32: [*]addrspace(.global) f32, NC: u32, M: u32, D_h: u32, n_ch: u32) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const tid = tidX();
    const warp, const lane = .{ tid >> 5, tid & 31 };
    const t0: usize, const m_u: usize, const m_base: usize, const qa_base: usize = .{ @as(usize, ch) * 16, M, @as(usize, ch) * 1024, @as(usize, ch) * 512 };
    const sm_dc, const sm_qad = .{ smemPtrU32(&sm_q2d_bqa), smemPtrU32(&sm_q2d_baa) };
    const has_dH = (dH_hist_bf16 != null) and ((ch % n_ch) + 1 < n_ch);

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const ti, const tj = .{ i >> 1, j >> 1 };
        var dcv: f32 = 0.0;
        if (ti > tj) {
            const mo = (t0 + @as(usize, ti)) * 8 + 2;
            const dl0 = -dBW_f32[m_base + @as(usize, 2 * ti) * 32 + @as(usize, j)];
            const dl1 = -dBW_f32[m_base + @as(usize, 2 * ti + 1) * 32 + @as(usize, j)];
            if ((i & 1) == 0) {
                dcv = fmaF32(Mp_f32[mo], dl0, Mp_f32[mo + 2] * dl1);
            } else {
                dcv = fmaF32(Mp_f32[mo + 1], dl0, fmaF32(Mp_f32[mo + 3], dl1, dQA_f32[qa_base + @as(usize, ti) * 32 + @as(usize, j)]));
            }
        }
        stSharedF32(sm_dc, i * 33 + j, dcv);
    }
    if (tid < 16) stSharedF32(sm_qad, tid, dQA_f32[qa_base + @as(usize, tid) * 32 + @as(usize, 2 * tid)]);
    if (ctaidY() == 0) {
        inline for (0..2) |it| {
            const ti: u32 = warp * 2 + @as(u32, @intCast(it));
            const r0, const r1 = .{ 2 * ti, 2 * ti + 1 };
            var dm00: f32, var dm01: f32, var dm10: f32, var dm11: f32 = .{ 0, 0, 0, 0 };
            if (lane < r0) {
                const dl0 = -dBW_f32[m_base + @as(usize, r0) * 32 + @as(usize, lane)];
                const dl1 = -dBW_f32[m_base + @as(usize, r1) * 32 + @as(usize, lane)];
                const c0 = C_f32[m_base + @as(usize, r0) * 32 + @as(usize, lane)];
                const c1 = C_f32[m_base + @as(usize, r1) * 32 + @as(usize, lane)];
                dm00 = dl0 * c0;
                dm01 = dl0 * c1;
                dm10 = dl1 * c0;
                dm11 = dl1 * c1;
            }
            const vb0 = (@as(usize, ch) * 32 + @as(usize, r0)) * m_u;
            const bb0 = (@as(usize, ch) * 64 + 32 + @as(usize, r0)) * m_u;
            var m_k: u32 = lane;
            while (m_k < M) : (m_k += 32) {
                const bh0, const bh1 = .{ dV_init_BH_f32[bb0 + m_k], dV_init_BH_f32[bb0 + m_u + m_k] };
                const vi0, const vi1 = .{ bf16BitsToF32(V_init_bf16[vb0 + m_k]), bf16BitsToF32(V_init_bf16[vb0 + m_u + m_k]) };
                dm00 = fmaF32(-bh0, vi0, dm00);
                dm01 = fmaF32(-bh0, vi1, dm01);
                dm10 = fmaF32(-bh1, vi0, dm10);
                dm11 = fmaF32(-bh1, vi1, dm11);
            }
            const dm_s = [4]f32{ warpSumF32(dm00), warpSumF32(dm01), warpSumF32(dm10), warpSumF32(dm11) };
            if (lane == 0) inline for (0..4) |q| {
                out_dM_f32[(t0 + @as(usize, ti)) * 4 + q] = dm_s[q];
            };
        }
    }
    barSync();

    const m_blk: u32 = ctaidY() * 16;
    const m_end: u32 = @min(m_blk + 16, M);
    const qd_h: u32 = D_h >> 2;
    const t_l: u32, const is_q: u32 = .{ lane >> 1, lane & 1 };
    const qad_t = ldSharedF32(sm_qad, t_l);
    var m: u32 = m_blk + warp;
    while (m < m_end) : (m += 8) {
        var gh_loc: f32 = 0.0;
        if (has_dH) {
            const dhh = dH_hist_bf16.?;
            const h_row: usize = (@as(usize, ch) * m_u + @as(usize, m)) * @as(usize, D_h);
            var c: u32 = lane;
            while (c < qd_h) : (c += 32) gh_loc += qDot(ldQuatBf16(dhh, h_row + 4 * @as(usize, c)), ldQuatBf16(H_h_bf16, h_row + 4 * @as(usize, c)));
        }
        const gh_dot = warpSumF32(gh_loc);

        const o = (t0 + @as(usize, t_l)) * m_u + @as(usize, m);
        const ov_i = (@as(usize, ch) * 64 + @as(usize, lane)) * m_u + @as(usize, m);
        const ov_e = (@as(usize, ch) * 32 + @as(usize, lane)) * m_u + @as(usize, m);
        const v_l = if (is_q == 0) A_f32[o] else Q_f32[o];
        const dv = d_f32[o];
        const al = rcpExactF32(fmaF32(dv, dv, 1.0));
        const dvi = dV_init_BH_f32[ov_i];
        const dve: f32 = if (has_dH) dV_end_f32[ov_e] else 0.0;

        const gs = warpScanProd2(true, al, lane);
        const gs_up = shflUpF32(gs, 2);
        const gm1: f32 = if (lane >= 2) gs_up else 1.0;
        const es = warpScanProd2(false, al, lane);

        const up = warpScanPow2(true, if (lane >= 2) al else 0.0);
        const p_end = dve * v_l + shflXorF32(dve * v_l, 1);
        const ev_up = if (has_dH) shflUpF32(warpAffineScan2(true, p_end, up), 2) else 0.0;
        const end_sum: f32 = if (has_dH and lane >= 2) ev_up else 0.0;
        const al_dn = shflDownF32(al, 2);
        const dn = warpScanPow2(false, if (lane < 30) al_dn else 0.0);
        const p_init = dvi * v_l + shflXorF32(dvi * v_l, 1);
        const init_sum = warpAffineScan2(false, p_init, dn);

        var r_col: f32 = 0.0;
        var dv_hi: f32 = 0.0;
        var gs_prev: f32 = 0.0;
        var al_next: f32 = 0.0;
        var s: u32 = 16;
        while (s > 1) {
            s -= 1;
            const as_v = shflIdxF32(v_l, 2 * s);
            const qs_v = shflIdxF32(v_l, 2 * s + 1);
            const al_s = shflIdxF32(al, 2 * s);
            const w_sl = fmaF32(ldSharedF32(sm_dc, (2 * s) * 33 + lane), as_v, ldSharedF32(sm_dc, (2 * s + 1) * 33 + lane) * qs_v);
            r_col = fmaF32(al_next, r_col, w_sl);
            if (t_l + 1 == s) dv_hi = al_s * r_col;
            const vr = v_l * r_col;
            const gv = warpAffineScan2(true, vr + shflXorF32(vr, 1), up);
            if (t_l + 1 == s) gs_prev = gv;
            al_next = al_s;
        }
        const gs_up2 = shflUpF32(gs_prev, 2);
        const gram_sum: f32 = if (lane >= 2) gs_up2 else 0.0;

        var lv: f32 = 0.0;
        var j: u32 = 0;
        while (j < 15) : (j += 1) {
            const aj = shflIdxF32(v_l, 2 * j);
            const qj = shflIdxF32(v_l, 2 * j + 1);
            const alj = shflIdxF32(al, 2 * j);
            if (t_l > j) lv = fmaF32(alj, lv, fmaF32(ldSharedF32(sm_dc, lane * 33 + 2 * j), aj, ldSharedF32(sm_dc, lane * 33 + 2 * j + 1) * qj));
        }
        const dv_bnd = if (has_dH) fmaF32(es, dve, gs * dvi) else gs * dvi;
        const dv_tot = dv_bnd + fmaF32(al, lv, dv_hi) + qad_t * shflXorF32(v_l, 1);
        if (is_q == 0) {
            out_dA[o] = dv_tot;
            var d_al = fmaF32(gm1, init_sum, gram_sum);
            if (has_dH) d_al = fmaF32(es, fmaF32(gm1, gh_dot, end_sum), d_al);
            out_dd_f32[o] = (-2.0 * dv * al * al) * d_al;
        } else out_dQ[o] = dv_tot;
    }
}

inline fn q2dL2BwdWrite(dX: [*]addrspace(.global) const f32, X: [*]addrspace(.global) const f32, Y_add: [*]addrspace(.global) const f32, dc: f32, rstd: f32, base: usize, out_dP: [*]addrspace(.global) u16, dst_base: usize, M_h: u32, lane: u32) void {
    var dot_s: f32 = 0.0;
    var m: u32 = lane;
    while (m < M_h) : (m += 32) dot_s = fmaF32(fmaF32(dc, Y_add[base + m], dX[base + m]), X[base + m], dot_s);
    const dot = warpSumF32(dot_s);
    m = lane;
    while (m < M_h) : (m += 32) out_dP[dst_base + m] = f32ToBf16Bits(rstd * fmaF32(-X[base + m], dot, fmaF32(dc, Y_add[base + m], dX[base + m])));
}

export fn q2d_chunk_prep_bwd(dA_f32: [*]addrspace(.global) const f32, dQ_f32: [*]addrspace(.global) const f32, dB_f32: [*]addrspace(.global) const f32, U_bf16: [*]addrspace(.global) const u16, dM_f32: [*]addrspace(.global) const f32, Mp_f32: [*]addrspace(.global) const f32, A_f32: [*]addrspace(.global) const f32, Q_f32: [*]addrspace(.global) const f32, a_rstd_f32: [*]addrspace(.global) const f32, q_rstd_f32: [*]addrspace(.global) const f32, g_f32: [*]addrspace(.global) const f32, tau_f32: [*]addrspace(.global) const f32, dd_f32: [*]addrspace(.global) const f32, out_dP_bf16: [*]addrspace(.global) u16, out_dg: [*]addrspace(.global) f32, B: u32, C: u32, H: u32, D_h: u32, M_h: u32, P_stride: u32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane, const th = .{ tid & 31, ctaidX() * 4 + (tid >> 5) };
    if (th >= B * H * C) return;

    const po = q2dProjOffs(th, B, C, H, D_h, M_h, P_stride);
    const hm_u: usize, const m_off = .{ po.hm, po.h_u * @as(usize, M_h) };
    const g_val, const tau = .{ g_f32[th], tau_f32[th] };
    const r_val = g_val * g_val;
    const inv_p, const mo = .{ rcpExactF32(1.0 + r_val), @as(usize, th) * 8 };
    const bt, const p0, const p1, const c_v = .{ (2.0 * r_val) * inv_p, Mp_f32[mo], Mp_f32[mo + 1], Mp_f32[mo + 6] };
    var acc_p0: f32, var acc_p1: f32, var k: u32 = .{ 0.0, 0.0, lane };
    while (k < (D_h >> 2)) : (k += 32) {
        const uq = ldQuatBf16(U_bf16, @as(usize, th) * @as(usize, D_h) + 4 * @as(usize, k));
        const db0 = ldQuat(dB_f32, @as(usize, th) * 2 * @as(usize, D_h) + 4 * @as(usize, k));
        const db1 = ldQuat(dB_f32, (@as(usize, th) * 2 + 1) * @as(usize, D_h) + 4 * @as(usize, k));
        stQuatBf16(out_dP_bf16, po.p_base + po.dh_off + 4 * k, qAdd(qScale(db0, p0), qScale(db1, p1)));
        acc_p0 += qDot(db0, uq);
        acc_p1 += qDot(db1, uq);
    }
    if (po.h_u == 0) {
        if (2 * H + lane < po.wg_rows) out_dP_bf16[po.p_base + po.p2d + 2 * hm_u + 2 * H + lane] = 0;
        var zp: u32 = 2 * po.D + 3 * po.hm + po.wg_rows + lane;
        while (zp < P_stride) : (zp += 32) out_dP_bf16[po.p_base + zp] = 0;
    }

    const dp0, const dp1 = .{ warpSumF32(acc_p0), warpSumF32(acc_p1) };
    const dmo = @as(usize, th) * 4;
    const dm00, const dm01, const dm10, const dm11 = .{ dM_f32[dmo], dM_f32[dmo + 1], dM_f32[dmo + 2], dM_f32[dmo + 3] };
    const gp0, const gp1 = .{ dp0 + dm00, dp1 + dm10 };
    const s2 = fmaF32(-c_v, c_v, 1.0);
    const inv_d = rcpExactF32(fmaF32(tau * tau, s2, 1.0));
    const kv = (2.0 * tau) * inv_d;
    const tsc = fmaF32(tau, s2, -c_v);
    const d_beta = fmaF32(gp0, 1.0 - kv * tsc, -gp1 * kv);
    const dk = fmaF32(dm00 + dm11, tau, fmaF32(dm01, -1.0 - tau * c_v, fmaF32(dm10, 1.0 - tau * c_v, -bt * fmaF32(gp0, tsc, gp1))));
    const d_tau = kv * (dm00 + dm11 - c_v * (dm01 + dm10) - gp0 * bt * s2) + dk * (2.0 * inv_d * inv_d * fmaF32(-tau * tau, s2, 1.0));
    const d_c = kv * (-tau * (dm01 + dm10) + gp0 * bt * fmaF32(2.0 * tau, c_v, 1.0)) + dk * (2.0 * kv * tau * tau * c_v * inv_d);

    const dg_base: usize = po.t_tok * (@as(usize, H) + hm_u);
    q2dL2BwdWrite(dA_f32, A_f32, Q_f32, d_c, a_rstd_f32[th], po.m_base, out_dP_bf16, po.p_base + po.p2d + m_off, M_h, lane);
    q2dL2BwdWrite(dQ_f32, Q_f32, A_f32, d_c, q_rstd_f32[th], po.m_base, out_dP_bf16, po.p_base + po.p2d + hm_u + m_off, M_h, lane);
    var m_idx: u32 = lane;
    while (m_idx < M_h) : (m_idx += 32) {
        const ddv = dd_f32[po.m_base + m_idx];
        out_dP_bf16[po.p_base + po.p2d + 2 * hm_u + @as(usize, po.wg_rows) + m_off + m_idx] = f32ToBf16Bits(ddv);
        out_dg[dg_base + @as(usize, H) + m_off + m_idx] = ddv;
    }

    if (lane == 0) {
        const dg = (4.0 * g_val * inv_p * inv_p) * d_beta;
        out_dP_bf16[po.p_base + po.p2d + 2 * hm_u + po.h_u] = f32ToBf16Bits(dg);
        out_dP_bf16[po.p_base + po.p2d + 2 * hm_u + @as(usize, H) + po.h_u] = f32ToBf16Bits(d_tau);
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
inline fn cpAsync16(comptime full: bool, smem_addr: u32, gmem_addr: u64, src_bytes: u32) void {
    if (full) {
        asm volatile ("cp.async.cg.shared.global [%[dst]], [%[src]], 16;"
            :
            : [dst] "r" (smem_addr),
              [src] "l" (gmem_addr),
        );
    } else asm volatile ("cp.async.cg.shared.global [%[dst]], [%[src]], 16, %[sz];"
        :
        : [dst] "r" (smem_addr),
          [src] "l" (gmem_addr),
          [sz] "r" (src_bytes),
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
    var r0: u32, var r1: u32, var r2: u32, var r3: u32 = .{ undefined, undefined, undefined, undefined };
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
    var d0, var d1 = .{ d[0], d[1] };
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
    var r0: u32, var r1: u32, var r2: u32, var r3: u32 = .{ undefined, undefined, undefined, undefined };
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
var sm_wy_fwd_buf: [19456]u16 align(128) addrspace(.shared) = undefined;
var sm_wy_bwd_buf: [21504]u16 align(128) addrspace(.shared) = undefined;
var sm_tc_buf: [24576]u16 align(128) addrspace(.shared) = undefined;

inline fn smZAddrU32(sm_z: u32, r_loc: u32, c_u32: u32) u32 {
    return sm_z + r_loc * 128 + ((c_u32 >> 2) ^ (r_loc & 7)) * 16 + (c_u32 & 3) * 4;
}
inline fn zTileIo(comptime is_load: bool, sm_z: u32, z_base: u64, row_blk: u32, col_blk: u32, rows_lim: u32, cols_lim: u32, stride_u64: u64, tid: u32) void {
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const zr, const zc = .{ idx >> 3, idx & 7 };
        const rg, const cg = .{ row_blk + zr, col_blk + zc * 8 };
        const valid = rg < rows_lim and cg < cols_lim;
        const sm_a = sm_z + zr * 128 + (zc ^ (zr & 7)) * 16;
        if (is_load) {
            cpAsync16(false, sm_a, z_base + (@as(u64, if (valid) rg else 0) * stride_u64 + @as(u64, if (valid) cg else 0)) * 2, if (valid) 16 else 0);
        } else if (valid) stGlobalV4U32Mode(false, z_base + (@as(u64, rg) * stride_u64 + @as(u64, cg)) * 2, ldSharedV4U32(sm_a));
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
    cpAsync16(false, sm_stage + kr * 64 + (kc ^ ((kr >> 1) & 3)) * 16, K_ptr + ((b_u * c_u + @as(u64, kt + kr)) * d_u + @as(u64, if (valid_k) gk_m else 0)) * 2, if (valid_k) 16 else 0);
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const xr: u32 = idx >> 3;
        const xc: u32 = idx & 7;
        const gx: u32 = col_blk + xc * 8;
        const valid_x = gx < D;
        cpAsync16(false, sm_stage + 2048 + xr * 128 + (xc ^ (xr & 7)) * 16, X_ptr + ((b_u * c_u + @as(u64, kt + xr)) * d_u + @as(u64, if (valid_x) gx else 0)) * 2, if (valid_x) 16 else 0);
    }
    cpAsyncCommit();
}

// =============================================================================
// 5. Exact Zero-Noise Quaternion RTRL (2) & Fused Tensor-Core 2D WY (2) (`BF16` Tensor-Core, C = infinity)
// =============================================================================

inline fn rtrl1dAccumRow(comptime half: usize, dh0_f32: [*]addrspace(.global) const f32, P_f32: [*]addrspace(.global) const f32, b_d: usize, q_off: u32, D: u32, comp: u32, sm_z: u32, r_loc: u32, wn: u32, tid_g: u32, lane_base: u32, delta: [4][4]f32, g_acc: *[4][4]f32) void {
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
export fn rtrl_q1d_fused_update(noalias dh0_f32: [*]addrspace(.global) const f32, noalias P_f32: [*]addrspace(.global) const f32, noalias K_bf16: [*]addrspace(.global) const u16, noalias Xn_bf16: [*]addrspace(.global) const u16, noalias z1d_bf16: [*]addrspace(.global) u16, noalias grad_wu_f32: [*]addrspace(.global) f32, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const col_blk, const row_blk, const bz = .{ ctaidX() * 64, ctaidY() * 32, ctaidZ() };
    if (bz >= B) return;
    const n_bz, const tid = .{ ptxU32("%%nctaid.z"), tidX() };
    const warp, const lane = .{ tid >> 5, tid & 31 };
    const wm, const wn = .{ (warp >> 1) * 16, (warp & 1) * 32 };
    const grp, const tid_g, const lane_base = .{ lane >> 2, lane & 3, lane & ~@as(u32, 12) };
    const comp, const r0_g = .{ grp & 3, row_blk + wm + grp };
    const r1_g = r0_g + 8;
    const q0_off, const q1_off = .{ r0_g & ~@as(u32, 3), r1_g & ~@as(u32, 3) };
    const d_u: u64, const c_u: u64 = .{ D, C };
    const dd = d_u * d_u;
    const K_ptr, const X_ptr, const Z_ptr = .{ @intFromPtr(K_bf16), @intFromPtr(Xn_bf16), @intFromPtr(z1d_bf16) };
    const sm_root = smemPtrU32(&sm_rtrl1d_buf);
    const sm_z, const r0_loc, const r1_loc = .{ sm_root + 12288, wm + grp, wm + grp + 8 };
    var g_acc: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    var stage: u32 = 0;
    loadRtrl1dStage(sm_root, K_ptr, X_ptr, bz, c_u, d_u, 0, row_blk, col_blk, D, tid);

    var b: u32 = bz;
    while (b < B) : (b += n_bz) {
        const b_u: u64 = b;
        const z_base: u64 = Z_ptr + b_u * dd * 2;
        zTileIo(true, sm_z, z_base, row_blk, col_blk, D, D, d_u, tid);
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
        zTileIo(false, sm_z, z_base, row_blk, col_blk, D, D, d_u, tid);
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
        stSmQuat(sm_root, smHIdx(r, q_col), q);
    }
}
inline fn wyStoreH(comptime T: type, sm_root: u32, dst: [*]addrspace(.global) T, base: usize, col_blk: u32, M_h: u32, D_h: u32, tid: u32) void {
    const q_col = (tid & 15) * 4;
    const cg = col_blk + q_col;
    if (cg >= D_h) return;
    var r: u32 = tid >> 4;
    while (r < M_h) : (r += 8) {
        const si = smHIdx(r, q_col);
        const q = Quat{ .r = ldSharedF32(sm_root, si), .x = ldSharedF32(sm_root, si + 1), .y = ldSharedF32(sm_root, si + 2), .z = ldSharedF32(sm_root, si + 3) };
        if (T == f32) stQuat(dst, base + @as(usize, r) * @as(usize, D_h) + cg, q) else stQuatBf16(dst, base + @as(usize, r) * @as(usize, D_h) + cg, q);
    }
}
inline fn wyGeom(M_h: u32) struct { col_blk: u32, bh: u32, tid: u32, lane: u32, wm: u32, wn: u32, grp: u32, tid_g: u32, r0: u32, m_blks: u32 } {
    const tid = tidX();
    const lane = tid & 31;
    const wm = (tid >> 6) * 16;
    const grp = lane >> 2;
    return .{ .col_blk = ctaidX() * 64, .bh = ctaidY(), .tid = tid, .lane = lane, .wm = wm, .wn = ((tid >> 5) & 1) * 32, .grp = grp, .tid_g = lane & 3, .r0 = wm + grp, .m_blks = (M_h + 31) >> 5 };
}
inline fn wyLoadA32x32(smA: u32, src: [*]addrspace(.global) const u16, row_base: usize, col_off: u32, col_stride: u32, col_lim: u32, tid: u32) void {
    const ar, const ac = .{ tid >> 2, tid & 3 };
    const rb = row_base + @as(usize, ar) * @as(usize, col_stride);
    const c_base = col_off + ac * 8;
    const sm_a = smA + ar * 64 + (ac ^ ((ar >> 1) & 3)) * 16;
    if ((col_stride & 7) == 0 and (col_lim & 7) == 0) {
        cpAsync16(false, sm_a, @intFromPtr(src + rb + (if (c_base < col_lim) c_base else 0)), if (c_base < col_lim) 16 else 0);
        cpAsyncCommit();
        cpAsyncWait(0);
    } else {
        var av: [4]u32 = .{ 0, 0, 0, 0 };
        inline for (0..4) |p| {
            const c0 = c_base + @as(u32, @intCast(p)) * 2;
            if (c0 < col_lim) av[p] = @as(u32, src[rb + c0]) | (@as(u32, if (c0 + 1 < col_lim) src[rb + c0 + 1] else 0) << 16);
        }
        stSharedV4U32(sm_a, av);
    }
}
inline fn wyLoadQA32x32(smA: u32, C_f32: [*]addrspace(.global) const f32, ch_base: usize, tid: u32) void {
    const ar, const ac = .{ tid >> 2, tid & 3 };
    var av: [4]u32 = .{ 0, 0, 0, 0 };
    if ((ar & 1) == 1) {
        const rb, const c_base = .{ ch_base + @as(usize, ar) * 32, ac * 8 };
        inline for (0..4) |p| {
            const c0 = c_base + @as(u32, @intCast(p)) * 2;
            av[p] = packBf16x2(if (c0 < ar) C_f32[rb + c0] else if (c0 == ar) 1.0 else 0.0, if (c0 + 1 < ar) C_f32[rb + c0 + 1] else if (c0 + 1 == ar) 1.0 else 0.0);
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

inline fn wyLoadMpRow(Mp_f32: [*]addrspace(.global) const f32, tok: usize, is_q: bool) [3]f32 {
    const o = tok * 8;
    return if (!is_q) .{ Mp_f32[o], Mp_f32[o + 2], Mp_f32[o + 3] } else .{ Mp_f32[o + 1], Mp_f32[o + 4], Mp_f32[o + 5] };
}
inline fn wyPackB(comptime T: type, sm_dst: u32, r_acc: [4][4]f32, src: [*]addrspace(.global) const T, row0: usize, row1: usize, stride: u32, mp0: [3]f32, mp1: [3]f32, col_blk: u32, wn: u32, r0: u32, tid_g: u32, is_q: bool) void {
    inline for (0..4) |ns| {
        const cg = col_blk + wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        const cu = (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g;
        const o0, const o1 = .{ row0 * @as(usize, stride) + cg, row1 * @as(usize, stride) + cg };
        const x0: [2]f32 = if (cg < stride) (if (T == f32) .{ src[o0], src[o0 + 1] } else unpackBf16x2(ldGlobalU32(@intFromPtr(src + o0)))) else .{ 0, 0 };
        const x1: [2]f32 = if (cg < stride) (if (T == f32) .{ src[o1], src[o1 + 1] } else unpackBf16x2(ldGlobalU32(@intFromPtr(src + o1)))) else .{ 0, 0 };
        var bv: [4]f32 = undefined;
        inline for (0..4) |e| {
            const v, const vp = .{ r_acc[ns][e], shflXorF32(r_acc[ns][e], 4) };
            const ra, const rq = if (!is_q) .{ v, vp } else .{ vp, v };
            const mp = if (e < 2) mp0 else mp1;
            bv[e] = if (cg < stride) fmaF32(mp[0], if (e < 2) x0[e] else x1[e - 2], -fmaF32(mp[1], ra, mp[2] * rq)) else 0.0;
        }
        stSharedU32Byte(smZAddrU32(sm_dst, r0, cu), packBf16x2(bv[0], bv[1]));
        stSharedU32Byte(smZAddrU32(sm_dst, r0 + 8, cu), packBf16x2(bv[2], bv[3]));
    }
}

/// Single-launch multi-chunk Tensor-Core 2D Compact WY forward (`WY_CHUNK = 16`, `32x32` stacked `[a, q]` `SKR2K`, `38 KiB` smem).
export fn q2d_wy_fwd_fused(noalias U_f32: [*]addrspace(.global) const f32, noalias V_init_bf16: [*]addrspace(.global) const u16, noalias V_end_bf16: [*]addrspace(.global) const u16, noalias G_end_f32: [*]addrspace(.global) const f32, noalias TiL_bf16: [*]addrspace(.global) const u16, noalias C_f32: [*]addrspace(.global) const f32, noalias Mp_f32: [*]addrspace(.global) const f32, noalias inout_H_st: [*]addrspace(.global) f32, noalias out_Hh_bf16: ?[*]addrspace(.global) u16, noalias out_W_bf16: ?[*]addrspace(.global) u16, noalias out_Y_head: [*]addrspace(.global) f32, n_ch: u32, M_h: u32, D_h: u32) callconv(.nvptx_kernel) void {
    const g = wyGeom(M_h);
    const sm_root = smemPtrU32(&sm_wy_fwd_buf);
    const sm_a, const sm_b = .{ sm_root + 32768, sm_root + 34816 };
    const md: usize, const is_q = .{ @as(usize, M_h) * @as(usize, D_h), (g.r0 & 1) != 0 };

    wyLoadH(sm_root, inout_H_st, @as(usize, g.bh) * md, g.col_blk, M_h, D_h, g.tid);
    barSync();
    var ch: u32 = 0;
    while (ch < n_ch) : (ch += 1) {
        const gch: usize = @as(usize, g.bh) * @as(usize, n_ch) + @as(usize, ch);
        if (out_Hh_bf16) |hh| wyStoreH(u16, sm_root, hh, gch * md, g.col_blk, M_h, D_h, g.tid);
        var r_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        var mb: u32 = 0;
        while (mb < g.m_blks) : (mb += 1) {
            wyPackH32x64(sm_root, sm_b, mb * 32, M_h, g.tid);
            wyLoadA32x32(sm_a, V_init_bf16, gch * 32 * @as(usize, M_h), mb * 32, M_h, M_h, g.tid);
            barSync();
            tileMma32x64Bf16(false, &r_acc, sm_a, sm_b, g.wm, g.wn, g.lane);
            barSync();
        }
        const t0: usize = gch * 16;
        const tk0, const tk1 = .{ t0 + (g.r0 >> 1), t0 + ((g.r0 + 8) >> 1) };
        wyPackB(f32, sm_b, r_acc, U_f32, tk0, tk1, D_h, wyLoadMpRow(Mp_f32, tk0, is_q), wyLoadMpRow(Mp_f32, tk1, is_q), g.col_blk, g.wn, g.r0, g.tid_g, is_q);
        wyLoadA32x32(sm_a, TiL_bf16, gch * 1024, 0, 32, 32, g.tid);
        barSync();
        var w_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(false, &w_acc, sm_a, sm_b, g.wm, g.wn, g.lane);
        barSync();
        wyPackAcc(sm_b, w_acc, g.wm, g.wn, g.grp, g.tid_g);
        wyLoadQA32x32(sm_a, C_f32, gch * 1024, g.tid);
        barSync();
        if (out_W_bf16) |wp| zTileIo(false, sm_b, @intFromPtr(wp + gch * 32 * @as(usize, D_h)), 0, g.col_blk, 32, D_h, D_h, g.tid);
        tileMma32x64Bf16(false, &r_acc, sm_a, sm_b, g.wm, g.wn, g.lane);
        if (is_q) inline for (0..4) |ns| {
            const cg = g.col_blk + g.wn + @as(u32, @intCast(ns)) * 8 + g.tid_g * 2;
            if (cg < D_h) {
                const o0, const o1 = .{ tk0 * @as(usize, D_h) + cg, tk1 * @as(usize, D_h) + cg };
                out_Y_head[o0], out_Y_head[o0 + 1], out_Y_head[o1], out_Y_head[o1 + 1] = .{ r_acc[ns][0], r_acc[ns][1], r_acc[ns][2], r_acc[ns][3] };
            }
        };
        barSync();
        mb = 0;
        while (mb < g.m_blks) : (mb += 1) {
            wyLoadA32x32(sm_a, V_end_bf16, gch * 32 * @as(usize, M_h), mb * 32, M_h, M_h, g.tid);
            barSync();
            var dh_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
            tileMma32x64Bf16(true, &dh_acc, sm_a, sm_b, g.wm, g.wn, g.lane);
            wyUpdateH(sm_root, G_end_f32, gch, mb * 32, M_h, g.r0, g.wn, g.tid_g, dh_acc, true);
            barSync();
        }
    }
    wyStoreH(f32, sm_root, inout_H_st, @as(usize, g.bh) * md, g.col_blk, M_h, D_h, g.tid);
}

/// Single-launch multi-chunk Tensor-Core 2D Compact WY backward (`WY_CHUNK = 16`, compact `dY_head`, `42 KiB` smem).
export fn q2d_wy_bwd_fused(noalias V_init_bf16: [*]addrspace(.global) const u16, noalias V_end_bf16: [*]addrspace(.global) const u16, noalias G_end_f32: [*]addrspace(.global) const f32, noalias TiL_bf16: [*]addrspace(.global) const u16, noalias C_f32: [*]addrspace(.global) const f32, noalias Mp_f32: [*]addrspace(.global) const f32, noalias dY_head_bf16: [*]addrspace(.global) const u16, noalias out_dRB_bf16: [*]addrspace(.global) u16, noalias out_dB: [*]addrspace(.global) f32, noalias out_dH_hist_bf16: ?[*]addrspace(.global) u16, noalias out_dH0: ?[*]addrspace(.global) f32, n_ch: u32, M_h: u32, D_h: u32) callconv(.nvptx_kernel) void {
    const g = wyGeom(M_h);
    const sm_root = smemPtrU32(&sm_wy_bwd_buf);
    const sm_a, const sm_b, const sm_w = .{ sm_root + 32768, sm_root + 34816, sm_root + 38912 };
    const md: usize, const is_q = .{ @as(usize, M_h) * @as(usize, D_h), (g.r0 & 1) != 0 };

    var ch: u32 = n_ch;
    while (ch > 0) {
        ch -= 1;
        const has_next = (ch + 1 < n_ch);
        const gch: usize = @as(usize, g.bh) * @as(usize, n_ch) + @as(usize, ch);
        inline for (0..2) |it| {
            const idx: u32 = g.tid + @as(u32, @intCast(it)) * 128;
            const zr, const zc = .{ idx >> 3, idx & 7 };
            const cg = g.col_blk + zc * 8;
            const valid = ((zr & 1) == 1) and (cg < D_h);
            cpAsync16(false, sm_b + zr * 128 + (zc ^ (zr & 7)) * 16, @intFromPtr(dY_head_bf16 + (gch * 16 + (zr >> 1)) * @as(usize, D_h) + (if (valid) cg else 0)), if (valid) 16 else 0);
        }
        cpAsyncCommit();
        wyLoadQA32x32(sm_a, C_f32, gch * 1024, g.tid);
        cpAsyncWait(0);
        barSync();
        var dw_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(true, &dw_acc, sm_a, sm_b, g.wm, g.wn, g.lane);
        barSync();
        if (has_next) {
            var mb: u32 = 0;
            while (mb < g.m_blks) : (mb += 1) {
                const m0 = mb * 32;
                wyPackH32x64(sm_root, sm_w, m0, M_h, g.tid);
                wyLoadA32x32(sm_a, V_end_bf16, gch * 32 * @as(usize, M_h), m0, M_h, M_h, g.tid);
                barSync();
                tileMma32x64Bf16(false, &dw_acc, sm_a, sm_w, g.wm, g.wn, g.lane);
                barSync();
            }
        }
        wyPackAcc(sm_w, dw_acc, g.wm, g.wn, g.grp, g.tid_g);
        wyLoadA32x32(sm_a, TiL_bf16, gch * 1024, 0, 32, 32, g.tid);
        barSync();
        var db_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(true, &db_acc, sm_a, sm_w, g.wm, g.wn, g.lane);
        wyStoreAcc(out_dB, gch * 32, g.col_blk, D_h, db_acc, g.wm, g.wn, g.grp, g.tid_g);
        barSync();
        wyPackAcc(sm_w, db_acc, g.wm, g.wn, g.grp, g.tid_g);
        barSync();
        zTileIo(false, sm_w, @intFromPtr(out_dRB_bf16 + (gch * 64 + 32) * @as(usize, D_h)), 0, g.col_blk, 32, D_h, D_h, g.tid);
        const t0: usize = gch * 16;
        const tk0, const tk1 = .{ (t0 + (g.r0 >> 1)) * 8 + 2, (t0 + ((g.r0 + 8) >> 1)) * 8 + 2 };
        const mt0: [2]f32 = if (!is_q) .{ Mp_f32[tk0], Mp_f32[tk0 + 2] } else .{ Mp_f32[tk0 + 1], Mp_f32[tk0 + 3] };
        const mt1: [2]f32 = if (!is_q) .{ Mp_f32[tk1], Mp_f32[tk1 + 2] } else .{ Mp_f32[tk1 + 1], Mp_f32[tk1 + 3] };
        var dr_acc: [4][4]f32 = undefined;
        inline for (0..4) |ns| {
            const cu = (g.wn >> 1) + @as(u32, @intCast(ns)) * 4 + g.tid_g;
            const dy0: [2]f32 = if (is_q) unpackBf16x2(ldSharedU32Byte(smZAddrU32(sm_b, g.r0, cu))) else .{ 0, 0 };
            const dy1: [2]f32 = if (is_q) unpackBf16x2(ldSharedU32Byte(smZAddrU32(sm_b, g.r0 + 8, cu))) else .{ 0, 0 };
            inline for (0..4) |e| {
                const v = db_acc[ns][e];
                const vp = shflXorF32(v, 4);
                const dba, const dbq = if (!is_q) .{ v, vp } else .{ vp, v };
                const mt = if (e < 2) mt0 else mt1;
                const dyv = if (e < 2) dy0[e] else dy1[e - 2];
                dr_acc[ns][e] = dyv - fmaF32(mt[0], dba, mt[1] * dbq);
            }
        }
        barSync();
        wyPackAcc(sm_w, dr_acc, g.wm, g.wn, g.grp, g.tid_g);
        barSync();
        zTileIo(false, sm_w, @intFromPtr(out_dRB_bf16 + gch * 64 * @as(usize, D_h)), 0, g.col_blk, 32, D_h, D_h, g.tid);
        if (ch > 0 or out_dH0 != null) {
            var mb: u32 = 0;
            while (mb < g.m_blks) : (mb += 1) {
                const m0 = mb * 32;
                wyLoadA32x32(sm_a, V_init_bf16, gch * 32 * @as(usize, M_h), m0, M_h, M_h, g.tid);
                barSync();
                var dh_add: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
                tileMma32x64Bf16(true, &dh_add, sm_a, sm_w, g.wm, g.wn, g.lane);
                wyUpdateH(sm_root, G_end_f32, gch, m0, M_h, g.r0, g.wn, g.tid_g, dh_add, has_next);
                barSync();
            }
            if (ch > 0) wyStoreH(u16, sm_root, out_dH_hist_bf16.?, (gch - 1) * md, g.col_blk, M_h, D_h, g.tid) else if (out_dH0) |dh0| wyStoreH(f32, sm_root, dh0, @as(usize, g.bh) * md, g.col_blk, M_h, D_h, g.tid);
        }
    }
}

/// Single-launch SRAM-resident multi-chunk Tensor-Core real 2D RTRL update (`C_CHUNK = 16`, `SKR2K`).
export fn rtrl_q2d_chunk_fused(noalias V_init_bf16: [*]addrspace(.global) const u16, noalias V_end_bf16: [*]addrspace(.global) const u16, noalias G_end_f32: [*]addrspace(.global) const f32, noalias TiL_bf16: [*]addrspace(.global) const u16, noalias Mp_f32: [*]addrspace(.global) const f32, noalias Xn_bf16: [*]addrspace(.global) const u16, noalias z2d_bf16: [*]addrspace(.global) u16, B: u32, n_ch: u32, M_h: u32, D: u32) callconv(.nvptx_kernel) void {
    const g = wyGeom(M_h);
    const b: u32, const C: u32, const d_u: u64, const is_q = .{ g.bh % B, n_ch * 16, D, (g.r0 & 1) != 0 };
    const Z_ptr: u64 = @intFromPtr(z2d_bf16) + @as(u64, g.bh) * @as(u64, M_h) * d_u * 2;
    const sm_z: u32 = smemPtrU32(&sm_rtrl2d_buf);
    const smA: u32, const smW: u32 = .{ sm_z + 16384, sm_z + 18432 };

    var mb: u32 = 0;
    while (mb < g.m_blks) : (mb += 1) zTileIo(true, sm_z + mb * 4096, Z_ptr, mb * 32, g.col_blk, M_h, D, d_u, g.tid);
    cpAsyncCommit();
    cpAsyncWait(0);
    barSync();

    var ch: u32 = 0;
    while (ch < n_ch) : (ch += 1) {
        const gch: usize = @as(usize, g.bh) * @as(usize, n_ch) + @as(usize, ch);
        var az_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        mb = 0;
        while (mb < g.m_blks) : (mb += 1) {
            wyLoadA32x32(smA, V_init_bf16, gch * 32 * @as(usize, M_h), mb * 32, M_h, M_h, g.tid);
            barSync();
            tileMma32x64Bf16(false, &az_acc, smA, sm_z + mb * 4096, g.wm, g.wn, g.lane);
            barSync();
        }
        const t0: usize = gch * 16;
        const x_row0: usize = @as(usize, b) * @as(usize, C) + @as(usize, ch) * 16;
        wyPackB(u16, smW, az_acc, Xn_bf16, x_row0 + (g.r0 >> 1), x_row0 + ((g.r0 + 8) >> 1), D, wyLoadMpRow(Mp_f32, t0 + (g.r0 >> 1), is_q), wyLoadMpRow(Mp_f32, t0 + ((g.r0 + 8) >> 1), is_q), g.col_blk, g.wn, g.r0, g.tid_g, is_q);
        wyLoadA32x32(smA, TiL_bf16, gch * 1024, 0, 32, 32, g.tid);
        barSync();
        var w_acc: [4][4]f32 = @splat(.{ 0, 0, 0, 0 });
        tileMma32x64Bf16(false, &w_acc, smA, smW, g.wm, g.wn, g.lane);
        barSync();
        wyPackAcc(smW, w_acc, g.wm, g.wn, g.grp, g.tid_g);
        mb = 0;
        while (mb < g.m_blks) : (mb += 1) {
            const m0 = mb * 32;
            wyLoadA32x32(smA, V_end_bf16, gch * 32 * @as(usize, M_h), m0, M_h, M_h, g.tid);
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
    while (mb < g.m_blks) : (mb += 1) zTileIo(false, sm_z + mb * 4096, Z_ptr, mb * 32, g.col_blk, M_h, D, d_u, g.tid);
}

// =============================================================================
// 6. Resolvent Muon PE-3+1, Factored Resolvent Adam & Sparse Resolvent RMSProp (10 kernels, zero clamps)
// =============================================================================

export fn finalize_step_telemetry(partial_sq_f32: [*]addrspace(.global) const f32, loss_nats_f32: ?[*]addrspace(.global) const f32, inout_scale_norm_bpb_f32: [*]addrspace(.global) f32, n_blocks: u32, loss_T: u32, inv_tokens: f32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp, const lane, const sm_ptr = .{ tid >> 5, tid & 31, smemPtrU32(&sm_rms_warps) };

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

export fn resolvent_adam_row_stats(grad_f32: [*]addrspace(.global) const f32, s: f32, r_state: [*]addrspace(.global) f32, n_rows: u32, D: u32, inv_D: f32, beta2: f32) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp, const lane = .{ tid >> 5, tid & 31 };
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
    const warp, const lane, const d_usz: usize = .{ tid >> 5, tid & 31, D };
    const j = ctaidX() * 32 + lane;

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
    const warp, const lane = .{ tid >> 5, tid & 31 };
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

export fn muon_nesterov_sq(noalias grad_f32: [*]addrspace(.global) const f32, noalias m_f32: [*]addrspace(.global) f32, s: f32, noalias mat_offs: [*]addrspace(.global) const u64, noalias out_part_sq: [*]addrspace(.global) f32, noalias out_g_sq: [*]addrspace(.global) f32, mat_elems: u32, beta1: f32, n_by: u32) callconv(.nvptx_kernel) void {
    const mat, const blk, const tid = .{ ctaidX(), ctaidY(), tidX() };
    const warp, const lane, const src_base: usize = .{ tid >> 5, tid & 31, @intCast(mat_offs[mat]) };
    const n4, const stride, const one_m_b: f32 = .{ mat_elems >> 2, n_by * 256, 1.0 - beta1 };
    var iv, var acc: f32, var gsq: f32 = .{ blk * 256 + tid, 0.0, 0.0 };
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

export fn muon_norm_to_f16(noalias grad_f32: [*]addrspace(.global) const f32, noalias m_f32: [*]addrspace(.global) const f32, s: f32, noalias mat_offs: [*]addrspace(.global) const u64, noalias part_sq: [*]addrspace(.global) const f32, noalias out_X_f16: [*]addrspace(.global) u16, mat_elems: u32, beta1: f32, n_by: u32) callconv(.nvptx_kernel) void {
    const mat, const blk, const tid = .{ ctaidX(), ctaidY(), tidX() };
    const lane = tid & 31;
    var p_loc: f32 = 0.0;
    const pbase: usize = @as(usize, mat) * @as(usize, n_by);
    var pi: u32 = lane;
    while (pi < n_by) : (pi += 32) p_loc += part_sq[pbase + pi];
    const inv_n = rsqrtExactF32(warpSumF32(p_loc) * (1.02 * 1.02) + 1.0e-12);
    const src_base: usize, const dst_base: usize = .{ @intCast(mat_offs[mat]), @as(usize, mat) * @as(usize, mat_elems) };
    const n8, const stride, const one_m_b: f32 = .{ mat_elems >> 3, n_by * 256, 1.0 - beta1 };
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
            cpAsync16(true, sm_a, base + (@as(u64, gr) * c_u + @as(u64, gc)) * 2, 16);
        } else {
            const valid = (gr < R) and (gc < C);
            cpAsync16(false, sm_a, base + (@as(u64, if (valid) gr else 0) * c_u + @as(u64, if (valid) gc else 0)) * 2, if (valid) 16 else 0);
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
        const r, const ch = .{ idx >> 4, idx & 15 };
        const gr, const gc = .{ row_blk + r, col_blk + ch * 8 };
        if (gr < R and gc < C) stGlobalV4U32Mode(false, base + (@as(u64, gr) * c_u + @as(u64, gc)) * 2, ldSharedV4U32(sm_root + r * 256 + (ch ^ (r & 7)) * 16));
    }
}

/// Batched FP16-FP16 symmetric SYRK (3-stage cp.async, 1 barSync/tile): `C[m] = alpha*(U[m]*U[m]^T) + beta*D_sym[m] + diag_add*I`.
export fn muon_syrk_f16(noalias U_f16: [*]addrspace(.global) const u16, noalias D_f16: ?[*]addrspace(.global) const u16, noalias C_f16: [*]addrspace(.global) u16, R: u32, K: u32, alpha: f32, beta: f32, diag_add: f32) callconv(.nvptx_kernel) void {
    const n_blk: u32 = (R + 127) >> 7;
    var bi: u32 = 0;
    var rem: u32 = ctaidX();
    while (rem >= n_blk - bi) {
        rem -= n_blk - bi;
        bi += 1;
    }
    const bj, const mat: u64, const tid = .{ bi + rem, ctaidY(), tidX() };
    const lane, const r_u: u64, const row_blk, const col_blk = .{ tid & 31, R, bi * 128, (bi + rem) * 128 };
    const U_base, const C_base = .{ @intFromPtr(U_f16) + mat * r_u * @as(u64, K) * 2, @intFromPtr(C_f16) + mat * r_u * r_u * 2 };
    const is_diag, const aligned = .{ bi == bj, ((R & 127) == 0) and ((K & 31) == 0) };
    const wm, const wn, const sm_root = .{ (tid >> 6) * 32, ((tid >> 5) & 1) * 64, smemPtrU32(&sm_tc_buf) };
    const acc = muonTcLoop(true, sm_root, U_base, 0, row_blk, col_blk, R, R, K, tid, wm, wn, lane, is_diag, aligned, aligned);
    const grp, const tid_g, const has_d = .{ lane >> 2, lane & 3, (beta != 0.0) and (D_f16 != null) };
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
            const rd, const chd = .{ idx >> 4, idx & 15 };
            const gr, const gc = .{ col_blk + rd, row_blk + chd * 8 };
            if (gr < R and gc < R) {
                var v4: [4]u32 = undefined;
                const chs, const ins = .{ rd >> 3, rd & 7 };
                inline for (0..4) |p| {
                    const sr0 = chd * 8 + @as(u32, @intCast(p)) * 2;
                    const sr1 = sr0 + 1;
                    v4[p] = @as(u32, ldSharedU16(sm_root + sr0 * 256 + (chs ^ (sr0 & 7)) * 16 + ins * 2)) | (@as(u32, ldSharedU16(sm_root + sr1 * 256 + (chs ^ (sr1 & 7)) * 16 + ins * 2)) << 16);
                }
                stGlobalV4U32Mode(false, C_base + (@as(u64, gr) * r_u + @as(u64, gc)) * 2, v4);
            }
        }
    }
}

/// Batched FP16-FP16 GEMM (`128x128` 3-stage cp.async, `Y[m] = B[m] @ X[m]`) with optional fused final-step weight update.
export fn muon_gemm_f16(noalias B_f16: [*]addrspace(.global) const u16, noalias X_f16: [*]addrspace(.global) const u16, noalias Y_f16: ?[*]addrspace(.global) u16, noalias W_f32: ?[*]addrspace(.global) f32, noalias W_bf16: ?[*]addrspace(.global) u16, noalias mat_offs: ?[*]addrspace(.global) const u64, noalias mat_mults: ?[*]addrspace(.global) const f32, R: u32, C: u32, lr_muon: f32, lr_wd: f32) callconv(.nvptx_kernel) void {
    const n_r, const n_c, const blk_id = .{ (R + 127) >> 7, (C + 127) >> 7, ctaidX() };
    const g_id = blk_id / (4 * n_c);
    const r0, const rem = .{ g_id * 4, blk_id - g_id * 4 * n_c };
    const g_r = @min(@as(u32, 4), n_r - r0);
    const bj = rem / g_r;
    const bi, const mat: u64, const tid = .{ r0 + (rem - bj * g_r), ctaidY(), tidX() };
    const lane, const r_u: u64, const c_u: u64 = .{ tid & 31, R, C };
    const row_blk, const col_blk, const wm, const wn, const sm_root = .{ bi * 128, bj * 128, (tid >> 6) * 32, ((tid >> 5) & 1) * 64, smemPtrU32(&sm_tc_buf) };
    const acc = muonTcLoop(false, sm_root, @intFromPtr(B_f16) + mat * r_u * r_u * 2, @intFromPtr(X_f16) + mat * r_u * c_u * 2, row_blk, col_blk, R, C, R, tid, wm, wn, lane, false, (R & 127) == 0, ((R & 31) == 0) and ((C & 127) == 0));
    const grp, const tid_g = .{ lane >> 2, lane & 3 };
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
        const wb, const w_base: usize, const mult = .{ W_bf16.?, @as(usize, @intCast(mat_offs.?[mat])), mat_mults.?[mat] };
        const lm, const lw = .{ lr_muon * mult, lr_wd * mult };
        inline for (0..8) |it| {
            const idx: u32 = tid + @as(u32, @intCast(it)) * 256;
            const r, const ch = .{ idx >> 4, idx & 15 };
            const gr, const gc = .{ row_blk + r, col_blk + ch * 8 };
            if (gr < R and gc < C) {
                const v4 = ldSharedV4U32(sm_root + r * 256 + (ch ^ (r & 7)) * 16);
                const didx = w_base + @as(usize, gr) * @as(usize, C) + @as(usize, gc);
                const w0, const w1 = .{ ldQuatMode(true, wf, didx), ldQuatMode(true, wf, didx + 4) };
                inline for (0..2) |p| {
                    const w = if (p == 0) w0 else w1;
                    const x01, const x23 = .{ unpackF16x2(v4[p * 2]), unpackF16x2(v4[p * 2 + 1]) };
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

inline fn radamStep(grad_f32: [*]addrspace(.global) f32, m_f32: [*]addrspace(.global) f32, idx: usize, s: f32, beta1: f32) struct { m_new: f32, g_sq: f32 } {
    const g = grad_f32[idx] * s;
    grad_f32[idx] = 0.0;
    const m_new = fmaF32(beta1, m_f32[idx], (1.0 - beta1) * g);
    m_f32[idx] = m_new;
    return .{ .m_new = m_new, .g_sq = g * g };
}

export fn muon_radam_emb_bias(W_f32: [*]addrspace(.global) f32, W_bf16: [*]addrspace(.global) u16, grad_f32: [*]addrspace(.global) f32, m_f32: [*]addrspace(.global) f32, r_state: [*]addrspace(.global) const f32, c_state: [*]addrspace(.global) const f32, inv_mean_c: [*]addrspace(.global) const f32, vb_state: [*]addrspace(.global) f32, s: f32, out_g_sq: [*]addrspace(.global) f32, n_emb: u32, n_decay: u64, n_bias: u32, D: u32, L: u32, lr_e: f32, lr_b: f32, beta1: f32, beta2: f32, sigma0_sq: f32, wd: f32, emb_mult: f32, layer_mults: [*]addrspace(.global) const f32) callconv(.nvptx_kernel) void {
    const tid_g = ctaidX() * 256 + tidX();
    var g_sq: f32 = 0.0;
    if (tid_g < n_emb) {
        const st = radamStep(grad_f32, m_f32, @as(usize, tid_g), s, beta1);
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
        const idx: usize = @as(usize, @intCast(n_decay)) + @as(usize, b);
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

// =============================================================================
// 6. Multi-Head Gated Quadratic 2D Householder KV Bank (`Q2D`, head-major `bh = h*B+b`, 0 spills)
// =============================================================================

inline fn shflBflyU32(val: u32, mask: u32) u32 {
    return asm volatile ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 31, 0xffffffff;"
        : [ret] "=r" (-> u32),
        : [v] "r" (val),
          [m] "r" (mask),
    );
}

var sm_q2_minv: [16]f32 align(16) addrspace(.shared) = undefined;
var sm_q2_mini: [16]u32 align(16) addrspace(.shared) = undefined;

inline fn hq2dCopyRow(comptime to_bf16: bool, dst: anytype, src: anytype, dst_off: usize, src_off: usize, len: u32, lane: u32) void {
    var q: u32 = lane;
    while (q < (len >> 2)) : (q += 32) {
        if (to_bf16) stQuatBf16(dst, dst_off + 4 * @as(usize, q), ldQuat(src, src_off + 4 * @as(usize, q))) else stQuat(dst, dst_off + 4 * @as(usize, q), ldQuatBf16(src, src_off + 4 * @as(usize, q)));
    }
}

export fn hq2d_prep_fwd(P_bf16: [*]addrspace(.global) const u16, bg_f32: [*]addrspace(.global) const f32, state_f32: [*]addrspace(.global) const f32, out_q_rstd: [*]addrspace(.global) f32, out_A_pool: [*]addrspace(.global) u16, out_a_rstd: [*]addrspace(.global) f32, out_U_pool: [*]addrspace(.global) u16, out_Z_bf16: [*]addrspace(.global) u16, out_g: [*]addrspace(.global) f32, out_beta: [*]addrspace(.global) f32, B: u32, q_c: u32, C_tot: u32, t_off: u32, H: u32, m_h: u32, d_h: u32, P_q2d: u32, q2d_hf: u32, q2d_sf: u32) callconv(.nvptx_kernel) void {
    const lane, const th = .{ tidX() & 31, ctaidX() * 4 + (tidX() >> 5) };
    if (th >= B * H * q_c) return;
    const tc = q2dTokCoords(th, B, q_c);
    const t_tok: usize = @as(usize, tc.b) * @as(usize, C_tot) + @as(usize, t_off + tc.t);
    const D, const hm, const pc, const qa_rows = .{ H * d_h, H * m_h, m_h + q_c, m_h + 2 * q_c };
    const p_base = t_tok * @as(usize, P_q2d);
    const ap_bh, const up_bh = .{ @as(usize, tc.bh) * @as(usize, qa_rows) * @as(usize, m_h), @as(usize, tc.bh) * @as(usize, pc) * @as(usize, d_h) };

    const st_off, const mm = .{ @as(usize, tc.b) * @as(usize, q2d_sf) + @as(usize, tc.h) * @as(usize, q2d_hf), @as(usize, m_h) * @as(usize, m_h) };
    var rm: u32 = tc.t;
    while (rm < m_h) : (rm += q_c) {
        hq2dCopyRow(true, out_A_pool, state_f32, ap_bh + @as(usize, rm) * @as(usize, m_h), st_off + @as(usize, rm) * @as(usize, m_h), m_h, lane);
        hq2dCopyRow(true, out_U_pool, state_f32, up_bh + @as(usize, rm) * @as(usize, d_h), st_off + mm + @as(usize, rm) * @as(usize, d_h), d_h, lane);
    }
    const up_dst = up_bh + @as(usize, m_h + tc.t) * @as(usize, d_h);
    const z_dst: usize = t_tok * @as(usize, D) + @as(usize, tc.h) * @as(usize, d_h);
    var di: u32 = lane;
    while (di < (d_h >> 2)) : (di += 32) {
        stQuatBf16(out_U_pool, up_dst + 4 * @as(usize, di), ldQuatBf16(P_bf16, p_base + @as(usize, tc.h) * @as(usize, d_h) + 4 * @as(usize, di)));
        stQuatBf16(out_Z_bf16, z_dst + 4 * @as(usize, di), ldQuatBf16(P_bf16, p_base + @as(usize, D) + @as(usize, tc.h) * @as(usize, d_h) + 4 * @as(usize, di)));
    }
    const a_src = p_base + 2 * @as(usize, D) + @as(usize, tc.h) * @as(usize, m_h);
    const q_src = a_src + @as(usize, hm);
    var asq: f32, var qsq: f32 = .{ 0.0, 0.0 };
    var mi: u32 = lane;
    while (mi < (m_h >> 2)) : (mi += 32) {
        const av, const qv = .{ ldQuatBf16(P_bf16, a_src + 4 * @as(usize, mi)), ldQuatBf16(P_bf16, q_src + 4 * @as(usize, mi)) };
        asq += qDot(av, av);
        qsq += qDot(qv, qv);
    }
    const arstd, const qrstd = .{ rsqrtExactF32(warpSumF32(asq) + L2_EPS), rsqrtExactF32(warpSumF32(qsq) + L2_EPS) };
    if (lane == 0) {
        out_a_rstd[th], out_q_rstd[th] = .{ arstd, qrstd };
        const gv = bf16BitsToF32(P_bf16[p_base + 2 * @as(usize, D) + 2 * @as(usize, hm) + @as(usize, tc.h)]) + bg_f32[tc.h];
        out_g[th] = gv;
        const r = gv * gv;
        out_beta[th] = (2.0 * r) * rcpExactF32(1.0 + r);
    }
    const ap_dst, const q_dst = .{ ap_bh + @as(usize, m_h + tc.t) * @as(usize, m_h), ap_bh + @as(usize, pc + tc.t) * @as(usize, m_h) };
    mi = lane;
    while (mi < (m_h >> 2)) : (mi += 32) {
        stQuatBf16(out_A_pool, ap_dst + 4 * @as(usize, mi), qScale(ldQuatBf16(P_bf16, a_src + 4 * @as(usize, mi)), arstd));
        stQuatBf16(out_A_pool, q_dst + 4 * @as(usize, mi), qScale(ldQuatBf16(P_bf16, q_src + 4 * @as(usize, mi)), qrstd));
    }
}

inline fn minPick(mv: *f32, mi: *u32, ov: f32, oi: u32) void {
    if (ov < mv.* or (ov == mv.* and oi < mi.*)) {
        mv.* = ov;
        mi.* = oi;
    }
}

/// Parallel `block = max(32, m_h)` (`1` slot/thread, `0` barriers at `m_h <= 32`) register-resident `Q2D` bank simulator.
export fn hq2d_bank_sim_fwd(G_bf16: [*]addrspace(.global) const u16, beta_buf: [*]addrspace(.global) const f32, inout_state: [*]addrspace(.global) f32, out_e0: [*]addrspace(.global) f32, out_eta_post: [*]addrspace(.global) f32, out_src_post: [*]addrspace(.global) i16, out_wrote: [*]addrspace(.global) i16, B: u32, C: u32, m_h: u32, d_h: u32, q2d_hf: u32, q2d_sf: u32) callconv(.nvptx_kernel) void {
    const bh, const tid = .{ ctaidX(), tidX() };
    const lane, const warp, const n_warps = .{ tid & 31, tid >> 5, blockDimX() >> 5 };
    const h, const b, const pc = .{ bh / B, bh % B, m_h + C };
    const bank_eta = inout_state + @as(usize, b) * @as(usize, q2d_sf) + @as(usize, h) * @as(usize, q2d_hf) + @as(usize, m_h) * @as(usize, m_h + d_h);
    const aa_b = G_bf16 + @as(usize, bh) * 2 * @as(usize, C) * @as(usize, pc);
    const cm_off = @as(usize, bh) * @as(usize, C) * @as(usize, m_h);
    const eo_b, const so_b, const wr_b = .{ out_eta_post + cm_off, out_src_post + cm_off, out_wrote + @as(usize, bh) * @as(usize, C) };

    var eta_r: f32 = if (tid < m_h) bank_eta[tid] else 1.0e30;
    if (tid < m_h) out_e0[@as(usize, bh) * @as(usize, m_h) + tid] = eta_r;
    var src_r: i16 = if (tid < m_h and eta_r != 0.0) @intCast(tid) else -1;
    var t: u32 = 0;
    while (t < C) : (t += 1) {
        const bt_c: f32 = beta_buf[@as(usize, bh) * @as(usize, C) + @as(usize, t)];
        var mv: f32, var mi: u32 = .{ if (tid < m_h) @abs(eta_r) else 1.0e30, tid };
        inline for (.{ 16, 8, 4, 2, 1 }) |off| minPick(&mv, &mi, shflF32("bfly", "31", mv, off), shflBflyU32(mi, off));
        if (m_h > 32) {
            const sb = (t & 1) << 3;
            if (lane == 0) {
                sm_q2_minv[sb + warp] = mv;
                sm_q2_mini[sb + warp] = mi;
            }
            barSync();
            mv, mi = .{ sm_q2_minv[sb], sm_q2_mini[sb] };
            var w: u32 = 1;
            while (w < n_warps) : (w += 1) minPick(&mv, &mi, sm_q2_minv[sb + w], sm_q2_mini[sb + w]);
        }
        const admit = (mv == 0.0) or (bt_c >= mv);
        if (tid == 0) wr_b[t] = if (admit) @intCast(mi) else -1;
        if (admit and tid < m_h) {
            if (tid == mi) {
                eta_r, src_r = .{ bt_c, @intCast(m_h + t) };
            } else if (src_r >= 0) {
                const c = bf16BitsToF32(aa_b[@as(usize, t) * @as(usize, pc) + @as(usize, @intCast(src_r))]);
                const c2 = c * c;
                eta_r *= fmaF32(-bt_c, c2 * c2 * c2, 1.0);
            }
        }
        if (tid < m_h) {
            eo_b[@as(usize, t) * @as(usize, m_h) + tid] = eta_r;
            so_b[@as(usize, t) * @as(usize, m_h) + tid] = src_r;
        }
    }
    if (tid < m_h) bank_eta[tid] = eta_r;
}

export fn hq2d_build_Wr_fwd(G_bf16: [*]addrspace(.global) const u16, eta_post: [*]addrspace(.global) const f32, src_post: [*]addrspace(.global) const i16, wrote_buf: [*]addrspace(.global) const i16, beta_buf: [*]addrspace(.global) const f32, A_pool: [*]addrspace(.global) const u16, U_pool: [*]addrspace(.global) const u16, inout_state: [*]addrspace(.global) f32, out_Wr: [*]addrspace(.global) u16, B: u32, q_c: u32, H: u32, m_h: u32, d_h: u32, q2d_hf: u32, q2d_sf: u32) callconv(.nvptx_kernel) void {
    const lane, const th = .{ tidX() & 31, ctaidX() * 4 + (tidX() >> 5) };
    if (th >= B * H * q_c) return;
    const tc = q2dTokCoords(th, B, q_c);
    const pc, const qa_rows = .{ m_h + q_c, m_h + 2 * q_c };
    const wr_row = @as(usize, th) * @as(usize, pc);
    const qa_row = (@as(usize, tc.bh) * 2 * @as(usize, q_c) + @as(usize, q_c) + @as(usize, tc.t)) * @as(usize, pc);
    const tm = @as(usize, th) * @as(usize, m_h);
    var c0: u32 = lane;
    while (c0 < pc) : (c0 += 32) out_Wr[wr_row + c0] = 0;
    warpSync();
    var m: u32 = lane;
    while (m < m_h) : (m += 32) if (src_post[tm + m] >= 0 and eta_post[tm + m] != 0.0) {
        const su: usize = @intCast(src_post[tm + m]);
        const c = bf16BitsToF32(G_bf16[qa_row + su]);
        out_Wr[wr_row + su] = f32ToBf16Bits((c * c * c) * eta_post[tm + m]);
    };
    if (lane == 0 and wrote_buf[th] < 0) {
        const su: usize = @as(usize, m_h + tc.t);
        const c = bf16BitsToF32(G_bf16[qa_row + su]);
        out_Wr[wr_row + su] = f32ToBf16Bits((c * c * c) * beta_buf[th]);
    }
    const st = inout_state + @as(usize, tc.b) * @as(usize, q2d_sf) + @as(usize, tc.h) * @as(usize, q2d_hf);
    const bank_u, const final_so = .{ st + @as(usize, m_h) * @as(usize, m_h), src_post + (@as(usize, tc.bh) * @as(usize, q_c) + @as(usize, q_c - 1)) * @as(usize, m_h) };
    var rm: u32 = tc.t;
    while (rm < m_h) : (rm += q_c) if (final_so[rm] >= @as(i16, @intCast(m_h))) {
        const su: usize = @intCast(final_so[rm]);
        hq2dCopyRow(false, st, A_pool, @as(usize, rm) * @as(usize, m_h), (@as(usize, tc.bh) * @as(usize, qa_rows) + su) * @as(usize, m_h), m_h, lane);
        hq2dCopyRow(false, bank_u, U_pool, @as(usize, rm) * @as(usize, d_h), (@as(usize, tc.bh) * @as(usize, pc) + su) * @as(usize, d_h), d_h, lane);
    };
}

inline fn hq2dCubicBwd(dWr: [*]addrspace(.global) const u16, G_bf16: [*]addrspace(.global) const u16, out_dG: [*]addrspace(.global) u16, wr_idx: usize, qa_idx: usize, eta: f32) f32 {
    const dw, const c = .{ bf16BitsToF32(dWr[wr_idx]), bf16BitsToF32(G_bf16[qa_idx]) };
    const c2 = c * c;
    out_dG[qa_idx] = f32ToBf16Bits(dw * (3.0 * c2 * eta));
    return dw * (c2 * c);
}

export fn hq2d_read_bwd(dWr: [*]addrspace(.global) const u16, G_bf16: [*]addrspace(.global) const u16, eta_post: [*]addrspace(.global) const f32, src_post: [*]addrspace(.global) const i16, wrote_buf: [*]addrspace(.global) const i16, beta_buf: [*]addrspace(.global) const f32, out_dG: [*]addrspace(.global) u16, out_deta_r: [*]addrspace(.global) f32, out_dbeta_r: [*]addrspace(.global) f32, T_h: u32, q_c: u32, m_h: u32) callconv(.nvptx_kernel) void {
    const lane, const th = .{ tidX() & 31, ctaidX() * 4 + (tidX() >> 5) };
    if (th >= T_h) return;
    const bh, const pc = .{ th / q_c, m_h + q_c };
    const t = th - bh * q_c;
    const wr_row, const aa_row = .{ @as(usize, th) * @as(usize, pc), (@as(usize, bh) * 2 * @as(usize, q_c) + @as(usize, t)) * @as(usize, pc) };
    const qa_row, const tm = .{ aa_row + @as(usize, q_c) * @as(usize, pc), @as(usize, th) * @as(usize, m_h) };
    var c0: u32 = lane;
    while (c0 < pc) : (c0 += 32) {
        out_dG[aa_row + c0] = 0;
        out_dG[qa_row + c0] = 0;
    }
    warpSync();
    var m: u32 = lane;
    while (m < m_h) : (m += 32) {
        const sp = src_post[tm + m];
        out_deta_r[tm + m] = if (sp >= 0 and eta_post[tm + m] != 0.0) hq2dCubicBwd(dWr, G_bf16, out_dG, wr_row + @as(usize, @intCast(sp)), qa_row + @as(usize, @intCast(sp)), eta_post[tm + m]) else 0.0;
    }
    if (lane == 0) out_dbeta_r[th] = if (wrote_buf[th] < 0) hq2dCubicBwd(dWr, G_bf16, out_dG, wr_row + @as(usize, m_h + t), qa_row + @as(usize, m_h + t), beta_buf[th]) else 0.0;
}

/// Parallel `block = max(32, m_h)` (`1` slot/thread) software-pipelined chunked `Q2D` bank backward (`de_carry` across chunks).
export fn hq2d_bank_sim_bwd(G_bf16: [*]addrspace(.global) const u16, e0_buf: [*]addrspace(.global) const f32, eta_post: [*]addrspace(.global) const f32, src_post: [*]addrspace(.global) const i16, wrote_buf: [*]addrspace(.global) const i16, beta_buf: [*]addrspace(.global) const f32, g_buf: [*]addrspace(.global) const f32, deta_r: [*]addrspace(.global) const f32, dbeta_r: [*]addrspace(.global) const f32, out_dG: [*]addrspace(.global) u16, out_dg: [*]addrspace(.global) f32, grad_bg: [*]addrspace(.global) f32, inout_de_carry: ?[*]addrspace(.global) f32, B: u32, q_c: u32, m_h: u32, has_next: u32, save_prev: u32) callconv(.nvptx_kernel) void {
    const bh, const tid = .{ ctaidX(), tidX() };
    const lane, const warp, const n_warps = .{ tid & 31, tid >> 5, blockDimX() >> 5 };
    const h, const pc = .{ bh / B, m_h + q_c };
    const cg_off, const cm_off = .{ @as(usize, bh) * 2 * @as(usize, q_c) * @as(usize, pc), @as(usize, bh) * @as(usize, q_c) * @as(usize, m_h) };
    const aa_b, const daa_b = .{ G_bf16 + cg_off, out_dG + cg_off };
    const eo_b, const so_b, const der_b = .{ eta_post + cm_off, src_post + cm_off, deta_r + cm_off };

    const e0_val: f32 = if (tid < m_h) e0_buf[@as(usize, bh) * @as(usize, m_h) + tid] else 0.0;
    const sp0_val: i16 = if (tid < m_h and e0_val != 0.0) @intCast(tid) else -1;
    var wm_c, var bv_c = .{ wrote_buf[bh * q_c + q_c - 1], beta_buf[bh * q_c + q_c - 1] };
    var der_c: f32 = if (tid < m_h) der_b[@as(usize, q_c - 1) * @as(usize, m_h) + tid] else 0.0;
    var ep_c: f32 = if (tid < m_h) (if (q_c > 1) eo_b[@as(usize, q_c - 2) * @as(usize, m_h) + tid] else e0_val) else 0.0;
    var sp_c: i16 = if (tid < m_h) (if (q_c > 1) so_b[@as(usize, q_c - 2) * @as(usize, m_h) + tid] else sp0_val) else -1;
    var de_r: f32 = if (has_next != 0 and tid < m_h) inout_de_carry.?[@as(usize, bh) * @as(usize, m_h) + tid] else 0.0;
    var bg_acc: f32 = 0.0;
    var t_rev: u32 = q_c;
    while (t_rev > 0) {
        t_rev -= 1;
        const th = bh * q_c + t_rev;
        var wm_n: i16, var bv_n: f32, var der_n: f32, var ep_n: f32, var sp_n: i16 = .{ -1, 0.0, 0.0, 0.0, -1 };
        if (t_rev > 0) {
            wm_n, bv_n = .{ wrote_buf[th - 1], beta_buf[th - 1] };
            if (tid < m_h) {
                der_n = der_b[@as(usize, t_rev - 1) * @as(usize, m_h) + tid];
                ep_n = if (t_rev > 1) eo_b[@as(usize, t_rev - 2) * @as(usize, m_h) + tid] else e0_val;
                sp_n = if (t_rev > 1) so_b[@as(usize, t_rev - 2) * @as(usize, m_h) + tid] else sp0_val;
            }
        }
        if (tid < m_h) de_r += der_c;
        var db_tot: f32 = if (tid == 0 and wm_c < 0) dbeta_r[th] else 0.0;
        if (wm_c >= 0) {
            var loc_db: f32 = 0.0;
            if (tid < m_h) {
                if (tid == @as(u32, @intCast(wm_c))) {
                    loc_db = de_r;
                    de_r = 0.0;
                } else if (sp_c >= 0) {
                    const row_su = @as(usize, t_rev) * @as(usize, pc) + @as(usize, @intCast(sp_c));
                    const c = bf16BitsToF32(aa_b[row_su]);
                    const c2 = c * c;
                    const k6 = c2 * c2 * c2;
                    loc_db = de_r * (-k6 * ep_c);
                    daa_b[row_su] = f32ToBf16Bits(de_r * (-bv_c * 6.0 * c2 * c2 * c * ep_c));
                    de_r *= fmaF32(-bv_c, k6, 1.0);
                }
            }
            const wdb = warpSumF32(loc_db);
            if (m_h > 32) {
                const sb = (t_rev & 1) << 3;
                if (lane == 0) sm_q2_minv[sb + warp] = wdb;
                barSync();
                if (tid == 0) {
                    db_tot = sm_q2_minv[sb];
                    var w: u32 = 1;
                    while (w < n_warps) : (w += 1) db_tot += sm_q2_minv[sb + w];
                }
            } else if (tid == 0) db_tot = wdb;
        }
        if (tid == 0) {
            const gv = g_buf[th];
            const pv = 1.0 + gv * gv;
            const dg = (4.0 * gv * rcpExactF32(pv * pv)) * db_tot;
            out_dg[th] = dg;
            bg_acc += dg;
        }
        wm_c, bv_c, der_c, ep_c, sp_c = .{ wm_n, bv_n, der_n, ep_n, sp_n };
    }
    if (save_prev != 0 and tid < m_h) inout_de_carry.?[@as(usize, bh) * @as(usize, m_h) + tid] = de_r;
    if (tid == 0 and bg_acc != 0.0) redAddGlobalF32(@intFromPtr(grad_bg + h), bg_acc);
}

inline fn hq2dCarryRow(dst: [*]addrspace(.global) f32, src: [*]addrspace(.global) const f32, carry_in: ?[*]addrspace(.global) const f32, dst_off: usize, src_off: usize, carry_off: usize, len: u32, lane: u32, add_carry: bool) void {
    var q: u32 = lane;
    while (q < (len >> 2)) : (q += 32) {
        const q4 = 4 * @as(usize, q);
        const v = ldQuat(src, src_off + q4);
        stQuat(dst, dst_off + q4, if (add_carry) qAdd(v, ldQuat(carry_in.?, carry_off + q4)) else v);
    }
}

export fn hq2d_prep_bwd(A_pool: [*]addrspace(.global) const u16, src_post: [*]addrspace(.global) const i16, q_rstd: [*]addrspace(.global) const f32, a_rstd: [*]addrspace(.global) const f32, dA_pool: [*]addrspace(.global) const f32, dAQ: [*]addrspace(.global) const f32, dU_pool: [*]addrspace(.global) f32, dg_buf: [*]addrspace(.global) const f32, dU_bank_in: ?[*]addrspace(.global) const f32, dU_bank_out: ?[*]addrspace(.global) f32, dA_bank_in: ?[*]addrspace(.global) const f32, dA_bank_out: ?[*]addrspace(.global) f32, out_dP_bf16: [*]addrspace(.global) u16, B: u32, q_c: u32, C_tot: u32, t_off: u32, H: u32, m_h: u32, d_h: u32, P_q2d: u32, has_next: u32, save_prev: u32) callconv(.nvptx_kernel) void {
    const lane, const th = .{ tidX() & 31, ctaidX() * 4 + (tidX() >> 5) };
    if (th >= B * H * q_c) return;
    const tc = q2dTokCoords(th, B, q_c);
    const t_tok: usize = @as(usize, tc.b) * @as(usize, C_tot) + @as(usize, t_off + tc.t);
    const D, const hm, const pc, const qa_rows = .{ H * d_h, H * m_h, m_h + q_c, m_h + 2 * q_c };
    const p_base = t_tok * @as(usize, P_q2d);
    const final_so = src_post + (@as(usize, tc.bh) * @as(usize, q_c) + @as(usize, q_c - 1)) * @as(usize, m_h);
    const up_bh, const dap_bh = .{ @as(usize, tc.bh) * @as(usize, pc) * @as(usize, d_h), @as(usize, tc.bh) * @as(usize, pc) * @as(usize, m_h) };
    const ub_bh, const ab_bh = .{ @as(usize, tc.bh) * @as(usize, m_h) * @as(usize, d_h), @as(usize, tc.bh) * @as(usize, m_h) * @as(usize, m_h) };
    var hit_slot: i32 = -1;
    if (has_next != 0) {
        const target: i16 = @intCast(m_h + tc.t);
        var loc_hit: u32 = 0;
        var s: u32 = lane;
        while (s < m_h) : (s += 32) if (final_so[s] == target) {
            loc_hit = s + 1;
        };
        inline for (.{ 16, 8, 4, 2, 1 }) |o| loc_hit |= shflBflyU32(loc_hit, o);
        if (loc_hit != 0) hit_slot = @intCast(loc_hit - 1);
    }
    const up_off, const u_dst = .{ up_bh + @as(usize, m_h + tc.t) * @as(usize, d_h), p_base + @as(usize, tc.h) * @as(usize, d_h) };
    const hit_u: usize = if (hit_slot >= 0) ub_bh + @as(usize, @intCast(hit_slot)) * @as(usize, d_h) else 0;
    const hit_a: usize = if (hit_slot >= 0) ab_bh + @as(usize, @intCast(hit_slot)) * @as(usize, m_h) else 0;
    var di: u32 = lane;
    while (di < (d_h >> 2)) : (di += 32) {
        const d4 = 4 * @as(usize, di);
        const du = ldQuat(dU_pool, up_off + d4);
        stQuatBf16(out_dP_bf16, u_dst + d4, if (hit_slot >= 0) qAdd(du, ldQuat(dU_bank_in.?, hit_u + d4)) else du);
    }
    const ap_bh = @as(usize, tc.bh) * @as(usize, qa_rows) * @as(usize, m_h);
    const ah_off, const qh_off, const dap_off = .{ ap_bh + @as(usize, m_h + tc.t) * @as(usize, m_h), ap_bh + @as(usize, pc + tc.t) * @as(usize, m_h), dap_bh + @as(usize, m_h + tc.t) * @as(usize, m_h) };
    const daa_off, const dq_off, const a_dst = .{ (@as(usize, tc.bh) * 2 * @as(usize, q_c) + @as(usize, tc.t)) * @as(usize, m_h), (@as(usize, tc.bh) * 2 * @as(usize, q_c) + @as(usize, q_c + tc.t)) * @as(usize, m_h), p_base + 2 * @as(usize, D) + @as(usize, tc.h) * @as(usize, m_h) };
    var adot: f32, var qdot: f32 = .{ 0.0, 0.0 };
    var mi: u32 = lane;
    while (mi < (m_h >> 2)) : (mi += 32) {
        const m4 = 4 * @as(usize, mi);
        const da0 = qAdd(ldQuat(dA_pool, dap_off + m4), ldQuat(dAQ, daa_off + m4));
        adot += qDot(ldQuatBf16(A_pool, ah_off + m4), if (hit_slot >= 0) qAdd(da0, ldQuat(dA_bank_in.?, hit_a + m4)) else da0);
        qdot += qDot(ldQuatBf16(A_pool, qh_off + m4), ldQuat(dAQ, dq_off + m4));
    }
    const adot_s, const qdot_s, const ars, const qrs = .{ warpSumF32(adot), warpSumF32(qdot), a_rstd[th], q_rstd[th] };
    mi = lane;
    while (mi < (m_h >> 2)) : (mi += 32) {
        const m4 = 4 * @as(usize, mi);
        const ah, const da0 = .{ ldQuatBf16(A_pool, ah_off + m4), qAdd(ldQuat(dA_pool, dap_off + m4), ldQuat(dAQ, daa_off + m4)) };
        const da = if (hit_slot >= 0) qAdd(da0, ldQuat(dA_bank_in.?, hit_a + m4)) else da0;
        stQuatBf16(out_dP_bf16, a_dst + m4, qScale(qAdd(da, qScale(ah, -adot_s)), ars));
        stQuatBf16(out_dP_bf16, a_dst + @as(usize, hm) + m4, qScale(qAdd(ldQuat(dAQ, dq_off + m4), qScale(ldQuatBf16(A_pool, qh_off + m4), -qdot_s)), qrs));
    }
    if (lane == 0) out_dP_bf16[p_base + 2 * @as(usize, D) + 2 * @as(usize, hm) + @as(usize, tc.h)] = f32ToBf16Bits(dg_buf[th]);
    if (tc.h == 0) {
        var zp: u32 = 2 * D + 2 * hm + H + lane;
        while (zp < P_q2d) : (zp += 32) out_dP_bf16[p_base + zp] = 0;
    }
    if (save_prev != 0 or has_next != 0) {
        var rm: u32 = tc.t;
        while (rm < m_h) : (rm += q_c) {
            const kept = (has_next != 0) and (final_so[rm] == @as(i16, @intCast(rm)));
            const ru, const ra = .{ @as(usize, rm) * @as(usize, d_h), @as(usize, rm) * @as(usize, m_h) };
            if (save_prev != 0) {
                hq2dCarryRow(dU_bank_out.?, dU_pool, dU_bank_in, ub_bh + ru, up_bh + ru, ub_bh + ru, d_h, lane, kept);
                hq2dCarryRow(dA_bank_out.?, dA_pool, dA_bank_in, ab_bh + ra, dap_bh + ra, ab_bh + ra, m_h, lane, kept);
            } else if (kept) hq2dCarryRow(dU_pool, dU_pool, dU_bank_in, up_bh + ru, up_bh + ru, ub_bh + ru, d_h, lane, true);
        }
    }
}

export fn hq2d_rtrl_update_x(src_post: [*]addrspace(.global) const i16, Xfir_bf16: [*]addrspace(.global) const u16, inout_X_bank: [*]addrspace(.global) u16, B: u32, q_c: u32, C_tot: u32, t_off: u32, m_h: u32, D: u32) callconv(.nvptx_kernel) void {
    const m, const bh = .{ ctaidX(), ctaidY() };
    const src = src_post[(@as(usize, bh * q_c + q_c - 1)) * @as(usize, m_h) + m];
    if (src < @as(i16, @intCast(m_h))) return;
    const x_src: [*]align(16) addrspace(.global) const @Vector(4, u32) = @ptrCast(@alignCast(Xfir_bf16 + @as(usize, (bh % B) * C_tot + t_off + @as(u32, @intCast(src - @as(i16, @intCast(m_h))))) * @as(usize, D)));
    const x_dst: [*]align(16) addrspace(.global) @Vector(4, u32) = @ptrCast(@alignCast(inout_X_bank + (@as(usize, bh) * @as(usize, m_h) + m) * @as(usize, D)));
    var q: u32 = tidX();
    while (q < (D >> 3)) : (q += 256) x_dst[q] = x_src[q];
}
