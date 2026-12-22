//! Canonical Pure-Zig `nvptx64-cuda` Kernel Suite (`40` kernels — zero dead ablations).
//!
//!   - Common (9):     f32_to_bf16, embed_rms_norm_fwd_bf16, embed_grad_tile_f32,
//!                     residual_add_rms_norm_fwd_bf16, rms_norm_bwd_add_f32,
//!                     reduce_rows_add_f32, softmax_ce_fwd_bwd, quat_readout_{fwd,bwd}.
//!   - 1D Cayley (6):  quat_1d_{fwd,bwd}_{pass1,interchunk,emit}.
//!   - 2D WY (9):      q2d_prep_fwd_wy, q2d_build_T_inv_L_and_QA, q2d_tinv_rank8_mma,
//!                     q2d_expand_M_to_A256, q2d_elem_op, q2d_planar_interleave,
//!                     q2d_readout_bwd_to_planar, q2d_bwd_slot_decay, q2d_chunk_prep_bwd.
//!   - RTRL (6):       rtrl_q1d_{fused_update,prep_tile}, rtrl_q2d_{pack_dH0,scale_G,innov_tinv_bf16,fused_advance}.
//!   - Optimizer (10): grad_norm_partial_sq, finalize_step_telemetry, resolvent_adam_*, muon_*.

const LOG2_E: f32 = 1.4426950408889634;
const LN_2: f32 = 0.6931471805599453;
const L2_EPS: f32 = 1.0e-6;
const C1D_CH: u32 = 128;

// =============================================================================
// 0. PTX Intrinsics & Exact Quaternion Math
// =============================================================================

inline fn tidX() u32 {
    return asm ("mov.u32 %[ret], %%tid.x;" : [ret] "=r" (-> u32));
}
inline fn ctaidX() u32 {
    return asm ("mov.u32 %[ret], %%ctaid.x;" : [ret] "=r" (-> u32));
}
inline fn ctaidY() u32 {
    return asm ("mov.u32 %[ret], %%ctaid.y;" : [ret] "=r" (-> u32));
}
inline fn ctaidZ() u32 {
    return asm ("mov.u32 %[ret], %%ctaid.z;" : [ret] "=r" (-> u32));
}
inline fn blockDimX() u32 {
    return asm ("mov.u32 %[ret], %%ntid.x;" : [ret] "=r" (-> u32));
}
extern fn @"llvm.nvvm.barrier0"() void;
inline fn barSync() void {
    @"llvm.nvvm.barrier0"();
}
inline fn syncWarp() void {
    asm volatile ("bar.warp.sync 0xffffffff;");
}
inline fn smemPtrU32(ptr: anytype) u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(ptr)));
}
inline fn ldSharedF32(base: u32, idx: u32) f32 {
    return asm volatile ("ld.shared.f32 %[ret], [%[addr]];" : [ret] "=f" (-> f32) : [addr] "r" (base + (idx << 2)));
}
inline fn stSharedF32(base: u32, idx: u32, val: f32) void {
    asm volatile ("st.shared.f32 [%[addr]], %[v];" :: [addr] "r" (base + (idx << 2)), [v] "f" (val));
}
inline fn shflXorF32(val: f32, mask: u32) f32 {
    return asm volatile ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 31, 0xffffffff;" : [ret] "=f" (-> f32) : [v] "f" (val), [m] "r" (mask));
}
inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}
inline fn f32ToBf16Bits(x: f32) u16 {
    return asm ("cvt.rn.bf16.f32 %[ret], %[x];" : [ret] "=h" (-> u16) : [x] "f" (x));
}
inline fn rsqrtExactF32(x: f32) f32 {
    var ret: f32 = undefined;
    var s: f32 = undefined;
    asm volatile ("sqrt.rn.f32 %[s], %[x]; rcp.rn.f32 %[ret], %[s];" : [ret] "=f" (ret), [s] "=&f" (s) : [x] "f" (x));
    return ret;
}
inline fn rcpExactF32(x: f32) f32 {
    return asm ("rcp.rn.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn exp2ApproxF32(x: f32) f32 {
    return asm ("ex2.approx.ftz.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn log2ApproxF32(x: f32) f32 {
    return asm ("lg2.approx.ftz.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn warpSumF32(val: f32) f32 {
    var v = val;
    v += shflXorF32(v, 16);
    v += shflXorF32(v, 8);
    v += shflXorF32(v, 4);
    v += shflXorF32(v, 2);
    v += shflXorF32(v, 1);
    return v;
}
inline fn warpMaxF32(val: f32) f32 {
    var v = val;
    v = @max(v, shflXorF32(v, 16));
    v = @max(v, shflXorF32(v, 8));
    v = @max(v, shflXorF32(v, 4));
    v = @max(v, shflXorF32(v, 2));
    v = @max(v, shflXorF32(v, 1));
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
inline fn ldQuat(ptr: [*]addrspace(.global) const f32, off: usize) Quat {
    var r: f32 = undefined;
    var x: f32 = undefined;
    var y: f32 = undefined;
    var z: f32 = undefined;
    asm volatile ("ld.global.v4.f32 {%[r], %[x], %[y], %[z]}, [%[a]];" : [r] "=f" (r), [x] "=f" (x), [y] "=f" (y), [z] "=f" (z) : [a] "l" (@intFromPtr(ptr + off)));
    return .{ .r = r, .x = x, .y = y, .z = z };
}
inline fn stQuat(ptr: [*]addrspace(.global) f32, off: usize, q: Quat) void {
    asm volatile ("st.global.v4.f32 [%[a]], {%[r], %[x], %[y], %[z]};" :: [a] "l" (@intFromPtr(ptr + off)), [r] "f" (q.r), [x] "f" (q.x), [y] "f" (q.y), [z] "f" (q.z));
}
inline fn stQuatBf16(ptr: [*]addrspace(.global) u16, off: usize, q: Quat) void {
    const p0: u32 = asm ("cvt.rn.bf16x2.f32 %[ret], %[hi], %[lo];" : [ret] "=r" (-> u32) : [hi] "f" (q.x), [lo] "f" (q.r));
    const p1: u32 = asm ("cvt.rn.bf16x2.f32 %[ret], %[hi], %[lo];" : [ret] "=r" (-> u32) : [hi] "f" (q.z), [lo] "f" (q.y));
    asm volatile ("st.global.v2.u32 [%[a]], {%[p0], %[p1]};" :: [a] "l" (@intFromPtr(ptr + off)), [p0] "r" (p0), [p1] "r" (p1));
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
// 1. Common Kernels (9 + fused 2D readout-bwd-to-planar)
// =============================================================================

export fn f32_to_bf16(
    src_f32: [*]addrspace(.global) const f32,
    dst_bf16: [*]addrspace(.global) u16,
    n: u32,
) callconv(.nvptx_kernel) void {
    const idx: usize = @as(usize, ctaidX()) * @as(usize, blockDimX()) + @as(usize, tidX());
    if (idx < @as(usize, n)) dst_bf16[idx] = f32ToBf16Bits(src_f32[idx]);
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

export fn embed_rms_norm_fwd_bf16(
    E_f32: [*]addrspace(.global) const f32,
    seq_i16: [*]addrspace(.global) const i16,
    out_X0_f32: [*]addrspace(.global) f32,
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

    const row_off = @as(usize, bt) * @as(usize, D);
    const s = seq_i16[bt];
    const valid = (s >= 0 and s < 256);
    const e_off: usize = if (valid) (@as(usize, @intCast(s)) * @as(usize, D)) else 0;
    const qd = D >> 2;
    var sq_sum: f32 = 0.0;
    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const d4: usize = @as(usize, k) * 4;
        const q: Quat = if (valid) ldQuat(E_f32, e_off + d4) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
        stQuat(out_X0_f32, row_off + d4, q);
        sq_sum += quatNormSq(q);
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
    if (lane == 0) out_rstd0_f32[bt] = rstd;
    k = lane;
    while (k < qd) : (k += 32) {
        const d4: usize = @as(usize, k) * 4;
        const q: Quat = if (valid) ldQuat(E_f32, e_off + d4) else .{ .r = 0, .x = 0, .y = 0, .z = 0 };
        stQuatBf16(out_Xn0_bf16, row_off + d4, qScale(q, rstd));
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

inline fn resRmsVec(
    comptime KQ: usize,
    X_prev_f32: [*]addrspace(.global) const f32,
    proj_f32: [*]addrspace(.global) const f32,
    out_X_next_f32: [*]addrspace(.global) f32,
    out_Xn_next_bf16: [*]addrspace(.global) u16,
    out_rstd_next_f32: [*]addrspace(.global) f32,
    bt: u32,
    lane: u32,
    row_off: usize,
) void {
    var rx: [KQ]Quat = undefined;
    var sq_sum: f32 = 0.0;
    inline for (0..KQ) |k| {
        const idx = row_off + (@as(usize, lane) + k * 32) * 4;
        const x = qAdd(ldQuat(X_prev_f32, idx), ldQuat(proj_f32, idx));
        rx[k] = x;
        stQuat(out_X_next_f32, idx, x);
        sq_sum += quatNormSq(x);
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / @as(f32, @floatFromInt(KQ * 128)), 1.0e-6));
    if (lane == 0) out_rstd_next_f32[bt] = rstd;
    inline for (0..KQ) |k| {
        const idx = row_off + (@as(usize, lane) + k * 32) * 4;
        stQuatBf16(out_Xn_next_bf16, idx, qScale(rx[k], rstd));
    }
}

export fn residual_add_rms_norm_fwd_bf16(
    X_prev_f32: [*]addrspace(.global) const f32,
    proj_f32: [*]addrspace(.global) const f32,
    out_X_next_f32: [*]addrspace(.global) f32,
    out_Xn_next_bf16: [*]addrspace(.global) u16,
    out_rstd_next_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const bt = ctaidX() * 4 + warp;
    if (bt >= T) return;
    const row_off = @as(usize, bt) * @as(usize, D);

    if (D == 256) {
        resRmsVec(2, X_prev_f32, proj_f32, out_X_next_f32, out_Xn_next_bf16, out_rstd_next_f32, bt, lane, row_off);
    } else if (D == 512) {
        resRmsVec(4, X_prev_f32, proj_f32, out_X_next_f32, out_Xn_next_bf16, out_rstd_next_f32, bt, lane, row_off);
    } else if (D == 1024) {
        resRmsVec(8, X_prev_f32, proj_f32, out_X_next_f32, out_Xn_next_bf16, out_rstd_next_f32, bt, lane, row_off);
    } else {
        const qd = D >> 2;
        var sq_sum: f32 = 0.0;
        var k: u32 = lane;
        while (k < qd) : (k += 32) {
            const idx = row_off + @as(usize, k) * 4;
            const x = qAdd(ldQuat(X_prev_f32, idx), ldQuat(proj_f32, idx));
            stQuat(out_X_next_f32, idx, x);
            sq_sum += quatNormSq(x);
        }
        const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
        if (lane == 0) out_rstd_next_f32[bt] = rstd;
        k = lane;
        while (k < qd) : (k += 32) {
            const idx = row_off + @as(usize, k) * 4;
            stQuatBf16(out_Xn_next_bf16, idx, qScale(ldQuat(out_X_next_f32, idx), rstd));
        }
    }
}

inline fn emitRmsBwdQuat(inout_dX_f32: [*]addrspace(.global) f32, out_dX_bf16: ?[*]addrspace(.global) u16, idx: usize, g: Quat, xv: Quat, rstd: f32, mgx_rstd: f32, add_residual: u32, emit_bf16: u32) void {
    var dx = Quat{ .r = rstd * fmaF32(-xv.r, mgx_rstd, g.r), .x = rstd * fmaF32(-xv.x, mgx_rstd, g.x), .y = rstd * fmaF32(-xv.y, mgx_rstd, g.y), .z = rstd * fmaF32(-xv.z, mgx_rstd, g.z) };
    if (add_residual != 0) dx = qAdd(dx, ldQuat(inout_dX_f32, idx));
    stQuat(inout_dX_f32, idx, dx);
    if (emit_bf16 != 0) if (out_dX_bf16) |ob| stQuatBf16(ob, idx, dx);
}

inline fn rmsBwdVec(comptime KQ: usize, dX_norm_f32: [*]addrspace(.global) const f32, X_f32: [*]addrspace(.global) const f32, inout_dX_f32: [*]addrspace(.global) f32, out_dX_bf16: ?[*]addrspace(.global) u16, lane: u32, row_off: usize, rstd: f32, add_residual: u32, emit_bf16: u32) void {
    var rg: [KQ]Quat = undefined;
    var rx: [KQ]Quat = undefined;
    var gx_sum: f32 = 0.0;
    inline for (0..KQ) |k| {
        const idx = row_off + (@as(usize, lane) + k * 32) * 4;
        rg[k] = ldQuat(dX_norm_f32, idx);
        rx[k] = ldQuat(X_f32, idx);
        gx_sum += qDot(rg[k], rx[k]);
    }
    const mgx_rstd = warpSumF32(gx_sum) * (rstd * rstd * (1.0 / @as(f32, @floatFromInt(KQ * 128))));
    inline for (0..KQ) |k| emitRmsBwdQuat(inout_dX_f32, out_dX_bf16, row_off + (@as(usize, lane) + k * 32) * 4, rg[k], rx[k], rstd, mgx_rstd, add_residual, emit_bf16);
}

export fn rms_norm_bwd_add_f32(
    dX_norm_f32: [*]addrspace(.global) const f32,
    X_f32: [*]addrspace(.global) const f32,
    rstd_f32: [*]addrspace(.global) const f32,
    inout_dX_f32: [*]addrspace(.global) f32,
    out_dX_bf16: ?[*]addrspace(.global) u16,
    T: u32,
    D: u32,
    add_residual: u32,
    emit_bf16: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const bt = ctaidX() * 4 + warp;
    if (bt >= T) return;
    const row_off = @as(usize, bt) * @as(usize, D);
    const rstd = rstd_f32[bt];

    if (D == 256) {
        rmsBwdVec(2, dX_norm_f32, X_f32, inout_dX_f32, out_dX_bf16, lane, row_off, rstd, add_residual, emit_bf16);
    } else if (D == 512) {
        rmsBwdVec(4, dX_norm_f32, X_f32, inout_dX_f32, out_dX_bf16, lane, row_off, rstd, add_residual, emit_bf16);
    } else if (D == 1024) {
        rmsBwdVec(8, dX_norm_f32, X_f32, inout_dX_f32, out_dX_bf16, lane, row_off, rstd, add_residual, emit_bf16);
    } else {
        const qd = D >> 2;
        var gx_sum: f32 = 0.0;
        var k: u32 = lane;
        while (k < qd) : (k += 32) {
            const idx = row_off + @as(usize, k) * 4;
            gx_sum += qDot(ldQuat(dX_norm_f32, idx), ldQuat(X_f32, idx));
        }
        const mgx_rstd = warpSumF32(gx_sum) * rstd * rstd * rcpExactF32(@as(f32, @floatFromInt(D)));
        k = lane;
        while (k < qd) : (k += 32) {
            const idx = row_off + @as(usize, k) * 4;
            emitRmsBwdQuat(inout_dX_f32, out_dX_bf16, idx, ldQuat(dX_norm_f32, idx), ldQuat(X_f32, idx), rstd, mgx_rstd, add_residual, emit_bf16);
        }
    }
}

export fn reduce_rows_add_f32(
    partial_f32: [*]addrspace(.global) const f32,
    inout_dst_f32: [*]addrspace(.global) f32,
    rows: u32,
    cols: u32,
) callconv(.nvptx_kernel) void {
    const col = ctaidX() * blockDimX() + tidX();
    if (col >= cols) return;
    var acc: f32 = 0.0;
    var r: u32 = 0;
    while (r < rows) : (r += 1) {
        acc += partial_f32[@as(usize, r) * @as(usize, cols) + @as(usize, col)];
    }
    inout_dst_f32[col] += acc;
}

export fn softmax_ce_fwd_bwd(
    scores_f32: [*]addrspace(.global) const f32,
    tgt_i32: [*]addrspace(.global) const i32,
    out_loss_nats_f32: [*]addrspace(.global) f32,
    out_dScores_bf16: ?[*]addrspace(.global) u16,
    T: u32,
    compute_grad: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const bt = ctaidX() * 4 + warp;
    if (bt >= T) return;

    const row_base = @as(usize, bt) * 256;
    const y = tgt_i32[bt];
    if (y < 0 or y >= 256) {
        if (lane == 0) out_loss_nats_f32[bt] = 0.0;
        if (compute_grad != 0) {
            if (out_dScores_bf16) |ds| {
                inline for (0..8) |k| ds[row_base + @as(usize, lane + @as(u32, @intCast(k)) * 32)] = 0;
            }
        }
        return;
    }

    var s: [8]f32 = undefined;
    var local_max: f32 = -1.0e30;
    inline for (0..8) |k| {
        const sv = scores_f32[row_base + @as(usize, lane + @as(u32, @intCast(k)) * 32)];
        s[k] = sv;
        local_max = @max(local_max, sv);
    }
    const row_max = warpMaxF32(local_max);

    var e: [8]f32 = undefined;
    var local_sum: f32 = 0.0;
    inline for (0..8) |k| {
        const ev = exp2ApproxF32((s[k] - row_max) * LOG2_E);
        e[k] = ev;
        local_sum += ev;
    }
    const row_sum = warpSumF32(local_sum);

    const y_u32: u32 = @intCast(y);
    if ((y_u32 & 31) == lane) {
        out_loss_nats_f32[bt] = (row_max - s[y_u32 >> 5]) + LN_2 * log2ApproxF32(row_sum);
    }
    if (compute_grad != 0) {
        if (out_dScores_bf16) |ds| {
            const inv_sum = rcpExactF32(row_sum);
            inline for (0..8) |k| {
                const v = lane + @as(u32, @intCast(k)) * 32;
                const ind: f32 = if (v == y_u32) 1.0 else 0.0;
                ds[row_base + @as(usize, v)] = f32ToBf16Bits(fmaF32(e[k], inv_sum, -ind));
            }
        }
    }
}

inline fn readoutZHat(z0: Quat) struct { zh: Quat, r: f32 } {
    const z = Quat{ .r = 1.0 + z0.r, .x = z0.x, .y = z0.y, .z = z0.z };
    const r = rsqrtExactF32(fmaF32(z.r, z.r, fmaF32(z.x, z.x, fmaF32(z.y, z.y, fmaF32(z.z, z.z, 1.0)))));
    return .{ .zh = .{ .r = z.r * r, .x = z.x * r, .y = z.y * r, .z = z.z * r }, .r = r };
}

inline fn readoutGateBwd(z0: Quat, y: Quat, dyg: Quat) struct { dy: Quat, dz: Quat } {
    const z = readoutZHat(z0);
    const dzh = qMul(qConj(y), dyg);
    const dot = fmaF32(dzh.r, z.zh.r, fmaF32(dzh.x, z.zh.x, fmaF32(dzh.y, z.zh.y, dzh.z * z.zh.z)));
    return .{
        .dy = qMul(dyg, qConj(z.zh)),
        .dz = .{
            .r = z.r * fmaF32(-dot, z.zh.r, dzh.r),
            .x = z.r * fmaF32(-dot, z.zh.x, dzh.x),
            .y = z.r * fmaF32(-dot, z.zh.y, dzh.y),
            .z = z.r * fmaF32(-dot, z.zh.z, dzh.z),
        },
    };
}

/// Identity-centered bounded right-hand quaternion readout gate: `out_Yb = bf16(Y_raw * z_hat)` (`SO(4)`).
export fn quat_readout_fwd(
    Y_raw_f32: [*]addrspace(.global) const f32,
    Z_src_f32: [*]addrspace(.global) const f32,
    out_Yb_bf16: [*]addrspace(.global) u16,
    T: u32,
    D: u32,
    z_stride: u32,
    z_col_off: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const y_off = @as(usize, t) * @as(usize, D) + 4 * @as(usize, k);
    const z_off = @as(usize, t) * @as(usize, z_stride) + @as(usize, z_col_off) + 4 * @as(usize, k);
    stQuatBf16(out_Yb_bf16, y_off, qMul(ldQuat(Y_raw_f32, y_off), readoutZHat(ldQuat(Z_src_f32, z_off)).zh));
}

/// Exact adjoint of `quat_readout_fwd`: in-place `dY_out -> dY_raw` and strided `dZ` (`bf16`).
export fn quat_readout_bwd(
    inout_dY_f32: [*]addrspace(.global) f32,
    Y_raw_f32: [*]addrspace(.global) const f32,
    Z_src_f32: [*]addrspace(.global) const f32,
    out_dZ_bf16: [*]addrspace(.global) u16,
    T: u32,
    D: u32,
    z_stride: u32,
    z_col_off: u32,
    dz_stride: u32,
    dz_col_off: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const y_off = @as(usize, t) * @as(usize, D) + 4 * @as(usize, k);
    const z_off = @as(usize, t) * @as(usize, z_stride) + @as(usize, z_col_off) + 4 * @as(usize, k);
    const dz_off = @as(usize, t) * @as(usize, dz_stride) + @as(usize, dz_col_off) + 4 * @as(usize, k);
    const rg = readoutGateBwd(ldQuat(Z_src_f32, z_off), ldQuat(Y_raw_f32, y_off), ldQuat(inout_dY_f32, y_off));
    stQuat(inout_dY_f32, y_off, rg.dy);
    stQuatBf16(out_dZ_bf16, dz_off, rg.dz);
}

/// Fused 2D readout backward + interleaved->planar transpose: emits `dZ` (`bf16`) and planar `dY_raw`.
export fn q2d_readout_bwd_to_planar(
    dY_f32: [*]addrspace(.global) const f32,
    Y_raw_f32: [*]addrspace(.global) const f32,
    Z_f32: [*]addrspace(.global) const f32,
    out_dY_planar: [*]addrspace(.global) f32,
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
    const bh: u32 = th / C;
    const c_loc: u32 = th - bh * C;
    const h: u32 = bh / B;
    const b: u32 = bh - h * B;
    const t_tok: usize = @as(usize, b) * @as(usize, C) + @as(usize, c_loc);
    const D: usize = @as(usize, H) * @as(usize, D_h);
    const h_off: usize = @as(usize, h) * @as(usize, D_h) + 4 * @as(usize, k);
    const i_base: usize = t_tok * D + h_off;
    const dz_off: usize = t_tok * @as(usize, P_stride) + D + h_off;
    const rg = readoutGateBwd(ldQuat(Z_f32, i_base), ldQuat(Y_raw_f32, i_base), ldQuat(dY_f32, i_base));
    stQuatBf16(out_dP_bf16, dz_off, rg.dz);
    const qd_u: usize = qd_h;
    const p_base: usize = @as(usize, th) * @as(usize, D_h) + @as(usize, k);
    out_dY_planar[p_base] = rg.dy.r;
    out_dY_planar[p_base + qd_u] = rg.dy.x;
    out_dY_planar[p_base + 2 * qd_u] = rg.dy.y;
    out_dY_planar[p_base + 3 * qd_u] = rg.dy.z;
}

// =============================================================================
// 2. 1D Quaternion Cayley Kernels (6) — `SU(2)` at `g = 0`
// =============================================================================

export fn quat_1d_fwd_pass1(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    cA: [*]addrspace(.global) f32,
    cB: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = @min(t_start + C1D_CH, C);

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];

    var a = Quat{ .r = 1.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var bb = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var t_loc: u32 = t_start;
    while (t_loc < t_end) : (t_loc += 1) {
        const ug = (t0_b + t_loc) * 3 * d_usz;
        const u = ldQuat(UG_f32, ug + 4 * k);
        const m = quatCayleyMu(UG_f32[ug + d_usz + k] + bg_g, UG_f32[ug + d_usz + qd + k] + bg_x, UG_f32[ug + d_usz + 2 * qd + k] + bg_y, UG_f32[ug + d_usz + 3 * qd + k] + bg_z);
        a = qMul(m.mu, a);
        bb = qMulAdd(m.mu, bb, qMul(m.gamma, u));
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
    stQuat(cA, c_off, a);
    stQuat(cB, c_off, bb);
}

export fn quat_1d_fwd_interchunk(
    cA: [*]addrspace(.global) const f32,
    cB: [*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    cIn: [*]addrspace(.global) f32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const d_usz: usize = D;
    const h_off = @as(usize, b) * d_usz + 4 * @as(usize, k);
    var h = ldQuat(h_state, h_off);
    var tc: u32 = 0;
    while (tc < n_tc) : (tc += 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        stQuat(cIn, c_off, h);
        const a = ldQuat(cA, c_off);
        const bb = ldQuat(cB, c_off);
        h = qMulAdd(a, h, bb);
    }
    stQuat(h_state, h_off, h);
}

export fn quat_1d_fwd_emit(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    cIn: ?[*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    out_H_f32: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = @min(t_start + C1D_CH, C);

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];
    const h_off = @as(usize, b) * d_usz + 4 * @as(usize, k);

    var h: Quat = if (n_tc > 1)
        ldQuat(cIn.?, (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k))
    else
        ldQuat(h_state, h_off);

    var t_loc: u32 = t_start;
    while (t_loc < t_end) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const ug = t * 3 * d_usz;
        const u = ldQuat(UG_f32, ug + 4 * k);
        const m = quatCayleyMu(UG_f32[ug + d_usz + k] + bg_g, UG_f32[ug + d_usz + qd + k] + bg_x, UG_f32[ug + d_usz + 2 * qd + k] + bg_y, UG_f32[ug + d_usz + 3 * qd + k] + bg_z);
        h = qMulAdd(m.mu, h, qMul(m.gamma, u));
        stQuat(out_H_f32, t * d_usz + 4 * @as(usize, k), h);
    }
    if (n_tc == 1) stQuat(h_state, h_off, h);
}

export fn quat_1d_bwd_pass1(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    cA: [*]addrspace(.global) f32,
    cB: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = @min(t_start + C1D_CH, C);

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];

    var a = Quat{ .r = 1.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var bb = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var t_loc: u32 = t_end;
    while (t_loc > t_start) {
        t_loc -= 1;
        const t = t0_b + t_loc;
        const ug = t * 3 * d_usz;
        const cmu = qConj(quatCayleyMu(UG_f32[ug + d_usz + k] + bg_g, UG_f32[ug + d_usz + qd + k] + bg_x, UG_f32[ug + d_usz + 2 * qd + k] + bg_y, UG_f32[ug + d_usz + 3 * qd + k] + bg_z).mu);
        const dy = ldQuat(dY_f32, t * d_usz + 4 * @as(usize, k));
        a = qMul(cmu, a);
        bb = qMul(cmu, qAdd(bb, dy));
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
    stQuat(cA, c_off, a);
    stQuat(cB, c_off, bb);
}

export fn quat_1d_bwd_interchunk(
    cA: [*]addrspace(.global) const f32,
    cB: [*]addrspace(.global) const f32,
    cIn: [*]addrspace(.global) f32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const d_usz: usize = D;
    var c = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var tc: u32 = n_tc;
    while (tc > 0) {
        tc -= 1;
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        stQuat(cIn, c_off, c);
        const a = ldQuat(cA, c_off);
        const bb = ldQuat(cB, c_off);
        c = qMulAdd(a, c, bb);
    }
}

export fn quat_1d_bwd_emit(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) const f32,
    h_init: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    cIn: ?[*]addrspace(.global) const f32,
    out_dUG_bf16: [*]addrspace(.global) u16,
    out_db_part: [*]addrspace(.global) f32,
    out_dh0: ?[*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = @min(t_start + C1D_CH, C);

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];

    var carry: Quat = if (n_tc > 1)
        ldQuat(cIn.?, (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k))
    else
        .{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };

    var sum_dg: f32 = 0.0;
    var sum_dx: f32 = 0.0;
    var sum_dy: f32 = 0.0;
    var sum_dz: f32 = 0.0;
    var t_loc: u32 = t_end;
    while (t_loc > t_start) {
        t_loc -= 1;
        const t = t0_b + t_loc;
        const ug = t * 3 * d_usz;
        const u = ldQuat(UG_f32, ug + 4 * k);
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const wx = UG_f32[ug + d_usz + qd + k] + bg_x;
        const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_y;
        const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_z;
        const m = quatCayleyMu(g, wx, wy, wz);

        const dy = ldQuat(dY_f32, t * d_usz + 4 * @as(usize, k));
        const gh = qAdd(dy, carry);
        const next_carry = qMul(qConj(m.mu), gh);
        stQuatBf16(out_dUG_bf16, ug + 4 * k, qMul(qConj(m.gamma), gh));

        const hp: Quat = if (t_loc > 0)
            ldQuat(H_f32, (t - 1) * d_usz + 4 * @as(usize, k))
        else
            ldQuat(h_init, @as(usize, b) * d_usz + 4 * @as(usize, k));
        const dmu0 = qMul(gh, qConj(hp));
        const dgm = qMul(gh, qConj(u));
        const dmu = Quat{ .r = fmaF32(m.r, dgm.r, dmu0.r), .x = fmaF32(m.r, dgm.x, dmu0.x), .y = fmaF32(m.r, dgm.y, dmu0.y), .z = fmaF32(m.r, dgm.z, dmu0.z) };
        const two_inv = 2.0 * m.inv;
        const dp_ex = fmaF32(dgm.r, two_inv * m.p, fmaF32(dgm.x, m.mu.x, fmaF32(dgm.y, m.mu.y, dgm.z * m.mu.z)));
        const d_inv = 2.0 * fmaF32(m.p, dmu.r, fmaF32(-wx, dmu.x, fmaF32(-wy, dmu.y, -(wz * dmu.z))));
        const two_den = -2.0 * (m.inv * m.inv) * d_inv;
        const dg = 2.0 * g * (fmaF32(two_inv, dmu.r, m.p * two_den) + dp_ex);
        const dwx = fmaF32(-two_inv, dmu.x, wx * two_den);
        const dwy = fmaF32(-two_inv, dmu.y, wy * two_den);
        const dwz = fmaF32(-two_inv, dmu.z, wz * two_den);

        out_dUG_bf16[ug + d_usz + k] = f32ToBf16Bits(dg);
        out_dUG_bf16[ug + d_usz + qd + k] = f32ToBf16Bits(dwx);
        out_dUG_bf16[ug + d_usz + 2 * qd + k] = f32ToBf16Bits(dwy);
        out_dUG_bf16[ug + d_usz + 3 * qd + k] = f32ToBf16Bits(dwz);
        sum_dg += dg;
        sum_dx += dwx;
        sum_dy += dwy;
        sum_dz += dwz;
        carry = next_carry;
    }
    const p_base = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz;
    out_db_part[p_base + k] = sum_dg;
    out_db_part[p_base + qd + k] = sum_dx;
    out_db_part[p_base + 2 * qd + k] = sum_dy;
    out_db_part[p_base + 3 * qd + k] = sum_dz;
    if (tc == 0) {
        if (out_dh0) |dhp| stQuat(dhp, @as(usize, b) * d_usz + 4 * @as(usize, k), carry);
    }
}

// =============================================================================
// 3. 2D Quaternion Householder Compact WY (`C = 32`) Kernels (8 + 1 above = 9)
// =============================================================================

var sm_q2d_ti: [8256]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_strip: [512]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_bqa: [1024]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_baa: [1024]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_bsl: [8 * 32 * 7]f32 align(16) addrspace(.shared) = undefined;

export fn q2d_prep_fwd_wy(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U: [*]addrspace(.global) f32,
    out_Z: [*]addrspace(.global) f32,
    out_A: [*]addrspace(.global) f32,
    out_Q: [*]addrspace(.global) f32,
    out_a_rstd: [*]addrspace(.global) f32,
    out_q_rstd: [*]addrspace(.global) f32,
    out_gw: [*]addrspace(.global) f32,
    out_beta: [*]addrspace(.global) f32,
    out_d: [*]addrspace(.global) f32,
    out_U_sc: ?[*]addrspace(.global) f32,
    B: u32,
    C: u32,
    H: u32,
    D_h: u32,
    M_h: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const T_h: u32 = B * H * C;
    const th = ctaidX() * 4 + warp;
    if (th >= T_h) return;

    const bh: u32 = th / C;
    const c_loc: u32 = th - bh * C;
    const h: u32 = bh / B;
    const b: u32 = bh - h * B;
    const t_tok: u32 = b * C + c_loc;
    const D: u32 = H * D_h;
    const hm: u32 = H * M_h;

    const p_base: usize = @as(usize, t_tok) * @as(usize, P_stride);
    const u_base: usize = @as(usize, th) * @as(usize, D_h);
    const m_base: usize = @as(usize, th) * @as(usize, M_h);
    const qd_h: u32 = D_h >> 2;
    const qd_u: usize = qd_h;
    const m_u: usize = M_h;
    const h_u: usize = h;
    const dh_off: usize = h_u * @as(usize, D_h);
    const a_off: usize = 2 * @as(usize, D) + h_u * m_u;
    const q_off: usize = 2 * @as(usize, D) + @as(usize, hm) + h_u * m_u;
    const gw_off: usize = 2 * @as(usize, D) + 2 * @as(usize, hm) + 4 * h_u;
    const d_off: usize = 2 * @as(usize, D) + 2 * @as(usize, hm) + 4 * @as(usize, H) + h_u * m_u;

    const gw = qAdd(ldQuat(P_f32, p_base + gw_off), ldQuat(b_g_f32, 4 * h_u));
    const qm = quatCayleyMu(gw.r, gw.x, gw.y, gw.z);
    const bt = Quat{ .r = 1.0 - qm.mu.r, .x = -qm.mu.x, .y = -qm.mu.y, .z = -qm.mu.z };

    const z_base: usize = @as(usize, t_tok) * @as(usize, D) + dh_off;
    var k: u32 = lane;
    while (k < qd_h) : (k += 32) {
        const u = ldQuat(P_f32, p_base + dh_off + 4 * k);
        stQuat(out_Z, z_base + 4 * k, ldQuat(P_f32, p_base + @as(usize, D) + dh_off + 4 * k));
        out_U[u_base + k] = u.r;
        out_U[u_base + qd_u + k] = u.x;
        out_U[u_base + 2 * qd_u + k] = u.y;
        out_U[u_base + 3 * qd_u + k] = u.z;
        if (out_U_sc) |usc| {
            const bu = qMul(qm.gamma, u);
            usc[u_base + k] = bu.r;
            usc[u_base + qd_u + k] = bu.x;
            usc[u_base + 2 * qd_u + k] = bu.y;
            usc[u_base + 3 * qd_u + k] = bu.z;
        }
    }

    var a_sq: f32 = 0.0;
    var q_sq: f32 = 0.0;
    var m: u32 = lane;
    while (m < M_h) : (m += 32) {
        const av = P_f32[p_base + a_off + m];
        const qv = P_f32[p_base + q_off + m];
        a_sq = fmaF32(av, av, a_sq);
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const a_rstd = rsqrtExactF32(warpSumF32(a_sq) + L2_EPS);
    const q_rstd = rsqrtExactF32(warpSumF32(q_sq) + L2_EPS);
    m = lane;
    while (m < M_h) : (m += 32) {
        out_A[m_base + m] = P_f32[p_base + a_off + m] * a_rstd;
        out_Q[m_base + m] = P_f32[p_base + q_off + m] * q_rstd;
        out_d[m_base + m] = P_f32[p_base + d_off + m] + b_g_f32[4 * @as(usize, H) + h_u * m_u + m];
    }

    if (lane == 0) {
        out_a_rstd[th] = a_rstd;
        out_q_rstd[th] = q_rstd;
        const t4 = @as(usize, th) * 4;
        stQuat(out_gw, t4, gw);
        stQuat(out_beta, t4, bt);
    }
}

export fn q2d_build_T_inv_L_and_QA(
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    d_f32: [*]addrspace(.global) const f32,
    out_Tinv_L: [*]addrspace(.global) f32,
    out_QA_tril_f32: [*]addrspace(.global) f32,
    out_AA_strict_f32: [*]addrspace(.global) f32,
    out_A_sc: ?[*]addrspace(.global) f32,
    out_A_init: [*]addrspace(.global) f32,
    out_A_end: [*]addrspace(.global) f32,
    out_Q_init: [*]addrspace(.global) f32,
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
    const sm_st = smemPtrU32(&sm_q2d_strip);
    const t_off: u32 = 0;
    const ti_off: u32 = 4128;

    // Phase 1: warps 0..3 accumulate QA(m=g+4k), warps 4..7 accumulate AA(m=g+4k) in sm_q2d_ti[0..8192]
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
        stSharedF32(sm_st, warp * 64 + lane, al);
        stSharedF32(sm_st, warp * 64 + 32 + lane, xv);
        syncWarp();
        var p: f32 = 1.0;
        var i: u32 = lane;
        while (i < 32) : (i += 1) {
            if (i > lane) p *= ldSharedF32(sm_st, warp * 64 + i);
            if (!is_aa or i > lane) {
                const idx = warp * 1024 + i * 32 + lane;
                stSharedF32(sm, idx, fmaF32(ldSharedF32(sm_st, warp * 64 + 32 + i), p * aj, ldSharedF32(sm, idx)));
            }
        }
        syncWarp();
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
        out_AA_strict_f32[out_idx] = aa;

        const sm_ij = i * 129 + j * 4;
        if (i == j) {
            stSharedF32(sm, t_off + sm_ij, 1.0);
            stSharedF32(sm, t_off + sm_ij + 1, 0.0);
            stSharedF32(sm, t_off + sm_ij + 2, 0.0);
            stSharedF32(sm, t_off + sm_ij + 3, 0.0);
            stSharedF32(sm, ti_off + sm_ij, 1.0);
            stSharedF32(sm, ti_off + sm_ij + 1, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 2, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 3, 0.0);
        } else if (i > j) {
            const bi = (t0 + @as(usize, i)) * 4;
            stSharedF32(sm, t_off + sm_ij, beta_f32[bi] * aa);
            stSharedF32(sm, t_off + sm_ij + 1, beta_f32[bi + 1] * aa);
            stSharedF32(sm, t_off + sm_ij + 2, beta_f32[bi + 2] * aa);
            stSharedF32(sm, t_off + sm_ij + 3, beta_f32[bi + 3] * aa);
            inline for (0..4) |c| stSharedF32(sm, ti_off + sm_ij + @as(u32, @intCast(c)), 0.0);
        } else {
            inline for (0..4) |c| {
                stSharedF32(sm, t_off + sm_ij + @as(u32, @intCast(c)), 0.0);
                stSharedF32(sm, ti_off + sm_ij + @as(u32, @intCast(c)), 0.0);
            }
        }
    }
    barSync();

    if (tid < 32) {
        const j = tid;
        var i: u32 = 1;
        while (i < 32) : (i += 1) {
            if (j < i) {
                var acc = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
                var k: u32 = j;
                while (k < i) : (k += 1) {
                    const tik_o = t_off + i * 129 + k * 4;
                    const tkj_o = ti_off + k * 129 + j * 4;
                    const tik = Quat{ .r = ldSharedF32(sm, tik_o), .x = ldSharedF32(sm, tik_o + 1), .y = ldSharedF32(sm, tik_o + 2), .z = ldSharedF32(sm, tik_o + 3) };
                    const tkj = Quat{ .r = ldSharedF32(sm, tkj_o), .x = ldSharedF32(sm, tkj_o + 1), .y = ldSharedF32(sm, tkj_o + 2), .z = ldSharedF32(sm, tkj_o + 3) };
                    acc = qMulAdd(tik, tkj, acc);
                }
                const dst_o = ti_off + i * 129 + j * 4;
                stSharedF32(sm, dst_o, -acc.r);
                stSharedF32(sm, dst_o + 1, -acc.x);
                stSharedF32(sm, dst_o + 2, -acc.y);
                stSharedF32(sm, dst_o + 3, -acc.z);
            }
        }
    }
    barSync();

    const ch_base: usize = @as(usize, ch) * 4096;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const src_o = ti_off + i * 129 + j * 4;
        const ij: usize = @as(usize, i) * 32 + @as(usize, j);
        out_Tinv_L[ch_base + ij] = ldSharedF32(sm, src_o);
        out_Tinv_L[ch_base + 1024 + ij] = ldSharedF32(sm, src_o + 1);
        out_Tinv_L[ch_base + 2048 + ij] = ldSharedF32(sm, src_o + 2);
        out_Tinv_L[ch_base + 3072 + ij] = ldSharedF32(sm, src_o + 3);
    }

    // Per-slot prefix/suffix scans for A_init, Q_init, A_end, G_end, and optional A_sc
    var ms: u32 = tid;
    while (ms < M) : (ms += 256) {
        var gp: f32 = 1.0;
        var i: u32 = 0;
        while (i < 32) : (i += 1) {
            const ti: usize = t0 + @as(usize, i);
            const o = ti * m_usz + @as(usize, ms);
            const dv = d_f32[o];
            gp *= rcpExactF32(fmaF32(dv, dv, 1.0));
            const ga = gp * A_f32[o];
            out_A_init[o] = ga;
            out_Q_init[o] = gp * Q_f32[o];
            if (out_A_sc) |asc| {
                const bt = ldQuat(beta_f32, ti * 4);
                const asc_base: usize = ti * 4 * m_usz + @as(usize, ms);
                asc[asc_base] = bt.r * ga;
                asc[asc_base + m_usz] = bt.x * ga;
                asc[asc_base + 2 * m_usz] = bt.y * ga;
                asc[asc_base + 3 * m_usz] = bt.z * ga;
            }
        }
        out_G_end[@as(usize, ch) * m_usz + @as(usize, ms)] = gp;
        var ep: f32 = 1.0;
        var ir: u32 = 32;
        while (ir > 0) {
            ir -= 1;
            const o = (t0 + @as(usize, ir)) * m_usz + @as(usize, ms);
            out_A_end[o] = ep * A_f32[o];
            const dv = d_f32[o];
            ep *= rcpExactF32(fmaF32(dv, dv, 1.0));
        }
    }
}

var sm_r8_A: [8 * 32 * 20]u32 align(16) addrspace(.shared) = undefined;
var sm_r8_B: [8 * 16 * 20]u32 align(16) addrspace(.shared) = undefined;

inline fn ldSharedU32(base: u32, idx: u32) u32 {
    return asm volatile ("ld.shared.u32 %[ret], [%[addr]];" : [ret] "=r" (-> u32) : [addr] "r" (base + (idx << 2)));
}
inline fn stSharedU32(base: u32, idx: u32, val: u32) void {
    asm volatile ("st.shared.u32 [%[addr]], %[v];" :: [addr] "r" (base + (idx << 2)), [v] "r" (val));
}

inline fn packBf16x2(lo: f32, hi: f32) u32 {
    return asm ("cvt.rn.bf16x2.f32 %[ret], %[hi], %[lo];" : [ret] "=r" (-> u32) : [hi] "f" (hi), [lo] "f" (lo));
}

inline fn mmaM16N8K16Bf16(d: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = d[0];
    var d1 = d[1];
    var d2 = d[2];
    var d3 = d[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0), [d1] "=f" (d1), [d2] "=f" (d2), [d3] "=f" (d3)
        : [a0] "r" (a0), [a1] "r" (a1), [a2] "r" (a2), [a3] "r" (a3), [b0] "r" (b0), [b1] "r" (b1), [c0] "f" (d0), [c1] "f" (d1), [c2] "f" (d2), [c3] "f" (d3),
    );
    d.* = .{ d0, d1, d2, d3 };
}

inline fn rank8TermPacked(
    smA: u32,
    smB: u32,
    comptime t_id: u32,
    r0: u32,
    bn: u32,
    tid_g: u32,
    k_start: u32,
    k_end: u32,
) [4]f32 {
    var acc = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
    const a_t = t_id * 640;
    const b_t = t_id * 320 + bn * 20;
    const ar0 = a_t + r0 * 20;
    const ar1 = ar0 + 8 * 20;
    var k_blk: u32 = k_start;
    while (k_blk < k_end) : (k_blk += 1) {
        const kp0 = k_blk * 8 + tid_g;
        const kp1 = kp0 + 4;
        const a0 = ldSharedU32(smA, ar0 + kp0);
        const a1 = ldSharedU32(smA, ar1 + kp0);
        const a2 = ldSharedU32(smA, ar0 + kp1);
        const a3 = ldSharedU32(smA, ar1 + kp1);
        const b0 = ldSharedU32(smB, b_t + kp0);
        const b1 = ldSharedU32(smB, b_t + kp1);
        mmaM16N8K16Bf16(&acc, a0, a1, a2, a3, b0, b1);
    }
    return acc;
}

inline fn loadRank8TinvA(smA: u32, Tinv_f32: [*]addrspace(.global) const f32, ti_base: usize, tid: u32, is_conj_t: u32) void {
    inline for (0..4) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const i: u32 = idx >> 4;
        const jp: u32 = idx & 15;
        const j0: usize = @as(usize, jp) * 2;
        var a0: Quat = undefined;
        var a1: Quat = undefined;
        if (is_conj_t == 0) {
            const o0 = ti_base + @as(usize, i) * 32 + j0;
            a0 = .{ .r = Tinv_f32[o0], .x = Tinv_f32[o0 + 1024], .y = Tinv_f32[o0 + 2048], .z = Tinv_f32[o0 + 3072] };
            a1 = .{ .r = Tinv_f32[o0 + 1], .x = Tinv_f32[o0 + 1025], .y = Tinv_f32[o0 + 2049], .z = Tinv_f32[o0 + 3073] };
        } else {
            const o0 = ti_base + j0 * 32 + @as(usize, i);
            const o1 = o0 + 32;
            a0 = .{ .r = Tinv_f32[o0], .x = -Tinv_f32[o0 + 1024], .y = -Tinv_f32[o0 + 2048], .z = -Tinv_f32[o0 + 3072] };
            a1 = .{ .r = Tinv_f32[o1], .x = -Tinv_f32[o1 + 1024], .y = -Tinv_f32[o1 + 2048], .z = -Tinv_f32[o1 + 3072] };
        }
        const dst_a = i * 20 + jp;
        stSharedU32(smA, 0 * 640 + dst_a, packBf16x2(a0.r + a0.x, a1.r + a1.x));
        stSharedU32(smA, 1 * 640 + dst_a, packBf16x2(a0.z - a0.y, a1.z - a1.y));
        stSharedU32(smA, 2 * 640 + dst_a, packBf16x2(a0.r - a0.x, a1.r - a1.x));
        stSharedU32(smA, 3 * 640 + dst_a, packBf16x2(a0.y + a0.z, a1.y + a1.z));
        stSharedU32(smA, 4 * 640 + dst_a, packBf16x2(a0.x + a0.z, a1.x + a1.z));
        stSharedU32(smA, 5 * 640 + dst_a, packBf16x2(a0.x - a0.z, a1.x - a1.z));
        stSharedU32(smA, 6 * 640 + dst_a, packBf16x2(a0.r + a0.y, a1.r + a1.y));
        stSharedU32(smA, 7 * 640 + dst_a, packBf16x2(a0.r - a0.y, a1.r - a1.y));
    }
}

inline fn packRank8B(smB: u32, dst_b: u32, q0: Quat, q1: Quat) void {
    stSharedU32(smB, 0 * 320 + dst_b, packBf16x2(q0.r + q0.x, q1.r + q1.x));
    stSharedU32(smB, 1 * 320 + dst_b, packBf16x2(q0.y - q0.z, q1.y - q1.z));
    stSharedU32(smB, 2 * 320 + dst_b, packBf16x2(q0.y + q0.z, q1.y + q1.z));
    stSharedU32(smB, 3 * 320 + dst_b, packBf16x2(q0.r - q0.x, q1.r - q1.x));
    stSharedU32(smB, 4 * 320 + dst_b, packBf16x2(q0.x + q0.y, q1.x + q1.y));
    stSharedU32(smB, 5 * 320 + dst_b, packBf16x2(q0.x - q0.y, q1.x - q1.y));
    stSharedU32(smB, 6 * 320 + dst_b, packBf16x2(q0.r - q0.z, q1.r - q1.z));
    stSharedU32(smB, 7 * 320 + dst_b, packBf16x2(q0.r + q0.z, q1.r + q1.z));
}

inline fn evalRank8Chunk(smA: u32, smB: u32, warp: u32, lane: u32, is_conj_t: u32) [4][4]f32 {
    const m_blk: u32 = warp & 1;
    const n_warp: u32 = (warp >> 1) * 8;
    const grp = lane >> 2;
    const tid_g = lane & 3;
    const r0 = m_blk * 16 + grp;
    const bn = n_warp + grp;
    const k_start: u32 = if (is_conj_t != 0 and m_blk == 1) 1 else 0;
    const k_end: u32 = if (is_conj_t == 0 and m_blk == 0) 1 else 2;

    var cx = rank8TermPacked(smA, smB, 0, r0, bn, tid_g, k_start, k_end);
    var cr = rank8TermPacked(smA, smB, 1, r0, bn, tid_g, k_start, k_end);
    var cy = rank8TermPacked(smA, smB, 2, r0, bn, tid_g, k_start, k_end);
    var cz = rank8TermPacked(smA, smB, 3, r0, bn, tid_g, k_start, k_end);
    const t5 = rank8TermPacked(smA, smB, 4, r0, bn, tid_g, k_start, k_end);
    const t6 = rank8TermPacked(smA, smB, 5, r0, bn, tid_g, k_start, k_end);
    const t7 = rank8TermPacked(smA, smB, 6, r0, bn, tid_g, k_start, k_end);
    const t8 = rank8TermPacked(smA, smB, 7, r0, bn, tid_g, k_start, k_end);

    inline for (0..4) |e| {
        const s56 = 0.5 * (t5[e] + t6[e]);
        const d56 = 0.5 * (t5[e] - t6[e]);
        const s78 = 0.5 * (t7[e] + t8[e]);
        const d78 = 0.5 * (t7[e] - t8[e]);
        cr[e] += s78 - s56;
        cx[e] -= s78 + s56;
        cy[e] += d56 + d78;
        cz[e] += d56 - d78;
    }
    return .{ cr, cx, cy, cz };
}

/// Optimal bilinear rank-8 triangular quaternion GEMM `Y = op(T^{-1}) * X` via `mma.sync.aligned.m16n8k16`.
/// `Tinv_f32`: `[..., 4, 32, 32]` lower-triangular; `X_f32`, `Y_f32`: `[NC, 32, 4, N]`.
/// `grid = (NC, ceil(N/16), 1)`, `block = 128` (`4` warps = `2 m_blk x 2 n_warp`, 0-way bank-conflict packed bf16x2).
export fn q2d_tinv_rank8_mma(
    Tinv_f32: [*]addrspace(.global) const f32,
    X_f32: [*]addrspace(.global) const f32,
    Y_f32: [*]addrspace(.global) f32,
    NC: u32,
    N: u32,
    is_conj_t: u32,
    ti_stride_chunks: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const n_blk = ctaidY() * 16;
    if (n_blk >= N) return;

    const tid = tidX();
    const smA = smemPtrU32(&sm_r8_A);
    const smB = smemPtrU32(&sm_r8_B);
    const ti_base: usize = @as(usize, ch) * @as(usize, ti_stride_chunks) * 4096;
    const n_u: usize = N;
    const x_base: usize = @as(usize, ch) * 128 * n_u;

    loadRank8TinvA(smA, Tinv_f32, ti_base, tid, is_conj_t);

    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const kp: u32 = idx >> 4;
        const nl: u32 = idx & 15;
        const col = n_blk + nl;
        var q0 = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
        var q1 = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
        if (col < N) {
            const b0 = x_base + @as(usize, (2 * kp) * 4) * n_u + @as(usize, col);
            const b1 = b0 + 4 * n_u;
            q0 = .{ .r = X_f32[b0], .x = X_f32[b0 + n_u], .y = X_f32[b0 + 2 * n_u], .z = X_f32[b0 + 3 * n_u] };
            q1 = .{ .r = X_f32[b1], .x = X_f32[b1 + n_u], .y = X_f32[b1 + 2 * n_u], .z = X_f32[b1 + 3 * n_u] };
        }
        packRank8B(smB, nl * 20 + kp, q0, q1);
    }
    barSync();

    const warp = tid >> 5;
    const lane = tid & 31;
    const n_warp: u32 = (warp >> 1) * 8;
    if (n_blk + n_warp >= N) return;

    const out_c = evalRank8Chunk(smA, smB, warp, lane, is_conj_t);
    const row0 = (warp & 1) * 16 + (lane >> 2);
    const row1 = row0 + 8;
    const col0 = n_blk + n_warp + 2 * (lane & 3);
    const col1 = col0 + 1;
    inline for (0..4) |p| {
        const o0 = x_base + @as(usize, row0 * 4 + @as(u32, @intCast(p))) * n_u;
        const o1 = x_base + @as(usize, row1 * 4 + @as(u32, @intCast(p))) * n_u;
        if (col0 < N) {
            Y_f32[o0 + @as(usize, col0)] = out_c[p][0];
            Y_f32[o1 + @as(usize, col0)] = out_c[p][2];
        }
        if (col1 < N) {
            Y_f32[o0 + @as(usize, col1)] = out_c[p][1];
            Y_f32[o1 + @as(usize, col1)] = out_c[p][3];
        }
    }
}

export fn q2d_expand_M_to_A256(
    M_mats_f32: [*]addrspace(.global) const f32,
    G_end_f32: [*]addrspace(.global) const f32,
    out_A256: [*]addrspace(.global) f32,
    NC: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const m_sq: u32 = M * M;
    const blocks_per_ch: u32 = (m_sq + 255) >> 8;
    const ch: u32 = ctaidX() / blocks_per_ch;
    if (ch >= NC) return;
    const local_idx: u32 = (ctaidX() - ch * blocks_per_ch) * 256 + tidX();
    if (local_idx >= m_sq) return;
    const r: u32 = local_idx / M;
    const c: u32 = local_idx - r * M;

    const m_usz: usize = M;
    const m4: usize = 4 * m_usz;
    const m_base: usize = @as(usize, ch) * m4 * m_usz + @as(usize, r) * m4 + @as(usize, c);
    var qr = M_mats_f32[m_base];
    const qx = M_mats_f32[m_base + m_usz];
    const qy = M_mats_f32[m_base + 2 * m_usz];
    const qz = M_mats_f32[m_base + 3 * m_usz];
    if (r == c) qr += G_end_f32[@as(usize, ch) * m_usz + @as(usize, r)];

    const a_base: usize = @as(usize, ch) * m4 * m4 + @as(usize, 4 * r) * m4 + @as(usize, 4 * c);
    stQuat(out_A256, a_base, .{ .r = qr, .x = -qx, .y = -qy, .z = -qz });
    stQuat(out_A256, a_base + m4, .{ .r = qx, .x = qr, .y = -qz, .z = qy });
    stQuat(out_A256, a_base + 2 * m4, .{ .r = qy, .x = qz, .y = qr, .z = -qx });
    stQuat(out_A256, a_base + 3 * m4, .{ .r = qz, .x = -qy, .y = qx, .z = qr });
}

export fn q2d_elem_op(
    A_f32: [*]addrspace(.global) const f32,
    B_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    out_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    mode: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const base: usize = @as(usize, t) * @as(usize, D) + @as(usize, k);
    const qd_u: usize = qd;

    const a = Quat{ .r = A_f32[base], .x = A_f32[base + qd_u], .y = A_f32[base + 2 * qd_u], .z = A_f32[base + 3 * qd_u] };
    const res: Quat = if (mode == 0) blk: {
        const b = Quat{ .r = B_f32[base], .x = B_f32[base + qd_u], .y = B_f32[base + 2 * qd_u], .z = B_f32[base + 3 * qd_u] };
        const gw = ldQuat(beta_f32, @as(usize, t) * 4);
        const qm = quatCayleyMu(gw.r, gw.x, gw.y, gw.z);
        const bt = Quat{ .r = 1.0 - qm.mu.r, .x = -qm.mu.x, .y = -qm.mu.y, .z = -qm.mu.z };
        break :blk qSub(qMul(qm.gamma, a), qMul(bt, b));
    } else qMul(qConj(ldQuat(beta_f32, @as(usize, t) * 4)), a);
    out_f32[base] = res.r;
    out_f32[base + qd_u] = res.x;
    out_f32[base + 2 * qd_u] = res.y;
    out_f32[base + 3 * qd_u] = res.z;
}

export fn q2d_planar_interleave(
    src_f32: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    Z_f32: ?[*]addrspace(.global) const f32,
    dst_bf16: ?[*]addrspace(.global) u16,
    T: u32,
    D_h: u32,
    to_interleaved: u32,
    H: u32,
    B: u32,
    C: u32,
) callconv(.nvptx_kernel) void {
    const qd_h: u32 = D_h >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd_h) return;
    const th = idx / qd_h;
    const k = idx - th * qd_h;
    const qd_u: usize = qd_h;
    const p_base: usize = @as(usize, th) * @as(usize, D_h) + @as(usize, k);
    const i_base: usize = if (H == 1)
        @as(usize, th) * @as(usize, D_h) + 4 * @as(usize, k)
    else blk: {
        const bh: u32 = th / C;
        const c_loc: u32 = th - bh * C;
        const h: u32 = bh / B;
        const b: u32 = bh - h * B;
        const t_tok: usize = @as(usize, b) * @as(usize, C) + @as(usize, c_loc);
        break :blk t_tok * @as(usize, H * D_h) + @as(usize, h) * @as(usize, D_h) + 4 * @as(usize, k);
    };
    if (to_interleaved != 0) {
        const q = Quat{
            .r = src_f32[p_base],
            .x = src_f32[p_base + qd_u],
            .y = src_f32[p_base + 2 * qd_u],
            .z = src_f32[p_base + 3 * qd_u],
        };
        stQuat(dst_f32, i_base, q);
        if (to_interleaved == 1) {
            if (dst_bf16) |bf| {
                const out_q = if (Z_f32) |zp| qMul(q, readoutZHat(ldQuat(zp, i_base)).zh) else q;
                stQuatBf16(bf, i_base, out_q);
            }
        }
    } else {
        const q = ldQuat(src_f32, i_base);
        dst_f32[p_base] = q.r;
        dst_f32[p_base + qd_u] = q.x;
        dst_f32[p_base + 2 * qd_u] = q.y;
        dst_f32[p_base + 3 * qd_u] = q.z;
    }
}

/// Fused zero-division per-slot backward for `dQ`, `dA`, and `dd[t, m]` (replaces mask+scale+3 GEMMs).
export fn q2d_bwd_slot_decay(
    dQA_f32: [*]addrspace(.global) const f32,
    dAA_f32: [*]addrspace(.global) const f32,
    inout_dQ: [*]addrspace(.global) f32,
    inout_dA: [*]addrspace(.global) f32,
    dA_init_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    H_h_f32: [*]addrspace(.global) const f32,
    dH_hist_f32: ?[*]addrspace(.global) const f32,
    d_f32: [*]addrspace(.global) const f32,
    out_dd_f32: [*]addrspace(.global) f32,
    NC: u32,
    M: u32,
    D_h: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t0: usize = @as(usize, ch) * 32;
    const m_u: usize = M;
    const m_base: usize = @as(usize, ch) * 1024;
    const sm_qa = smemPtrU32(&sm_q2d_bqa);
    const sm_aa = smemPtrU32(&sm_q2d_baa);
    const sm_sl = smemPtrU32(&sm_q2d_bsl);
    const has_dH = dH_hist_f32 != null;

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const ij = i * 32 + j;
        stSharedF32(sm_qa, ij, if (i >= j) dQA_f32[m_base + @as(usize, ij)] else 0.0);
        stSharedF32(sm_aa, ij, if (i > j) dAA_f32[m_base + @as(usize, ij)] else 0.0);
    }
    barSync();

    const sb: u32 = warp * 224;
    var m: u32 = warp;
    while (m < M) : (m += 8) {
        var gh_loc: f32 = 0.0;
        if (dH_hist_f32) |dhh| {
            const h_row: usize = (@as(usize, ch) * m_u + @as(usize, m)) * @as(usize, D_h);
            var c: u32 = lane;
            while (c < D_h) : (c += 32) gh_loc = fmaF32(dhh[h_row + c], H_h_f32[h_row + c], gh_loc);
        }
        const gh_dot = warpSumF32(gh_loc);

        const s = lane;
        const o = (t0 + @as(usize, s)) * m_u + @as(usize, m);
        const dv = d_f32[o];
        const al = rcpExactF32(fmaF32(dv, dv, 1.0));
        stSharedF32(sm_sl, sb + s, A_f32[o]);
        stSharedF32(sm_sl, sb + 32 + s, Q_f32[o]);
        stSharedF32(sm_sl, sb + 64 + s, al);
        stSharedF32(sm_sl, sb + 96 + s, inout_dQ[o]);
        stSharedF32(sm_sl, sb + 128 + s, dA_init_f32[o]);
        stSharedF32(sm_sl, sb + 160 + s, if (has_dH) inout_dA[o] else 0.0);
        syncWarp();

        var gm1: f32 = 1.0;
        var r_i: u32 = 0;
        while (r_i < s) : (r_i += 1) gm1 *= ldSharedF32(sm_sl, sb + 64 + r_i);
        const gs = gm1 * al;
        var es: f32 = 1.0;
        r_i = s + 1;
        while (r_i < 32) : (r_i += 1) es *= ldSharedF32(sm_sl, sb + 64 + r_i);

        var dq_sum: f32 = ldSharedF32(sm_qa, s * 32 + s) * ldSharedF32(sm_sl, sb + s);
        var da_low: f32 = 0.0;
        var end_sum: f32 = 0.0;
        var p_sm1: f32 = 1.0;
        var jb: u32 = s;
        while (jb > 0) {
            jb -= 1;
            const aj = ldSharedF32(sm_sl, sb + jb);
            const p_sj = p_sm1 * al;
            dq_sum = fmaF32(ldSharedF32(sm_qa, s * 32 + jb), p_sj * aj, dq_sum);
            da_low = fmaF32(ldSharedF32(sm_aa, s * 32 + jb), p_sj * aj, da_low);
            if (has_dH) end_sum = fmaF32(ldSharedF32(sm_sl, sb + 160 + jb), aj * p_sm1, end_sum);
            p_sm1 *= ldSharedF32(sm_sl, sb + 64 + jb);
        }

        var da_hi: f32 = 0.0;
        var init_sum: f32 = 0.0;
        var gram_sum: f32 = 0.0;
        var p_r: f32 = 1.0;
        var i: u32 = s;
        while (i < 32) : (i += 1) {
            if (i > s) p_r *= ldSharedF32(sm_sl, sb + 64 + i);
            const ai = ldSharedF32(sm_sl, sb + i);
            const qi = ldSharedF32(sm_sl, sb + 32 + i);
            da_hi = fmaF32(ldSharedF32(sm_qa, i * 32 + s), p_r * qi, da_hi);
            if (i > s) da_hi = fmaF32(ldSharedF32(sm_aa, i * 32 + s), p_r * ai, da_hi);
            init_sum = fmaF32(p_r, fmaF32(ldSharedF32(sm_sl, sb + 96 + i), qi, ldSharedF32(sm_sl, sb + 128 + i) * ai), init_sum);
            if (s > 0) {
                var inner: f32 = 0.0;
                var pm: f32 = 1.0;
                var j: u32 = s;
                while (j > 0) {
                    j -= 1;
                    const w_ij = fmaF32(ldSharedF32(sm_qa, i * 32 + j), qi, ldSharedF32(sm_aa, i * 32 + j) * ai);
                    inner = fmaF32(w_ij, ldSharedF32(sm_sl, sb + j) * pm, inner);
                    pm *= ldSharedF32(sm_sl, sb + 64 + j);
                }
                gram_sum = fmaF32(p_r, inner, gram_sum);
            }
        }

        inout_dQ[o] = fmaF32(gs, ldSharedF32(sm_sl, sb + 96 + s), dq_sum);
        const da_bnd = if (has_dH) fmaF32(es, ldSharedF32(sm_sl, sb + 160 + s), gs * ldSharedF32(sm_sl, sb + 128 + s)) else gs * ldSharedF32(sm_sl, sb + 128 + s);
        inout_dA[o] = da_bnd + da_low + da_hi;
        var d_al = fmaF32(gm1, init_sum, gram_sum);
        if (has_dH) d_al = fmaF32(es, fmaF32(gm1, gh_dot, end_sum), d_al);
        out_dd_f32[o] = (-2.0 * dv * al * al) * d_al;
        syncWarp();
    }
}

export fn q2d_chunk_prep_bwd(
    dA_f32: [*]addrspace(.global) const f32,
    dQ_f32: [*]addrspace(.global) const f32,
    dB_f32: [*]addrspace(.global) const f32,
    U_f32: [*]addrspace(.global) const f32,
    saved_AH0_f32: [*]addrspace(.global) const f32,
    AAW_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    a_rstd_f32: [*]addrspace(.global) const f32,
    q_rstd_f32: [*]addrspace(.global) const f32,
    gw_f32: [*]addrspace(.global) const f32,
    dd_f32: [*]addrspace(.global) const f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dgw: [*]addrspace(.global) f32,
    B: u32,
    C: u32,
    H: u32,
    D_h: u32,
    M_h: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const T_h: u32 = B * H * C;
    const th = ctaidX() * 4 + warp;
    if (th >= T_h) return;

    const bh: u32 = th / C;
    const c_loc: u32 = th - bh * C;
    const h: u32 = bh / B;
    const b: u32 = bh - h * B;
    const t_tok: u32 = b * C + c_loc;
    const D: u32 = H * D_h;
    const hm: u32 = H * M_h;
    const h_u: usize = h;
    const m_u: usize = M_h;
    const dh_off: usize = h_u * @as(usize, D_h);
    const a_off: usize = 2 * @as(usize, D) + h_u * m_u;
    const q_off: usize = 2 * @as(usize, D) + @as(usize, hm) + h_u * m_u;
    const gw_off: usize = 2 * @as(usize, D) + 2 * @as(usize, hm) + 4 * h_u;
    const d_off: usize = 2 * @as(usize, D) + 2 * @as(usize, hm) + 4 * @as(usize, H) + h_u * m_u;

    const p_base: usize = @as(usize, t_tok) * @as(usize, P_stride);
    const u_base: usize = @as(usize, th) * @as(usize, D_h);
    const m_base: usize = @as(usize, th) * m_u;
    const qd_h: u32 = D_h >> 2;
    const qd_u: usize = qd_h;

    const gw = ldQuat(gw_f32, @as(usize, th) * 4);
    const qm = quatCayleyMu(gw.r, gw.x, gw.y, gw.z);
    const conj_gm = qConj(qm.gamma);
    var acc_m = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var acc_g = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var k: u32 = lane;
    while (k < qd_h) : (k += 32) {
        const po = u_base + k;
        const db = Quat{ .r = dB_f32[po], .x = dB_f32[po + qd_u], .y = dB_f32[po + 2 * qd_u], .z = dB_f32[po + 3 * qd_u] };
        stQuatBf16(out_dP_bf16, p_base + dh_off + 4 * k, qMul(conj_gm, db));
        const uq = Quat{ .r = U_f32[po], .x = U_f32[po + qd_u], .y = U_f32[po + 2 * qd_u], .z = U_f32[po + 3 * qd_u] };
        const kvq = Quat{
            .r = saved_AH0_f32[po] + AAW_f32[po],
            .x = saved_AH0_f32[po + qd_u] + AAW_f32[po + qd_u],
            .y = saved_AH0_f32[po + 2 * qd_u] + AAW_f32[po + 2 * qd_u],
            .z = saved_AH0_f32[po + 3 * qd_u] + AAW_f32[po + 3 * qd_u],
        };
        acc_g = qMulAdd(db, qConj(uq), acc_g);
        acc_m = qMulAdd(db, qConj(kvq), acc_m);
    }
    if (h == 0) {
        var zp: u32 = 2 * D + 3 * hm + 4 * H + lane;
        while (zp < P_stride) : (zp += 32) out_dP_bf16[p_base + zp] = 0;
    }

    const dg_cols: usize = 4 * @as(usize, H) + @as(usize, hm);
    const dg_base: usize = @as(usize, t_tok) * dg_cols;
    var dot_a_s: f32 = 0.0;
    var m_idx: u32 = lane;
    while (m_idx < M_h) : (m_idx += 32) dot_a_s = fmaF32(dA_f32[m_base + m_idx], A_f32[m_base + m_idx], dot_a_s);
    const dot_a = warpSumF32(dot_a_s);
    const ars = a_rstd_f32[th];
    m_idx = lane;
    while (m_idx < M_h) : (m_idx += 32) {
        out_dP_bf16[p_base + a_off + m_idx] = f32ToBf16Bits(ars * fmaF32(-A_f32[m_base + m_idx], dot_a, dA_f32[m_base + m_idx]));
        const ddv = dd_f32[m_base + m_idx];
        out_dP_bf16[p_base + d_off + m_idx] = f32ToBf16Bits(ddv);
        out_dgw[dg_base + 4 * @as(usize, H) + h_u * m_u + m_idx] = ddv;
    }

    var dot_q_s: f32 = 0.0;
    m_idx = lane;
    while (m_idx < M_h) : (m_idx += 32) dot_q_s = fmaF32(dQ_f32[m_base + m_idx], Q_f32[m_base + m_idx], dot_q_s);
    const dot_q = warpSumF32(dot_q_s);
    const qrs = q_rstd_f32[th];
    m_idx = lane;
    while (m_idx < M_h) : (m_idx += 32) {
        out_dP_bf16[p_base + q_off + m_idx] = f32ToBf16Bits(qrs * fmaF32(-Q_f32[m_base + m_idx], dot_q, dQ_f32[m_base + m_idx]));
    }

    const dmr = warpSumF32(acc_m.r);
    const dmx = warpSumF32(acc_m.x);
    const dmy = warpSumF32(acc_m.y);
    const dmz = warpSumF32(acc_m.z);
    const dgr = warpSumF32(acc_g.r);
    const dgx = warpSumF32(acc_g.x);
    const dgy = warpSumF32(acc_g.y);
    const dgz = warpSumF32(acc_g.z);
    if (lane == 0) {
        const dmu = Quat{ .r = fmaF32(qm.r, dgr, dmr), .x = fmaF32(qm.r, dgx, dmx), .y = fmaF32(qm.r, dgy, dmy), .z = fmaF32(qm.r, dgz, dmz) };
        const two_inv = 2.0 * qm.inv;
        const dp_ex = fmaF32(dgr, two_inv * qm.p, fmaF32(dgx, qm.mu.x, fmaF32(dgy, qm.mu.y, dgz * qm.mu.z)));
        const d_inv = 2.0 * fmaF32(qm.p, dmu.r, fmaF32(-gw.x, dmu.x, fmaF32(-gw.y, dmu.y, -(gw.z * dmu.z))));
        const two_den = -2.0 * (qm.inv * qm.inv) * d_inv;
        const dgw = Quat{
            .r = 2.0 * gw.r * (fmaF32(two_inv, dmu.r, qm.p * two_den) + dp_ex),
            .x = fmaF32(-two_inv, dmu.x, gw.x * two_den),
            .y = fmaF32(-two_inv, dmu.y, gw.y * two_den),
            .z = fmaF32(-two_inv, dmu.z, gw.z * two_den),
        };
        stQuatBf16(out_dP_bf16, p_base + gw_off, dgw);
        stQuat(out_dgw, dg_base + 4 * h_u, dgw);
    }
}

// =============================================================================
// 4. Shared Helpers for Exact Quaternion RTRL & Resolvent Muon / Adam
// =============================================================================

inline fn gridDimX() u32 {
    return asm ("mov.u32 %[ret], %%nctaid.x;" : [ret] "=r" (-> u32));
}
inline fn gridDimZ() u32 {
    return asm ("mov.u32 %[ret], %%nctaid.z;" : [ret] "=r" (-> u32));
}
inline fn sqrtExactF32(x: f32) f32 {
    return asm ("sqrt.rn.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn shflIdxF32(val: f32, src_lane: u32) f32 {
    return asm volatile ("shfl.sync.idx.b32 %[ret], %[v], %[s], 31, 0xffffffff;" : [ret] "=f" (-> f32) : [v] "f" (val), [s] "r" (src_lane));
}
inline fn f16BitsToF32(bits: u16) f32 {
    return asm ("cvt.f32.f16 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "h" (bits));
}
inline fn packF16x2(lo: f32, hi: f32) u32 {
    return asm ("cvt.rn.f16x2.f32 %[ret], %[hi], %[lo];" : [ret] "=r" (-> u32) : [hi] "f" (hi), [lo] "f" (lo));
}
inline fn unpackF16x2(v: u32) [2]f32 {
    return .{ f16BitsToF32(@truncate(v)), f16BitsToF32(@truncate(v >> 16)) };
}
inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
inline fn unpackBf16x2(v: u32) [2]f32 {
    return .{ @bitCast(v << 16), @bitCast(v & 0xffff0000) };
}
inline fn cpAsync16(smem_addr: u32, gmem_addr: u64, src_bytes: u32) void {
    asm volatile ("cp.async.cg.shared.global [%[dst]], [%[src]], 16, %[sz];" :: [dst] "r" (smem_addr), [src] "l" (gmem_addr), [sz] "r" (src_bytes));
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
    asm volatile (op : [r0] "=r" (r0), [r1] "=r" (r1), [r2] "=r" (r2), [r3] "=r" (r3) : [a] "r" (smem_addr));
    return .{ r0, r1, r2, r3 };
}
inline fn mmaM16N8K16F16(d: *[2]u32, a: [4]u32, b0: u32, b1: u32) void {
    var d0 = d[0];
    var d1 = d[1];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%[d0], %[d1]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1]};"
        : [d0] "=r" (d0), [d1] "=r" (d1)
        : [a0] "r" (a[0]), [a1] "r" (a[1]), [a2] "r" (a[2]), [a3] "r" (a[3]), [b0] "r" (b0), [b1] "r" (b1), [c0] "r" (d0), [c1] "r" (d1),
    );
    d.* = .{ d0, d1 };
}
inline fn ldGlobalU32(addr: u64) u32 {
    return asm volatile ("ld.global.u32 %[ret], [%[a]];" : [ret] "=r" (-> u32) : [a] "l" (addr));
}
inline fn stGlobalU32(addr: u64, val: u32) void {
    asm volatile ("st.global.u32 [%[a]], %[v];" :: [a] "l" (addr), [v] "r" (val));
}
inline fn ldGlobalV2U32(addr: u64) [2]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    asm volatile ("ld.global.v2.u32 {%[r0], %[r1]}, [%[a]];" : [r0] "=r" (r0), [r1] "=r" (r1) : [a] "l" (addr));
    return .{ r0, r1 };
}
inline fn stGlobalV2U32(addr: u64, v0: u32, v1: u32) void {
    asm volatile ("st.global.v2.u32 [%[a]], {%[v0], %[v1]};" :: [a] "l" (addr), [v0] "r" (v0), [v1] "r" (v1));
}
inline fn stGlobalV4U32(addr: u64, v: [4]u32) void {
    asm volatile ("st.global.v4.u32 [%[a]], {%[v0], %[v1], %[v2], %[v3]};" :: [a] "l" (addr), [v0] "r" (v[0]), [v1] "r" (v[1]), [v2] "r" (v[2]), [v3] "r" (v[3]));
}
inline fn ldSharedU32Byte(addr: u32) u32 {
    return asm volatile ("ld.shared.u32 %[ret], [%[a]];" : [ret] "=r" (-> u32) : [a] "r" (addr));
}
inline fn stSharedU32Byte(addr: u32, val: u32) void {
    asm volatile ("st.shared.u32 [%[a]], %[v];" :: [a] "r" (addr), [v] "r" (val));
}
inline fn stSharedV4U32(addr: u32, v: [4]u32) void {
    asm volatile ("st.shared.v4.u32 [%[a]], {%[v0], %[v1], %[v2], %[v3]};" :: [a] "r" (addr), [v0] "r" (v[0]), [v1] "r" (v[1]), [v2] "r" (v[2]), [v3] "r" (v[3]));
}
inline fn ldSharedV4U32(addr: u32) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.shared.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];" : [r0] "=r" (r0), [r1] "=r" (r1), [r2] "=r" (r2), [r3] "=r" (r3) : [a] "r" (addr));
    return .{ r0, r1, r2, r3 };
}
inline fn ldSharedU16(addr: u32) u16 {
    return asm volatile ("ld.shared.u16 %[ret], [%[a]];" : [ret] "=h" (-> u16) : [a] "r" (addr));
}
inline fn redAddGlobalF32(addr: u64, val: f32) void {
    asm volatile ("red.relaxed.gpu.global.add.f32 [%[a]], %[v];" :: [a] "l" (addr), [v] "f" (val));
}

var sm_rms_warps: [16]f32 align(16) addrspace(.shared) = undefined;
var sm_radam_cols: [8 * 32]f32 align(16) addrspace(.shared) = undefined;
var sm_muon_sq: [8]f32 align(16) addrspace(.shared) = undefined;
var sm_rtrl1d_buf: [8192]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl2d_buf: [5120]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl2d_gw: [256]f32 align(16) addrspace(.shared) = undefined;
var sm_tc_buf: [16384]u16 align(128) addrspace(.shared) = undefined;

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

/// Shared `32 x 64 x 32` transposed BF16 Tensor-Core accumulation (`4` warps = `2 M x 2 N`, each warp `16 x 32`).
inline fn tileMma32x64Bf16(delta: *[4][4]f32, smA: u32, smB: u32, wm: u32, wn: u32, lane: u32) void {
    const a_k_l: u32 = ((lane >> 4) << 3) | (lane & 7);
    const a_c_l: u32 = (lane >> 3) & 1;
    const b_k_l: u32 = lane & 15;
    const b_c_l: u32 = lane >> 4;
    inline for (0..2) |ks| {
        const k_off: u32 = @as(u32, @intCast(ks)) * 16;
        const ak = k_off + a_k_l;
        const af = ldMatrixX4(true, smA + ak * 64 + (((wm >> 3) + a_c_l) ^ ((ak >> 1) & 3)) * 16);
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
// 5. Exact Zero-Noise Quaternion RTRL (`Z_1D` & `Z_2D` BF16 Tensor-Core, C = infinity)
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
    const dr: [4]f32 = switch (comp) { 0 => .{ d0.r, d0.x, d0.y, d0.z }, 1 => .{ d0.x, -d0.r, -d0.z, d0.y }, 2 => .{ d0.y, d0.z, -d0.r, -d0.x }, else => .{ d0.z, -d0.y, d0.x, -d0.r } };
    const pr: [4]f32 = switch (comp) { 0 => .{ p0.r, -p0.x, -p0.y, -p0.z }, 1 => .{ p0.x, p0.r, -p0.z, p0.y }, 2 => .{ p0.y, p0.z, p0.r, -p0.x }, else => .{ p0.z, -p0.y, p0.x, p0.r } };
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
            tileMma32x64Bf16(&delta, sm_cur, sm_cur + 2048, wm, wn, lane);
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
            if (n_bz == 1) {
                if (r0_g < D) {
                    grad_wu_f32[@as(usize, @intCast(gw0)) + c0] += g_acc[ns][0];
                    grad_wu_f32[@as(usize, @intCast(gw0)) + c0 + 1] += g_acc[ns][1];
                }
                if (r1_g < D) {
                    grad_wu_f32[@as(usize, @intCast(gw1)) + c0] += g_acc[ns][2];
                    grad_wu_f32[@as(usize, @intCast(gw1)) + c0 + 1] += g_acc[ns][3];
                }
            } else {
                if (r0_g < D) {
                    redAddGlobalF32(gw_ptr + (gw0 + c0) * 4, g_acc[ns][0]);
                    redAddGlobalF32(gw_ptr + (gw0 + c0 + 1) * 4, g_acc[ns][1]);
                }
                if (r1_g < D) {
                    redAddGlobalF32(gw_ptr + (gw1 + c0) * 4, g_acc[ns][2]);
                    redAddGlobalF32(gw_ptr + (gw1 + c0 + 1) * 4, g_acc[ns][3]);
                }
            }
        }
    }
}

/// Backward suffix scan over `C` steps for exact 1D tile collapse: `P[b, k]` and coalesced `K_bf16[b, t, 4*k..+4]`.
export fn rtrl_q1d_prep_tile(
    noalias UG_f32: [*]addrspace(.global) const f32,
    noalias bg_f32: [*]addrspace(.global) const f32,
    noalias out_P_f32: [*]addrspace(.global) f32,
    noalias out_K_bf16: [*]addrspace(.global) u16,
    B: u32,
    C: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * qd) return;
    const b: u32 = idx / qd;
    const k: u32 = idx - b * qd;
    const d_usz: usize = D;
    const c_usz: usize = C;
    const qd_u: usize = qd;

    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd_u + k];
    const bg_y = bg_f32[2 * qd_u + k];
    const bg_z = bg_f32[3 * qd_u + k];
    const k4: usize = 4 * @as(usize, k);

    var s = Quat{ .r = 1.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var t_loc: u32 = C;
    while (t_loc > 0) {
        t_loc -= 1;
        const t: usize = @as(usize, b) * c_usz + @as(usize, t_loc);
        const ug: usize = t * (3 * d_usz);
        const m = quatCayleyMu(
            UG_f32[ug + d_usz + k] + bg_g,
            UG_f32[ug + d_usz + qd_u + k] + bg_x,
            UG_f32[ug + d_usz + 2 * qd_u + k] + bg_y,
            UG_f32[ug + d_usz + 3 * qd_u + k] + bg_z,
        );
        stQuatBf16(out_K_bf16, t * d_usz + k4, qMul(s, m.gamma));
        s = qMul(s, m.mu);
    }
    stQuat(out_P_f32, @as(usize, idx) * 4, s);
}

/// Packs planar tile-entry `dH0` (`dQ_mats` chunk 0) into `BF16` `[4*B*M, D]` so `Dpack^T @ Z2d` accumulates `conj(Z2d) * dH0`.
export fn rtrl_q2d_pack_dH0(
    noalias dQ_mats_f32: [*]addrspace(.global) const f32,
    noalias out_Dpack_bf16: [*]addrspace(.global) u16,
    B: u32,
    n_ch: u32,
    M: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * M * qd) return;
    const n: u32 = idx / qd;
    const k: u32 = idx - n * qd;
    const b: u32 = n / M;
    const m: u32 = n - b * M;
    const d_usz: usize = D;
    const qd_u: usize = qd;

    const src: usize = (@as(usize, b) * @as(usize, n_ch) * @as(usize, M) + @as(usize, m)) * d_usz + @as(usize, k);
    const dr = dQ_mats_f32[src];
    const dx = dQ_mats_f32[src + qd_u];
    const dy = dQ_mats_f32[src + 2 * qd_u];
    const dz = dQ_mats_f32[src + 3 * qd_u];

    const r0: usize = @as(usize, 4 * n) * d_usz + @as(usize, 4 * k);
    stQuatBf16(out_Dpack_bf16, r0, .{ .r = dr, .x = dx, .y = dy, .z = dz });
    stQuatBf16(out_Dpack_bf16, r0 + d_usz, .{ .r = dx, .x = -dr, .y = dz, .z = -dy });
    stQuatBf16(out_Dpack_bf16, r0 + 2 * d_usz, .{ .r = dy, .x = -dz, .y = -dr, .z = dx });
    stQuatBf16(out_Dpack_bf16, r0 + 3 * d_usz, .{ .r = dz, .x = dy, .y = -dx, .z = -dr });
}

/// Scales `dst[bh, m, d] = src[bh, m, d] * G_end[bh, m]` (`n_ch == 1` slot-wise contraction).
export fn rtrl_q2d_scale_G(
    src_f32: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    G_end_f32: [*]addrspace(.global) const f32,
    B_h: u32,
    M_h: u32,
    D_h: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B_h * M_h * D_h) return;
    dst_f32[idx] = src_f32[idx] * G_end_f32[idx / D_h];
}

/// Fused in-place 2D RTRL innovation + Rank-8 `T^{-1}` solve (`AZ_bf16 <- bf16(T^{-1}*(gamma*Xn - beta*AZ_bf16))`), `64` cols/CTA.
export fn rtrl_q2d_innov_tinv_bf16(
    noalias Tinv_f32: [*]addrspace(.global) const f32,
    noalias AZ_W_bf16: [*]addrspace(.global) u16,
    noalias Xn_bf16: [*]addrspace(.global) const u16,
    noalias gw_f32: [*]addrspace(.global) const f32,
    B: u32,
    H: u32,
    C: u32,
    ch_idx: u32,
    D: u32,
    n_ch: u32,
) callconv(.nvptx_kernel) void {
    const bh: u32 = ctaidX();
    if (bh >= B * H) return;
    const col_base: u32 = ctaidY() * 64;
    if (col_base >= D) return;
    const tid: u32 = tidX();
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const smA = smemPtrU32(&sm_r8_A);
    const smB = smemPtrU32(&sm_r8_B);
    const sm_gw = smemPtrU32(&sm_rtrl2d_gw);
    const ti_base: usize = @as(usize, bh) * @as(usize, n_ch) * 4096;
    loadRank8TinvA(smA, Tinv_f32, ti_base, tid, 0);

    if (tid < 32) {
        const gw_off: usize = (@as(usize, bh) * @as(usize, C) + @as(usize, ch_idx) * 32 + @as(usize, tid)) * 4;
        const gw = ldQuat(gw_f32, gw_off);
        const qm = quatCayleyMu(gw.r, gw.x, gw.y, gw.z);
        const sb: u32 = tid * 8;
        stSharedF32(sm_gw, sb + 0, qm.gamma.r);
        stSharedF32(sm_gw, sb + 1, qm.gamma.x);
        stSharedF32(sm_gw, sb + 2, qm.gamma.y);
        stSharedF32(sm_gw, sb + 3, qm.gamma.z);
        stSharedF32(sm_gw, sb + 4, 1.0 - qm.mu.r);
        stSharedF32(sm_gw, sb + 5, -qm.mu.x);
        stSharedF32(sm_gw, sb + 6, -qm.mu.y);
        stSharedF32(sm_gw, sb + 7, -qm.mu.z);
    }
    barSync();

    const b: u32 = bh % B;
    const d_u: usize = D;
    const az_base: usize = @as(usize, bh) * 128 * d_u;
    const az_ptr: u64 = @intFromPtr(AZ_W_bf16);
    const xn_base: usize = (@as(usize, b) * @as(usize, C) + @as(usize, ch_idx) * 32) * d_u;
    const row0: u32 = (warp & 1) * 16 + (lane >> 2);
    const row1: u32 = row0 + 8;
    const n_warp: u32 = (warp >> 1) * 8;
    const tid_g: u32 = lane & 3;

    var tile: u32 = 0;
    while (tile < 4) : (tile += 1) {
        const n_blk: u32 = col_base + tile * 16;
        if (n_blk >= D) break;
        inline for (0..2) |it| {
            const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
            const kp: u32 = idx >> 4;
            const nl: u32 = idx & 15;
            const col: u32 = n_blk + nl;
            var q0 = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
            var q1 = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
            if (col < D) {
                const t0: u32 = 2 * kp;
                const t1: u32 = t0 + 1;
                const g0 = t0 * 8;
                const g1 = t1 * 8;
                const x0 = bf16BitsToF32(Xn_bf16[xn_base + @as(usize, t0) * d_u + @as(usize, col)]);
                const x1 = bf16BitsToF32(Xn_bf16[xn_base + @as(usize, t1) * d_u + @as(usize, col)]);
                const b0 = az_base + @as(usize, t0 * 4) * d_u + @as(usize, col);
                const b1 = b0 + 4 * d_u;
                const ba0 = qMul(.{ .r = ldSharedF32(sm_gw, g0 + 4), .x = ldSharedF32(sm_gw, g0 + 5), .y = ldSharedF32(sm_gw, g0 + 6), .z = ldSharedF32(sm_gw, g0 + 7) }, .{ .r = bf16BitsToF32(AZ_W_bf16[b0]), .x = bf16BitsToF32(AZ_W_bf16[b0 + d_u]), .y = bf16BitsToF32(AZ_W_bf16[b0 + 2 * d_u]), .z = bf16BitsToF32(AZ_W_bf16[b0 + 3 * d_u]) });
                const ba1 = qMul(.{ .r = ldSharedF32(sm_gw, g1 + 4), .x = ldSharedF32(sm_gw, g1 + 5), .y = ldSharedF32(sm_gw, g1 + 6), .z = ldSharedF32(sm_gw, g1 + 7) }, .{ .r = bf16BitsToF32(AZ_W_bf16[b1]), .x = bf16BitsToF32(AZ_W_bf16[b1 + d_u]), .y = bf16BitsToF32(AZ_W_bf16[b1 + 2 * d_u]), .z = bf16BitsToF32(AZ_W_bf16[b1 + 3 * d_u]) });
                q0 = .{ .r = fmaF32(ldSharedF32(sm_gw, g0), x0, -ba0.r), .x = fmaF32(ldSharedF32(sm_gw, g0 + 1), x0, -ba0.x), .y = fmaF32(ldSharedF32(sm_gw, g0 + 2), x0, -ba0.y), .z = fmaF32(ldSharedF32(sm_gw, g0 + 3), x0, -ba0.z) };
                q1 = .{ .r = fmaF32(ldSharedF32(sm_gw, g1), x1, -ba1.r), .x = fmaF32(ldSharedF32(sm_gw, g1 + 1), x1, -ba1.x), .y = fmaF32(ldSharedF32(sm_gw, g1 + 2), x1, -ba1.y), .z = fmaF32(ldSharedF32(sm_gw, g1 + 3), x1, -ba1.z) };
            }
            packRank8B(smB, nl * 20 + kp, q0, q1);
        }
        barSync();

        const out_c = evalRank8Chunk(smA, smB, warp, lane, 0);
        const col0: u32 = n_blk + n_warp + 2 * tid_g;
        if (col0 < D) {
            inline for (0..4) |p| {
                const o0: u64 = @as(u64, az_base + @as(usize, row0 * 4 + @as(u32, @intCast(p))) * d_u + @as(usize, col0));
                const o1: u64 = @as(u64, az_base + @as(usize, row1 * 4 + @as(u32, @intCast(p))) * d_u + @as(usize, col0));
                stGlobalU32(az_ptr + o0 * 2, packBf16x2(out_c[p][0], out_c[p][1]));
                stGlobalU32(az_ptr + o1 * 2, packBf16x2(out_c[p][2], out_c[p][3]));
            }
        }
        if (tile < 3) barSync();
    }
}

/// Fused single-pass Tensor-Core 2D RTRL advance on `BF16` `Z_2D`: `Z2d[bh] <- bf16(G_end[bh]*Z2d[bh] + A_end[bh]^T @ W_rtrl_bf16[bh])`.
export fn rtrl_q2d_fused_advance(
    noalias A_end_f32: [*]addrspace(.global) const f32,
    noalias W_rtrl_bf16: [*]addrspace(.global) const u16,
    noalias G_end_f32: [*]addrspace(.global) const f32,
    noalias z2d_bf16: [*]addrspace(.global) u16,
    n_ch: u32,
    ch_idx: u32,
    M_h: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const col_blk: u32 = ctaidX() * 64;
    const row_blk: u32 = ctaidY() * 32;
    const bh: u32 = ctaidZ();
    const tid: u32 = tidX();
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const wm: u32 = (warp >> 1) * 16;
    const wn: u32 = (warp & 1) * 32;
    const grp: u32 = lane >> 2;
    const tid_g: u32 = lane & 3;
    const r0_loc: u32 = wm + grp;
    const r1_loc: u32 = r0_loc + 8;
    const r0_g: u32 = row_blk + r0_loc;
    const r1_g: u32 = row_blk + r1_loc;

    const d4_u: u64 = 4 * @as(u64, D);
    const mh_u: u64 = M_h;
    const Z_ptr: u64 = @intFromPtr(z2d_bf16) + @as(u64, bh) * mh_u * d4_u * 2;
    const ge_base: usize = (@as(usize, bh) * @as(usize, n_ch) + @as(usize, ch_idx)) * @as(usize, M_h);
    const g_end0: f32 = if (r0_g < M_h) G_end_f32[ge_base + @as(usize, r0_g)] else 0.0;
    const g_end1: f32 = if (r1_g < M_h) G_end_f32[ge_base + @as(usize, r1_g)] else 0.0;

    const smA: u32 = smemPtrU32(&sm_rtrl2d_buf);
    const smB: u32 = smA + 2048;
    const sm_z: u32 = smA + 6144;
    const ar_l: u32 = tid >> 2;
    const ac_l: u32 = tid & 3;
    const ae_base: usize = (@as(usize, bh) * @as(usize, n_ch) * 32 + @as(usize, ar_l)) * @as(usize, M_h);
    var av: [4]u32 = undefined;
    inline for (0..4) |p| {
        const m0 = row_blk + ac_l * 8 + @as(u32, @intCast(p)) * 2;
        const v0: f32 = if (m0 < M_h) A_end_f32[ae_base + m0] else 0.0;
        const v1: f32 = if (m0 + 1 < M_h) A_end_f32[ae_base + m0 + 1] else 0.0;
        av[p] = packBf16x2(v0, v1);
    }
    stSharedV4U32(smA + ar_l * 64 + (ac_l ^ ((ar_l >> 1) & 3)) * 16, av);

    const w_ptr: u64 = @intFromPtr(W_rtrl_bf16) + @as(u64, bh) * 32 * d4_u * 2;
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const wr: u32 = idx >> 3;
        const wc: u32 = idx & 7;
        cpAsync16(smB + wr * 128 + (wc ^ (wr & 7)) * 16, w_ptr + (@as(u64, wr) * d4_u + @as(u64, col_blk + wc * 8)) * 2, 16);
    }
    loadZTileAsync(sm_z, Z_ptr, row_blk, col_blk, M_h, 4 * D, d4_u, tid);
    cpAsyncCommit();
    cpAsyncWait(0);
    barSync();

    var delta: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    tileMma32x64Bf16(&delta, smA, smB, wm, wn, lane);

    inline for (0..4) |ns| {
        const cu: u32 = (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g;
        const sz0 = smZAddrU32(sm_z, r0_loc, cu);
        const sz1 = smZAddrU32(sm_z, r1_loc, cu);
        const z0 = unpackBf16x2(ldSharedU32Byte(sz0));
        const z1 = unpackBf16x2(ldSharedU32Byte(sz1));
        stSharedU32Byte(sz0, packBf16x2(fmaF32(g_end0, z0[0], delta[ns][0]), fmaF32(g_end0, z0[1], delta[ns][1])));
        stSharedU32Byte(sz1, packBf16x2(fmaF32(g_end1, z1[0], delta[ns][2]), fmaF32(g_end1, z1[1], delta[ns][3])));
    }
    barSync();
    storeZTileV4(sm_z, Z_ptr, row_blk, col_blk, M_h, 4 * D, d4_u, tid);
}

// =============================================================================
// 6. Resolvent Muon NS-5 & Factored Resolvent Adam (10 kernels, zero clamps)
// =============================================================================

export fn grad_norm_partial_sq(
    noalias grad_f32: [*]addrspace(.global) const f32,
    noalias out_partial_sq_f32: [*]addrspace(.global) f32,
    n_total: u32,
    inv_tokens: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const stride: usize = @as(usize, gridDimX()) * 256;
    const n4: usize = @as(usize, n_total) >> 2;
    var iv: usize = @as(usize, ctaidX()) * 256 + @as(usize, tid);
    var sq: f32 = 0.0;
    while (iv < n4) : (iv += stride) {
        const q = ldQuat(grad_f32, iv * 4);
        const g0 = q.r * inv_tokens;
        const g1 = q.x * inv_tokens;
        const g2 = q.y * inv_tokens;
        const g3 = q.z * inv_tokens;
        sq = fmaF32(g0, g0, fmaF32(g1, g1, fmaF32(g2, g2, fmaF32(g3, g3, sq))));
    }
    const sm_ptr = smemPtrU32(&sm_rms_warps);
    const w_sum = warpSumF32(sq);
    if (lane == 0) stSharedF32(sm_ptr, warp, w_sum);
    barSync();
    if (warp == 0) {
        const cta_sum = warpSumF32(if (lane < 8) ldSharedF32(sm_ptr, lane) else 0.0);
        if (lane == 0) out_partial_sq_f32[ctaidX()] = cta_sum;
    }
}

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
    scale_and_norm_f32: [*]addrspace(.global) const f32,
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
    const s = scale_and_norm_f32[0];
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

export fn resolvent_adam_col_stats(
    grad_f32: [*]addrspace(.global) const f32,
    scale_and_norm_f32: [*]addrspace(.global) const f32,
    c_state: [*]addrspace(.global) f32,
    D: u32,
    beta2: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const j = ctaidX() * 32 + lane;
    const s = scale_and_norm_f32[0];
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

export fn resolvent_adam_col_mean(
    c_state: [*]addrspace(.global) const f32,
    out_inv_mean_c: [*]addrspace(.global) f32,
    D: u32,
    inv_D: f32,
    sigma0_sq: f32,
) callconv(.nvptx_kernel) void {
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
    noalias scale_and_norm_f32: [*]addrspace(.global) const f32,
    noalias mat_offs: [*]addrspace(.global) const u64,
    noalias out_X_f32: [*]addrspace(.global) f32,
    noalias out_part_sq: [*]addrspace(.global) f32,
    mat_elems: u32,
    beta1: f32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const s = scale_and_norm_f32[0];
    const src_base: usize = @intCast(mat_offs[mat]);
    const dst_base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const n4: u32 = mat_elems >> 2;
    const stride: u32 = 16 * 256;
    const one_m_b: f32 = 1.0 - beta1;
    var iv: u32 = blk * 256 + tid;
    var acc: f32 = 0.0;
    while (iv < n4) : (iv += stride) {
        const sidx = src_base + @as(usize, iv) * 4;
        const didx = dst_base + @as(usize, iv) * 4;
        const gq = ldQuat(grad_f32, sidx);
        const mq = ldQuat(m_f32, sidx);
        const g0 = gq.r * s;
        const g1 = gq.x * s;
        const g2 = gq.y * s;
        const g3 = gq.z * s;
        const m_new = Quat{ .r = fmaF32(beta1, mq.r, one_m_b * g0), .x = fmaF32(beta1, mq.x, one_m_b * g1), .y = fmaF32(beta1, mq.y, one_m_b * g2), .z = fmaF32(beta1, mq.z, one_m_b * g3) };
        const b_new = Quat{ .r = fmaF32(beta1, m_new.r, one_m_b * g0), .x = fmaF32(beta1, m_new.x, one_m_b * g1), .y = fmaF32(beta1, m_new.y, one_m_b * g2), .z = fmaF32(beta1, m_new.z, one_m_b * g3) };
        stQuat(m_f32, sidx, m_new);
        stQuat(out_X_f32, didx, b_new);
        acc = fmaF32(b_new.r, b_new.r, fmaF32(b_new.x, b_new.x, fmaF32(b_new.y, b_new.y, fmaF32(b_new.z, b_new.z, acc))));
    }
    const sm = smemPtrU32(&sm_muon_sq);
    const ws = warpSumF32(acc);
    if (lane == 0) stSharedF32(sm, warp, ws);
    barSync();
    if (tid == 0) {
        var tot: f32 = 0.0;
        inline for (0..8) |w| tot += ldSharedF32(sm, @as(u32, @intCast(w)));
        out_part_sq[@as(usize, mat) * 16 + @as(usize, blk)] = tot;
    }
}

export fn muon_norm_to_f16(
    noalias X_f32: [*]addrspace(.global) const f32,
    noalias part_sq: [*]addrspace(.global) const f32,
    noalias out_X_f16: [*]addrspace(.global) u16,
    mat_elems: u32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    var tot: f32 = 0.0;
    const pbase: usize = @as(usize, mat) * 16;
    inline for (0..16) |k| tot += part_sq[pbase + k];
    const inv_n = rsqrtExactF32(tot * (1.02 * 1.02) + 1.0e-12);
    const base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const n4: u32 = mat_elems >> 2;
    const stride: u32 = 16 * 256;
    var iv: u32 = blk * 256 + tid;
    while (iv < n4) : (iv += stride) {
        const idx = base + @as(usize, iv) * 4;
        const q = ldQuat(X_f32, idx);
        stGlobalV2U32(@intFromPtr(out_X_f16 + idx), packF16x2(q.r * inv_n, q.x * inv_n), packF16x2(q.y * inv_n, q.z * inv_n));
    }
}

inline fn syrkLoadTile(sm_base: u32, U_base: u64, row_blk: u32, k_blk: u32, R: u32, K: u32, tid: u32) void {
    const k_u: u64 = K;
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 256;
        const r: u32 = idx >> 2;
        const c: u32 = idx & 3;
        const gr: u32 = row_blk + r;
        const gk: u32 = k_blk + c * 8;
        const valid = (gr < R) and (gk < K);
        cpAsync16(sm_base + r * 64 + (c ^ ((r >> 1) & 3)) * 16, U_base + (@as(u64, if (valid) gr else 0) * k_u + @as(u64, if (valid) gk else 0)) * 2, if (valid) 16 else 0);
    }
}

/// Batched FP16-FP16 symmetric SYRK: `C[m] = alpha*(U[m]*U[m]^T) + beta*D_sym[m] + diag_add*I`.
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
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const r_u: u64 = R;
    const k_u: u64 = K;
    const U_base: u64 = @intFromPtr(U_f16) + mat * r_u * k_u * 2;
    const C_base: u64 = @intFromPtr(C_f16) + mat * r_u * r_u * 2;
    const row_blk: u32 = bi * 128;
    const col_blk: u32 = bj * 128;
    const is_diag: bool = (bi == bj);
    const wm: u32 = (warp >> 1) * 32;
    const wn: u32 = (warp & 1) * 64;
    var acc: [2][8][2]u32 = @splat(@splat(.{ 0, 0 }));
    const sm_root: u32 = smemPtrU32(&sm_tc_buf);
    const n_k_tiles: u32 = (K + 31) >> 5;

    if (n_k_tiles > 0) {
        syrkLoadTile(sm_root, U_base, row_blk, 0, R, K, tid);
        if (!is_diag) syrkLoadTile(sm_root + 8192, U_base, col_blk, 0, R, K, tid);
        cpAsyncCommit();
    }
    const a_row_l: u32 = lane & 15;
    const a_c_l: u32 = lane >> 4;
    const b_row_l: u32 = ((lane >> 4) << 3) | (lane & 7);
    const b_c_l: u32 = (lane >> 3) & 1;

    var kt: u32 = 0;
    while (kt < n_k_tiles) : (kt += 1) {
        const smA_cur: u32 = sm_root + (kt & 1) * 16384;
        const smB_cur: u32 = if (is_diag) smA_cur else (smA_cur + 8192);
        if (kt + 1 < n_k_tiles) {
            const smA_nxt: u32 = sm_root + ((kt & 1) ^ 1) * 16384;
            syrkLoadTile(smA_nxt, U_base, row_blk, (kt + 1) * 32, R, K, tid);
            if (!is_diag) syrkLoadTile(smA_nxt + 8192, U_base, col_blk, (kt + 1) * 32, R, K, tid);
            cpAsyncCommit();
            cpAsyncWait(1);
        } else cpAsyncWait(0);
        barSync();
        inline for (0..2) |ks| {
            const cb: u32 = @as(u32, @intCast(ks)) * 2;
            var af: [2][4]u32 = undefined;
            inline for (0..2) |ms| {
                const ar = wm + @as(u32, @intCast(ms)) * 16 + a_row_l;
                af[ms] = ldMatrixX4(false, smA_cur + ar * 64 + ((cb + a_c_l) ^ ((ar >> 1) & 3)) * 16);
            }
            inline for (0..4) |np| {
                const br = wn + @as(u32, @intCast(np)) * 16 + b_row_l;
                const bf = ldMatrixX4(false, smB_cur + br * 64 + ((cb + b_c_l) ^ ((br >> 1) & 3)) * 16);
                inline for (0..2) |ms| {
                    mmaM16N8K16F16(&acc[ms][np * 2], af[ms], bf[0], bf[1]);
                    mmaM16N8K16F16(&acc[ms][np * 2 + 1], af[ms], bf[2], bf[3]);
                }
            }
        }
        barSync();
    }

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
                stSharedU32Byte(sm_root + rl * 256 + ((c0_l >> 3) ^ (rl & 7)) * 16 + (c0_l & 7) * 2, packF16x2(v[0], v[1]));
            }
        }
    }
    barSync();
    inline for (0..8) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 256;
        const r: u32 = idx >> 4;
        const ch: u32 = idx & 15;
        const gr: u32 = row_blk + r;
        const gc: u32 = col_blk + ch * 8;
        if (gr < R and gc < R) stGlobalV4U32(C_base + (@as(u64, gr) * r_u + @as(u64, gc)) * 2, ldSharedV4U32(sm_root + r * 256 + (ch ^ (r & 7)) * 16));
    }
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
                    const a0 = sm_root + sr0 * 256 + (chs ^ (sr0 & 7)) * 16 + ins * 2;
                    const a1 = sm_root + sr1 * 256 + (chs ^ (sr1 & 7)) * 16 + ins * 2;
                    v4[p] = @as(u32, ldSharedU16(a0)) | (@as(u32, ldSharedU16(a1)) << 16);
                }
                stGlobalV4U32(C_base + (@as(u64, gr) * r_u + @as(u64, gc)) * 2, v4);
            }
        }
    }
}

export fn muon_apply_update(
    noalias W_f32: [*]addrspace(.global) f32,
    noalias W_bf16: [*]addrspace(.global) u16,
    noalias mat_offs: [*]addrspace(.global) const u64,
    noalias mat_mults: [*]addrspace(.global) const f32,
    noalias X_f16: [*]addrspace(.global) const u16,
    mat_elems: u32,
    lr_muon: f32,
    lr_wd: f32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    const dst_base: usize = @intCast(mat_offs[mat]);
    const mult = mat_mults[mat];
    const lm = lr_muon * mult;
    const lw = lr_wd * mult;
    const src_base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const n4: u32 = mat_elems >> 2;
    const stride: u32 = 16 * 256;
    var iv: u32 = blk * 256 + tid;
    while (iv < n4) : (iv += stride) {
        const didx = dst_base + @as(usize, iv) * 4;
        const sidx = src_base + @as(usize, iv) * 4;
        const w = ldQuat(W_f32, didx);
        const xr = ldGlobalV2U32(@intFromPtr(X_f16 + sidx));
        const x01 = unpackF16x2(xr[0]);
        const x23 = unpackF16x2(xr[1]);
        const wn = Quat{
            .r = fmaF32(-lm, x01[0], fmaF32(-lw, w.r, w.r)),
            .x = fmaF32(-lm, x01[1], fmaF32(-lw, w.x, w.x)),
            .y = fmaF32(-lm, x23[0], fmaF32(-lw, w.y, w.y)),
            .z = fmaF32(-lm, x23[1], fmaF32(-lw, w.z, w.z)),
        };
        stQuat(W_f32, didx, wn);
        stQuatBf16(W_bf16, didx, wn);
    }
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
    scale_and_norm_f32: [*]addrspace(.global) const f32,
    n_emb: u32,
    n_decay: u32,
    n_bias: u32,
    D: u32,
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
    if (tid_g >= n_emb + n_bias) return;
    const s = scale_and_norm_f32[0];
    if (tid_g < n_emb) {
        const idx = tid_g;
        const g = grad_f32[idx] * s;
        grad_f32[idx] = 0.0;
        const m_new = fmaF32(beta1, m_f32[idx], (1.0 - beta1) * g);
        m_f32[idx] = m_new;
        const row = idx / D;
        const j = idx - row * D;
        const v = r_state[row] * (c_state[j] * inv_mean_c[0]);
        const step = m_new * rsqrtExactF32(fmaF32(m_new, m_new, v + sigma0_sq));
        const lr_e_eff = lr_e * emb_mult;
        var w = W_f32[idx];
        w = fmaF32(-lr_e_eff * wd, w, w);
        w = fmaF32(-lr_e_eff, step, w);
        W_f32[idx] = w;
        W_bf16[idx] = f32ToBf16Bits(w);
    } else {
        const b = tid_g - n_emb;
        const idx = n_decay + b;
        const g = grad_f32[idx] * s;
        grad_f32[idx] = 0.0;
        const m_new = fmaF32(beta1, m_f32[idx], (1.0 - beta1) * g);
        m_f32[idx] = m_new;
        const v = fmaF32(beta2, vb_state[b], (1.0 - beta2) * (g * g));
        vb_state[b] = v;
        const step = m_new * rsqrtExactF32(fmaF32(m_new, m_new, v + sigma0_sq));
        const lr_b_eff = lr_b * layer_mults[b / D];
        W_f32[idx] = fmaF32(-lr_b_eff, step, W_f32[idx]);
    }
}
