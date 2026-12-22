//! Canonical Pure-Zig `nvptx64-cuda` Kernel Suite (`40` kernels — zero dead ablations).
//!
//!   - Common (9):     f32_to_bf16, embed_rms_norm_fwd_bf16, embed_grad_tile_f32,
//!                     residual_add_rms_norm_fwd_bf16, rms_norm_bwd_add_f32,
//!                     reduce_rows_add_f32, softmax_ce_fwd_bwd, quat_readout_{fwd,bwd}.
//!   - 1D Cayley (6):  quat_1d_{fwd,bwd}_{pass1,interchunk,emit}.
//!   - 2D WY (8):      q2d_prep_fwd_wy, q2d_build_T_inv_L_and_QA, q2d_tinv_rank8_mma,
//!                     q2d_expand_M_to_A256, q2d_elem_op, q2d_planar_interleave,
//!                     q2d_mask_dQA_dAA, q2d_chunk_prep_bwd.
//!   - RTRL (6):       bf16_to_f32, rtrl_q1d_{grad_add,prep_tile,mul_P}, rtrl_q2d_{pack_dH0,beta_innov}.
//!   - Optimizer (11): grad_norm_partial_sq, finalize_step_telemetry, resolvent_adam_*, muon_*.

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
    return asm ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 31, 0xffffffff;" : [ret] "=f" (-> f32) : [v] "f" (val), [m] "r" (mask));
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
    const addr = @intFromPtr(ptr + off);
    var r: f32 = undefined;
    var x: f32 = undefined;
    var y: f32 = undefined;
    var z: f32 = undefined;
    asm volatile ("ld.global.v4.f32 {%[r], %[x], %[y], %[z]}, [%[a]];"
        : [r] "=f" (r),
          [x] "=f" (x),
          [y] "=f" (y),
          [z] "=f" (z),
        : [a] "l" (addr),
    );
    return .{ .r = r, .x = x, .y = y, .z = z };
}
inline fn stQuat(ptr: [*]addrspace(.global) f32, off: usize, q: Quat) void {
    const addr = @intFromPtr(ptr + off);
    asm volatile ("st.global.v4.f32 [%[a]], {%[r], %[x], %[y], %[z]};"
        :
        : [a] "l" (addr),
          [r] "f" (q.r),
          [x] "f" (q.x),
          [y] "f" (q.y),
          [z] "f" (q.z),
    );
}
inline fn stQuatBf16(ptr: [*]addrspace(.global) u16, off: usize, q: Quat) void {
    const addr = @intFromPtr(ptr + off);
    const p0: u32 = asm ("cvt.rn.bf16x2.f32 %[ret], %[hi], %[lo];"
        : [ret] "=r" (-> u32),
        : [hi] "f" (q.x),
          [lo] "f" (q.r),
    );
    const p1: u32 = asm ("cvt.rn.bf16x2.f32 %[ret], %[hi], %[lo];"
        : [ret] "=r" (-> u32),
        : [hi] "f" (q.z),
          [lo] "f" (q.y),
    );
    asm volatile ("st.global.v2.u32 [%[a]], {%[p0], %[p1]};"
        :
        : [a] "l" (addr),
          [p0] "r" (p0),
          [p1] "r" (p1),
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
// 1. Common Kernels (7)
// =============================================================================

export fn f32_to_bf16(
    src_f32: [*]addrspace(.global) const f32,
    dst_bf16: [*]addrspace(.global) u16,
    n: u32,
) callconv(.nvptx_kernel) void {
    const idx: usize = @as(usize, ctaidX()) * @as(usize, blockDimX()) + @as(usize, tidX());
    if (idx < @as(usize, n)) dst_bf16[idx] = f32ToBf16Bits(src_f32[idx]);
}

inline fn embedRmsUnrolled(
    comptime K: usize,
    E_f32: [*]addrspace(.global) const f32,
    out_X0_f32: [*]addrspace(.global) f32,
    out_Xn0_bf16: [*]addrspace(.global) u16,
    out_rstd0_f32: [*]addrspace(.global) f32,
    bt: u32,
    lane: u32,
    row_off: usize,
    e_off: usize,
    valid: bool,
) void {
    var rx: [K]f32 = undefined;
    var sq_sum: f32 = 0.0;
    inline for (0..K) |k| {
        const d: usize = @as(usize, lane) + k * 32;
        const x: f32 = if (valid) E_f32[e_off + d] else 0.0;
        rx[k] = x;
        out_X0_f32[row_off + d] = x;
        sq_sum = fmaF32(x, x, sq_sum);
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / @as(f32, @floatFromInt(K * 32)), 1.0e-6));
    if (lane == 0) out_rstd0_f32[bt] = rstd;
    inline for (0..K) |k| out_Xn0_bf16[row_off + @as(usize, lane) + k * 32] = f32ToBf16Bits(rx[k] * rstd);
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

    if (D == 256) {
        embedRmsUnrolled(8, E_f32, out_X0_f32, out_Xn0_bf16, out_rstd0_f32, bt, lane, row_off, e_off, valid);
    } else if (D == 512) {
        embedRmsUnrolled(16, E_f32, out_X0_f32, out_Xn0_bf16, out_rstd0_f32, bt, lane, row_off, e_off, valid);
    } else {
        var sq_sum: f32 = 0.0;
        var d: u32 = lane;
        while (d < D) : (d += 32) {
            const x: f32 = if (valid) E_f32[e_off + @as(usize, d)] else 0.0;
            out_X0_f32[row_off + @as(usize, d)] = x;
            sq_sum = fmaF32(x, x, sq_sum);
        }
        const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
        if (lane == 0) out_rstd0_f32[bt] = rstd;
        d = lane;
        while (d < D) : (d += 32) {
            const x: f32 = if (valid) E_f32[e_off + @as(usize, d)] else 0.0;
            out_Xn0_bf16[row_off + @as(usize, d)] = f32ToBf16Bits(x * rstd);
        }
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

inline fn resRmsUnrolled(
    comptime K: usize,
    X_prev_f32: [*]addrspace(.global) const f32,
    proj_f32: [*]addrspace(.global) const f32,
    out_X_next_f32: [*]addrspace(.global) f32,
    out_Xn_next_bf16: [*]addrspace(.global) u16,
    out_rstd_next_f32: [*]addrspace(.global) f32,
    bt: u32,
    lane: u32,
    row_off: usize,
) void {
    var rx: [K]f32 = undefined;
    var sq_sum: f32 = 0.0;
    inline for (0..K) |k| {
        const idx = row_off + @as(usize, lane) + k * 32;
        const x = X_prev_f32[idx] + proj_f32[idx];
        rx[k] = x;
        out_X_next_f32[idx] = x;
        sq_sum = fmaF32(x, x, sq_sum);
    }
    const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / @as(f32, @floatFromInt(K * 32)), 1.0e-6));
    if (lane == 0) out_rstd_next_f32[bt] = rstd;
    inline for (0..K) |k| out_Xn_next_bf16[row_off + @as(usize, lane) + k * 32] = f32ToBf16Bits(rx[k] * rstd);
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
        resRmsUnrolled(8, X_prev_f32, proj_f32, out_X_next_f32, out_Xn_next_bf16, out_rstd_next_f32, bt, lane, row_off);
    } else if (D == 512) {
        resRmsUnrolled(16, X_prev_f32, proj_f32, out_X_next_f32, out_Xn_next_bf16, out_rstd_next_f32, bt, lane, row_off);
    } else {
        var sq_sum: f32 = 0.0;
        var d: u32 = lane;
        while (d < D) : (d += 32) {
            const idx = row_off + @as(usize, d);
            const x = X_prev_f32[idx] + proj_f32[idx];
            out_X_next_f32[idx] = x;
            sq_sum = fmaF32(x, x, sq_sum);
        }
        const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
        if (lane == 0) out_rstd_next_f32[bt] = rstd;
        d = lane;
        while (d < D) : (d += 32) {
            const idx = row_off + @as(usize, d);
            out_Xn_next_bf16[idx] = f32ToBf16Bits(out_X_next_f32[idx] * rstd);
        }
    }
}

inline fn rmsBwdUnrolled(
    comptime K: usize,
    dX_norm_f32: [*]addrspace(.global) const f32,
    X_f32: [*]addrspace(.global) const f32,
    inout_dX_f32: [*]addrspace(.global) f32,
    out_dX_bf16: ?[*]addrspace(.global) u16,
    lane: u32,
    row_off: usize,
    rstd: f32,
    add_residual: u32,
    emit_bf16: u32,
) void {
    var rg: [K]f32 = undefined;
    var rxh: [K]f32 = undefined;
    var gx_sum: f32 = 0.0;
    inline for (0..K) |k| {
        const idx = row_off + @as(usize, lane) + k * 32;
        rg[k] = dX_norm_f32[idx];
        rxh[k] = X_f32[idx] * rstd;
        gx_sum = fmaF32(rg[k], rxh[k], gx_sum);
    }
    const mean_gx = warpSumF32(gx_sum) * (1.0 / @as(f32, @floatFromInt(K * 32)));
    inline for (0..K) |k| {
        const idx = row_off + @as(usize, lane) + k * 32;
        var dx = rstd * fmaF32(-rxh[k], mean_gx, rg[k]);
        if (add_residual != 0) dx += inout_dX_f32[idx];
        inout_dX_f32[idx] = dx;
        if (emit_bf16 != 0) {
            if (out_dX_bf16) |ob| ob[idx] = f32ToBf16Bits(dx);
        }
    }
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
        rmsBwdUnrolled(8, dX_norm_f32, X_f32, inout_dX_f32, out_dX_bf16, lane, row_off, rstd, add_residual, emit_bf16);
    } else if (D == 512) {
        rmsBwdUnrolled(16, dX_norm_f32, X_f32, inout_dX_f32, out_dX_bf16, lane, row_off, rstd, add_residual, emit_bf16);
    } else {
        var gx_sum: f32 = 0.0;
        var d: u32 = lane;
        while (d < D) : (d += 32) {
            const idx = row_off + @as(usize, d);
            gx_sum = fmaF32(dX_norm_f32[idx], X_f32[idx] * rstd, gx_sum);
        }
        const mean_gx = warpSumF32(gx_sum) * rcpExactF32(@as(f32, @floatFromInt(D)));
        d = lane;
        while (d < D) : (d += 32) {
            const idx = row_off + @as(usize, d);
            const x_hat = X_f32[idx] * rstd;
            var dx = rstd * fmaF32(-x_hat, mean_gx, dX_norm_f32[idx]);
            if (add_residual != 0) dx += inout_dX_f32[idx];
            inout_dX_f32[idx] = dx;
            if (emit_bf16 != 0) {
                if (out_dX_bf16) |ob| ob[idx] = f32ToBf16Bits(dx);
            }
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
// 3. 2D Quaternion Householder Compact WY (`C = 32`) Kernels (7)
// =============================================================================

var sm_q2d_ti: [8256]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_dec: [128]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_c: [1024]f32 align(16) addrspace(.shared) = undefined;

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
    const d_off: usize = 2 * @as(usize, D) + 2 * @as(usize, hm) + 4 * @as(usize, H) + h_u;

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
    }

    if (lane == 0) {
        out_a_rstd[th] = a_rstd;
        out_q_rstd[th] = q_rstd;
        const t4 = @as(usize, th) * 4;
        stQuat(out_gw, t4, gw);
        stQuat(out_beta, t4, bt);
        out_d[th] = P_f32[p_base + d_off] + b_g_f32[4 * @as(usize, H) + h_u];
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
    const sm_dec = smemPtrU32(&sm_q2d_dec);
    const t_off: u32 = 0;
    const ti_off: u32 = 4128;

    if (tid < 32) {
        const dv = d_f32[t0 + @as(usize, tid)];
        stSharedF32(sm_dec, tid, rcpExactF32(fmaF32(dv, dv, 1.0)));
    }
    barSync();
    if (tid < 32) {
        var gp: f32 = 1.0;
        var s: u32 = 0;
        while (s <= tid) : (s += 1) gp *= ldSharedF32(sm_dec, s);
        var ep: f32 = 1.0;
        s = tid + 1;
        while (s < 32) : (s += 1) ep *= ldSharedF32(sm_dec, s);
        stSharedF32(sm_dec, 32 + tid, gp);
        stSharedF32(sm_dec, 64 + tid, ep);
        if (tid == 31) out_G_end[ch] = gp;
    }
    barSync();

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        var aa: f32 = 0.0;
        var qa: f32 = 0.0;
        if (i >= j) {
            var d_ij: f32 = 1.0;
            var s: u32 = j + 1;
            while (s <= i) : (s += 1) d_ij *= ldSharedF32(sm_dec, s);
            const ai_base = (t0 + @as(usize, i)) * m_usz;
            const aj_base = (t0 + @as(usize, j)) * m_usz;
            var k: u32 = 0;
            while (k < M) : (k += 1) {
                const aj = A_f32[aj_base + k];
                qa = fmaF32(Q_f32[ai_base + k], aj, qa);
                if (i > j) aa = fmaF32(A_f32[ai_base + k], aj, aa);
            }
            qa *= d_ij;
            aa *= d_ij;
        }
        const out_idx = @as(usize, ch) * 1024 + @as(usize, i) * 32 + @as(usize, j);
        out_QA_tril_f32[out_idx] = if (i >= j) qa else 0.0;
        out_AA_strict_f32[out_idx] = if (i > j) aa else 0.0;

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

    var idx: u32 = tid;
    const n_m: u32 = 32 * M;
    while (idx < n_m) : (idx += 256) {
        const i: u32 = idx / M;
        const m: u32 = idx - i * M;
        const ti: usize = t0 + @as(usize, i);
        const gm = ldSharedF32(sm_dec, 32 + i);
        const em = ldSharedF32(sm_dec, 64 + i);
        const am = A_f32[ti * m_usz + @as(usize, m)];
        const qm = Q_f32[ti * m_usz + @as(usize, m)];
        const ga = gm * am;
        out_A_init[ti * m_usz + @as(usize, m)] = ga;
        out_A_end[ti * m_usz + @as(usize, m)] = em * am;
        out_Q_init[ti * m_usz + @as(usize, m)] = gm * qm;
        if (out_A_sc) |asc| {
            const bt = ldQuat(beta_f32, ti * 4);
            const asc_base: usize = ti * 4 * m_usz + @as(usize, m);
            asc[asc_base] = bt.r * ga;
            asc[asc_base + m_usz] = bt.x * ga;
            asc[asc_base + 2 * m_usz] = bt.y * ga;
            asc[asc_base + 3 * m_usz] = bt.z * ga;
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
    return asm ("cvt.rn.bf16x2.f32 %[ret], %[hi], %[lo];"
        : [ret] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

inline fn mmaM16N8K16Bf16(d: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = d[0];
    var d1 = d[1];
    var d2 = d[2];
    var d3 = d[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " ++
            "{%[d0], %[d1], %[d2], %[d3]}, " ++
            "{%[a0], %[a1], %[a2], %[a3]}, " ++
            "{%[b0], %[b1]}, " ++
            "{%[c0], %[c1], %[c2], %[c3]};"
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

    // 1. Cooperative load & Rank-8 bf16x2 pack of A (512 pairs / 128 threads = 4 iters)
    inline for (0..4) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const i: u32 = idx >> 4;
        const jp: u32 = idx & 15;
        const j0: usize = @as(usize, jp) * 2;
        const j1: usize = j0 + 1;
        var r0: f32 = undefined;
        var x0: f32 = undefined;
        var y0: f32 = undefined;
        var z0: f32 = undefined;
        var r1: f32 = undefined;
        var x1: f32 = undefined;
        var y1: f32 = undefined;
        var z1: f32 = undefined;
        if (is_conj_t == 0) {
            const o0 = ti_base + @as(usize, i) * 32 + j0;
            r0 = Tinv_f32[o0];
            r1 = Tinv_f32[o0 + 1];
            x0 = Tinv_f32[o0 + 1024];
            x1 = Tinv_f32[o0 + 1025];
            y0 = Tinv_f32[o0 + 2048];
            y1 = Tinv_f32[o0 + 2049];
            z0 = Tinv_f32[o0 + 3072];
            z1 = Tinv_f32[o0 + 3073];
        } else {
            const o0 = ti_base + j0 * 32 + @as(usize, i);
            const o1 = ti_base + j1 * 32 + @as(usize, i);
            r0 = Tinv_f32[o0];
            r1 = Tinv_f32[o1];
            x0 = -Tinv_f32[o0 + 1024];
            x1 = -Tinv_f32[o1 + 1024];
            y0 = -Tinv_f32[o0 + 2048];
            y1 = -Tinv_f32[o1 + 2048];
            z0 = -Tinv_f32[o0 + 3072];
            z1 = -Tinv_f32[o1 + 3072];
        }
        const dst_a = i * 20 + jp;
        stSharedU32(smA, 0 * 640 + dst_a, packBf16x2(r0 + x0, r1 + x1));
        stSharedU32(smA, 1 * 640 + dst_a, packBf16x2(z0 - y0, z1 - y1));
        stSharedU32(smA, 2 * 640 + dst_a, packBf16x2(r0 - x0, r1 - x1));
        stSharedU32(smA, 3 * 640 + dst_a, packBf16x2(y0 + z0, y1 + z1));
        stSharedU32(smA, 4 * 640 + dst_a, packBf16x2(x0 + z0, x1 + z1));
        stSharedU32(smA, 5 * 640 + dst_a, packBf16x2(x0 - z0, x1 - z1));
        stSharedU32(smA, 6 * 640 + dst_a, packBf16x2(r0 + y0, r1 + y1));
        stSharedU32(smA, 7 * 640 + dst_a, packBf16x2(r0 - y0, r1 - y1));
    }

    // 2. Cooperative load & Rank-8 bf16x2 pack of B (256 pairs / 128 threads = 2 iters)
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const kp: u32 = idx >> 4;
        const nl: u32 = idx & 15;
        const col = n_blk + nl;
        var br0: f32 = 0.0;
        var bx0: f32 = 0.0;
        var by0: f32 = 0.0;
        var bz0: f32 = 0.0;
        var br1: f32 = 0.0;
        var bx1: f32 = 0.0;
        var by1: f32 = 0.0;
        var bz1: f32 = 0.0;
        if (col < N) {
            const b0 = x_base + @as(usize, (2 * kp) * 4) * n_u + @as(usize, col);
            const b1 = b0 + 4 * n_u;
            br0 = X_f32[b0];
            bx0 = X_f32[b0 + n_u];
            by0 = X_f32[b0 + 2 * n_u];
            bz0 = X_f32[b0 + 3 * n_u];
            br1 = X_f32[b1];
            bx1 = X_f32[b1 + n_u];
            by1 = X_f32[b1 + 2 * n_u];
            bz1 = X_f32[b1 + 3 * n_u];
        }
        const dst_b = nl * 20 + kp;
        stSharedU32(smB, 0 * 320 + dst_b, packBf16x2(br0 + bx0, br1 + bx1));
        stSharedU32(smB, 1 * 320 + dst_b, packBf16x2(by0 - bz0, by1 - bz1));
        stSharedU32(smB, 2 * 320 + dst_b, packBf16x2(by0 + bz0, by1 + bz1));
        stSharedU32(smB, 3 * 320 + dst_b, packBf16x2(br0 - bx0, br1 - bx1));
        stSharedU32(smB, 4 * 320 + dst_b, packBf16x2(bx0 + by0, bx1 + by1));
        stSharedU32(smB, 5 * 320 + dst_b, packBf16x2(bx0 - by0, bx1 - by1));
        stSharedU32(smB, 6 * 320 + dst_b, packBf16x2(br0 - bz0, br1 - bz1));
        stSharedU32(smB, 7 * 320 + dst_b, packBf16x2(br0 + bz0, br1 + bz1));
    }
    barSync();

    // 3. 4 warps = 2 m_blk (0, 1) x 2 n_warp (0, 8)
    const warp = tid >> 5;
    const lane = tid & 31;
    const m_blk: u32 = warp & 1;
    const n_warp: u32 = (warp >> 1) * 8;
    if (n_blk + n_warp >= N) return;

    const grp = lane >> 2;
    const tid_g = lane & 3;
    const m_off = m_blk * 16;
    const r0 = m_off + grp;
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

    const row0 = r0;
    const row1 = r0 + 8;
    const col0 = n_blk + n_warp + 2 * tid_g;
    const col1 = col0 + 1;
    const out_c = [4][4]f32{ cr, cx, cy, cz };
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
    is_bwd: u32,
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
    var qx = M_mats_f32[m_base + m_usz];
    var qy = M_mats_f32[m_base + 2 * m_usz];
    var qz = M_mats_f32[m_base + 3 * m_usz];
    if (r == c) qr += G_end_f32[ch];

    var br: u32 = r;
    var bc: u32 = c;
    if (is_bwd != 0) {
        br = c;
        bc = r;
        qx = -qx;
        qy = -qy;
        qz = -qz;
    }

    const a_base: usize = @as(usize, ch) * m4 * m4 + @as(usize, 4 * br) * m4 + @as(usize, 4 * bc);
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

export fn q2d_mask_dQA_dAA(
    inout_dQA: [*]addrspace(.global) f32,
    inout_dAA: [*]addrspace(.global) f32,
    QA_f32: [*]addrspace(.global) const f32,
    AA_f32: [*]addrspace(.global) const f32,
    d_f32: [*]addrspace(.global) const f32,
    out_sD_f32: [*]addrspace(.global) f32,
    NC: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t0: usize = @as(usize, ch) * 32;
    const base: usize = @as(usize, ch) * 1024;
    const sm_dec = smemPtrU32(&sm_q2d_dec);
    const sm_c = smemPtrU32(&sm_q2d_c);
    if (tid < 32) {
        const dv = d_f32[t0 + @as(usize, tid)];
        stSharedF32(sm_dec, tid, rcpExactF32(fmaF32(dv, dv, 1.0)));
    }
    barSync();
    var vals: [4]f32 = undefined;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const idx = base + @as(usize, i) * 32 + @as(usize, j);
        var d_ij: f32 = 1.0;
        if (i > j) {
            var s: u32 = j + 1;
            while (s <= i) : (s += 1) d_ij *= ldSharedF32(sm_dec, s);
        } else if (i < j) {
            var s: u32 = i + 1;
            while (s <= j) : (s += 1) d_ij *= ldSharedF32(sm_dec, s);
        }
        const dqa_r = inout_dQA[idx];
        const daa_r = inout_dAA[idx];
        stSharedF32(sm_c, i * 32 + j, if (i > j) fmaF32(dqa_r, QA_f32[idx], daa_r * AA_f32[idx]) else 0.0);
        inout_dQA[idx] = if (i > j) d_ij * dqa_r else if (i == j) dqa_r else 0.0;
        vals[r] = if (i > j) d_ij * daa_r else if (i < j) d_ij * inout_dAA[base + @as(usize, j) * 32 + @as(usize, i)] else 0.0;
    }
    barSync();
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        inout_dAA[base + @as(usize, i) * 32 + @as(usize, j)] = vals[r];
    }
    if (tid < 32) {
        var acc: f32 = 0.0;
        var i: u32 = tid;
        while (i < 32) : (i += 1) {
            var j: u32 = 0;
            while (j < tid) : (j += 1) acc += ldSharedF32(sm_c, i * 32 + j);
        }
        out_sD_f32[t0 + @as(usize, tid)] = acc;
    }
}

export fn q2d_dalpha_scale_dAQ(
    inout_dQ: [*]addrspace(.global) f32,
    inout_dA: [*]addrspace(.global) f32,
    dA_init_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    H_h_f32: [*]addrspace(.global) const f32,
    dH_hist_f32: ?[*]addrspace(.global) const f32,
    d_f32: [*]addrspace(.global) const f32,
    sD_f32: [*]addrspace(.global) const f32,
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
    const sm_dec = smemPtrU32(&sm_q2d_dec);
    const sm_c = smemPtrU32(&sm_q2d_c);
    const has_dH = dH_hist_f32 != null;
    if (tid < 32) {
        const dv = d_f32[t0 + @as(usize, tid)];
        stSharedF32(sm_dec, tid, rcpExactF32(fmaF32(dv, dv, 1.0)));
    }
    barSync();
    if (tid < 32) {
        var gp: f32 = 1.0;
        var s: u32 = 0;
        while (s <= tid) : (s += 1) gp *= ldSharedF32(sm_dec, s);
        var ep: f32 = 1.0;
        if (has_dH) {
            s = tid + 1;
            while (s < 32) : (s += 1) ep *= ldSharedF32(sm_dec, s);
        }
        stSharedF32(sm_dec, 32 + tid, gp);
        stSharedF32(sm_dec, 64 + tid, ep);
        const row_off = (t0 + @as(usize, tid)) * m_u;
        var dot_g: f32 = 0.0;
        var dot_e: f32 = 0.0;
        var m: u32 = 0;
        while (m < M) : (m += 1) {
            const o = row_off + @as(usize, m);
            const dq = inout_dQ[o];
            const dae: f32 = if (has_dH) inout_dA[o] else 0.0;
            const dai = dA_init_f32[o];
            const am = A_f32[o];
            const qm = Q_f32[o];
            dot_g = fmaF32(dq, qm, fmaF32(dai, am, dot_g));
            if (has_dH) dot_e = fmaF32(dae, am, dot_e);
            inout_dQ[o] = gp * dq;
            inout_dA[o] = if (has_dH) fmaF32(ep, dae, gp * dai) else gp * dai;
        }
        stSharedF32(sm_c, tid, gp * dot_g);
        stSharedF32(sm_c, 32 + tid, ep * dot_e);
    }
    if (dH_hist_f32) |dhh| {
        const md: u32 = M * D_h;
        const h_base: usize = @as(usize, ch) * @as(usize, md);
        var loc: f32 = 0.0;
        var k: u32 = tid;
        while (k < md) : (k += 256) loc = fmaF32(dhh[h_base + k], H_h_f32[h_base + k], loc);
        const ws = warpSumF32(loc);
        if (lane == 0) stSharedF32(sm_c, 64 + warp, ws);
    } else if (lane == 0) {
        stSharedF32(sm_c, 64 + warp, 0.0);
    }
    barSync();
    if (tid < 32) {
        var gend: f32 = 0.0;
        if (has_dH) {
            inline for (0..8) |w| gend += ldSharedF32(sm_c, 64 + @as(u32, @intCast(w)));
        }
        var tot: f32 = fmaF32(ldSharedF32(sm_dec, 63), gend, sD_f32[t0 + @as(usize, tid)]);
        var i: u32 = tid;
        while (i < 32) : (i += 1) tot += ldSharedF32(sm_c, i);
        if (has_dH) {
            var j: u32 = 0;
            while (j < tid) : (j += 1) tot += ldSharedF32(sm_c, 32 + j);
        }
        out_dd_f32[t0 + @as(usize, tid)] = (-2.0 * d_f32[t0 + @as(usize, tid)] * ldSharedF32(sm_dec, tid)) * tot;
    }
}

export fn q2d_chunk_prep_bwd(
    dU_f32: [*]addrspace(.global) const f32,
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
    const d_off: usize = 2 * @as(usize, D) + 2 * @as(usize, hm) + 4 * @as(usize, H) + h_u;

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
        _ = dU_f32;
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
        var zp: u32 = 2 * D + 2 * hm + 5 * H + lane;
        while (zp < P_stride) : (zp += 32) out_dP_bf16[p_base + zp] = 0;
    }

    var dot_a_s: f32 = 0.0;
    var m_idx: u32 = lane;
    while (m_idx < M_h) : (m_idx += 32) dot_a_s = fmaF32(dA_f32[m_base + m_idx], A_f32[m_base + m_idx], dot_a_s);
    const dot_a = warpSumF32(dot_a_s);
    const ars = a_rstd_f32[th];
    m_idx = lane;
    while (m_idx < M_h) : (m_idx += 32) {
        out_dP_bf16[p_base + a_off + m_idx] = f32ToBf16Bits(ars * fmaF32(-A_f32[m_base + m_idx], dot_a, dA_f32[m_base + m_idx]));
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
        const ddv = dd_f32[th];
        stQuatBf16(out_dP_bf16, p_base + gw_off, dgw);
        out_dP_bf16[p_base + d_off] = f32ToBf16Bits(ddv);
        const dg_base = @as(usize, t_tok) * @as(usize, 5 * H);
        stQuat(out_dgw, dg_base + 4 * h_u, dgw);
        out_dgw[dg_base + 4 * @as(usize, H) + h_u] = ddv;
    }
}

// =============================================================================
// 4. Shared Helpers for Exact Quaternion RTRL & Resolvent Muon / Adam
// =============================================================================

inline fn gridDimX() u32 {
    return asm ("mov.u32 %[ret], %%nctaid.x;" : [ret] "=r" (-> u32));
}
inline fn sqrtExactF32(x: f32) f32 {
    return asm ("sqrt.rn.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

var sm_rms_warps: [16]f32 align(16) addrspace(.shared) = undefined;
var sm_radam_cols: [8 * 32]f32 align(16) addrspace(.shared) = undefined;
var sm_muon_sq: [8]f32 align(16) addrspace(.shared) = undefined;

// =============================================================================
// 5. Exact Zero-Noise Quaternion RTRL (`Z_1D` + `Z_2D` Compact WY, C = infinity)
// =============================================================================

export fn bf16_to_f32(
    src_bf16: [*]addrspace(.global) const u16,
    dst_f32: [*]addrspace(.global) f32,
    n: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n) return;
    dst_f32[idx] = bf16BitsToF32(src_bf16[idx]);
}

/// Exact 1D cross-tile `W_u` gradient: `grad_wu[k, j] += sum_b conj(Z1d[b, k, j]) * dh0[b, k]`.
export fn rtrl_q1d_grad_add(
    dh0_f32: [*]addrspace(.global) const f32,
    z1d_f32: [*]addrspace(.global) const f32,
    grad_wu_f32: [*]addrspace(.global) f32,
    B: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= qd * D) return;
    const k: u32 = idx / D;
    const j: u32 = idx - k * D;
    const d_usz: usize = D;
    const dd: usize = d_usz * d_usz;
    const k4_d: usize = @as(usize, 4 * k) * d_usz + @as(usize, j);

    var gr: f32 = 0.0;
    var gx: f32 = 0.0;
    var gy: f32 = 0.0;
    var gz: f32 = 0.0;
    var b: u32 = 0;
    while (b < B) : (b += 1) {
        const d = ldQuat(dh0_f32, @as(usize, b) * d_usz + @as(usize, 4 * k));
        const zoff: usize = @as(usize, b) * dd + k4_d;
        const zr = z1d_f32[zoff];
        const zx = z1d_f32[zoff + d_usz];
        const zy = z1d_f32[zoff + 2 * d_usz];
        const zz = z1d_f32[zoff + 3 * d_usz];
        gr = fmaF32(zr, d.r, fmaF32(zx, d.x, fmaF32(zy, d.y, fmaF32(zz, d.z, gr))));
        gx = fmaF32(zr, d.x, fmaF32(-zx, d.r, fmaF32(-zy, d.z, fmaF32(zz, d.y, gx))));
        gy = fmaF32(zr, d.y, fmaF32(zx, d.z, fmaF32(-zy, d.r, fmaF32(-zz, d.x, gy))));
        gz = fmaF32(zr, d.z, fmaF32(-zx, d.y, fmaF32(zy, d.x, fmaF32(-zz, d.r, gz))));
    }
    grad_wu_f32[k4_d] += gr;
    grad_wu_f32[k4_d + d_usz] += gx;
    grad_wu_f32[k4_d + 2 * d_usz] += gy;
    grad_wu_f32[k4_d + 3 * d_usz] += gz;
}

/// Backward suffix scan over `C` steps for exact 1D tile collapse: `P[b, k]`, `K[b, 4*k + c, t]`.
export fn rtrl_q1d_prep_tile(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    out_P_f32: [*]addrspace(.global) f32,
    out_K_f32: [*]addrspace(.global) f32,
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
    const k_base: usize = (@as(usize, b) * d_usz + @as(usize, 4 * k)) * c_usz;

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
        const kv = qMul(s, m.gamma);
        out_K_f32[k_base + @as(usize, t_loc)] = kv.r;
        out_K_f32[k_base + c_usz + @as(usize, t_loc)] = kv.x;
        out_K_f32[k_base + 2 * c_usz + @as(usize, t_loc)] = kv.y;
        out_K_f32[k_base + 3 * c_usz + @as(usize, t_loc)] = kv.z;
        s = qMul(s, m.mu);
    }
    stQuat(out_P_f32, @as(usize, idx) * 4, s);
}

/// In-place left quaternion scale `Z1d[b, k, j] <- P[b, k] * Z1d[b, k, j]`.
export fn rtrl_q1d_mul_P(
    P_f32: [*]addrspace(.global) const f32,
    z1d_f32: [*]addrspace(.global) f32,
    B: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * qd * D) return;
    const bk: u32 = idx / D;
    const j: u32 = idx - bk * D;
    const d_usz: usize = D;
    const p = ldQuat(P_f32, @as(usize, bk) * 4);
    const z_off: usize = @as(usize, bk) * 4 * d_usz + @as(usize, j);
    const z = Quat{ .r = z1d_f32[z_off], .x = z1d_f32[z_off + d_usz], .y = z1d_f32[z_off + 2 * d_usz], .z = z1d_f32[z_off + 3 * d_usz] };
    const r = qMul(p, z);
    z1d_f32[z_off] = r.r;
    z1d_f32[z_off + d_usz] = r.x;
    z1d_f32[z_off + 2 * d_usz] = r.y;
    z1d_f32[z_off + 3 * d_usz] = r.z;
}

/// Packs planar tile-entry `dH0` (`dQ_mats` chunk 0) into `[4*B*M, D]` so `Dpack^T @ Z2d` accumulates `conj(Z2d) * dH0`.
export fn rtrl_q2d_pack_dH0(
    dQ_mats_f32: [*]addrspace(.global) const f32,
    out_Dpack_f32: [*]addrspace(.global) f32,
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
    stQuat(out_Dpack_f32, r0, .{ .r = dr, .x = dx, .y = dy, .z = dz });
    stQuat(out_Dpack_f32, r0 + d_usz, .{ .r = dx, .x = -dr, .y = dz, .z = -dy });
    stQuat(out_Dpack_f32, r0 + 2 * d_usz, .{ .r = dy, .x = -dz, .y = -dr, .z = dx });
    stQuat(out_Dpack_f32, r0 + 3 * d_usz, .{ .r = dz, .x = dy, .y = -dx, .z = -dr });
}

/// Scales `dst[bh] = src[bh] * G_end[bh * n_ch + ch_idx]` (in-place when `src == dst`).
export fn rtrl_q2d_scale_G(
    src_f32: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    G_end_f32: [*]addrspace(.global) const f32,
    B_h: u32,
    n_ch: u32,
    ch_idx: u32,
    stride_bh: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    const tot = B_h * stride_bh;
    if (idx >= tot) return;
    const bh: u32 = idx / stride_bh;
    dst_f32[idx] = src_f32[idx] * G_end_f32[@as(usize, bh) * @as(usize, n_ch) + @as(usize, ch_idx)];
}

/// Computes `BZ = beta * (X_n - A * Z2d)` for one `C = 32` chunk (`ch_idx`) of exact 2D Compact WY RTRL advance.
export fn rtrl_q2d_beta_innov(
    Xn_bf16: [*]addrspace(.global) const u16,
    AZ_f32: [*]addrspace(.global) const f32,
    bt_f32: [*]addrspace(.global) const f32,
    out_BZ_f32: [*]addrspace(.global) f32,
    B: u32,
    H: u32,
    C: u32,
    ch_idx: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const B_h: u32 = B * H;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B_h * 32 * D) return;
    const bt_idx: u32 = idx / D;
    const j: u32 = idx - bt_idx * D;
    const bh: u32 = bt_idx >> 5;
    const t_loc: u32 = bt_idx & 31;
    const b: u32 = bh % B;
    const d_usz: usize = D;
    const t_xn: usize = @as(usize, b) * @as(usize, C) + @as(usize, ch_idx) * 32 + @as(usize, t_loc);
    const t_bt: usize = @as(usize, bh) * @as(usize, C) + @as(usize, ch_idx) * 32 + @as(usize, t_loc);

    const xv = bf16BitsToF32(Xn_bf16[t_xn * d_usz + @as(usize, j)]);
    const az_base: usize = @as(usize, bt_idx) * 4 * d_usz + @as(usize, j);
    const az = Quat{
        .r = AZ_f32[az_base],
        .x = AZ_f32[az_base + d_usz],
        .y = AZ_f32[az_base + 2 * d_usz],
        .z = AZ_f32[az_base + 3 * d_usz],
    };
    const gw = ldQuat(bt_f32, t_bt * 4);
    const qm = quatCayleyMu(gw.r, gw.x, gw.y, gw.z);
    const bt = Quat{ .r = 1.0 - qm.mu.r, .x = -qm.mu.x, .y = -qm.mu.y, .z = -qm.mu.z };
    const baz = qMul(bt, az);
    out_BZ_f32[az_base] = fmaF32(qm.gamma.r, xv, -baz.r);
    out_BZ_f32[az_base + d_usz] = fmaF32(qm.gamma.x, xv, -baz.x);
    out_BZ_f32[az_base + 2 * d_usz] = fmaF32(qm.gamma.y, xv, -baz.y);
    out_BZ_f32[az_base + 3 * d_usz] = fmaF32(qm.gamma.z, xv, -baz.z);
}

// =============================================================================
// 6. Resolvent Muon NS-5 & Factored Resolvent Adam (11 kernels, zero clamps)
// =============================================================================

export fn grad_norm_partial_sq(
    grad_f32: [*]addrspace(.global) const f32,
    out_partial_sq_f32: [*]addrspace(.global) f32,
    n_total: u32,
    inv_tokens: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const stride: usize = @as(usize, gridDimX()) * 256;
    var i: usize = @as(usize, ctaidX()) * 256 + @as(usize, tid);
    const n_usz: usize = n_total;

    var sq: f32 = 0.0;
    while (i < n_usz) : (i += stride) {
        const g = grad_f32[i] * inv_tokens;
        sq = fmaF32(g, g, sq);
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
    inv_D: f32,
    beta2: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const k = ctaidX();
    const j = ctaidY() * 32 + lane;
    const row0: u32 = if (k == 0) 0 else 256 + (k - 1) * D;
    const nr: u32 = if (k == 0) 256 else D;
    const s = scale_and_norm_f32[0];
    const d_usz: usize = D;

    var sq: f32 = 0.0;
    if (j < D) {
        var r: u32 = warp;
        while (r < nr) : (r += 8) {
            const g = grad_f32[@as(usize, row0 + r) * d_usz + @as(usize, j)] * s;
            sq = fmaF32(g, g, sq);
        }
    }
    const sm_ptr = smemPtrU32(&sm_radam_cols);
    stSharedF32(sm_ptr, warp * 32 + lane, sq);
    barSync();
    if (warp == 0 and j < D) {
        var tot: f32 = 0.0;
        inline for (0..8) |w| tot += ldSharedF32(sm_ptr, @as(u32, @intCast(w)) * 32 + lane);
        const ms = tot * (if (k == 0) @as(f32, 1.0 / 256.0) else inv_D);
        const ci: usize = @as(usize, k) * d_usz + @as(usize, j);
        c_state[ci] = fmaF32(beta2, c_state[ci], (1.0 - beta2) * ms);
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
    const k = ctaidX();
    const base: usize = @as(usize, k) * @as(usize, D);
    var acc: f32 = 0.0;
    var j: u32 = tid;
    while (j < D) : (j += 256) acc += c_state[base + j];
    const sm_ptr = smemPtrU32(&sm_rms_warps);
    const w_sum = warpSumF32(acc);
    if (lane == 0) stSharedF32(sm_ptr, warp, w_sum);
    barSync();
    if (warp == 0) {
        const tot = warpSumF32(if (lane < 8) ldSharedF32(sm_ptr, lane) else 0.0);
        if (lane == 0) out_inv_mean_c[k] = rcpExactF32(fmaF32(tot, inv_D, sigma0_sq));
    }
}

export fn muon_nesterov_sq(
    grad_f32: [*]addrspace(.global) f32,
    m_f32: [*]addrspace(.global) f32,
    scale_and_norm_f32: [*]addrspace(.global) const f32,
    mat_offs: [*]addrspace(.global) const u64,
    out_X_f32: [*]addrspace(.global) f32,
    out_part_sq: [*]addrspace(.global) f32,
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
    const stride: u32 = 16 * 256;
    var i: u32 = blk * 256 + tid;
    var acc: f32 = 0.0;
    while (i < mat_elems) : (i += stride) {
        const sidx = src_base + @as(usize, i);
        const didx = dst_base + @as(usize, i);
        const g = grad_f32[sidx] * s;
        grad_f32[sidx] = 0.0;
        const m_new = fmaF32(beta1, m_f32[sidx], (1.0 - beta1) * g);
        m_f32[sidx] = m_new;
        const b = fmaF32(beta1, m_new, (1.0 - beta1) * g);
        out_X_f32[didx] = b;
        acc = fmaF32(b, b, acc);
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

export fn muon_norm_to_bf16(
    X_f32: [*]addrspace(.global) const f32,
    part_sq: [*]addrspace(.global) const f32,
    out_X_bf16: [*]addrspace(.global) u16,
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
    const stride: u32 = 16 * 256;
    var i: u32 = blk * 256 + tid;
    while (i < mat_elems) : (i += stride) {
        const idx = base + @as(usize, i);
        out_X_bf16[idx] = f32ToBf16Bits(X_f32[idx] * inv_n);
    }
}

export fn muon_ns_combine(
    A_f32: [*]addrspace(.global) const f32,
    A2_f32: [*]addrspace(.global) const f32,
    out_B_bf16: [*]addrspace(.global) u16,
    n_elems: u32,
    b_coeff: f32,
    c_coeff: f32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n_elems) return;
    out_B_bf16[idx] = f32ToBf16Bits(fmaF32(b_coeff, A_f32[idx], c_coeff * A2_f32[idx]));
}

export fn muon_ns_step_bf16(
    X_bf16: [*]addrspace(.global) u16,
    XB_f32: [*]addrspace(.global) const f32,
    n_elems: u32,
    a_coeff: f32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n_elems) return;
    X_bf16[idx] = f32ToBf16Bits(fmaF32(a_coeff, bf16BitsToF32(X_bf16[idx]), XB_f32[idx]));
}

export fn muon_apply_update(
    W_f32: [*]addrspace(.global) f32,
    W_bf16: [*]addrspace(.global) u16,
    mat_offs: [*]addrspace(.global) const u64,
    mat_mults: [*]addrspace(.global) const f32,
    X_bf16: [*]addrspace(.global) const u16,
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
    const stride: u32 = 16 * 256;
    var i: u32 = blk * 256 + tid;
    while (i < mat_elems) : (i += stride) {
        const didx = dst_base + @as(usize, i);
        const sidx = src_base + @as(usize, i);
        var w = W_f32[didx];
        w = fmaF32(-lw, w, w);
        w = fmaF32(-lm, bf16BitsToF32(X_bf16[sidx]), w);
        W_f32[didx] = w;
        W_bf16[didx] = f32ToBf16Bits(w);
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
