//! Canonical Pure-Zig `nvptx64-cuda` Kernel Suite (21 kernels — zero dead ablations).
//!
//!   - Common (7):  f32_to_bf16, embed_rms_norm_fwd_bf16, embed_grad_tile_f32,
//!                  residual_add_rms_norm_fwd_bf16, rms_norm_bwd_add_f32,
//!                  reduce_rows_add_f32, softmax_ce_fwd_bwd.
//!   - 1D Cayley (7): q1d_pack_unpack_row0, quat_1d_{fwd,bwd}_{pass1,interchunk,emit}.
//!   - 2D WY (7):     q2d_prep_fwd_wy, q2d_build_T_inv_L_and_QA, q2d_expand_M_to_A256,
//!                    q2d_elem_op, q2d_planar_interleave, q2d_mask_dQA_dAA, q2d_chunk_prep_bwd.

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
    return asm ("fma.rn.f32 %[ret], %[a], %[b], %[c];" : [ret] "=f" (-> f32) : [a] "f" (a), [b] "f" (b), [c] "f" (c));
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
        .r = a.r * b.r - a.x * b.x - a.y * b.y - a.z * b.z,
        .x = a.r * b.x + a.x * b.r + a.y * b.z - a.z * b.y,
        .y = a.r * b.y - a.x * b.z + a.y * b.r + a.z * b.x,
        .z = a.r * b.z + a.x * b.y - a.y * b.x + a.z * b.r,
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
inline fn quatCayleyMu(g: f32, wx: f32, wy: f32, wz: f32) struct { mu: Quat, inv: f32, p: f32 } {
    const p = 1.0 + g * g;
    const w2 = fmaF32(wx, wx, fmaF32(wy, wy, wz * wz));
    const inv = rcpExactF32(fmaF32(p, p, w2));
    return .{
        .mu = .{
            .r = fmaF32(2.0 * p, inv, -1.0),
            .x = (-2.0 * wx) * inv,
            .y = (-2.0 * wy) * inv,
            .z = (-2.0 * wz) * inv,
        },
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
        var rx: [8]f32 = undefined;
        var sq_sum: f32 = 0.0;
        inline for (0..8) |k| {
            const d: usize = @as(usize, lane) + k * 32;
            const x: f32 = if (valid) E_f32[e_off + d] else 0.0;
            rx[k] = x;
            out_X0_f32[row_off + d] = x;
            sq_sum = fmaF32(x, x, sq_sum);
        }
        const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / 256.0, 1.0e-6));
        if (lane == 0) out_rstd0_f32[bt] = rstd;
        inline for (0..8) |k| {
            out_Xn0_bf16[row_off + @as(usize, lane) + k * 32] = f32ToBf16Bits(rx[k] * rstd);
        }
    } else if (D == 512) {
        var rx: [16]f32 = undefined;
        var sq_sum: f32 = 0.0;
        inline for (0..16) |k| {
            const d: usize = @as(usize, lane) + k * 32;
            const x: f32 = if (valid) E_f32[e_off + d] else 0.0;
            rx[k] = x;
            out_X0_f32[row_off + d] = x;
            sq_sum = fmaF32(x, x, sq_sum);
        }
        const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / 512.0, 1.0e-6));
        if (lane == 0) out_rstd0_f32[bt] = rstd;
        inline for (0..16) |k| {
            out_Xn0_bf16[row_off + @as(usize, lane) + k * 32] = f32ToBf16Bits(rx[k] * rstd);
        }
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
        var rx: [8]f32 = undefined;
        var sq_sum: f32 = 0.0;
        inline for (0..8) |k| {
            const idx = row_off + @as(usize, lane) + k * 32;
            const x = X_prev_f32[idx] + proj_f32[idx];
            rx[k] = x;
            out_X_next_f32[idx] = x;
            sq_sum = fmaF32(x, x, sq_sum);
        }
        const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / 256.0, 1.0e-6));
        if (lane == 0) out_rstd_next_f32[bt] = rstd;
        inline for (0..8) |k| out_Xn_next_bf16[row_off + @as(usize, lane) + k * 32] = f32ToBf16Bits(rx[k] * rstd);
    } else if (D == 512) {
        var rx: [16]f32 = undefined;
        var sq_sum: f32 = 0.0;
        inline for (0..16) |k| {
            const idx = row_off + @as(usize, lane) + k * 32;
            const x = X_prev_f32[idx] + proj_f32[idx];
            rx[k] = x;
            out_X_next_f32[idx] = x;
            sq_sum = fmaF32(x, x, sq_sum);
        }
        const rstd = rsqrtExactF32(fmaF32(warpSumF32(sq_sum), 1.0 / 512.0, 1.0e-6));
        if (lane == 0) out_rstd_next_f32[bt] = rstd;
        inline for (0..16) |k| out_Xn_next_bf16[row_off + @as(usize, lane) + k * 32] = f32ToBf16Bits(rx[k] * rstd);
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
        var rg: [8]f32 = undefined;
        var rxh: [8]f32 = undefined;
        var gx_sum: f32 = 0.0;
        inline for (0..8) |k| {
            const idx = row_off + @as(usize, lane) + k * 32;
            rg[k] = dX_norm_f32[idx];
            rxh[k] = X_f32[idx] * rstd;
            gx_sum = fmaF32(rg[k], rxh[k], gx_sum);
        }
        const mean_gx = warpSumF32(gx_sum) * (1.0 / 256.0);
        inline for (0..8) |k| {
            const idx = row_off + @as(usize, lane) + k * 32;
            var dx = rstd * fmaF32(-rxh[k], mean_gx, rg[k]);
            if (add_residual != 0) dx += inout_dX_f32[idx];
            inout_dX_f32[idx] = dx;
            if (emit_bf16 != 0) {
                if (out_dX_bf16) |ob| ob[idx] = f32ToBf16Bits(dx);
            }
        }
    } else if (D == 512) {
        var rg: [16]f32 = undefined;
        var rxh: [16]f32 = undefined;
        var gx_sum: f32 = 0.0;
        inline for (0..16) |k| {
            const idx = row_off + @as(usize, lane) + k * 32;
            rg[k] = dX_norm_f32[idx];
            rxh[k] = X_f32[idx] * rstd;
            gx_sum = fmaF32(rg[k], rxh[k], gx_sum);
        }
        const mean_gx = warpSumF32(gx_sum) * (1.0 / 512.0);
        inline for (0..16) |k| {
            const idx = row_off + @as(usize, lane) + k * 32;
            var dx = rstd * fmaF32(-rxh[k], mean_gx, rg[k]);
            if (add_residual != 0) dx += inout_dX_f32[idx];
            inout_dX_f32[idx] = dx;
            if (emit_bf16 != 0) {
                if (out_dX_bf16) |ob| ob[idx] = f32ToBf16Bits(dx);
            }
        }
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

// =============================================================================
// 2. 1D Quaternion Cayley Kernels (7) — `SU(2)` at `g = 0`
// =============================================================================

export fn q1d_pack_unpack_row0(
    st_f32: [*]addrspace(.global) f32,
    cur_f32: [*]addrspace(.global) f32,
    hi_f32: ?[*]addrspace(.global) f32,
    B: u32,
    D: u32,
    M: u32,
    mode: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * D) return;
    const b = idx / D;
    const d = idx - b * D;
    const st_off = (@as(usize, b) * @as(usize, M) * @as(usize, D)) + @as(usize, d);
    if (mode == 0) {
        const v = st_f32[st_off];
        cur_f32[idx] = v;
        if (hi_f32) |hi| hi[idx] = v;
    } else {
        st_f32[st_off] = cur_f32[idx];
    }
}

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
        const ug = (t0_b + t_loc) * 2 * d_usz;
        const u = Quat{ .r = UG_f32[ug + 4 * k], .x = UG_f32[ug + 4 * k + 1], .y = UG_f32[ug + 4 * k + 2], .z = UG_f32[ug + 4 * k + 3] };
        const m = quatCayleyMu(UG_f32[ug + d_usz + k] + bg_g, UG_f32[ug + d_usz + qd + k] + bg_x, UG_f32[ug + d_usz + 2 * qd + k] + bg_y, UG_f32[ug + d_usz + 3 * qd + k] + bg_z);
        const one_m = Quat{ .r = 1.0 - m.mu.r, .x = -m.mu.x, .y = -m.mu.y, .z = -m.mu.z };
        a = qMul(m.mu, a);
        bb = qAdd(qMul(m.mu, bb), qMul(one_m, u));
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
    cA[c_off] = a.r;
    cA[c_off + 1] = a.x;
    cA[c_off + 2] = a.y;
    cA[c_off + 3] = a.z;
    cB[c_off] = bb.r;
    cB[c_off + 1] = bb.x;
    cB[c_off + 2] = bb.y;
    cB[c_off + 3] = bb.z;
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
    var h = Quat{ .r = h_state[h_off], .x = h_state[h_off + 1], .y = h_state[h_off + 2], .z = h_state[h_off + 3] };
    var tc: u32 = 0;
    while (tc < n_tc) : (tc += 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        cIn[c_off] = h.r;
        cIn[c_off + 1] = h.x;
        cIn[c_off + 2] = h.y;
        cIn[c_off + 3] = h.z;
        const a = Quat{ .r = cA[c_off], .x = cA[c_off + 1], .y = cA[c_off + 2], .z = cA[c_off + 3] };
        const bb = Quat{ .r = cB[c_off], .x = cB[c_off + 1], .y = cB[c_off + 2], .z = cB[c_off + 3] };
        h = qAdd(qMul(a, h), bb);
    }
    h_state[h_off] = h.r;
    h_state[h_off + 1] = h.x;
    h_state[h_off + 2] = h.y;
    h_state[h_off + 3] = h.z;
}

export fn quat_1d_fwd_emit(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    cIn: ?[*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    out_H_f32: [*]addrspace(.global) f32,
    out_Y_bf16: [*]addrspace(.global) u16,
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

    var h: Quat = undefined;
    if (n_tc > 1) {
        const ci = cIn.?;
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        h = .{ .r = ci[c_off], .x = ci[c_off + 1], .y = ci[c_off + 2], .z = ci[c_off + 3] };
    } else {
        h = .{ .r = h_state[h_off], .x = h_state[h_off + 1], .y = h_state[h_off + 2], .z = h_state[h_off + 3] };
    }

    var t_loc: u32 = t_start;
    while (t_loc < t_end) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const u = Quat{ .r = UG_f32[ug + 4 * k], .x = UG_f32[ug + 4 * k + 1], .y = UG_f32[ug + 4 * k + 2], .z = UG_f32[ug + 4 * k + 3] };
        const m = quatCayleyMu(UG_f32[ug + d_usz + k] + bg_g, UG_f32[ug + d_usz + qd + k] + bg_x, UG_f32[ug + d_usz + 2 * qd + k] + bg_y, UG_f32[ug + d_usz + 3 * qd + k] + bg_z);
        h = qAdd(u, qMul(m.mu, qSub(h, u)));
        const y_off = t * d_usz + 4 * @as(usize, k);
        out_H_f32[y_off] = h.r;
        out_H_f32[y_off + 1] = h.x;
        out_H_f32[y_off + 2] = h.y;
        out_H_f32[y_off + 3] = h.z;
        out_Y_bf16[y_off] = f32ToBf16Bits(h.r);
        out_Y_bf16[y_off + 1] = f32ToBf16Bits(h.x);
        out_Y_bf16[y_off + 2] = f32ToBf16Bits(h.y);
        out_Y_bf16[y_off + 3] = f32ToBf16Bits(h.z);
    }
    if (n_tc == 1) {
        h_state[h_off] = h.r;
        h_state[h_off + 1] = h.x;
        h_state[h_off + 2] = h.y;
        h_state[h_off + 3] = h.z;
    }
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
        const ug = t * 2 * d_usz;
        const cmu = qConj(quatCayleyMu(UG_f32[ug + d_usz + k] + bg_g, UG_f32[ug + d_usz + qd + k] + bg_x, UG_f32[ug + d_usz + 2 * qd + k] + bg_y, UG_f32[ug + d_usz + 3 * qd + k] + bg_z).mu);
        const y_off = t * d_usz + 4 * @as(usize, k);
        const dy = Quat{ .r = dY_f32[y_off], .x = dY_f32[y_off + 1], .y = dY_f32[y_off + 2], .z = dY_f32[y_off + 3] };
        a = qMul(cmu, a);
        bb = qMul(cmu, qAdd(bb, dy));
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
    cA[c_off] = a.r;
    cA[c_off + 1] = a.x;
    cA[c_off + 2] = a.y;
    cA[c_off + 3] = a.z;
    cB[c_off] = bb.r;
    cB[c_off + 1] = bb.x;
    cB[c_off + 2] = bb.y;
    cB[c_off + 3] = bb.z;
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
        cIn[c_off] = c.r;
        cIn[c_off + 1] = c.x;
        cIn[c_off + 2] = c.y;
        cIn[c_off + 3] = c.z;
        const a = Quat{ .r = cA[c_off], .x = cA[c_off + 1], .y = cA[c_off + 2], .z = cA[c_off + 3] };
        const bb = Quat{ .r = cB[c_off], .x = cB[c_off + 1], .y = cB[c_off + 2], .z = cB[c_off + 3] };
        c = qAdd(qMul(a, c), bb);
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

    var carry = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    if (n_tc > 1) {
        const ci = cIn.?;
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        carry = .{ .r = ci[c_off], .x = ci[c_off + 1], .y = ci[c_off + 2], .z = ci[c_off + 3] };
    }

    var sum_dg: f32 = 0.0;
    var sum_dx: f32 = 0.0;
    var sum_dy: f32 = 0.0;
    var sum_dz: f32 = 0.0;
    var t_loc: u32 = t_end;
    while (t_loc > t_start) {
        t_loc -= 1;
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const u = Quat{ .r = UG_f32[ug + 4 * k], .x = UG_f32[ug + 4 * k + 1], .y = UG_f32[ug + 4 * k + 2], .z = UG_f32[ug + 4 * k + 3] };
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const wx = UG_f32[ug + d_usz + qd + k] + bg_x;
        const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_y;
        const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_z;
        const m = quatCayleyMu(g, wx, wy, wz);

        const y_off = t * d_usz + 4 * @as(usize, k);
        const dy = Quat{ .r = dY_f32[y_off], .x = dY_f32[y_off + 1], .y = dY_f32[y_off + 2], .z = dY_f32[y_off + 3] };
        const gh = qAdd(dy, carry);
        const next_carry = qMul(qConj(m.mu), gh);
        const du = qSub(gh, next_carry);

        out_dUG_bf16[ug + 4 * k] = f32ToBf16Bits(du.r);
        out_dUG_bf16[ug + 4 * k + 1] = f32ToBf16Bits(du.x);
        out_dUG_bf16[ug + 4 * k + 2] = f32ToBf16Bits(du.y);
        out_dUG_bf16[ug + 4 * k + 3] = f32ToBf16Bits(du.z);

        const hp: Quat = if (t_loc > 0) blk: {
            const p_off = (t - 1) * d_usz + 4 * @as(usize, k);
            break :blk .{ .r = H_f32[p_off], .x = H_f32[p_off + 1], .y = H_f32[p_off + 2], .z = H_f32[p_off + 3] };
        } else blk: {
            const hi_off = @as(usize, b) * d_usz + 4 * @as(usize, k);
            break :blk .{ .r = h_init[hi_off], .x = h_init[hi_off + 1], .y = h_init[hi_off + 2], .z = h_init[hi_off + 3] };
        };
        const dmu = qMul(gh, qConj(qSub(hp, u)));

        const d_inv = 2.0 * (m.p * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z);
        const d_den = -(m.inv * m.inv) * d_inv;
        const dp = fmaF32(2.0 * m.inv, dmu.r, 2.0 * m.p * d_den);
        const dg = 2.0 * g * dp;
        const dwx = fmaF32(-2.0 * m.inv, dmu.x, 2.0 * wx * d_den);
        const dwy = fmaF32(-2.0 * m.inv, dmu.y, 2.0 * wy * d_den);
        const dwz = fmaF32(-2.0 * m.inv, dmu.z, 2.0 * wz * d_den);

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
        if (out_dh0) |dhp| {
            const ho = @as(usize, b) * d_usz + 4 * @as(usize, k);
            dhp[ho] = carry.r;
            dhp[ho + 1] = carry.x;
            dhp[ho + 2] = carry.y;
            dhp[ho + 3] = carry.z;
        }
    }
}

// =============================================================================
// 3. 2D Quaternion Householder Compact WY (`C = 32`) Kernels (7)
// =============================================================================

var sm_q2d_ti: [8256]f32 align(16) addrspace(.shared) = undefined;

export fn q2d_prep_fwd_wy(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U: [*]addrspace(.global) f32,
    out_A: [*]addrspace(.global) f32,
    out_Q: [*]addrspace(.global) f32,
    out_a_rstd: [*]addrspace(.global) f32,
    out_q_rstd: [*]addrspace(.global) f32,
    out_gw: [*]addrspace(.global) f32,
    out_beta: [*]addrspace(.global) f32,
    out_A_sc: [*]addrspace(.global) f32,
    out_U_sc: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);
    const qd: u32 = D >> 2;
    const qd_u: usize = qd;
    const m_u: usize = M;

    const g = P_f32[p_base + D + 2 * M] + b_g_f32[0];
    const wx = P_f32[p_base + D + 2 * M + 1] + b_g_f32[1];
    const wy = P_f32[p_base + D + 2 * M + 2] + b_g_f32[2];
    const wz = P_f32[p_base + D + 2 * M + 3] + b_g_f32[3];
    const qm = quatCayleyMu(g, wx, wy, wz);
    const bt = Quat{ .r = 1.0 - qm.mu.r, .x = -qm.mu.x, .y = -qm.mu.y, .z = -qm.mu.z };

    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const u = Quat{
            .r = P_f32[p_base + 4 * k],
            .x = P_f32[p_base + 4 * k + 1],
            .y = P_f32[p_base + 4 * k + 2],
            .z = P_f32[p_base + 4 * k + 3],
        };
        const bu = qMul(bt, u);
        out_U[u_base + k] = u.r;
        out_U[u_base + qd_u + k] = u.x;
        out_U[u_base + 2 * qd_u + k] = u.y;
        out_U[u_base + 3 * qd_u + k] = u.z;
        out_U_sc[u_base + k] = bu.r;
        out_U_sc[u_base + qd_u + k] = bu.x;
        out_U_sc[u_base + 2 * qd_u + k] = bu.y;
        out_U_sc[u_base + 3 * qd_u + k] = bu.z;
    }

    var a_sq: f32 = 0.0;
    var q_sq: f32 = 0.0;
    var m: u32 = lane;
    while (m < M) : (m += 32) {
        const av = P_f32[p_base + D + m];
        const qv = P_f32[p_base + D + M + m];
        a_sq = fmaF32(av, av, a_sq);
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const a_rstd = rsqrtExactF32(warpSumF32(a_sq) + L2_EPS);
    const q_rstd = rsqrtExactF32(warpSumF32(q_sq) + L2_EPS);
    const asc_base: usize = @as(usize, t) * 4 * m_u;
    m = lane;
    while (m < M) : (m += 32) {
        const an = P_f32[p_base + D + m] * a_rstd;
        out_A[m_base + m] = an;
        out_Q[m_base + m] = P_f32[p_base + D + M + m] * q_rstd;
        out_A_sc[asc_base + m] = bt.r * an;
        out_A_sc[asc_base + m_u + m] = bt.x * an;
        out_A_sc[asc_base + 2 * m_u + m] = bt.y * an;
        out_A_sc[asc_base + 3 * m_u + m] = bt.z * an;
    }

    if (lane == 0) {
        out_a_rstd[t] = a_rstd;
        out_q_rstd[t] = q_rstd;
        const t4 = @as(usize, t) * 4;
        out_gw[t4] = g;
        out_gw[t4 + 1] = wx;
        out_gw[t4 + 2] = wy;
        out_gw[t4 + 3] = wz;
        out_beta[t4] = bt.r;
        out_beta[t4 + 1] = bt.x;
        out_beta[t4 + 2] = bt.y;
        out_beta[t4 + 3] = bt.z;
    }
}

export fn q2d_build_T_inv_L_and_QA(
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    out_Tinv_L: [*]addrspace(.global) f32,
    out_QA_tril_f32: [*]addrspace(.global) f32,
    out_AA_strict_f32: [*]addrspace(.global) f32,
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
    const ti_off: u32 = 4128;

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        var aa: f32 = 0.0;
        var qa: f32 = 0.0;
        if (i >= j) {
            const ai_base = (t0 + @as(usize, i)) * m_usz;
            const aj_base = (t0 + @as(usize, j)) * m_usz;
            var k: u32 = 0;
            while (k < M) : (k += 1) {
                const aj = A_f32[aj_base + k];
                qa = fmaF32(Q_f32[ai_base + k], aj, qa);
                if (i > j) aa = fmaF32(A_f32[ai_base + k], aj, aa);
            }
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
                    acc = qAdd(acc, qMul(tik, tkj));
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

    const ch_base: usize = @as(usize, ch) * 16384;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const src_o = ti_off + i * 129 + j * 4;
        const qr = ldSharedF32(sm, src_o);
        const qx = ldSharedF32(sm, src_o + 1);
        const qy = ldSharedF32(sm, src_o + 2);
        const qz = ldSharedF32(sm, src_o + 3);
        const r0: usize = ch_base + @as(usize, 4 * i) * 128 + @as(usize, 4 * j);
        out_Tinv_L[r0] = qr;
        out_Tinv_L[r0 + 1] = -qx;
        out_Tinv_L[r0 + 2] = -qy;
        out_Tinv_L[r0 + 3] = -qz;
        const r1 = r0 + 128;
        out_Tinv_L[r1] = qx;
        out_Tinv_L[r1 + 1] = qr;
        out_Tinv_L[r1 + 2] = -qz;
        out_Tinv_L[r1 + 3] = qy;
        const r2 = r1 + 128;
        out_Tinv_L[r2] = qy;
        out_Tinv_L[r2 + 1] = qz;
        out_Tinv_L[r2 + 2] = qr;
        out_Tinv_L[r2 + 3] = -qx;
        const r3 = r2 + 128;
        out_Tinv_L[r3] = qz;
        out_Tinv_L[r3 + 1] = -qy;
        out_Tinv_L[r3 + 2] = qx;
        out_Tinv_L[r3 + 3] = qr;
    }
}

export fn q2d_expand_M_to_A256(
    M_mats_f32: [*]addrspace(.global) const f32,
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
    if (r == c) qr += 1.0;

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
    out_A256[a_base] = qr;
    out_A256[a_base + 1] = -qx;
    out_A256[a_base + 2] = -qy;
    out_A256[a_base + 3] = -qz;
    const a1 = a_base + m4;
    out_A256[a1] = qx;
    out_A256[a1 + 1] = qr;
    out_A256[a1 + 2] = -qz;
    out_A256[a1 + 3] = qy;
    const a2 = a1 + m4;
    out_A256[a2] = qy;
    out_A256[a2 + 1] = qz;
    out_A256[a2 + 2] = qr;
    out_A256[a2 + 3] = -qx;
    const a3 = a2 + m4;
    out_A256[a3] = qz;
    out_A256[a3 + 1] = -qy;
    out_A256[a3 + 2] = qx;
    out_A256[a3 + 3] = qr;
}

export fn q2d_elem_op(
    A_f32: [*]addrspace(.global) const f32,
    B_f32: [*]addrspace(.global) const f32,
    C_f32: [*]addrspace(.global) const f32,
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
        const t4 = @as(usize, t) * 4;
        break :blk qMul(.{ .r = beta_f32[t4], .x = beta_f32[t4 + 1], .y = beta_f32[t4 + 2], .z = beta_f32[t4 + 3] }, qSub(a, b));
    } else if (mode == 1) blk: {
        const t4 = @as(usize, t) * 4;
        break :blk qMul(qConj(.{ .r = beta_f32[t4], .x = beta_f32[t4 + 1], .y = beta_f32[t4 + 2], .z = beta_f32[t4 + 3] }), a);
    } else blk: {
        const b = Quat{ .r = B_f32[base], .x = B_f32[base + qd_u], .y = B_f32[base + 2 * qd_u], .z = B_f32[base + 3 * qd_u] };
        const c = Quat{ .r = C_f32[base], .x = C_f32[base + qd_u], .y = C_f32[base + 2 * qd_u], .z = C_f32[base + 3 * qd_u] };
        break :blk qSub(qSub(a, b), c);
    };
    out_f32[base] = res.r;
    out_f32[base + qd_u] = res.x;
    out_f32[base + 2 * qd_u] = res.y;
    out_f32[base + 3 * qd_u] = res.z;
}

export fn q2d_planar_interleave(
    src_f32: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    dst_bf16: ?[*]addrspace(.global) u16,
    T: u32,
    D: u32,
    to_interleaved: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const qd_u: usize = qd;
    const p_base: usize = @as(usize, t) * @as(usize, D) + @as(usize, k);
    const i_base: usize = @as(usize, t) * @as(usize, D) + 4 * @as(usize, k);
    if (to_interleaved != 0) {
        const r = src_f32[p_base];
        const x = src_f32[p_base + qd_u];
        const y = src_f32[p_base + 2 * qd_u];
        const z = src_f32[p_base + 3 * qd_u];
        dst_f32[i_base] = r;
        dst_f32[i_base + 1] = x;
        dst_f32[i_base + 2] = y;
        dst_f32[i_base + 3] = z;
        if (to_interleaved == 1) {
            if (dst_bf16) |bf| {
                bf[i_base] = f32ToBf16Bits(r);
                bf[i_base + 1] = f32ToBf16Bits(x);
                bf[i_base + 2] = f32ToBf16Bits(y);
                bf[i_base + 3] = f32ToBf16Bits(z);
            }
        }
    } else {
        dst_f32[p_base] = src_f32[i_base];
        dst_f32[p_base + qd_u] = src_f32[i_base + 1];
        dst_f32[p_base + 2 * qd_u] = src_f32[i_base + 2];
        dst_f32[p_base + 3 * qd_u] = src_f32[i_base + 3];
    }
}

export fn q2d_mask_dQA_dAA(
    inout_dQA: [*]addrspace(.global) f32,
    inout_dAA: [*]addrspace(.global) f32,
    NC: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const base: usize = @as(usize, ch) * 1024;
    var vals: [4]f32 = undefined;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const idx = base + @as(usize, i) * 32 + @as(usize, j);
        if (i < j) inout_dQA[idx] = 0.0;
        vals[r] = if (i > j) inout_dAA[idx] else if (i < j) inout_dAA[base + @as(usize, j) * 32 + @as(usize, i)] else 0.0;
    }
    barSync();
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        inout_dAA[base + @as(usize, i) * 32 + @as(usize, j)] = vals[r];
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
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dgw: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);
    const qd: u32 = D >> 2;
    const qd_u: usize = qd;

    var acc = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const po = u_base + k;
        out_dP_bf16[p_base + 4 * k] = f32ToBf16Bits(dU_f32[po]);
        out_dP_bf16[p_base + 4 * k + 1] = f32ToBf16Bits(dU_f32[po + qd_u]);
        out_dP_bf16[p_base + 4 * k + 2] = f32ToBf16Bits(dU_f32[po + 2 * qd_u]);
        out_dP_bf16[p_base + 4 * k + 3] = f32ToBf16Bits(dU_f32[po + 3 * qd_u]);
        const db = Quat{ .r = dB_f32[po], .x = dB_f32[po + qd_u], .y = dB_f32[po + 2 * qd_u], .z = dB_f32[po + 3 * qd_u] };
        const df = Quat{
            .r = U_f32[po] - saved_AH0_f32[po] - AAW_f32[po],
            .x = U_f32[po + qd_u] - saved_AH0_f32[po + qd_u] - AAW_f32[po + qd_u],
            .y = U_f32[po + 2 * qd_u] - saved_AH0_f32[po + 2 * qd_u] - AAW_f32[po + 2 * qd_u],
            .z = U_f32[po + 3 * qd_u] - saved_AH0_f32[po + 3 * qd_u] - AAW_f32[po + 3 * qd_u],
        };
        acc = qAdd(acc, qMul(db, qConj(df)));
    }
    var zp: u32 = D + 2 * M + lane;
    while (zp < P_stride) : (zp += 32) out_dP_bf16[p_base + zp] = 0;

    var dot_a_s: f32 = 0.0;
    var m_idx: u32 = lane;
    while (m_idx < M) : (m_idx += 32) dot_a_s = fmaF32(dA_f32[m_base + m_idx], A_f32[m_base + m_idx], dot_a_s);
    const dot_a = warpSumF32(dot_a_s);
    const ars = a_rstd_f32[t];
    m_idx = lane;
    while (m_idx < M) : (m_idx += 32) {
        out_dP_bf16[p_base + D + m_idx] = f32ToBf16Bits(ars * fmaF32(-A_f32[m_base + m_idx], dot_a, dA_f32[m_base + m_idx]));
    }

    var dot_q_s: f32 = 0.0;
    m_idx = lane;
    while (m_idx < M) : (m_idx += 32) dot_q_s = fmaF32(dQ_f32[m_base + m_idx], Q_f32[m_base + m_idx], dot_q_s);
    const dot_q = warpSumF32(dot_q_s);
    const qrs = q_rstd_f32[t];
    m_idx = lane;
    while (m_idx < M) : (m_idx += 32) {
        out_dP_bf16[p_base + D + M + m_idx] = f32ToBf16Bits(qrs * fmaF32(-Q_f32[m_base + m_idx], dot_q, dQ_f32[m_base + m_idx]));
    }

    const dbr = warpSumF32(acc.r);
    const dbx = warpSumF32(acc.x);
    const dby = warpSumF32(acc.y);
    const dbz = warpSumF32(acc.z);
    if (lane == 0) {
        const t4 = @as(usize, t) * 4;
        const g = gw_f32[t4];
        const wx = gw_f32[t4 + 1];
        const wy = gw_f32[t4 + 2];
        const wz = gw_f32[t4 + 3];
        const qm = quatCayleyMu(g, wx, wy, wz);
        const dmu = Quat{ .r = -dbr, .x = -dbx, .y = -dby, .z = -dbz };
        const d_inv = 2.0 * (qm.p * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z);
        const d_den = -(qm.inv * qm.inv) * d_inv;
        const dp = fmaF32(2.0 * qm.inv, dmu.r, 2.0 * qm.p * d_den);
        const dg = 2.0 * g * dp;
        const dwx = fmaF32(-2.0 * qm.inv, dmu.x, 2.0 * wx * d_den);
        const dwy = fmaF32(-2.0 * qm.inv, dmu.y, 2.0 * wy * d_den);
        const dwz = fmaF32(-2.0 * qm.inv, dmu.z, 2.0 * wz * d_den);
        out_dP_bf16[p_base + D + 2 * M] = f32ToBf16Bits(dg);
        out_dP_bf16[p_base + D + 2 * M + 1] = f32ToBf16Bits(dwx);
        out_dP_bf16[p_base + D + 2 * M + 2] = f32ToBf16Bits(dwy);
        out_dP_bf16[p_base + D + 2 * M + 3] = f32ToBf16Bits(dwz);
        out_dgw[t4] = dg;
        out_dgw[t4 + 1] = dwx;
        out_dgw[t4 + 2] = dwy;
        out_dgw[t4 + 3] = dwz;
    }
}

// =============================================================================
// 4. Shared Helpers for UORO & Resolvent Muon / Adam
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
inline fn qDot4(a: Quat, b: Quat) f32 {
    return fmaF32(a.r, b.r, fmaF32(a.x, b.x, fmaF32(a.y, b.y, a.z * b.z)));
}

var sm_uoro_red: [8]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_sc: [2 * 8]f32 align(16) addrspace(.shared) = undefined;
var sm_rms_warps: [16]f32 align(16) addrspace(.shared) = undefined;
var sm_radam_cols: [8 * 32]f32 align(16) addrspace(.shared) = undefined;
var sm_muon_sq: [8]f32 align(16) addrspace(.shared) = undefined;

inline fn blockSum256(val: f32) f32 {
    const tid = tidX();
    const lane = tid & 31;
    const warp = tid >> 5;
    const sm = smemPtrU32(&sm_uoro_red);
    const ws = warpSumF32(val);
    if (lane == 0) stSharedF32(sm, warp, ws);
    barSync();
    var tot: f32 = if (tid < 8) ldSharedF32(sm, tid) else 0.0;
    tot = warpSumF32(tot);
    if (tid == 0) stSharedF32(sm, 0, tot);
    barSync();
    const res = ldSharedF32(sm, 0);
    barSync();
    return res;
}

inline fn uoroSign(seed: u32, b: u32, t: u32) f32 {
    var h: u32 = seed ^ (b *% 0x9e3779b1) ^ (t *% 0x85ebca77);
    h ^= h >> 16;
    h *%= 0x7feb352d;
    h ^= h >> 15;
    return if ((h & 1) == 0) 1.0 else -1.0;
}

// =============================================================================
// 5. WuOnly 1D + 2D Rank-1 Unitary UORO (6 kernels — C = infinity)
// =============================================================================

export fn uoro_q1d_advance(
    Xn_bf16: [*]addrspace(.global) const u16,
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    a_f32: [*]addrspace(.global) f32,
    b_f32: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    seed: u32,
    step_ptr: [*]addrspace(.global) const u32,
) callconv(.nvptx_kernel) void {
    const b = ctaidX();
    const tid = tidX();
    const qd = D >> 2;
    const d_usz: usize = D;
    const ab_base: usize = @as(usize, b) * d_usz;
    const eff_seed: u32 = seed +% (step_ptr[0] *% 2654435761);

    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = @as(usize, b) * @as(usize, C) + @as(usize, t_loc);
        const nu = uoroSign(eff_seed, b, t_loc);

        var na_s: f32 = 0.0;
        var nk_s: f32 = 0.0;
        var k: u32 = tid;
        while (k < qd) : (k += 256) {
            const ug = t * (2 * d_usz);
            const m = quatCayleyMu(
                UG_f32[ug + d_usz + k] + bg_f32[k],
                UG_f32[ug + d_usz + qd + k] + bg_f32[qd + k],
                UG_f32[ug + d_usz + 2 * qd + k] + bg_f32[2 * qd + k],
                UG_f32[ug + d_usz + 3 * qd + k] + bg_f32[3 * qd + k],
            );
            const ak = Quat{
                .r = a_f32[ab_base + 4 * k],
                .x = a_f32[ab_base + 4 * k + 1],
                .y = a_f32[ab_base + 4 * k + 2],
                .z = a_f32[ab_base + 4 * k + 3],
            };
            const ma = qMul(m.mu, ak);
            const om = Quat{ .r = 1.0 - m.mu.r, .x = -m.mu.x, .y = -m.mu.y, .z = -m.mu.z };
            na_s += qDot4(ma, ma);
            nk_s += qDot4(om, om);
        }
        var nb_s: f32 = 0.0;
        var nx_s: f32 = 0.0;
        var j: u32 = tid;
        while (j < D) : (j += 256) {
            const bv = b_f32[ab_base + j];
            const xv = bf16BitsToF32(Xn_bf16[t * d_usz + j]);
            nb_s = fmaF32(bv, bv, nb_s);
            nx_s = fmaF32(xv, xv, nx_s);
        }
        const na_tot = blockSum256(na_s) + 1.0e-8;
        const nk_tot = blockSum256(nk_s) + 1.0e-8;
        const nb_tot = blockSum256(nb_s) + 1.0e-8;
        const nx_tot = blockSum256(nx_s) + 1.0e-8;
        const rho0 = @sqrt(@sqrt(nb_tot / na_tot));
        const rho1 = @sqrt(@sqrt(nx_tot / nk_tot));
        const ir0 = 1.0 / rho0;
        const ir1 = 1.0 / rho1;

        k = tid;
        while (k < qd) : (k += 256) {
            const ug = t * (2 * d_usz);
            const m = quatCayleyMu(
                UG_f32[ug + d_usz + k] + bg_f32[k],
                UG_f32[ug + d_usz + qd + k] + bg_f32[qd + k],
                UG_f32[ug + d_usz + 2 * qd + k] + bg_f32[2 * qd + k],
                UG_f32[ug + d_usz + 3 * qd + k] + bg_f32[3 * qd + k],
            );
            const ak = Quat{
                .r = a_f32[ab_base + 4 * k],
                .x = a_f32[ab_base + 4 * k + 1],
                .y = a_f32[ab_base + 4 * k + 2],
                .z = a_f32[ab_base + 4 * k + 3],
            };
            const ma = qMul(m.mu, ak);
            const r1nu = rho1 * nu;
            a_f32[ab_base + 4 * k] = fmaF32(rho0, ma.r, r1nu * (1.0 - m.mu.r));
            a_f32[ab_base + 4 * k + 1] = fmaF32(rho0, ma.x, -r1nu * m.mu.x);
            a_f32[ab_base + 4 * k + 2] = fmaF32(rho0, ma.y, -r1nu * m.mu.y);
            a_f32[ab_base + 4 * k + 3] = fmaF32(rho0, ma.z, -r1nu * m.mu.z);
        }
        j = tid;
        while (j < D) : (j += 256) {
            const xv = bf16BitsToF32(Xn_bf16[t * d_usz + j]);
            b_f32[ab_base + j] = fmaF32(ir0, b_f32[ab_base + j], ir1 * nu * xv);
        }
        barSync();
    }
}

export fn uoro_q1d_dot(
    dh0_f32: [*]addrspace(.global) const f32,
    a_pre_f32: [*]addrspace(.global) const f32,
    out_s_f32: [*]addrspace(.global) f32,
    B: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * qd) return;
    const off: usize = @as(usize, idx) * 4;
    const d0 = dh0_f32[off];
    const d1 = dh0_f32[off + 1];
    const d2 = dh0_f32[off + 2];
    const d3 = dh0_f32[off + 3];
    const ar = a_pre_f32[off];
    const ax = a_pre_f32[off + 1];
    const ay = a_pre_f32[off + 2];
    const az = a_pre_f32[off + 3];
    out_s_f32[off] = d0 * ar + d1 * ax + d2 * ay + d3 * az;
    out_s_f32[off + 1] = -d0 * ax + d1 * ar + d2 * az - d3 * ay;
    out_s_f32[off + 2] = -d0 * ay - d1 * az + d2 * ar + d3 * ax;
    out_s_f32[off + 3] = -d0 * az + d1 * ay - d2 * ax + d3 * ar;
}

export fn uoro_q2d_b_advance(
    Xn_bf16: [*]addrspace(.global) const u16,
    bt_f32: [*]addrspace(.global) const f32,
    b2d_f32: [*]addrspace(.global) f32,
    norm_a: [*]addrspace(.global) f32,
    norm_b: [*]addrspace(.global) f32,
    rho0_out: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    seed: u32,
    step_ptr: [*]addrspace(.global) const u32,
) callconv(.nvptx_kernel) void {
    const b = ctaidX();
    const tid = tidX();
    const d_usz: usize = D;
    const b2_base: usize = @as(usize, b) * d_usz;
    const eff_seed: u32 = seed +% (step_ptr[0] *% 2654435761);

    const na_prev = norm_a[b];
    const nb_prev = norm_b[b];
    const rho0: f32 = if (na_prev > 1.0e-12 and nb_prev > 1.0e-12) @sqrt(@sqrt(nb_prev / na_prev)) else 1.0;
    const ir0: f32 = 1.0 / rho0;
    if (tid == 0) {
        rho0_out[b] = rho0;
        norm_a[b] = 0.0;
    }

    var j: u32 = tid;
    while (j < D) : (j += 256) b2d_f32[b2_base + j] *= ir0;
    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = @as(usize, b) * @as(usize, C) + @as(usize, t_loc);
        const nu = uoroSign(eff_seed, b, t_loc);
        const bt = Quat{ .r = bt_f32[t * 4], .x = bt_f32[t * 4 + 1], .y = bt_f32[t * 4 + 2], .z = bt_f32[t * 4 + 3] };
        const rho1 = @sqrt(@sqrt(4.0 / (qDot4(bt, bt) + 1.0e-8)));
        const ir1_nu = nu / rho1;
        j = tid;
        while (j < D) : (j += 256) {
            const xv = bf16BitsToF32(Xn_bf16[t * d_usz + j]);
            b2d_f32[b2_base + j] = fmaF32(ir1_nu, xv, b2d_f32[b2_base + j]);
        }
    }
    var nb_s: f32 = 0.0;
    j = tid;
    while (j < D) : (j += 256) {
        const bv = b2d_f32[b2_base + j];
        nb_s = fmaF32(bv, bv, nb_s);
    }
    const nb_tot = blockSum256(nb_s);
    if (tid == 0) norm_b[b] = nb_tot;
}

export fn uoro_q2d_advance_reg(
    A_f32: [*]addrspace(.global) const f32,
    bt_f32: [*]addrspace(.global) const f32,
    a2d_f32: [*]addrspace(.global) f32,
    rho0_in: [*]addrspace(.global) const f32,
    norm_a_out: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    M: u32,
    seed: u32,
    step_ptr: [*]addrspace(.global) const u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const grp = tid >> 6;
    const m = tid & 63;
    const half_w = m >> 5;
    const lane = m & 31;
    const k = ctaidX() * 2 + grp;
    const qd = D >> 2;
    if (k >= qd) return;
    const b = ctaidY();
    const d_usz: usize = D;
    const m_usz: usize = M;
    const a2_base: usize = @as(usize, b) * m_usz * d_usz;
    const n_mb: u32 = (M + 63) >> 6;
    const sm_sc = smemPtrU32(&sm_q2d_sc);
    const eff_seed: u32 = seed +% (step_ptr[0] *% 2654435761);

    const rho0 = rho0_in[b];
    var na_s: f32 = 0.0;
    if (M <= 256) {
        var a: [4]Quat = undefined;
        inline for (0..4) |mb| {
            const slot = @as(u32, @intCast(mb)) * 64 + m;
            if (slot < M) {
                const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
                a[mb] = .{ .r = a2d_f32[o] * rho0, .x = a2d_f32[o + 1] * rho0, .y = a2d_f32[o + 2] * rho0, .z = a2d_f32[o + 3] * rho0 };
            } else {
                a[mb] = .{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
            }
        }
        var t_loc: u32 = 0;
        while (t_loc < C) : (t_loc += 1) {
            const t = @as(usize, b) * @as(usize, C) + @as(usize, t_loc);
            const m_base = t * m_usz;
            var am_v: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
            var kr_s: f32 = 0.0;
            var kx_s: f32 = 0.0;
            var ky_s: f32 = 0.0;
            var kz_s: f32 = 0.0;
            inline for (0..4) |mb| {
                if (@as(u32, @intCast(mb)) < n_mb) {
                    const slot = @as(u32, @intCast(mb)) * 64 + m;
                    if (slot < M) {
                        const am = A_f32[m_base + slot];
                        am_v[mb] = am;
                        kr_s = fmaF32(am, a[mb].r, kr_s);
                        kx_s = fmaF32(am, a[mb].x, kx_s);
                        ky_s = fmaF32(am, a[mb].y, ky_s);
                        kz_s = fmaF32(am, a[mb].z, kz_s);
                    }
                }
            }
            const kr_w = warpSumF32(kr_s);
            const kx_w = warpSumF32(kx_s);
            const ky_w = warpSumF32(ky_s);
            const kz_w = warpSumF32(kz_s);
            if (lane == 0) {
                const sb = grp * 8 + half_w * 4;
                stSharedF32(sm_sc, sb, kr_w);
                stSharedF32(sm_sc, sb + 1, kx_w);
                stSharedF32(sm_sc, sb + 2, ky_w);
                stSharedF32(sm_sc, sb + 3, kz_w);
            }
            barSync();
            const gb = grp * 8;
            const kv = Quat{
                .r = ldSharedF32(sm_sc, gb) + ldSharedF32(sm_sc, gb + 4),
                .x = ldSharedF32(sm_sc, gb + 1) + ldSharedF32(sm_sc, gb + 5),
                .y = ldSharedF32(sm_sc, gb + 2) + ldSharedF32(sm_sc, gb + 6),
                .z = ldSharedF32(sm_sc, gb + 3) + ldSharedF32(sm_sc, gb + 7),
            };
            const t4 = t * 4;
            const bt = Quat{ .r = bt_f32[t4], .x = bt_f32[t4 + 1], .y = bt_f32[t4 + 2], .z = bt_f32[t4 + 3] };
            const nu = uoroSign(eff_seed, b, t_loc);
            const rho1 = @sqrt(@sqrt(4.0 / (qDot4(bt, bt) + 1.0e-8)));
            const r1_nu = rho1 * nu;
            const ka = qMul(bt, kv);
            const dlt = Quat{
                .r = fmaF32(r1_nu, bt.r, -ka.r),
                .x = fmaF32(r1_nu, bt.x, -ka.x),
                .y = fmaF32(r1_nu, bt.y, -ka.y),
                .z = fmaF32(r1_nu, bt.z, -ka.z),
            };
            inline for (0..4) |mb| {
                if (@as(u32, @intCast(mb)) < n_mb) {
                    const am = am_v[mb];
                    a[mb].r = fmaF32(am, dlt.r, a[mb].r);
                    a[mb].x = fmaF32(am, dlt.x, a[mb].x);
                    a[mb].y = fmaF32(am, dlt.y, a[mb].y);
                    a[mb].z = fmaF32(am, dlt.z, a[mb].z);
                }
            }
            barSync();
        }
        inline for (0..4) |mb| {
            const slot = @as(u32, @intCast(mb)) * 64 + m;
            if (slot < M) {
                const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
                a2d_f32[o] = a[mb].r;
                a2d_f32[o + 1] = a[mb].x;
                a2d_f32[o + 2] = a[mb].y;
                a2d_f32[o + 3] = a[mb].z;
                na_s += qDot4(a[mb], a[mb]);
            }
        }
    } else {
        var mb: u32 = 0;
        while (mb < n_mb) : (mb += 1) {
            const slot = mb * 64 + m;
            if (slot < M) {
                const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
                a2d_f32[o] *= rho0;
                a2d_f32[o + 1] *= rho0;
                a2d_f32[o + 2] *= rho0;
                a2d_f32[o + 3] *= rho0;
            }
        }
        var t_loc: u32 = 0;
        while (t_loc < C) : (t_loc += 1) {
            const t = @as(usize, b) * @as(usize, C) + @as(usize, t_loc);
            const m_base = t * m_usz;
            var kr_s: f32 = 0.0;
            var kx_s: f32 = 0.0;
            var ky_s: f32 = 0.0;
            var kz_s: f32 = 0.0;
            mb = 0;
            while (mb < n_mb) : (mb += 1) {
                const slot = mb * 64 + m;
                if (slot < M) {
                    const am = A_f32[m_base + slot];
                    const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
                    kr_s = fmaF32(am, a2d_f32[o], kr_s);
                    kx_s = fmaF32(am, a2d_f32[o + 1], kx_s);
                    ky_s = fmaF32(am, a2d_f32[o + 2], ky_s);
                    kz_s = fmaF32(am, a2d_f32[o + 3], kz_s);
                }
            }
            const kr_w = warpSumF32(kr_s);
            const kx_w = warpSumF32(kx_s);
            const ky_w = warpSumF32(ky_s);
            const kz_w = warpSumF32(kz_s);
            if (lane == 0) {
                const sb = grp * 8 + half_w * 4;
                stSharedF32(sm_sc, sb, kr_w);
                stSharedF32(sm_sc, sb + 1, kx_w);
                stSharedF32(sm_sc, sb + 2, ky_w);
                stSharedF32(sm_sc, sb + 3, kz_w);
            }
            barSync();
            const gb = grp * 8;
            const kv = Quat{
                .r = ldSharedF32(sm_sc, gb) + ldSharedF32(sm_sc, gb + 4),
                .x = ldSharedF32(sm_sc, gb + 1) + ldSharedF32(sm_sc, gb + 5),
                .y = ldSharedF32(sm_sc, gb + 2) + ldSharedF32(sm_sc, gb + 6),
                .z = ldSharedF32(sm_sc, gb + 3) + ldSharedF32(sm_sc, gb + 7),
            };
            const t4 = t * 4;
            const bt = Quat{ .r = bt_f32[t4], .x = bt_f32[t4 + 1], .y = bt_f32[t4 + 2], .z = bt_f32[t4 + 3] };
            const nu = uoroSign(eff_seed, b, t_loc);
            const rho1 = @sqrt(@sqrt(4.0 / (qDot4(bt, bt) + 1.0e-8)));
            const r1_nu = rho1 * nu;
            const ka = qMul(bt, kv);
            const dlt = Quat{
                .r = fmaF32(r1_nu, bt.r, -ka.r),
                .x = fmaF32(r1_nu, bt.x, -ka.x),
                .y = fmaF32(r1_nu, bt.y, -ka.y),
                .z = fmaF32(r1_nu, bt.z, -ka.z),
            };
            mb = 0;
            while (mb < n_mb) : (mb += 1) {
                const slot = mb * 64 + m;
                if (slot < M) {
                    const am = A_f32[m_base + slot];
                    const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
                    a2d_f32[o] = fmaF32(am, dlt.r, a2d_f32[o]);
                    a2d_f32[o + 1] = fmaF32(am, dlt.x, a2d_f32[o + 1]);
                    a2d_f32[o + 2] = fmaF32(am, dlt.y, a2d_f32[o + 2]);
                    a2d_f32[o + 3] = fmaF32(am, dlt.z, a2d_f32[o + 3]);
                }
            }
            barSync();
        }
        mb = 0;
        while (mb < n_mb) : (mb += 1) {
            const slot = mb * 64 + m;
            if (slot < M) {
                const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
                const av = Quat{ .r = a2d_f32[o], .x = a2d_f32[o + 1], .y = a2d_f32[o + 2], .z = a2d_f32[o + 3] };
                na_s += qDot4(av, av);
            }
        }
    }
    const na_w = warpSumF32(na_s);
    if (lane == 0) {
        const dst_ptr = @intFromPtr(&norm_a_out[b]);
        asm volatile ("red.global.add.f32 [%[ptr]], %[val];"
            :
            : [ptr] "l" (dst_ptr),
              [val] "f" (na_w),
            : .{ .memory = true }
        );
    }
}

export fn uoro_q2d_dot(
    dH0_f32: [*]addrspace(.global) const f32,
    a2d_pre_f32: [*]addrspace(.global) const f32,
    out_s_f32: [*]addrspace(.global) f32,
    B: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * qd) return;
    const b = idx / qd;
    const k = idx - b * qd;
    const d_usz: usize = D;
    const m_usz: usize = M;
    const h_base: usize = @as(usize, b) * m_usz * d_usz;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var mi: u32 = 0;
    while (mi < M) : (mi += 1) {
        const o = h_base + @as(usize, mi) * d_usz + 4 * k;
        const d0 = dH0_f32[o];
        const d1 = dH0_f32[o + 1];
        const d2 = dH0_f32[o + 2];
        const d3 = dH0_f32[o + 3];
        const ar = a2d_pre_f32[o];
        const ax = a2d_pre_f32[o + 1];
        const ay = a2d_pre_f32[o + 2];
        const az = a2d_pre_f32[o + 3];
        s0 += d0 * ar + d1 * ax + d2 * ay + d3 * az;
        s1 += -d0 * ax + d1 * ar + d2 * az - d3 * ay;
        s2 += -d0 * ay - d1 * az + d2 * ar + d3 * ax;
        s3 += -d0 * az + d1 * ay - d2 * ax + d3 * ar;
    }
    const so: usize = @as(usize, idx) * 4;
    out_s_f32[so] = s0;
    out_s_f32[so + 1] = s1;
    out_s_f32[so + 2] = s2;
    out_s_f32[so + 3] = s3;
}

export fn uoro_step_inc(step_ptr: [*]addrspace(.global) u32) callconv(.nvptx_kernel) void {
    if (tidX() == 0) step_ptr[0] +%= 1;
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

export fn finalize_grad_clip(
    partial_sq_f32: [*]addrspace(.global) const f32,
    loss_nats_f32: ?[*]addrspace(.global) const f32,
    inout_scale_norm_bpb_f32: [*]addrspace(.global) f32,
    n_blocks: u32,
    loss_T: u32,
    inv_tokens: f32,
    max_grad_norm: f32,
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
            const gnorm = sqrtExactF32(tot_sq);
            var clip_coef: f32 = 1.0;
            if (max_grad_norm < 0.0) {
                clip_coef = rsqrtExactF32(tot_sq + 1.0e-12);
            } else if (max_grad_norm > 0.0 and gnorm > max_grad_norm) {
                clip_coef = max_grad_norm * rsqrtExactF32(tot_sq + 1.0e-12);
            }
            inout_scale_norm_bpb_f32[0] = inv_tokens * clip_coef;
            inout_scale_norm_bpb_f32[1] = gnorm;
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
        const b = fmaF32(beta1, m_new, g);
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
    const inv_n = rsqrtExactF32(tot + 1.0e-14);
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
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n_elems) return;
    out_B_bf16[idx] = f32ToBf16Bits(fmaF32(-4.7750, A_f32[idx], 2.0315 * A2_f32[idx]));
}

export fn muon_ns_step_bf16(
    X_bf16: [*]addrspace(.global) u16,
    XB_f32: [*]addrspace(.global) const f32,
    n_elems: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n_elems) return;
    X_bf16[idx] = f32ToBf16Bits(fmaF32(3.4445, bf16BitsToF32(X_bf16[idx]), XB_f32[idx]));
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
