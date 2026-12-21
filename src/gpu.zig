//! Minimal CUDA Engine & `C = 32` Compact WY / Blelloch Tensor-Core Parallel Scan (`src/gpu.zig`).
//!
//! Pure canonical Quaternion (`H x H`) architecture — zero dead ablations, zero clamps.
//! `n_ch == 1` (`C = 32`) runs in a single Tensor-Core tile (`0` Blelloch tree sweeps).
//! `n_ch = 2^K` (`C > 32`) runs a work-efficient Blelloch scan reusing forward `A_tree` via `CUBLAS_OP_T`.

const std = @import("std");
pub const cu = @import("cuda.zig");
const ckpt = @import("ckpt.zig");
const cpu = @import("cpu.zig");

pub const C_CHUNK: u32 = 32;
pub const qhn_cubin = @embedFile("qhn_cubin");

pub const KernelSuite = struct {
    f32_to_bf16: cu.CUfunction = null,
    embed_rms_norm_fwd_bf16: cu.CUfunction = null,
    embed_grad_tile_f32: cu.CUfunction = null,
    residual_add_rms_norm_fwd_bf16: cu.CUfunction = null,
    rms_norm_bwd_add_f32: cu.CUfunction = null,
    reduce_rows_add_f32: cu.CUfunction = null,
    softmax_ce_fwd_bwd: cu.CUfunction = null,

    quat_1d_fwd_pass1: cu.CUfunction = null,
    quat_1d_fwd_interchunk: cu.CUfunction = null,
    quat_1d_fwd_emit: cu.CUfunction = null,
    quat_1d_bwd_pass1: cu.CUfunction = null,
    quat_1d_bwd_interchunk: cu.CUfunction = null,
    quat_1d_bwd_emit: cu.CUfunction = null,

    q2d_prep_fwd_wy: cu.CUfunction = null,
    q2d_build_T_inv_L_and_QA: cu.CUfunction = null,
    q2d_tinv_rank8_mma: cu.CUfunction = null,
    q2d_expand_M_to_A256: cu.CUfunction = null,
    q2d_elem_op: cu.CUfunction = null,
    q2d_planar_interleave: cu.CUfunction = null,
    q2d_mask_dQA_dAA: cu.CUfunction = null,
    q2d_chunk_prep_bwd: cu.CUfunction = null,

    bf16_to_f32: cu.CUfunction = null,
    rtrl_q1d_grad_add: cu.CUfunction = null,
    rtrl_q1d_prep_tile: cu.CUfunction = null,
    rtrl_q1d_mul_P: cu.CUfunction = null,
    rtrl_q2d_pack_dH0: cu.CUfunction = null,
    rtrl_q2d_beta_innov: cu.CUfunction = null,

    grad_norm_partial_sq: cu.CUfunction = null,
    finalize_step_telemetry: cu.CUfunction = null,
    resolvent_adam_row_stats: cu.CUfunction = null,
    resolvent_adam_col_stats: cu.CUfunction = null,
    resolvent_adam_col_mean: cu.CUfunction = null,
    muon_nesterov_sq: cu.CUfunction = null,
    muon_norm_to_bf16: cu.CUfunction = null,
    muon_ns_combine: cu.CUfunction = null,
    muon_ns_step_bf16: cu.CUfunction = null,
    muon_apply_update: cu.CUfunction = null,
    muon_radam_emb_bias: cu.CUfunction = null,

    pub fn load(cmod: cu.CUmodule) KernelSuite {
        var k = KernelSuite{};
        cu.checkCu(cu.cuModuleGetFunction(&k.f32_to_bf16, cmod, "f32_to_bf16"), "f32_to_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&k.embed_rms_norm_fwd_bf16, cmod, "embed_rms_norm_fwd_bf16"), "embed_rms_norm_fwd_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&k.embed_grad_tile_f32, cmod, "embed_grad_tile_f32"), "embed_grad_tile_f32");
        cu.checkCu(cu.cuModuleGetFunction(&k.residual_add_rms_norm_fwd_bf16, cmod, "residual_add_rms_norm_fwd_bf16"), "residual_add_rms_norm_fwd_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&k.rms_norm_bwd_add_f32, cmod, "rms_norm_bwd_add_f32"), "rms_norm_bwd_add_f32");
        cu.checkCu(cu.cuModuleGetFunction(&k.reduce_rows_add_f32, cmod, "reduce_rows_add_f32"), "reduce_rows_add_f32");
        cu.checkCu(cu.cuModuleGetFunction(&k.softmax_ce_fwd_bwd, cmod, "softmax_ce_fwd_bwd"), "softmax_ce_fwd_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_fwd_pass1, cmod, "quat_1d_fwd_pass1"), "quat_1d_fwd_pass1");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_fwd_interchunk, cmod, "quat_1d_fwd_interchunk"), "quat_1d_fwd_interchunk");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_fwd_emit, cmod, "quat_1d_fwd_emit"), "quat_1d_fwd_emit");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_bwd_pass1, cmod, "quat_1d_bwd_pass1"), "quat_1d_bwd_pass1");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_bwd_interchunk, cmod, "quat_1d_bwd_interchunk"), "quat_1d_bwd_interchunk");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_bwd_emit, cmod, "quat_1d_bwd_emit"), "quat_1d_bwd_emit");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_prep_fwd_wy, cmod, "q2d_prep_fwd_wy"), "q2d_prep_fwd_wy");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_build_T_inv_L_and_QA, cmod, "q2d_build_T_inv_L_and_QA"), "q2d_build_T_inv_L_and_QA");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_tinv_rank8_mma, cmod, "q2d_tinv_rank8_mma"), "q2d_tinv_rank8_mma");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_expand_M_to_A256, cmod, "q2d_expand_M_to_A256"), "q2d_expand_M_to_A256");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_elem_op, cmod, "q2d_elem_op"), "q2d_elem_op");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_planar_interleave, cmod, "q2d_planar_interleave"), "q2d_planar_interleave");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_mask_dQA_dAA, cmod, "q2d_mask_dQA_dAA"), "q2d_mask_dQA_dAA");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_chunk_prep_bwd, cmod, "q2d_chunk_prep_bwd"), "q2d_chunk_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&k.bf16_to_f32, cmod, "bf16_to_f32"), "bf16_to_f32");
        cu.checkCu(cu.cuModuleGetFunction(&k.rtrl_q1d_grad_add, cmod, "rtrl_q1d_grad_add"), "rtrl_q1d_grad_add");
        cu.checkCu(cu.cuModuleGetFunction(&k.rtrl_q1d_prep_tile, cmod, "rtrl_q1d_prep_tile"), "rtrl_q1d_prep_tile");
        cu.checkCu(cu.cuModuleGetFunction(&k.rtrl_q1d_mul_P, cmod, "rtrl_q1d_mul_P"), "rtrl_q1d_mul_P");
        cu.checkCu(cu.cuModuleGetFunction(&k.rtrl_q2d_pack_dH0, cmod, "rtrl_q2d_pack_dH0"), "rtrl_q2d_pack_dH0");
        cu.checkCu(cu.cuModuleGetFunction(&k.rtrl_q2d_beta_innov, cmod, "rtrl_q2d_beta_innov"), "rtrl_q2d_beta_innov");
        cu.checkCu(cu.cuModuleGetFunction(&k.grad_norm_partial_sq, cmod, "grad_norm_partial_sq"), "grad_norm_partial_sq");
        cu.checkCu(cu.cuModuleGetFunction(&k.finalize_step_telemetry, cmod, "finalize_step_telemetry"), "finalize_step_telemetry");
        cu.checkCu(cu.cuModuleGetFunction(&k.resolvent_adam_row_stats, cmod, "resolvent_adam_row_stats"), "resolvent_adam_row_stats");
        cu.checkCu(cu.cuModuleGetFunction(&k.resolvent_adam_col_stats, cmod, "resolvent_adam_col_stats"), "resolvent_adam_col_stats");
        cu.checkCu(cu.cuModuleGetFunction(&k.resolvent_adam_col_mean, cmod, "resolvent_adam_col_mean"), "resolvent_adam_col_mean");
        cu.checkCu(cu.cuModuleGetFunction(&k.muon_nesterov_sq, cmod, "muon_nesterov_sq"), "muon_nesterov_sq");
        cu.checkCu(cu.cuModuleGetFunction(&k.muon_norm_to_bf16, cmod, "muon_norm_to_bf16"), "muon_norm_to_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&k.muon_ns_combine, cmod, "muon_ns_combine"), "muon_ns_combine");
        cu.checkCu(cu.cuModuleGetFunction(&k.muon_ns_step_bf16, cmod, "muon_ns_step_bf16"), "muon_ns_step_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&k.muon_apply_update, cmod, "muon_apply_update"), "muon_apply_update");
        cu.checkCu(cu.cuModuleGetFunction(&k.muon_radam_emb_bias, cmod, "muon_radam_emb_bias"), "muon_radam_emb_bias");
        return k;
    }
};

pub fn estimatePermBytes(lay: ckpt.Layout, B: u32, extra_states: usize) usize {
    const b_u: usize = B;
    const state_bytes_1 = lay.stateFloats() * @sizeOf(f32);
    const param_bytes = lay.n_total * 2 * @sizeOf(f32) + lay.n_decay * @sizeOf(u16);
    const muon_bytes = lay.n_total * @sizeOf(f32) + (256 + lay.D + lay.L * lay.D + 64) * @sizeOf(f32) + b_u * 4096 * 12;
    const n1d: usize = lay.n1d();
    const n2d: usize = lay.n2d();
    const h_u: usize = ckpt.H_2D;
    const mh_u: usize = lay.mHead();
    const rtrl_bytes = (n1d * lay.D + n2d * h_u * 4 * mh_u) * b_u * lay.D * @sizeOf(f32) + 512;
    return param_bytes + muon_bytes + rtrl_bytes + state_bytes_1 * (b_u + extra_states) + 48 * 1024 * 1024;
}

pub fn estimateWorkBytes(lay: ckpt.Layout, B: u32, C: u32, for_training: bool) usize {
    const b_u: usize = B;
    const c_u: usize = C;
    const t_u: usize = b_u * c_u;
    const n_ch: usize = @max(@as(usize, 1), c_u / C_CHUNK);
    const h_u: usize = ckpt.H_2D;
    const mh_u: usize = lay.mHead();
    const dh_u: usize = lay.dHead();
    const bh_u: usize = b_u * h_u;
    const th_u: usize = t_u * h_u;
    const nch_u: usize = bh_u * n_ch;
    const n1d: usize = if (for_training) lay.n1d() else 1;
    const n2d: usize = if (for_training) lay.n2d() else 1;
    const td_f32 = t_u * lay.D * @sizeOf(f32);
    const m4h = 4 * mh_u;

    var bytes: usize = (lay.L + 1) * (td_f32 + t_u * lay.D * @sizeOf(u16) + t_u * @sizeOf(f32));
    bytes += n1d * (t_u * 2 * lay.D * @sizeOf(f32) + td_f32 + b_u * lay.D * @sizeOf(f32));
    bytes += n2d * (4 * td_f32 + 2 * th_u * mh_u * @sizeOf(f32) + 2 * th_u * 4 * @sizeOf(f32) + 2 * th_u * @sizeOf(f32));
    bytes += n2d * (nch_u * 4096 * @sizeOf(f32) + nch_u * mh_u * m4h * @sizeOf(f32) + 2 * nch_u * 1024 * @sizeOf(f32));
    bytes += n2d * (2 * nch_u * m4h * m4h * @sizeOf(f32) + nch_u * mh_u * dh_u * @sizeOf(f32));
    bytes += 4 * th_u * m4h * @sizeOf(f32) + 3 * nch_u * mh_u * dh_u * @sizeOf(f32) + 2 * nch_u * 1024 * @sizeOf(f32) + th_u * 4 * @sizeOf(f32);
    bytes += t_u * lay.P * @sizeOf(f32) + t_u * 256 * @sizeOf(f32);
    if (for_training) {
        const n_ech: usize = (t_u + 127) / 128;
        const rtrl_tmp1 = @max(t_u * lay.D, @max(bh_u * 128 * lay.D, b_u * 4 * mh_u * lay.D));
        const rtrl_tmp2 = @max(t_u * lay.D, bh_u * 128 * lay.D);
        const rtrl_work = (b_u * lay.D + rtrl_tmp1 + rtrl_tmp2) * @sizeOf(f32);
        bytes += n_ech * 256 * lay.D * @sizeOf(f32) + t_u * @max(lay.P, 2 * lay.D) * @sizeOf(u16) + 8 * td_f32 + rtrl_work;
        const max_chunk: usize = if (lay.D >= 2048) 16 else 64;
        const max_mat: usize = @max(lay.D * lay.D, (lay.P - lay.D) * lay.D);
        const muon_work = max_chunk * max_mat * 18 + max_chunk * 64;
        bytes = @max(bytes, muon_work);
    }
    return bytes + 48 * 1024 * 1024;
}

pub const GpuEngine = struct {
    dev: cu.CUdevice = 0,
    ctx: cu.CUcontext = null,
    gpu_name: [128]u8 = @splat(0),
    sm_version: i32 = 0,
    vram_total_bytes: usize = 0,
    cmod: cu.CUmodule = null,
    k: KernelSuite = .{},
    stream: cu.CUstream = null,
    blas: cu.cublasHandle_t = null,
    perm_arena: cu.VramArena = .{},
    work_arena: cu.VramArena = .{},

    pub fn init(perm_bytes: usize, work_bytes: usize) GpuEngine {
        var self = GpuEngine{};
        cu.checkCu(cu.cuInit(0), "cuInit");
        cu.checkCu(cu.cuDeviceGet(&self.dev, 0), "cuDeviceGet");
        cu.checkCu(cu.cuDeviceGetName(&self.gpu_name, 128, self.dev), "cuDeviceGetName");
        cu.checkCu(cu.cuDevicePrimaryCtxRetain(&self.ctx, self.dev), "cuDevicePrimaryCtxRetain");
        cu.checkCu(cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent");
        const caps = cu.queryDeviceCaps(self.dev);
        self.sm_version = caps.sm;
        self.vram_total_bytes = caps.total_bytes;

        cu.checkCu(cu.cuStreamCreate(&self.stream, cu.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        cu.checkCu(cu.cublasCreate_v2(&self.blas), "cublasCreate_v2");
        cu.checkCu(cu.cublasSetStream_v2(self.blas, self.stream), "cublasSetStream_v2");

        cu.checkCu(cu.cuModuleLoadData(&self.cmod, qhn_cubin.ptr), "cuModuleLoadData(qhn_cubin)");
        self.k = KernelSuite.load(self.cmod);

        self.perm_arena = cu.VramArena.init(perm_bytes);
        self.work_arena = cu.VramArena.init(work_bytes);
        if (perm_bytes >= 8 * 1024 * 1024) {
            const ws_bytes: usize = 4 * 1024 * 1024;
            const ws_ptr = self.perm_arena.alloc(ws_bytes);
            cu.checkCu(cu.cublasSetWorkspace_v2(self.blas, @ptrFromInt(@as(usize, @intCast(ws_ptr))), ws_bytes), "cublasSetWorkspace_v2");
        }
        return self;
    }

    pub fn deinit(self: *GpuEngine) void {
        if (self.stream != null) self.sync();
        if (self.blas != null) _ = cu.cublasDestroy_v2(self.blas);
        self.work_arena.deinit();
        self.perm_arena.deinit();
        if (self.stream != null) _ = cu.cuStreamDestroy_v2(self.stream);
    }

    pub inline fn sync(self: *const GpuEngine) void {
        cu.checkCu(cu.cuStreamSynchronize(self.stream), "cuStreamSynchronize");
    }

    pub fn pinPersistentInL2(self: *const GpuEngine) usize {
        return cu.pinRegionInL2Sram(self.dev, self.stream, self.perm_arena.base, self.perm_arena.offset);
    }

    pub fn gpuNameSlice(self: *const GpuEngine) []const u8 {
        const z = std.mem.indexOfScalar(u8, &self.gpu_name, 0) orelse self.gpu_name.len;
        return self.gpu_name[0..z];
    }
};

/// Work-efficient Blelloch Tensor-Core tree scan for `2D` Quaternion Householder (`n_ch = 2^K`).
/// Forward populates `d_A_tree` (`[lvl=0..K]`) and `d_H_hist`; backward reuses `d_A_tree` via `CUBLAS_OP_T` (`0` `A@A` GEMMs).
pub fn blellochScan2d(
    blas: cu.cublasHandle_t,
    stream: cu.CUstream,
    fn_expand: cu.CUfunction,
    d_Mm: cu.CUdeviceptr,
    d_Q: cu.CUdeviceptr,
    d_A_tree: cu.CUdeviceptr,
    d_H: cu.CUdeviceptr,
    d_H_hist: cu.CUdeviceptr,
    B: u32,
    n_ch: u32,
    D: u32,
    M: u32,
    is_bwd: u32,
) void {
    const NC: u32 = B * n_ch;
    const qd: u32 = D >> 2;
    const m4: u32 = 4 * M;
    const st_a: usize = @as(usize, m4) * @as(usize, m4);
    const a_bytes: usize = st_a * @sizeOf(f32);
    const st_q: usize = @as(usize, m4) * @as(usize, qd);
    const q_bytes: usize = st_q * @sizeOf(f32);

    if (is_bwd == 0) {
        var pm = d_Mm;
        var pa = d_A_tree;
        var pnc = NC;
        var pbwd: u32 = 0;
        var pm_u = M;
        const blocks_per_ch: u32 = (M * M + 255) / 256;
        var args = [_]*anyopaque{ @ptrCast(&pm), @ptrCast(&pa), @ptrCast(&pnc), @ptrCast(&pbwd), @ptrCast(&pm_u) };
        cu.checkCu(cu.cuLaunchKernel(fn_expand, NC * blocks_per_ch, 1, 1, 256, 1, 1, 0, stream, &args, null), "q2d_expand_M_to_A256");
    }

    const K: u32 = @ctz(n_ch);
    var lvl_off: [16]usize = undefined;
    var cur_off: usize = 0;
    for (0..K + 1) |l| {
        lvl_off[l] = cur_off;
        cur_off += (@as(usize, NC) >> @intCast(l)) * a_bytes;
    }

    // 1. Up-sweep
    for (0..K) |l| {
        const s: u32 = @as(u32, 1) << @intCast(l);
        const step: u32 = s << 1;
        const cnt_all: u32 = NC >> @intCast(l + 1);
        const a_cur = d_A_tree + lvl_off[l];
        const a_nxt = d_A_tree + lvl_off[l + 1];
        const st_q_step = @as(usize, step) * st_q;
        if (is_bwd == 0) {
            cu.gemmStridedBatchedRowMajorTF32(blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, m4, qd, m4, 1.0, a_cur + a_bytes, 2 * st_a, d_Q + @as(usize, s - 1) * q_bytes, st_q_step, 1.0, d_Q + @as(usize, step - 1) * q_bytes, st_q_step, cnt_all);
            cu.gemmStridedBatchedRowMajorTF32(blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, m4, m4, m4, 1.0, a_cur + a_bytes, 2 * st_a, a_cur, 2 * st_a, 0.0, a_nxt, st_a, cnt_all);
        } else {
            cu.gemmStridedBatchedRowMajorTF32(blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m4, qd, m4, 1.0, a_cur, 2 * st_a, d_Q + @as(usize, s) * q_bytes, st_q_step, 1.0, d_Q, st_q_step, cnt_all);
        }
    }

    // 2. Root & pre-populate `d_H_hist`
    if (n_ch == 1) {
        if (is_bwd == 0) {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_hist, d_H, @as(usize, B) * q_bytes, stream), "bl_h0_1");
            cu.gemmStridedBatchedRowMajorTF32(blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, m4, qd, m4, 1.0, d_A_tree, st_a, d_H, st_q, 1.0, d_Q, st_q, B);
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H, d_Q, @as(usize, B) * q_bytes, stream), "bl_hf_1");
        } else {
            cu.checkCu(cu.cuMemsetD32Async(d_H_hist, 0, @intCast(@as(usize, B) * st_q), stream), "bl_dh0_1");
        }
    } else for (0..B) |b| {
        const b_q = b * @as(usize, n_ch) * q_bytes;
        const b_h = b * q_bytes;
        if (is_bwd == 0) {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_hist + b_q, d_H + b_h, q_bytes, stream), "bl_h0");
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_hist + b_q + q_bytes, d_Q + b_q, @as(usize, n_ch - 1) * q_bytes, stream), "bl_pre");
            cu.gemmStridedBatchedRowMajorTF32(blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, m4, qd, m4, 1.0, d_A_tree + lvl_off[K] + b * a_bytes, st_a, d_H + b_h, st_q, 1.0, d_Q + b_q + @as(usize, n_ch - 1) * q_bytes, st_q, 1);
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H + b_h, d_Q + b_q + @as(usize, n_ch - 1) * q_bytes, q_bytes, stream), "bl_hf");
        } else {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_hist + b_q, d_Q + b_q + q_bytes, @as(usize, n_ch - 1) * q_bytes, stream), "bl_dpre");
            cu.checkCu(cu.cuMemsetD8Async(d_H_hist + b_q + @as(usize, n_ch - 1) * q_bytes, 0, q_bytes, stream), "bl_dh0");
        }
    }

    // 3. Down-sweep
    if (K > 0) {
        var l_rev: u32 = if (is_bwd == 0) K else (K - 1);
        while (l_rev > 0) {
            l_rev -= 1;
            const s: u32 = @as(u32, 1) << @intCast(l_rev);
            const step: u32 = s << 1;
            const cnt_all: u32 = NC >> @intCast(l_rev + 1);
            const a_cur = d_A_tree + lvl_off[l_rev];
            const st_q_step = @as(usize, step) * st_q;
            if (is_bwd == 0) {
                cu.gemmStridedBatchedRowMajorTF32(blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, m4, qd, m4, 1.0, a_cur, 2 * st_a, d_H_hist, st_q_step, 1.0, d_H_hist + @as(usize, s) * q_bytes, st_q_step, cnt_all);
            } else {
                cu.gemmStridedBatchedRowMajorTF32(blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m4, qd, m4, 1.0, a_cur + a_bytes, 2 * st_a, d_H_hist + @as(usize, step - 1) * q_bytes, st_q_step, 1.0, d_H_hist + @as(usize, s - 1) * q_bytes, st_q_step, cnt_all);
            }
        }
    }
}

pub const GpuModel = struct {
    lay: ckpt.Layout,
    opt_step: u64 = 0,
    d_W_f32: cu.CUdeviceptr,
    d_W_bf16: cu.CUdeviceptr,
    d_grad_f32: cu.CUdeviceptr,
    // Optional tile-entry boundary adjoints (`0` disables; used by external diagnostics).
    d_dh0_1d: cu.CUdeviceptr = 0, // [n1d, B, D]
    d_dH0_2d: cu.CUdeviceptr = 0, // [n2d, H, B, m_h, d_h]
    // Optional logits capture buffer (`T * 256 * f32`) for S_5 / MQAR evaluation.
    out_scores_capture: cu.CUdeviceptr = 0,
    // Exact Zero-Noise Quaternion RTRL (`Z_1D` [n1d, B, D, D] + `Z_2D` [n2d, H, B, 4*m_h, D], C = infinity).
    use_rtrl: bool = false,
    rtrl_b_cap: u32 = 0,
    d_rtrl_z1d: cu.CUdeviceptr = 0,
    d_rtrl_z2d: cu.CUdeviceptr = 0,

    pub fn initFromHost(eng: *GpuEngine, lay: ckpt.Layout, opt_step: u64, host_W: []const f32) GpuModel {
        std.debug.assert(host_W.len == lay.n_total);
        const self = GpuModel{
            .lay = lay,
            .opt_step = opt_step,
            .d_W_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32)),
            .d_W_bf16 = eng.perm_arena.alloc(lay.n_decay * @sizeOf(u16)),
            .d_grad_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32)),
        };
        self.uploadWeights(eng, host_W);
        self.zeroGrad(eng);
        return self;
    }

    pub fn initFromCpu(eng: *GpuEngine, m: *const cpu.CpuModel) GpuModel {
        return initFromHost(eng, m.lay, m.opt_step, m.W);
    }

    pub fn uploadWeights(self: *const GpuModel, eng: *const GpuEngine, host_W: []const f32) void {
        std.debug.assert(host_W.len == self.lay.n_total);
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_W_f32, host_W.ptr, self.lay.n_total * @sizeOf(f32), eng.stream), "upload W");
        var ps = self.d_W_f32;
        var pd = self.d_W_bf16;
        var pn: u32 = @intCast(self.lay.n_decay);
        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pn) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (pn + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "W f32_to_bf16");
    }

    pub fn downloadWeights(self: *const GpuModel, eng: *const GpuEngine, out_W: []f32) void {
        std.debug.assert(out_W.len == self.lay.n_total);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(out_W.ptr, self.d_W_f32, self.lay.n_total * @sizeOf(f32), eng.stream), "download W");
        eng.sync();
    }

    pub fn zeroGrad(self: *const GpuModel, eng: *const GpuEngine) void {
        cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, self.lay.n_total, eng.stream), "zero grad");
    }

    pub fn downloadGrad(self: *const GpuModel, eng: *const GpuEngine, out_grad: []f32) void {
        std.debug.assert(out_grad.len == self.lay.n_total);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(out_grad.ptr, self.d_grad_f32, self.lay.n_total * @sizeOf(f32), eng.stream), "download grad");
        eng.sync();
    }

    pub fn allocBatchState(self: *const GpuModel, eng: *GpuEngine, B: u32) cu.CUdeviceptr {
        const ptr = eng.perm_arena.alloc(self.lay.stateFloats() * @as(usize, B) * @sizeOf(f32));
        self.zeroBatchState(eng, ptr, B);
        return ptr;
    }

    pub fn zeroBatchState(self: *const GpuModel, eng: *const GpuEngine, d_state: cu.CUdeviceptr, B: u32) void {
        cu.checkCu(cu.cuMemsetD32Async(d_state, 0, self.lay.stateFloats() * @as(usize, B), eng.stream), "zero state");
    }

    pub fn uploadBatchState(self: *const GpuModel, eng: *const GpuEngine, d_state: cu.CUdeviceptr, host_state: []const f32, B: u32) void {
        std.debug.assert(host_state.len == self.lay.stateFloats() * @as(usize, B));
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_state, host_state.ptr, host_state.len * @sizeOf(f32), eng.stream), "upload state");
    }

    pub fn downloadBatchState(self: *const GpuModel, eng: *const GpuEngine, d_state: cu.CUdeviceptr, out_state: []f32, B: u32) void {
        std.debug.assert(out_state.len == self.lay.stateFloats() * @as(usize, B));
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(out_state.ptr, d_state, out_state.len * @sizeOf(f32), eng.stream), "download state");
        eng.sync();
    }

    pub fn enableRtrl(self: *GpuModel, eng: *GpuEngine, B: u32) void {
        if (self.use_rtrl) {
            std.debug.assert(self.rtrl_b_cap == B);
            return;
        }
        const b_u: usize = B;
        const n1d: usize = self.lay.n1d();
        const n2d: usize = self.lay.n2d();
        const h_u: usize = ckpt.H_2D;
        const mh_u: usize = self.lay.mHead();
        self.d_rtrl_z1d = eng.perm_arena.alloc(n1d * b_u * self.lay.D * self.lay.D * @sizeOf(f32));
        self.d_rtrl_z2d = eng.perm_arena.alloc(n2d * h_u * b_u * 4 * mh_u * self.lay.D * @sizeOf(f32));
        self.rtrl_b_cap = B;
        self.use_rtrl = true;
        self.zeroRtrlState(eng);
        eng.sync();
    }

    pub fn zeroRtrlState(self: *const GpuModel, eng: *const GpuEngine) void {
        if (!self.use_rtrl) return;
        const b_u: usize = self.rtrl_b_cap;
        const n1d: usize = self.lay.n1d();
        const n2d: usize = self.lay.n2d();
        const h_u: usize = ckpt.H_2D;
        const mh_u: usize = self.lay.mHead();
        cu.checkCu(cu.cuMemsetD32Async(self.d_rtrl_z1d, 0, n1d * b_u * self.lay.D * self.lay.D, eng.stream), "z rtrl1d");
        cu.checkCu(cu.cuMemsetD32Async(self.d_rtrl_z2d, 0, n2d * h_u * b_u * 4 * mh_u * self.lay.D, eng.stream), "z rtrl2d");
    }

    pub fn resetLane(self: *const GpuModel, eng: *const GpuEngine, d_batch_state: cu.CUdeviceptr, B: u32, lane: u32) void {
        const b_u: usize = B;
        const ln: usize = lane;
        const h_u: usize = ckpt.H_2D;
        const mh_u: usize = self.lay.mHead();
        const dh_u: usize = self.lay.dHead();
        for (0..self.lay.L) |l| {
            const base_st = self.lay.offState(l) * b_u;
            if (self.lay.is1d(l)) {
                const off = (base_st + ln * self.lay.D) * @sizeOf(f32);
                cu.checkCu(cu.cuMemsetD32Async(d_batch_state + off, 0, self.lay.D, eng.stream), "rst st1d");
            } else {
                const mhdh = mh_u * dh_u;
                for (0..h_u) |h| {
                    const off = (base_st + (h * b_u + ln) * mhdh) * @sizeOf(f32);
                    cu.checkCu(cu.cuMemsetD32Async(d_batch_state + off, 0, mhdh, eng.stream), "rst st2d");
                }
            }
        }
        if (self.use_rtrl and B == self.rtrl_b_cap) {
            const n1d: usize = self.lay.n1d();
            const n2d: usize = self.lay.n2d();
            const dd = self.lay.D * self.lay.D;
            const z2_one = 4 * mh_u * self.lay.D;
            for (0..n1d) |i| {
                cu.checkCu(cu.cuMemsetD32Async(self.d_rtrl_z1d + (i * b_u + ln) * dd * @sizeOf(f32), 0, dd, eng.stream), "rst z1d");
            }
            for (0..n2d) |i| {
                for (0..h_u) |h| {
                    cu.checkCu(cu.cuMemsetD32Async(self.d_rtrl_z2d + ((i * h_u + h) * b_u + ln) * z2_one * @sizeOf(f32), 0, z2_one, eng.stream), "rst z2d");
                }
            }
        }
    }

    inline fn launchTinvRank8(
        eng: *const GpuEngine,
        d_ti: cu.CUdeviceptr,
        d_x: cu.CUdeviceptr,
        d_y: cu.CUdeviceptr,
        nc: u32,
        n_cols: u32,
        is_conj_t: u32,
        ti_stride_ch: u32,
        comptime label: []const u8,
    ) void {
        var pti = d_ti;
        var px = d_x;
        var py = d_y;
        var pnc = nc;
        var pn = n_cols;
        var pct = is_conj_t;
        var pst = ti_stride_ch;
        var args = [_]*anyopaque{ @ptrCast(&pti), @ptrCast(&px), @ptrCast(&py), @ptrCast(&pnc), @ptrCast(&pn), @ptrCast(&pct), @ptrCast(&pst) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_tinv_rank8_mma, nc, (n_cols + 15) / 16, 1, 128, 1, 1, 0, eng.stream, &args, null), label);
    }

    inline fn ptrWF32(self: *const GpuModel, off: usize) cu.CUdeviceptr {
        return self.d_W_f32 + off * @sizeOf(f32);
    }
    inline fn ptrWBf16(self: *const GpuModel, off: usize) cu.CUdeviceptr {
        return self.d_W_bf16 + off * @sizeOf(u16);
    }
    inline fn ptrGradF32(self: *const GpuModel, off: usize) cu.CUdeviceptr {
        return self.d_grad_f32 + off * @sizeOf(f32);
    }

    pub fn forwardBackwardBatch(
        self: *const GpuModel,
        eng: *GpuEngine,
        seq: []const i16,
        tgt: []const i32,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        do_backward: bool,
        host_loss_out: []f32,
    ) void {
        const t_u: usize = @as(usize, B) * @as(usize, C);
        std.debug.assert(seq.len == t_u and tgt.len == t_u and host_loss_out.len == t_u);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_seq = eng.work_arena.alloc(t_u * @sizeOf(i16));
        const d_tgt = eng.work_arena.alloc(t_u * @sizeOf(i32));
        const d_loss = eng.work_arena.alloc(t_u * @sizeOf(f32));
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, seq.ptr, t_u * @sizeOf(i16), eng.stream), "up seq");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, tgt.ptr, t_u * @sizeOf(i32), eng.stream), "up tgt");

        self.enqueueForwardBackwardDevice(eng, d_seq, d_tgt, d_batch_state, B, C, do_backward, d_loss);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(host_loss_out.ptr, d_loss, t_u * @sizeOf(f32), eng.stream), "dl loss");
        eng.sync();
    }

    pub fn enqueueForwardBackwardDevice(
        self: *const GpuModel,
        eng: *GpuEngine,
        d_seq: cu.CUdeviceptr,
        d_tgt: cu.CUdeviceptr,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        do_backward: bool,
        d_loss_out: cu.CUdeviceptr,
    ) void {
        const D: u32 = @intCast(self.lay.D);
        const L: u32 = @intCast(self.lay.L);
        const P: u32 = @intCast(self.lay.P);
        const H: u32 = @intCast(ckpt.H_2D);
        const m_h: u32 = @intCast(self.lay.mHead());
        const d_h: u32 = @intCast(self.lay.dHead());
        const qd: u32 = D >> 2;
        const qd_h: u32 = d_h >> 2;
        const n_ch: u32 = C / C_CHUNK;
        const B_h: u32 = B * H;
        const NC_h: u32 = B_h * n_ch;
        const T: u32 = B * C;
        const T_h: u32 = B_h * C;
        const c1d_ntc: u32 = (C + 127) / 128;

        std.debug.assert(D >= 16 and (D % 16) == 0);
        std.debug.assert(m_h >= 1 and d_h >= 4 and (d_h % 4) == 0);
        std.debug.assert(C >= C_CHUNK and (C % C_CHUNK) == 0);
        std.debug.assert((n_ch & (n_ch - 1)) == 0);

        const d_u: usize = D;
        const l_u: usize = L;
        const p_u: usize = P;
        const mh_u: usize = m_h;
        const dh_u: usize = d_h;
        const t_u: usize = T;
        const th_u: usize = T_h;
        const b_u: usize = B;
        const bh_u: usize = B_h;
        const n_ch_u: usize = n_ch;
        const nch_u: usize = NC_h;
        const n1d: usize = if (do_backward) self.lay.n1d() else 1;
        const n2d: usize = if (do_backward) self.lay.n2d() else 1;

        const td_f32 = t_u * d_u * @sizeOf(f32);
        const td_bf16 = t_u * d_u * @sizeOf(u16);
        const tmh_f32 = th_u * mh_u * @sizeOf(f32);
        const th4_f32 = th_u * 4 * @sizeOf(f32);
        const t_f32 = t_u * @sizeOf(f32);
        const th_f32 = th_u * @sizeOf(f32);
        const mhdh_bytes = mh_u * dh_u * @sizeOf(f32);
        const bd_bytes = b_u * d_u * @sizeOf(f32);
        const nch_mat = nch_u * 1024 * @sizeOf(f32);
        const nch_md = nch_u * mhdh_bytes;
        const nch_ti = nch_u * 4096 * @sizeOf(f32);
        const m4h_u: usize = 4 * mh_u;
        const nch_mm = nch_u * mh_u * m4h_u * @sizeOf(f32);
        const a0_stride = 2 * nch_u * m4h_u * m4h_u * @sizeOf(f32);

        const st_32dh: usize = 32 * dh_u;
        const st_32mh: usize = 32 * mh_u;
        const st_32_4mh: usize = 32 * m4h_u;
        const st_mhdh: usize = mh_u * dh_u;
        const st_mm4h: usize = mh_u * m4h_u;
        const st_3232: usize = 1024;
        const st_ti: usize = 4096;

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        // Forward buffers
        const d_X = eng.work_arena.alloc((l_u + 1) * td_f32);
        const d_Xn = eng.work_arena.alloc((l_u + 1) * td_bf16);
        const d_rstd = eng.work_arena.alloc((l_u + 1) * t_f32);
        const d_P_tmp = eng.work_arena.alloc(t_u * p_u * @sizeOf(f32));
        const d_Y_bf16 = eng.work_arena.alloc(l_u * td_bf16);
        const d_Y_f32 = eng.work_arena.alloc(td_f32);
        const d_proj = eng.work_arena.alloc(td_f32);
        const d_scores = eng.work_arena.alloc(t_u * 256 * @sizeOf(f32));

        // 1D Cayley buffers
        const d_UG_1d = eng.work_arena.alloc(n1d * t_u * 2 * d_u * @sizeOf(f32));
        const d_H1d_f32 = eng.work_arena.alloc(n1d * td_f32);
        const d_h1d_init = eng.work_arena.alloc(n1d * bd_bytes);
        const c1d_buf_bytes = b_u * @as(usize, c1d_ntc) * d_u * @sizeOf(f32);
        const d_cA = if (c1d_ntc > 1) eng.work_arena.alloc(c1d_buf_bytes) else 0;
        const d_cB = if (c1d_ntc > 1) eng.work_arena.alloc(c1d_buf_bytes) else 0;
        const d_cIn = if (c1d_ntc > 1) eng.work_arena.alloc(c1d_buf_bytes) else 0;

        // 2D Multi-Head Compact WY buffers (head-major `bh = h * B + b`)
        const d_U = eng.work_arena.alloc(n2d * td_f32);
        const d_A = eng.work_arena.alloc(n2d * tmh_f32);
        const d_Q = eng.work_arena.alloc(n2d * tmh_f32);
        const d_a_rs = eng.work_arena.alloc(n2d * th_f32);
        const d_q_rs = eng.work_arena.alloc(n2d * th_f32);
        const d_gw = eng.work_arena.alloc(n2d * th4_f32);
        const d_bt = eng.work_arena.alloc(n2d * th4_f32);
        const d_AH0_sv = eng.work_arena.alloc(n2d * td_f32);
        const d_TiL = eng.work_arena.alloc(n2d * nch_ti);
        const d_Mm = eng.work_arena.alloc(n2d * nch_mm);
        const d_QA = eng.work_arena.alloc(n2d * nch_mat);
        const d_AA = eng.work_arena.alloc(n2d * nch_mat);
        const d_Hh = eng.work_arena.alloc(n2d * nch_md);
        const d_W_eff = eng.work_arena.alloc(n2d * td_f32);
        const d_A0 = eng.work_arena.alloc(n2d * a0_stride);
        const d_A_sc = eng.work_arena.alloc(th_u * m4h_u * @sizeOf(f32));
        const d_U_sc = eng.work_arena.alloc(td_f32);
        const d_K0 = eng.work_arena.alloc(th_u * m4h_u * @sizeOf(f32));
        const d_Q_mats = eng.work_arena.alloc(nch_md);
        const d_st_p = eng.work_arena.alloc(bh_u * mhdh_bytes);

        // 1. Embed + RMSNorm(0)
        {
            var pe = self.ptrWF32(self.lay.offE());
            var ps = d_seq;
            var px = d_X;
            var pxn = d_Xn;
            var prs = d_rstd;
            var pt = T;
            var pd = D;
            var args = [_]*anyopaque{ @ptrCast(&pe), @ptrCast(&ps), @ptrCast(&px), @ptrCast(&pxn), @ptrCast(&prs), @ptrCast(&pt), @ptrCast(&pd) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.embed_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "emb_rms");
        }

        // 2. Forward Layers
        for (0..l_u) |l| {
            const d_X_l = d_X + l * td_f32;
            const d_X_next = d_X + (l + 1) * td_f32;
            const d_Xn_l = d_Xn + l * td_bf16;
            const d_Xn_next = d_Xn + (l + 1) * td_bf16;
            const d_rstd_next = d_rstd + (l + 1) * t_f32;
            const d_Yb_l = d_Y_bf16 + l * td_bf16;
            const d_st_l = d_batch_state + self.lay.offState(l) * b_u * @sizeOf(f32);

            if (self.lay.is1d(l)) {
                const idx1: usize = if (do_backward) self.lay.idx1d(l) else 0;
                const d_UG_l = d_UG_1d + idx1 * t_u * 2 * d_u * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_hi_l = d_h1d_init + idx1 * bd_bytes;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l));

                if (do_backward) {
                    cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_hi_l, d_st_l, bd_bytes, eng.stream), "q1d_sv_hi");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 2 * D, D, 1.0, d_Xn_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_UG_l, cu.CUDA_R_32F);
                const q1d_blks: u32 = (qd + 63) / 64;
                if (c1d_ntc > 1) {
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var pca = d_cA;
                        var pcb = d_cB;
                        var pc = C;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.quat_1d_fwd_pass1, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fp1");
                    }
                    {
                        var pca = d_cA;
                        var pcb = d_cB;
                        var phs = d_st_l;
                        var pcin = d_cIn;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.quat_1d_fwd_interchunk, q1d_blks, B, 1, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fic");
                    }
                }
                {
                    var pug = d_UG_l;
                    var pbg = d_bg_l;
                    var pcin = d_cIn;
                    var phs = d_st_l;
                    var phf = d_H1_l;
                    var phb = d_Yb_l;
                    var pc = C;
                    var pd = D;
                    var pntc = c1d_ntc;
                    var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pcin), @ptrCast(&phs), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.quat_1d_fwd_emit, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fem");
                }
            } else {
                const idx2: usize = if (do_backward) self.lay.idx2d(l) else 0;
                const d_U_l = d_U + idx2 * td_f32;
                const d_A_l = d_A + idx2 * tmh_f32;
                const d_Q_l = d_Q + idx2 * tmh_f32;
                const d_ars_l = d_a_rs + idx2 * th_f32;
                const d_qrs_l = d_q_rs + idx2 * th_f32;
                const d_gw_l = d_gw + idx2 * th4_f32;
                const d_bt_l = d_bt + idx2 * th4_f32;
                const d_ks_l = d_AH0_sv + idx2 * td_f32;
                const d_TiL_l = d_TiL + idx2 * nch_ti;
                const d_Mm_l = d_Mm + idx2 * nch_mm;
                const d_QA_l = d_QA + idx2 * nch_mat;
                const d_AA_l = d_AA + idx2 * nch_mat;
                const d_Hh_l = d_Hh + idx2 * nch_md;
                const d_W_l = d_W_eff + idx2 * td_f32;
                const d_A0_l = d_A0 + idx2 * a0_stride;

                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P, D, 1.0, d_Xn_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_P_tmp, cu.CUDA_R_32F);
                {
                    var pP = d_P_tmp;
                    var pbg = self.ptrWF32(self.lay.offBG(l));
                    var pU = d_U_l;
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pars = d_ars_l;
                    var pqrs = d_qrs_l;
                    var pgw = d_gw_l;
                    var pbt = d_bt_l;
                    var pasc = d_A_sc;
                    var pusc = d_U_sc;
                    var pB = B;
                    var pC = C;
                    var pH = H;
                    var pDh = d_h;
                    var pMh = m_h;
                    var pPs = P;
                    var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pbt), @ptrCast(&pasc), @ptrCast(&pusc), @ptrCast(&pB), @ptrCast(&pC), @ptrCast(&pH), @ptrCast(&pDh), @ptrCast(&pMh), @ptrCast(&pPs) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_prep_fwd_wy, (T_h + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_prep_fwd_wy");
                }
                {
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pbt = d_bt_l;
                    var pTi = d_TiL_l;
                    var pQA = d_QA_l;
                    var pAA = d_AA_l;
                    var pNC = NC_h;
                    var pM = m_h;
                    var args = [_]*anyopaque{ @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pTi), @ptrCast(&pQA), @ptrCast(&pAA), @ptrCast(&pNC), @ptrCast(&pM) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_build_T_inv_L_and_QA, NC_h, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_build_T_inv_L");
                }
                launchTinvRank8(eng, d_TiL_l, d_A_sc, d_K0, NC_h, m_h, 0, 1, "q2d_r8_K0");
                launchTinvRank8(eng, d_TiL_l, d_U_sc, d_W_l, NC_h, qd_h, 0, 1, "q2d_r8_W0");
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, 4 * m_h, 32, -1.0, d_A_l, st_32mh, d_K0, st_32_4mh, 0.0, d_Mm_l, st_mm4h, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, d_h, 32, 1.0, d_A_l, st_32mh, d_W_l, st_32dh, 0.0, d_Q_mats, st_mhdh, NC_h);

                const bhm_u32: u32 = B_h * m_h;
                {
                    var ps = d_st_l;
                    var pdf = d_st_p;
                    var pdb: cu.CUdeviceptr = 0;
                    var pT = bhm_u32;
                    var pDh = d_h;
                    var pti: u32 = 0;
                    var pH1: u32 = 1;
                    var pB1: u32 = 1;
                    var pC1: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pDh), @ptrCast(&pti), @ptrCast(&pH1), @ptrCast(&pB1), @ptrCast(&pC1) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (bhm_u32 * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_st_to_p");
                }
                blellochScan2d(eng.blas, eng.stream, eng.k.q2d_expand_M_to_A256, d_Mm_l, d_Q_mats, d_A0_l, d_st_p, d_Hh_l, B_h, n_ch, d_h, m_h, 0);
                {
                    var ps = d_st_p;
                    var pdf = d_st_l;
                    var pdb: cu.CUdeviceptr = 0;
                    var pT = bhm_u32;
                    var pDh = d_h;
                    var pti: u32 = 2;
                    var pH1: u32 = 1;
                    var pB1: u32 = 1;
                    var pC1: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pDh), @ptrCast(&pti), @ptrCast(&pH1), @ptrCast(&pB1), @ptrCast(&pC1) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (bhm_u32 * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_st_to_i");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, m_h, 1.0, d_A_l, st_32mh, d_Hh_l, st_mhdh, 0.0, d_ks_l, st_32dh, NC_h);
                {
                    var pa = d_U_l;
                    var pb = d_ks_l;
                    var pc = d_ks_l;
                    var pbt = d_bt_l;
                    var po = d_U_sc;
                    var pT = T_h;
                    var pDh = d_h;
                    var pmode: u32 = 0;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pDh), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_elem_op, (T_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_B_fwd");
                }
                launchTinvRank8(eng, d_TiL_l, d_U_sc, d_W_l, NC_h, qd_h, 0, 1, "q2d_r8_W1");
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, m_h, 1.0, d_Q_l, st_32mh, d_Hh_l, st_mhdh, 0.0, d_U_sc, st_32dh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, 32, 1.0, d_QA_l, st_3232, d_W_l, st_32dh, 1.0, d_U_sc, st_32dh, NC_h);
                {
                    var ps = d_U_sc;
                    var pdf = d_Y_f32;
                    var pdb = d_Yb_l;
                    var pT = T_h;
                    var pDh = d_h;
                    var pti: u32 = 1;
                    var pH = H;
                    var pB = B;
                    var pC = C;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pDh), @ptrCast(&pti), @ptrCast(&pH), @ptrCast(&pB), @ptrCast(&pC) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (T_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_Y_out");
                }
            }

            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_Yb_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
            {
                var pxp = d_X_l;
                var ppr = d_proj;
                var pxn = d_X_next;
                var pxnb = d_Xn_next;
                var prsn = d_rstd_next;
                var pt = T;
                var pd = D;
                var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "res_rms");
            }
        }

        // 3. Logits + Softmax CE
        const d_X_L = d_X + l_u * td_f32;
        const d_Xn_L = d_Xn + l_u * td_bf16;
        const d_rstd_L = d_rstd + l_u * t_f32;
        const d_dScores = if (do_backward) eng.work_arena.alloc(t_u * 256 * @sizeOf(u16)) else 0;
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 256, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offE()), cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        if (self.out_scores_capture != 0) {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(self.out_scores_capture, d_scores, t_u * 256 * @sizeOf(f32), eng.stream), "cap scores");
        }
        {
            var psc = d_scores;
            var ptg = d_tgt;
            var pls = d_loss_out;
            var pds = d_dScores;
            var pt = T;
            var pcg: u32 = if (do_backward) 1 else 0;
            var args = [_]*anyopaque{ @ptrCast(&psc), @ptrCast(&ptg), @ptrCast(&pls), @ptrCast(&pds), @ptrCast(&pt), @ptrCast(&pcg) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.softmax_ce_fwd_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "softmax_ce");
        }
        if (!do_backward) return;

        // 4. Backward Pass
        const d_dX = eng.work_arena.alloc(td_f32);
        const d_dX_bf16 = eng.work_arena.alloc(td_bf16);
        const d_dXn = eng.work_arena.alloc(td_f32);
        const d_dY = eng.work_arena.alloc(td_f32);
        const d_dW = eng.work_arena.alloc(td_f32);
        const d_dB = eng.work_arena.alloc(td_f32);
        const d_dU = eng.work_arena.alloc(td_f32);
        const d_dA = eng.work_arena.alloc(tmh_f32);
        const d_dQ = eng.work_arena.alloc(tmh_f32);
        const d_AAW = eng.work_arena.alloc(td_f32);
        const d_dH_hist = eng.work_arena.alloc(nch_md);
        const d_dQA = eng.work_arena.alloc(nch_mat);
        const d_dAA = eng.work_arena.alloc(nch_mat);
        const d_dgw = eng.work_arena.alloc(th4_f32);
        const d_dP_bf16 = eng.work_arena.alloc(t_u * @max(p_u, 2 * d_u) * @sizeOf(u16));
        const d_db_part_1d = eng.work_arena.alloc(c1d_buf_bytes);
        const e_chunk: u32 = 128;
        const n_ech: u32 = (T + e_chunk - 1) / e_chunk;
        const d_de_part = eng.work_arena.alloc(@as(usize, n_ech) * 256 * d_u * @sizeOf(f32));
        const do_rtrl = self.use_rtrl and do_backward and (B == self.rtrl_b_cap);
        const rtrl_t1_elems: usize = @max(t_u * d_u, @max(bh_u * 128 * d_u, b_u * 4 * mh_u * d_u));
        const rtrl_t2_elems: usize = @max(t_u * d_u, bh_u * 128 * d_u);
        const d_rtrl_dh0 = if (do_rtrl) eng.work_arena.alloc(bd_bytes) else 0;
        const d_rtrl_tmp1 = if (do_rtrl) eng.work_arena.alloc(rtrl_t1_elems * @sizeOf(f32)) else 0;
        const d_rtrl_tmp2 = if (do_rtrl) eng.work_arena.alloc(rtrl_t2_elems * @sizeOf(f32)) else 0;

        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 256, D, T, 1.0, d_dScores, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offE()), cu.CUDA_R_32F);
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 256, 1.0, d_dScores, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offE()), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
        {
            var pdxn = d_dXn;
            var px = d_X_L;
            var prs = d_rstd_L;
            var pdx = d_dX;
            var pdxb = d_dX_bf16;
            var pt = T;
            var pd = D;
            var padd: u32 = 0;
            var pebf: u32 = 1;
            var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd_top");
        }

        var l_rev: usize = l_u;
        while (l_rev > 0) {
            l_rev -= 1;
            const d_X_l = d_X + l_rev * td_f32;
            const d_Xn_l = d_Xn + l_rev * td_bf16;
            const d_rstd_l = d_rstd + l_rev * t_f32;
            const d_Yb_l = d_Y_bf16 + l_rev * td_bf16;

            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, 1.0, d_dX_bf16, cu.CUDA_R_16BF, d_Yb_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offWOut(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l_rev)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);

            if (self.lay.is1d(l_rev)) {
                const idx1: usize = self.lay.idx1d(l_rev);
                const d_UG_l = d_UG_1d + idx1 * t_u * 2 * d_u * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_hi_l = d_h1d_init + idx1 * bd_bytes;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l_rev));
                const d_dh0_l: cu.CUdeviceptr = if (do_rtrl) d_rtrl_dh0 else (if (self.d_dh0_1d != 0) self.d_dh0_1d + idx1 * bd_bytes else 0);
                const q1d_blks: u32 = (qd + 63) / 64;
                if (c1d_ntc > 1) {
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var pdy = d_dY;
                        var pca = d_cA;
                        var pcb = d_cB;
                        var pc = C;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pdy), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.quat_1d_bwd_pass1, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bp1");
                    }
                    {
                        var pca = d_cA;
                        var pcb = d_cB;
                        var pcin = d_cIn;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.quat_1d_bwd_interchunk, q1d_blks, B, 1, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bic");
                    }
                }
                {
                    var pug = d_UG_l;
                    var pbg = d_bg_l;
                    var phf = d_H1_l;
                    var phi = d_hi_l;
                    var pdy = d_dY;
                    var pcin = d_cIn;
                    var pdug = d_dP_bf16;
                    var pdbp = d_db_part_1d;
                    var pdh0 = d_dh0_l;
                    var pc = C;
                    var pd = D;
                    var pntc = c1d_ntc;
                    var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&phf), @ptrCast(&phi), @ptrCast(&pdy), @ptrCast(&pcin), @ptrCast(&pdug), @ptrCast(&pdbp), @ptrCast(&pdh0), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.quat_1d_bwd_emit, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bem");
                }
                if (do_rtrl) {
                    const d_z1d_l = self.d_rtrl_z1d + idx1 * b_u * d_u * d_u * @sizeOf(f32);
                    const c_u: usize = C;
                    {
                        var pdh0 = d_rtrl_dh0;
                        var pz1 = d_z1d_l;
                        var pgw = self.ptrGradF32(self.lay.offWIn(l_rev));
                        var pB = B;
                        var pD = D;
                        var args = [_]*anyopaque{ @ptrCast(&pdh0), @ptrCast(&pz1), @ptrCast(&pgw), @ptrCast(&pB), @ptrCast(&pD) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.rtrl_q1d_grad_add, (qd * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "rtrl_q1d_grad");
                    }
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var pp = d_rtrl_dh0;
                        var pk = d_rtrl_tmp1;
                        var pB = B;
                        var pC = C;
                        var pD = D;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pp), @ptrCast(&pk), @ptrCast(&pB), @ptrCast(&pC), @ptrCast(&pD) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.rtrl_q1d_prep_tile, (B * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "rtrl_q1d_prep");
                    }
                    {
                        var pp = d_rtrl_dh0;
                        var pz1 = d_z1d_l;
                        var pB = B;
                        var pD = D;
                        var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pz1), @ptrCast(&pB), @ptrCast(&pD) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.rtrl_q1d_mul_P, (B * qd * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "rtrl_q1d_mulp");
                    }
                    {
                        var psrc = d_Xn_l;
                        var pdst = d_rtrl_tmp2;
                        var pn: u32 = T * D;
                        var args = [_]*anyopaque{ @ptrCast(&psrc), @ptrCast(&pdst), @ptrCast(&pn) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.bf16_to_f32, (pn + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "rtrl_xn_f32");
                    }
                    cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, D, D, C, 1.0, d_rtrl_tmp1, cu.CUDA_R_32F, d_u * c_u, d_rtrl_tmp2, cu.CUDA_R_32F, c_u * d_u, 1.0, d_z1d_l, cu.CUDA_R_32F, d_u * d_u, B);
                }
                {
                    var pp = d_db_part_1d;
                    var pdst = self.ptrGradF32(self.lay.offBG(l_rev));
                    var pr: u32 = B * c1d_ntc;
                    var pc = D;
                    var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pr), @ptrCast(&pc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q1d_red_bg");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 2 * D, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 2 * D, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
            } else {
                const idx2: usize = self.lay.idx2d(l_rev);
                const d_U_l = d_U + idx2 * td_f32;
                const d_A_l = d_A + idx2 * tmh_f32;
                const d_Q_l = d_Q + idx2 * tmh_f32;
                const d_ars_l = d_a_rs + idx2 * th_f32;
                const d_qrs_l = d_q_rs + idx2 * th_f32;
                const d_gw_l = d_gw + idx2 * th4_f32;
                const d_bt_l = d_bt + idx2 * th4_f32;
                const d_ks_l = d_AH0_sv + idx2 * td_f32;
                const d_TiL_l = d_TiL + idx2 * nch_ti;
                const d_Mm_l = d_Mm + idx2 * nch_mm;
                const d_QA_l = d_QA + idx2 * nch_mat;
                const d_AA_l = d_AA + idx2 * nch_mat;
                const d_Hh_l = d_Hh + idx2 * nch_md;
                const d_W_l = d_W_eff + idx2 * td_f32;
                const d_A0_l = d_A0 + idx2 * a0_stride;

                {
                    var ps = d_dY;
                    var pdf = d_U_sc;
                    var pdb: cu.CUdeviceptr = 0;
                    var pT = T_h;
                    var pDh = d_h;
                    var pti: u32 = 0;
                    var pH = H;
                    var pB = B;
                    var pC = C;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pDh), @ptrCast(&pti), @ptrCast(&pH), @ptrCast(&pB), @ptrCast(&pC) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (T_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dY_in");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, d_h, 32, 1.0, d_QA_l, st_3232, d_U_sc, st_32dh, 0.0, d_dW, st_32dh, NC_h);
                launchTinvRank8(eng, d_TiL_l, d_dW, d_dB, NC_h, qd_h, 1, 1, "q2d_r8_dB0");
                {
                    var pa = d_dB;
                    var pb = d_dB;
                    var pc = d_dB;
                    var pbt = d_bt_l;
                    var po = d_dU;
                    var pT = T_h;
                    var pDh = d_h;
                    var pmode: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pDh), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_elem_op, (T_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dU_base");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, d_h, 32, 1.0, d_Q_l, st_32mh, d_U_sc, st_32dh, 0.0, d_Q_mats, st_mhdh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, d_h, 32, -1.0, d_A_l, st_32mh, d_dU, st_32dh, 1.0, d_Q_mats, st_mhdh, NC_h);
                blellochScan2d(eng.blas, eng.stream, eng.k.q2d_expand_M_to_A256, d_Mm_l, d_Q_mats, d_A0_l, 0, d_dH_hist, B_h, n_ch, d_h, m_h, 1);

                const d_target_dH0: cu.CUdeviceptr = if (self.d_dH0_2d != 0) self.d_dH0_2d + idx2 * bh_u * mhdh_bytes else 0;
                if (d_target_dH0 != 0) {
                    if (n_ch == 1) {
                        var ps = d_Q_mats;
                        var pdf = d_target_dH0;
                        var pdb: cu.CUdeviceptr = 0;
                        var pTu: u32 = B_h * m_h;
                        var pDu = d_h;
                        var pti: u32 = 2;
                        var pH1: u32 = 1;
                        var pB1: u32 = 1;
                        var pC1: u32 = 1;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pTu), @ptrCast(&pDu), @ptrCast(&pti), @ptrCast(&pH1), @ptrCast(&pB1), @ptrCast(&pC1) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (B_h * m_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dH0_1");
                    } else for (0..bh_u) |bhu| {
                        var ps = d_Q_mats + bhu * n_ch_u * mhdh_bytes;
                        var pdf = d_target_dH0 + bhu * mhdh_bytes;
                        var pdb: cu.CUdeviceptr = 0;
                        var pTu = m_h;
                        var pDu = d_h;
                        var pti: u32 = 2;
                        var pH1: u32 = 1;
                        var pB1: u32 = 1;
                        var pC1: u32 = 1;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pTu), @ptrCast(&pDu), @ptrCast(&pti), @ptrCast(&pH1), @ptrCast(&pB1), @ptrCast(&pC1) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (m_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dH0");
                    }
                }
                if (do_rtrl) {
                    const st_z2d: usize = 4 * mh_u * d_u;
                    const d_z2d_l = self.d_rtrl_z2d + idx2 * bh_u * st_z2d * @sizeOf(f32);
                    {
                        var pdq = d_Q_mats;
                        var pdp = d_rtrl_tmp1;
                        var pBh = B_h;
                        var pnch = n_ch;
                        var pMh = m_h;
                        var pDh = d_h;
                        var args = [_]*anyopaque{ @ptrCast(&pdq), @ptrCast(&pdp), @ptrCast(&pBh), @ptrCast(&pnch), @ptrCast(&pMh), @ptrCast(&pDh) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.rtrl_q2d_pack_dH0, (B_h * m_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "rtrl_q2d_pack");
                    }
                    cu.gemmStridedBatchedRowMajorTF32(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_h, D, 4 * B * m_h, 1.0, d_rtrl_tmp1, 4 * b_u * mh_u * dh_u, d_z2d_l, 4 * b_u * mh_u * d_u, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), dh_u * d_u, H);

                    const st_128d: usize = 128 * d_u;
                    for (0..n_ch_u) |ch_i| {
                        const ch_u32: u32 = @intCast(ch_i);
                        const d_A_ch = d_A_l + ch_i * st_32mh * @sizeOf(f32);
                        const d_TiL_ch = d_TiL_l + ch_i * st_ti * @sizeOf(f32);
                        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, 4 * D, m_h, 1.0, d_A_ch, cu.CUDA_R_32F, n_ch_u * st_32mh, d_z2d_l, cu.CUDA_R_32F, st_z2d, 0.0, d_rtrl_tmp1, cu.CUDA_R_32F, st_128d, B_h);
                        {
                            var pxn = d_Xn_l;
                            var paz = d_rtrl_tmp1;
                            var pbt = d_bt_l;
                            var pbz = d_rtrl_tmp2;
                            var pB = B;
                            var pH = H;
                            var pC = C;
                            var pch = ch_u32;
                            var pD = D;
                            var args = [_]*anyopaque{ @ptrCast(&pxn), @ptrCast(&paz), @ptrCast(&pbt), @ptrCast(&pbz), @ptrCast(&pB), @ptrCast(&pH), @ptrCast(&pC), @ptrCast(&pch), @ptrCast(&pD) };
                            cu.checkCu(cu.cuLaunchKernel(eng.k.rtrl_q2d_beta_innov, (B_h * 32 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "rtrl_q2d_innov");
                        }
                        launchTinvRank8(eng, d_TiL_ch, d_rtrl_tmp2, d_rtrl_tmp1, B_h, D, 0, n_ch, "q2d_r8_rtrl");
                        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, 4 * D, 32, 1.0, d_A_ch, cu.CUDA_R_32F, n_ch_u * st_32mh, d_rtrl_tmp1, cu.CUDA_R_32F, st_128d, 1.0, d_z2d_l, cu.CUDA_R_32F, st_z2d, B_h);
                    }
                }

                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, m_h, 1.0, d_A_l, st_32mh, d_dH_hist, st_mhdh, 1.0, d_dW, st_32dh, NC_h);
                launchTinvRank8(eng, d_TiL_l, d_dW, d_dB, NC_h, qd_h, 1, 1, "q2d_r8_dB1");
                {
                    var pa = d_dB;
                    var pb = d_dB;
                    var pc = d_dB;
                    var pbt = d_bt_l;
                    var po = d_dU;
                    var pT = T_h;
                    var pDh = d_h;
                    var pmode: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pDh), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_elem_op, (T_h * qd_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dU_full");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, d_h, 1.0, d_U_sc, st_32dh, d_W_l, st_32dh, 0.0, d_dQA, st_3232, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, d_h, -1.0, d_dU, st_32dh, d_W_l, st_32dh, 0.0, d_dAA, st_3232, NC_h);
                {
                    var pdqa = d_dQA;
                    var pdaa = d_dAA;
                    var pNC = NC_h;
                    var args = [_]*anyopaque{ @ptrCast(&pdqa), @ptrCast(&pdaa), @ptrCast(&pNC) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_mask_dQA_dAA, NC_h, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_mask_dQA_dAA");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, 1.0, d_U_sc, st_32dh, d_Hh_l, st_mhdh, 0.0, d_dQ, st_32mh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, m_h, 32, 1.0, d_dQA, st_3232, d_A_l, st_32mh, 1.0, d_dQ, st_32mh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, 1.0, d_W_l, st_32dh, d_dH_hist, st_mhdh, 0.0, d_dA, st_32mh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, -1.0, d_dU, st_32dh, d_Hh_l, st_mhdh, 1.0, d_dA, st_32mh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, m_h, 32, 1.0, d_dQA, st_3232, d_Q_l, st_32mh, 1.0, d_dA, st_32mh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, m_h, 32, 1.0, d_dAA, st_3232, d_A_l, st_32mh, 1.0, d_dA, st_32mh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, 32, 1.0, d_AA_l, st_3232, d_W_l, st_32dh, 0.0, d_AAW, st_32dh, NC_h);
                {
                    var pdU = d_dU;
                    var pdA = d_dA;
                    var pdQ = d_dQ;
                    var pdB = d_dB;
                    var pU = d_U_l;
                    var pah0 = d_ks_l;
                    var paaw = d_AAW;
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pars = d_ars_l;
                    var pqrs = d_qrs_l;
                    var pgw = d_gw_l;
                    var pdP = d_dP_bf16;
                    var pdgw = d_dgw;
                    var pB = B;
                    var pC = C;
                    var pH = H;
                    var pDh = d_h;
                    var pMh = m_h;
                    var pPs = P;
                    var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&pdA), @ptrCast(&pdQ), @ptrCast(&pdB), @ptrCast(&pU), @ptrCast(&pah0), @ptrCast(&paaw), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pdP), @ptrCast(&pdgw), @ptrCast(&pB), @ptrCast(&pC), @ptrCast(&pH), @ptrCast(&pDh), @ptrCast(&pMh), @ptrCast(&pPs) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_chunk_prep_bwd, (T_h + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_chunk_prep_bwd");
                }
                {
                    var pp = d_dgw;
                    var pdst = self.ptrGradF32(self.lay.offBG(l_rev));
                    var pr = T;
                    var pc: u32 = 4 * H;
                    var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pr), @ptrCast(&pc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (4 * H + 31) / 32, 1, 1, 32, 1, 1, 0, eng.stream, &args, null), "q2d_red_bg");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
            }

            {
                var pdxn = d_dXn;
                var px = d_X_l;
                var prs = d_rstd_l;
                var pdx = d_dX;
                var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                var pt = T;
                var pd = D;
                var padd: u32 = 1;
                var pebf: u32 = if (l_rev > 0) 1 else 0;
                var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd");
            }
        }

        // 5. Embedding backward
        {
            var pdx0 = d_dX;
            var ps = d_seq;
            var pp = d_de_part;
            var pt = T;
            var pd = D;
            var pct = e_chunk;
            var args = [_]*anyopaque{ @ptrCast(&pdx0), @ptrCast(&ps), @ptrCast(&pp), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&pct) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.embed_grad_tile_f32, (D + 255) / 256, n_ech, 8, 256, 1, 1, 0, eng.stream, &args, null), "emb_bwd");
        }
        {
            var pp = d_de_part;
            var pde = self.ptrGradF32(self.lay.offE());
            var pr = n_ech;
            var pc: u32 = 256 * D;
            var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pde), @ptrCast(&pr), @ptrCast(&pc) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (256 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "red_dE");
        }
    }

    pub fn evalBytesBpb(self: *const GpuModel, eng: *GpuEngine, data: []const u8) f64 {
        if (data.len < 2) return 0.0;
        const mark = eng.perm_arena.mark();
        defer eng.perm_arena.resetTo(mark);
        const d_state = self.allocBatchState(eng, 1);

        const n_pred = data.len - 1;
        var seq_buf: [C_CHUNK]i16 = undefined;
        var tgt_buf: [C_CHUNK]i32 = undefined;
        var loss_buf: [C_CHUNK]f32 = undefined;
        var nats_sum: f64 = 0.0;
        var pos: usize = 0;
        while (pos < n_pred) : (pos += C_CHUNK) {
            for (0..C_CHUNK) |i| {
                if (pos + i < n_pred) {
                    seq_buf[i] = data[pos + i];
                    tgt_buf[i] = data[pos + i + 1];
                } else {
                    seq_buf[i] = 0;
                    tgt_buf[i] = -1;
                }
            }
            self.forwardBackwardBatch(eng, &seq_buf, &tgt_buf, d_state, 1, C_CHUNK, false, &loss_buf);
            for (0..C_CHUNK) |i| {
                if (pos + i < n_pred) nats_sum += @as(f64, loss_buf[i]);
            }
        }
        return (nats_sum / @log(2.0)) / @as(f64, @floatFromInt(n_pred));
    }
};
