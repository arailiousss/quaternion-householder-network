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

    q1d_pack_unpack_row0: cu.CUfunction = null,
    quat_1d_fwd_pass1: cu.CUfunction = null,
    quat_1d_fwd_interchunk: cu.CUfunction = null,
    quat_1d_fwd_emit: cu.CUfunction = null,
    quat_1d_bwd_pass1: cu.CUfunction = null,
    quat_1d_bwd_interchunk: cu.CUfunction = null,
    quat_1d_bwd_emit: cu.CUfunction = null,

    q2d_prep_fwd_wy: cu.CUfunction = null,
    q2d_build_T_inv_L_and_QA: cu.CUfunction = null,
    q2d_expand_M_to_A256: cu.CUfunction = null,
    q2d_elem_op: cu.CUfunction = null,
    q2d_planar_interleave: cu.CUfunction = null,
    q2d_mask_dQA_dAA: cu.CUfunction = null,
    q2d_chunk_prep_bwd: cu.CUfunction = null,

    uoro_q1d_advance: cu.CUfunction = null,
    uoro_q1d_dot: cu.CUfunction = null,
    uoro_q2d_b_advance: cu.CUfunction = null,
    uoro_q2d_advance_reg: cu.CUfunction = null,
    uoro_q2d_dot: cu.CUfunction = null,
    uoro_step_inc: cu.CUfunction = null,

    grad_norm_partial_sq: cu.CUfunction = null,
    finalize_grad_clip: cu.CUfunction = null,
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
        cu.checkCu(cu.cuModuleGetFunction(&k.q1d_pack_unpack_row0, cmod, "q1d_pack_unpack_row0"), "q1d_pack_unpack_row0");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_fwd_pass1, cmod, "quat_1d_fwd_pass1"), "quat_1d_fwd_pass1");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_fwd_interchunk, cmod, "quat_1d_fwd_interchunk"), "quat_1d_fwd_interchunk");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_fwd_emit, cmod, "quat_1d_fwd_emit"), "quat_1d_fwd_emit");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_bwd_pass1, cmod, "quat_1d_bwd_pass1"), "quat_1d_bwd_pass1");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_bwd_interchunk, cmod, "quat_1d_bwd_interchunk"), "quat_1d_bwd_interchunk");
        cu.checkCu(cu.cuModuleGetFunction(&k.quat_1d_bwd_emit, cmod, "quat_1d_bwd_emit"), "quat_1d_bwd_emit");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_prep_fwd_wy, cmod, "q2d_prep_fwd_wy"), "q2d_prep_fwd_wy");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_build_T_inv_L_and_QA, cmod, "q2d_build_T_inv_L_and_QA"), "q2d_build_T_inv_L_and_QA");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_expand_M_to_A256, cmod, "q2d_expand_M_to_A256"), "q2d_expand_M_to_A256");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_elem_op, cmod, "q2d_elem_op"), "q2d_elem_op");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_planar_interleave, cmod, "q2d_planar_interleave"), "q2d_planar_interleave");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_mask_dQA_dAA, cmod, "q2d_mask_dQA_dAA"), "q2d_mask_dQA_dAA");
        cu.checkCu(cu.cuModuleGetFunction(&k.q2d_chunk_prep_bwd, cmod, "q2d_chunk_prep_bwd"), "q2d_chunk_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&k.uoro_q1d_advance, cmod, "uoro_q1d_advance"), "uoro_q1d_advance");
        cu.checkCu(cu.cuModuleGetFunction(&k.uoro_q1d_dot, cmod, "uoro_q1d_dot"), "uoro_q1d_dot");
        cu.checkCu(cu.cuModuleGetFunction(&k.uoro_q2d_b_advance, cmod, "uoro_q2d_b_advance"), "uoro_q2d_b_advance");
        cu.checkCu(cu.cuModuleGetFunction(&k.uoro_q2d_advance_reg, cmod, "uoro_q2d_advance_reg"), "uoro_q2d_advance_reg");
        cu.checkCu(cu.cuModuleGetFunction(&k.uoro_q2d_dot, cmod, "uoro_q2d_dot"), "uoro_q2d_dot");
        cu.checkCu(cu.cuModuleGetFunction(&k.uoro_step_inc, cmod, "uoro_step_inc"), "uoro_step_inc");
        cu.checkCu(cu.cuModuleGetFunction(&k.grad_norm_partial_sq, cmod, "grad_norm_partial_sq"), "grad_norm_partial_sq");
        cu.checkCu(cu.cuModuleGetFunction(&k.finalize_grad_clip, cmod, "finalize_grad_clip"), "finalize_grad_clip");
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
    const n1d: usize = (lay.L + 1) / 2;
    const n2d: usize = @max(@as(usize, 1), lay.L / 2);
    const uoro_bytes = (n1d * 2 + n2d) * b_u * lay.D * @sizeOf(f32) + n2d * b_u * lay.M * lay.D * @sizeOf(f32) + n2d * b_u * 8 + 64;
    return param_bytes + muon_bytes + uoro_bytes + state_bytes_1 * (b_u + extra_states) + 48 * 1024 * 1024;
}

pub fn estimateWorkBytes(lay: ckpt.Layout, B: u32, C: u32, for_training: bool) usize {
    const b_u: usize = B;
    const c_u: usize = C;
    const t_u: usize = b_u * c_u;
    const n_ch: usize = @max(@as(usize, 1), c_u / C_CHUNK);
    const nc_u: usize = b_u * n_ch;
    const n1d: usize = if (for_training) (lay.L + 1) / 2 else 1;
    const n2d: usize = if (for_training) @max(@as(usize, 1), lay.L / 2) else 1;
    const td_f32 = t_u * lay.D * @sizeOf(f32);
    const m4 = 4 * lay.M;

    var bytes: usize = (lay.L + 1) * (td_f32 + t_u * lay.D * @sizeOf(u16) + t_u * @sizeOf(f32));
    bytes += n1d * (t_u * 2 * lay.D * @sizeOf(f32) + td_f32 + b_u * lay.D * @sizeOf(f32));
    bytes += n2d * (4 * td_f32 + 2 * t_u * lay.M * @sizeOf(f32) + 2 * t_u * 4 * @sizeOf(f32) + 2 * t_u * @sizeOf(f32));
    bytes += n2d * (nc_u * 16384 * @sizeOf(f32) + nc_u * lay.M * m4 * @sizeOf(f32) + 2 * nc_u * 1024 * @sizeOf(f32));
    bytes += n2d * (2 * nc_u * m4 * m4 * @sizeOf(f32) + nc_u * lay.M * lay.D * @sizeOf(f32));
    bytes += 4 * t_u * m4 * @sizeOf(f32) + 2 * nc_u * lay.M * lay.D * @sizeOf(f32);
    bytes += t_u * lay.P * @sizeOf(f32) + t_u * 256 * @sizeOf(f32);
    if (for_training) {
        const n_ech: usize = (t_u + 127) / 128;
        const uoro_work = b_u * lay.M * lay.D * @sizeOf(f32) + 2 * b_u * lay.D * @sizeOf(f32);
        bytes += n_ech * 256 * lay.D * @sizeOf(f32) + t_u * @max(lay.P, 2 * lay.D) * @sizeOf(u16) + 8 * td_f32 + uoro_work;
        const max_chunk: usize = if (lay.D >= 2048) 16 else 64;
        const muon_work = max_chunk * lay.D * lay.D * 18 + max_chunk * 64;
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
    d_dH0_2d: cu.CUdeviceptr = 0, // [n2d, B, M, D]
    // Optional logits capture buffer (`T * 256 * f32`) for S_5 / MQAR evaluation.
    out_scores_capture: cu.CUdeviceptr = 0,
    // WuOnly 1D + 2D Rank-1 Unitary UORO (C = infinity temporal credit assignment).
    use_uoro: bool = false,
    uoro_b_cap: u32 = 0,
    d_uoro_a1d: cu.CUdeviceptr = 0,
    d_uoro_b1d: cu.CUdeviceptr = 0,
    d_uoro_a2d: cu.CUdeviceptr = 0,
    d_uoro_b2d: cu.CUdeviceptr = 0,
    d_uoro_na2d: cu.CUdeviceptr = 0,
    d_uoro_nb2d: cu.CUdeviceptr = 0,
    d_uoro_step: cu.CUdeviceptr = 0,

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

    pub fn enableUoro(self: *GpuModel, eng: *GpuEngine, B: u32) void {
        if (self.use_uoro) {
            std.debug.assert(self.uoro_b_cap == B);
            return;
        }
        const b_u: usize = B;
        const n1d: usize = (self.lay.L + 1) / 2;
        const n2d: usize = @max(@as(usize, 1), self.lay.L / 2);
        self.d_uoro_a1d = eng.perm_arena.alloc(n1d * b_u * self.lay.D * @sizeOf(f32));
        self.d_uoro_b1d = eng.perm_arena.alloc(n1d * b_u * self.lay.D * @sizeOf(f32));
        self.d_uoro_a2d = eng.perm_arena.alloc(n2d * b_u * self.lay.M * self.lay.D * @sizeOf(f32));
        self.d_uoro_b2d = eng.perm_arena.alloc(n2d * b_u * self.lay.D * @sizeOf(f32));
        self.d_uoro_na2d = eng.perm_arena.alloc(n2d * b_u * @sizeOf(f32));
        self.d_uoro_nb2d = eng.perm_arena.alloc(n2d * b_u * @sizeOf(f32));
        self.d_uoro_step = eng.perm_arena.alloc(16);
        self.uoro_b_cap = B;
        self.use_uoro = true;
        self.zeroUoroState(eng);
        eng.sync();
    }

    pub fn zeroUoroTracesKeepStep(self: *const GpuModel, eng: *const GpuEngine) void {
        if (!self.use_uoro) return;
        const b_u: usize = self.uoro_b_cap;
        const n1d: usize = (self.lay.L + 1) / 2;
        const n2d: usize = @max(@as(usize, 1), self.lay.L / 2);
        cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a1d, 0, n1d * b_u * self.lay.D, eng.stream), "z ua1");
        cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b1d, 0, n1d * b_u * self.lay.D, eng.stream), "z ub1");
        cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a2d, 0, n2d * b_u * self.lay.M * self.lay.D, eng.stream), "z ua2");
        cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b2d, 0, n2d * b_u * self.lay.D, eng.stream), "z ub2");
        cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_na2d, 0, n2d * b_u, eng.stream), "z una2");
        cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_nb2d, 0, n2d * b_u, eng.stream), "z unb2");
    }

    pub fn zeroUoroState(self: *const GpuModel, eng: *const GpuEngine) void {
        if (!self.use_uoro) return;
        self.zeroUoroTracesKeepStep(eng);
        cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_step, 0, 4, eng.stream), "z ustep");
    }

    pub fn readUoroStep(self: *const GpuModel, eng: *const GpuEngine) u32 {
        if (!self.use_uoro) return 0;
        var val: [1]u32 = .{0};
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&val[0], self.d_uoro_step, @sizeOf(u32), eng.stream), "dl ustep");
        eng.sync();
        return val[0];
    }

    pub fn resetLane(self: *const GpuModel, eng: *const GpuEngine, d_batch_state: cu.CUdeviceptr, B: u32, lane: u32) void {
        const b_u: usize = B;
        const ln: usize = lane;
        const md = self.lay.M * self.lay.D;
        for (0..self.lay.L) |l| {
            cu.checkCu(cu.cuMemsetD32Async(d_batch_state + (l * b_u + ln) * md * @sizeOf(f32), 0, md, eng.stream), "rst st lane");
        }
        if (self.use_uoro and B == self.uoro_b_cap) {
            const n1d: usize = (self.lay.L + 1) / 2;
            const n2d: usize = @max(@as(usize, 1), self.lay.L / 2);
            const d_u = self.lay.D;
            for (0..n1d) |i| {
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a1d + (i * b_u + ln) * d_u * @sizeOf(f32), 0, d_u, eng.stream), "rst ua1");
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b1d + (i * b_u + ln) * d_u * @sizeOf(f32), 0, d_u, eng.stream), "rst ub1");
            }
            for (0..n2d) |i| {
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a2d + (i * b_u + ln) * md * @sizeOf(f32), 0, md, eng.stream), "rst ua2");
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b2d + (i * b_u + ln) * d_u * @sizeOf(f32), 0, d_u, eng.stream), "rst ub2");
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_na2d + (i * b_u + ln) * @sizeOf(f32), 0, 1, eng.stream), "rst una2");
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_nb2d + (i * b_u + ln) * @sizeOf(f32), 0, 1, eng.stream), "rst unb2");
            }
        }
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
        const M: u32 = @intCast(self.lay.M);
        const P: u32 = @intCast(self.lay.P);
        const qd: u32 = D >> 2;
        const n_ch: u32 = C / C_CHUNK;
        const NC: u32 = B * n_ch;
        const T: u32 = B * C;
        const c1d_ntc: u32 = (C + 127) / 128;

        std.debug.assert(D >= 32 and (D % 16) == 0);
        std.debug.assert(M >= 8 and (M % 8) == 0);
        std.debug.assert(C >= C_CHUNK and (C % C_CHUNK) == 0);
        std.debug.assert((n_ch & (n_ch - 1)) == 0);

        const d_u: usize = D;
        const l_u: usize = L;
        const m_u: usize = M;
        const p_u: usize = P;
        const t_u: usize = T;
        const b_u: usize = B;
        const nc_u: usize = NC;
        const n1d: usize = if (do_backward) (l_u + 1) / 2 else 1;
        const n2d: usize = if (do_backward) @max(@as(usize, 1), l_u / 2) else 1;

        const td_f32 = t_u * d_u * @sizeOf(f32);
        const td_bf16 = t_u * d_u * @sizeOf(u16);
        const tm_f32 = t_u * m_u * @sizeOf(f32);
        const t4_f32 = t_u * 4 * @sizeOf(f32);
        const t_f32 = t_u * @sizeOf(f32);
        const md_bytes = m_u * d_u * @sizeOf(f32);
        const bd_bytes = b_u * d_u * @sizeOf(f32);
        const nc_mat = nc_u * 1024 * @sizeOf(f32);
        const nc_md = nc_u * md_bytes;
        const nc_ti = nc_u * 16384 * @sizeOf(f32);
        const nc_mm = nc_u * m_u * 4 * m_u * @sizeOf(f32);
        const m4_u: usize = 4 * m_u;
        const a0_stride = 2 * nc_u * m4_u * m4_u * @sizeOf(f32);

        const st_32d: usize = 32 * d_u;
        const st_32m: usize = 32 * m_u;
        const st_32_4m: usize = 32 * 4 * m_u;
        const st_md: usize = m_u * d_u;
        const st_mm4: usize = m_u * 4 * m_u;
        const st_3232: usize = 1024;
        const st_128: usize = 16384;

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
        const d_h1d_cur = eng.work_arena.alloc(bd_bytes);
        const c1d_buf_bytes = b_u * @as(usize, c1d_ntc) * d_u * @sizeOf(f32);
        const d_cA = if (c1d_ntc > 1) eng.work_arena.alloc(c1d_buf_bytes) else 0;
        const d_cB = if (c1d_ntc > 1) eng.work_arena.alloc(c1d_buf_bytes) else 0;
        const d_cIn = if (c1d_ntc > 1) eng.work_arena.alloc(c1d_buf_bytes) else 0;

        // 2D Compact WY buffers
        const d_U = eng.work_arena.alloc(n2d * td_f32);
        const d_A = eng.work_arena.alloc(n2d * tm_f32);
        const d_Q = eng.work_arena.alloc(n2d * tm_f32);
        const d_a_rs = eng.work_arena.alloc(n2d * t_f32);
        const d_q_rs = eng.work_arena.alloc(n2d * t_f32);
        const d_gw = eng.work_arena.alloc(n2d * t4_f32);
        const d_bt = eng.work_arena.alloc(n2d * t4_f32);
        const d_AH0_sv = eng.work_arena.alloc(n2d * td_f32);
        const d_TiL = eng.work_arena.alloc(n2d * nc_ti);
        const d_Mm = eng.work_arena.alloc(n2d * nc_mm);
        const d_QA = eng.work_arena.alloc(n2d * nc_mat);
        const d_AA = eng.work_arena.alloc(n2d * nc_mat);
        const d_Hh = eng.work_arena.alloc(n2d * nc_md);
        const d_W_eff = eng.work_arena.alloc(n2d * td_f32);
        const d_A0 = eng.work_arena.alloc(n2d * a0_stride);
        const d_A_sc = eng.work_arena.alloc(t_u * m4_u * @sizeOf(f32));
        const d_U_sc = eng.work_arena.alloc(td_f32);
        const d_K0 = eng.work_arena.alloc(t_u * m4_u * @sizeOf(f32));
        const d_Q_mats = eng.work_arena.alloc(nc_md);
        const d_st_p = eng.work_arena.alloc(b_u * md_bytes);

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
            const d_st_l = d_batch_state + l * b_u * md_bytes;

            if (self.lay.is1d(l)) {
                const idx1: usize = if (do_backward) (l >> 1) else 0;
                const d_UG_l = d_UG_1d + idx1 * t_u * 2 * d_u * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_hi_l = d_h1d_init + idx1 * bd_bytes;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l));

                {
                    var pst = d_st_l;
                    var pcur = d_h1d_cur;
                    var phi: cu.CUdeviceptr = if (do_backward) d_hi_l else 0;
                    var pB = B;
                    var pD = D;
                    var pM = M;
                    var pmode: u32 = 0;
                    var args = [_]*anyopaque{ @ptrCast(&pst), @ptrCast(&pcur), @ptrCast(&phi), @ptrCast(&pB), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q1d_pack_unpack_row0, (B * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q1d_pk0");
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
                        var phs = d_h1d_cur;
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
                    var phs = d_h1d_cur;
                    var phf = d_H1_l;
                    var phb = d_Yb_l;
                    var pc = C;
                    var pd = D;
                    var pntc = c1d_ntc;
                    var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pcin), @ptrCast(&phs), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.quat_1d_fwd_emit, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fem");
                }
                {
                    var pst = d_st_l;
                    var pcur = d_h1d_cur;
                    var phi: cu.CUdeviceptr = 0;
                    var pB = B;
                    var pD = D;
                    var pM = M;
                    var pmode: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&pst), @ptrCast(&pcur), @ptrCast(&phi), @ptrCast(&pB), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q1d_pack_unpack_row0, (B * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q1d_upk0");
                }
            } else {
                const idx2: usize = if (do_backward) (l >> 1) else 0;
                const d_U_l = d_U + idx2 * td_f32;
                const d_A_l = d_A + idx2 * tm_f32;
                const d_Q_l = d_Q + idx2 * tm_f32;
                const d_ars_l = d_a_rs + idx2 * t_f32;
                const d_qrs_l = d_q_rs + idx2 * t_f32;
                const d_gw_l = d_gw + idx2 * t4_f32;
                const d_bt_l = d_bt + idx2 * t4_f32;
                const d_ks_l = d_AH0_sv + idx2 * td_f32;
                const d_TiL_l = d_TiL + idx2 * nc_ti;
                const d_Mm_l = d_Mm + idx2 * nc_mm;
                const d_QA_l = d_QA + idx2 * nc_mat;
                const d_AA_l = d_AA + idx2 * nc_mat;
                const d_Hh_l = d_Hh + idx2 * nc_md;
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
                    var pT = T;
                    var pD = D;
                    var pM = M;
                    var pPs = P;
                    var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pbt), @ptrCast(&pasc), @ptrCast(&pusc), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_prep_fwd_wy, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_prep_fwd_wy");
                }
                {
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pbt = d_bt_l;
                    var pTi = d_TiL_l;
                    var pQA = d_QA_l;
                    var pAA = d_AA_l;
                    var pNC = NC;
                    var pM = M;
                    var args = [_]*anyopaque{ @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pTi), @ptrCast(&pQA), @ptrCast(&pAA), @ptrCast(&pNC), @ptrCast(&pM) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_build_T_inv_L_and_QA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_build_T_inv_L");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, M, 128, 1.0, d_TiL_l, st_128, d_A_sc, st_32_4m, 0.0, d_K0, st_32_4m, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128, d_U_sc, st_32d, 0.0, d_W_l, st_32d, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, 4 * M, 32, -1.0, d_A_l, st_32m, d_K0, st_32_4m, 0.0, d_Mm_l, st_mm4, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_A_l, st_32m, d_W_l, st_32d, 0.0, d_Q_mats, st_md, NC);

                const bm_u32: u32 = B * M;
                {
                    var ps = d_st_l;
                    var pdf = d_st_p;
                    var pdb: cu.CUdeviceptr = 0;
                    var pT = bm_u32;
                    var pD = D;
                    var pti: u32 = 0;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (bm_u32 * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_st_to_p");
                }
                blellochScan2d(eng.blas, eng.stream, eng.k.q2d_expand_M_to_A256, d_Mm_l, d_Q_mats, d_A0_l, d_st_p, d_Hh_l, B, n_ch, D, M, 0);
                {
                    var ps = d_st_p;
                    var pdf = d_st_l;
                    var pdb: cu.CUdeviceptr = 0;
                    var pT = bm_u32;
                    var pD = D;
                    var pti: u32 = 2;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (bm_u32 * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_st_to_i");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_l, st_32m, d_Hh_l, st_md, 0.0, d_ks_l, st_32d, NC);
                {
                    var pa = d_U_l;
                    var pb = d_ks_l;
                    var pc = d_ks_l;
                    var pbt = d_bt_l;
                    var po = d_U_sc;
                    var pT = T;
                    var pD = D;
                    var pmode: u32 = 0;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_B_fwd");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128, d_U_sc, st_32d, 0.0, d_W_l, st_32d, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_Q_l, st_32m, d_Hh_l, st_md, 0.0, d_U_sc, st_32d, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_l, st_3232, d_W_l, st_32d, 1.0, d_U_sc, st_32d, NC);
                {
                    var ps = d_U_sc;
                    var pdf = d_Y_f32;
                    var pdb = d_Yb_l;
                    var pT = T;
                    var pD = D;
                    var pti: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_Y_out");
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
        const d_dA = eng.work_arena.alloc(tm_f32);
        const d_dQ = eng.work_arena.alloc(tm_f32);
        const d_AAW = eng.work_arena.alloc(td_f32);
        const d_dH_hist = eng.work_arena.alloc(nc_md);
        const d_dQA = eng.work_arena.alloc(nc_mat);
        const d_dAA = eng.work_arena.alloc(nc_mat);
        const d_dgw = eng.work_arena.alloc(t4_f32);
        const d_dP_bf16 = eng.work_arena.alloc(t_u * @max(p_u, 2 * d_u) * @sizeOf(u16));
        const d_db_part_1d = eng.work_arena.alloc(c1d_buf_bytes);
        const e_chunk: u32 = 128;
        const n_ech: u32 = (T + e_chunk - 1) / e_chunk;
        const d_de_part = eng.work_arena.alloc(@as(usize, n_ech) * 256 * d_u * @sizeOf(f32));
        const do_uoro = self.use_uoro and do_backward and (B == self.uoro_b_cap);
        const d_uoro_dh0 = if (do_uoro) eng.work_arena.alloc(bd_bytes) else 0;
        const d_uoro_dH0 = if (do_uoro) eng.work_arena.alloc(b_u * md_bytes) else 0;
        const d_uoro_s = if (do_uoro) eng.work_arena.alloc(bd_bytes) else 0;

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
                const idx1: usize = l_rev >> 1;
                const d_UG_l = d_UG_1d + idx1 * t_u * 2 * d_u * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_hi_l = d_h1d_init + idx1 * bd_bytes;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l_rev));
                const d_dh0_l: cu.CUdeviceptr = if (do_uoro) d_uoro_dh0 else (if (self.d_dh0_1d != 0) self.d_dh0_1d + idx1 * bd_bytes else 0);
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
                if (do_uoro) {
                    const d_a1_l = self.d_uoro_a1d + idx1 * bd_bytes;
                    const d_b1_l = self.d_uoro_b1d + idx1 * bd_bytes;
                    {
                        var pdh0 = d_uoro_dh0;
                        var pa1 = d_a1_l;
                        var ps = d_uoro_s;
                        var pB = B;
                        var pD = D;
                        var args = [_]*anyopaque{ @ptrCast(&pdh0), @ptrCast(&pa1), @ptrCast(&ps), @ptrCast(&pB), @ptrCast(&pD) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.uoro_q1d_dot, (B * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q1d_dot");
                    }
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, B, 1.0, d_uoro_s, cu.CUDA_R_32F, d_b1_l, cu.CUDA_R_32F, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                    {
                        var pxn = d_Xn_l;
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var pa1 = d_a1_l;
                        var pb1 = d_b1_l;
                        var pC = C;
                        var pD = D;
                        var pseed: u32 = @truncate(@as(u64, l_rev) *% 1013904223 +% 1);
                        var pstep = self.d_uoro_step;
                        var args = [_]*anyopaque{ @ptrCast(&pxn), @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pa1), @ptrCast(&pb1), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pseed), @ptrCast(&pstep) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.uoro_q1d_advance, B, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q1d_adv");
                    }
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
                const idx2: usize = l_rev >> 1;
                const d_U_l = d_U + idx2 * td_f32;
                const d_A_l = d_A + idx2 * tm_f32;
                const d_Q_l = d_Q + idx2 * tm_f32;
                const d_ars_l = d_a_rs + idx2 * t_f32;
                const d_qrs_l = d_q_rs + idx2 * t_f32;
                const d_gw_l = d_gw + idx2 * t4_f32;
                const d_bt_l = d_bt + idx2 * t4_f32;
                const d_ks_l = d_AH0_sv + idx2 * td_f32;
                const d_TiL_l = d_TiL + idx2 * nc_ti;
                const d_Mm_l = d_Mm + idx2 * nc_mm;
                const d_QA_l = d_QA + idx2 * nc_mat;
                const d_AA_l = d_AA + idx2 * nc_mat;
                const d_Hh_l = d_Hh + idx2 * nc_md;
                const d_W_l = d_W_eff + idx2 * td_f32;
                const d_A0_l = d_A0 + idx2 * a0_stride;

                {
                    var ps = d_dY;
                    var pdf = d_U_sc;
                    var pdb: cu.CUdeviceptr = 0;
                    var pT = T;
                    var pD = D;
                    var pti: u32 = 0;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dY_in");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_l, st_3232, d_U_sc, st_32d, 0.0, d_dW, st_32d, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128, d_dW, st_32d, 0.0, d_dB, st_32d, NC);
                {
                    var pa = d_dB;
                    var pb = d_dB;
                    var pc = d_dB;
                    var pbt = d_bt_l;
                    var po = d_dU;
                    var pT = T;
                    var pD = D;
                    var pmode: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dU_base");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_Q_l, st_32m, d_U_sc, st_32d, 0.0, d_Q_mats, st_md, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, -1.0, d_A_l, st_32m, d_dU, st_32d, 1.0, d_Q_mats, st_md, NC);
                blellochScan2d(eng.blas, eng.stream, eng.k.q2d_expand_M_to_A256, d_Mm_l, d_Q_mats, d_A0_l, 0, d_dH_hist, B, n_ch, D, M, 1);

                const d_target_dH0: cu.CUdeviceptr = if (do_uoro) d_uoro_dH0 else (if (self.d_dH0_2d != 0) self.d_dH0_2d + idx2 * b_u * md_bytes else 0);
                if (d_target_dH0 != 0) {
                    if (n_ch == 1) {
                        var ps = d_Q_mats;
                        var pdf = d_target_dH0;
                        var pdb: cu.CUdeviceptr = 0;
                        var pTu: u32 = B * M;
                        var pDu = D;
                        var pti: u32 = 2;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pTu), @ptrCast(&pDu), @ptrCast(&pti) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (B * M * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dH0_1");
                    } else for (0..b_u) |bu| {
                        var ps = d_Q_mats + bu * @as(usize, n_ch) * md_bytes;
                        var pdf = d_target_dH0 + bu * md_bytes;
                        var pdb: cu.CUdeviceptr = 0;
                        var pTu = M;
                        var pDu = D;
                        var pti: u32 = 2;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pTu), @ptrCast(&pDu), @ptrCast(&pti) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_planar_interleave, (M * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dH0");
                    }
                }
                if (do_uoro) {
                    const d_a2_l = self.d_uoro_a2d + idx2 * b_u * md_bytes;
                    const d_b2_l = self.d_uoro_b2d + idx2 * bd_bytes;
                    const d_na2_l = self.d_uoro_na2d + idx2 * b_u * @sizeOf(f32);
                    const d_nb2_l = self.d_uoro_nb2d + idx2 * b_u * @sizeOf(f32);
                    const d_rho0_tmp = d_uoro_dh0;
                    const u2_seed: u32 = @truncate(@as(u64, l_rev) *% 1013904223 +% 7);
                    {
                        var pdH0 = d_uoro_dH0;
                        var pa2 = d_a2_l;
                        var ps = d_uoro_s;
                        var pB = B;
                        var pD = D;
                        var pM = M;
                        var args = [_]*anyopaque{ @ptrCast(&pdH0), @ptrCast(&pa2), @ptrCast(&ps), @ptrCast(&pB), @ptrCast(&pD), @ptrCast(&pM) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.uoro_q2d_dot, (B * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q2d_dot");
                    }
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, B, 1.0, d_uoro_s, cu.CUDA_R_32F, d_b2_l, cu.CUDA_R_32F, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                    {
                        var pxn = d_Xn_l;
                        var pbt = d_bt_l;
                        var pb2 = d_b2_l;
                        var pna = d_na2_l;
                        var pnb = d_nb2_l;
                        var prho = d_rho0_tmp;
                        var pC = C;
                        var pD = D;
                        var pseed = u2_seed;
                        var pstep = self.d_uoro_step;
                        var args = [_]*anyopaque{ @ptrCast(&pxn), @ptrCast(&pbt), @ptrCast(&pb2), @ptrCast(&pna), @ptrCast(&pnb), @ptrCast(&prho), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pseed), @ptrCast(&pstep) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.uoro_q2d_b_advance, B, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q2d_badv");
                    }
                    {
                        var pA = d_A_l;
                        var pbt = d_bt_l;
                        var pa2 = d_a2_l;
                        var prho = d_rho0_tmp;
                        var pna = d_na2_l;
                        var pC = C;
                        var pD = D;
                        var pM = M;
                        var pseed = u2_seed;
                        var pstep = self.d_uoro_step;
                        var args = [_]*anyopaque{ @ptrCast(&pA), @ptrCast(&pbt), @ptrCast(&pa2), @ptrCast(&prho), @ptrCast(&pna), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pseed), @ptrCast(&pstep) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.uoro_q2d_advance_reg, (D + 7) / 8, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "uoro_q2d_areg");
                    }
                }

                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_l, st_32m, d_dH_hist, st_md, 1.0, d_dW, st_32d, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128, d_dW, st_32d, 0.0, d_dB, st_32d, NC);
                {
                    var pa = d_dB;
                    var pb = d_dB;
                    var pc = d_dB;
                    var pbt = d_bt_l;
                    var po = d_dU;
                    var pT = T;
                    var pD = D;
                    var pmode: u32 = 1;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dU_full");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, 1.0, d_U_sc, st_32d, d_W_l, st_32d, 0.0, d_dQA, st_3232, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, -1.0, d_dU, st_32d, d_W_l, st_32d, 0.0, d_dAA, st_3232, NC);
                {
                    var pdqa = d_dQA;
                    var pdaa = d_dAA;
                    var pNC = NC;
                    var args = [_]*anyopaque{ @ptrCast(&pdqa), @ptrCast(&pdaa), @ptrCast(&pNC) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_mask_dQA_dAA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_mask_dQA_dAA");
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_U_sc, st_32d, d_Hh_l, st_md, 0.0, d_dQ, st_32m, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, st_3232, d_A_l, st_32m, 1.0, d_dQ, st_32m, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_W_l, st_32d, d_dH_hist, st_md, 0.0, d_dA, st_32m, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, -1.0, d_dU, st_32d, d_Hh_l, st_md, 1.0, d_dA, st_32m, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, st_3232, d_Q_l, st_32m, 1.0, d_dA, st_32m, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dAA, st_3232, d_A_l, st_32m, 1.0, d_dA, st_32m, NC);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_AA_l, st_3232, d_W_l, st_32d, 0.0, d_AAW, st_32d, NC);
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
                    var pT = T;
                    var pD = D;
                    var pM = M;
                    var pPs = P;
                    var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&pdA), @ptrCast(&pdQ), @ptrCast(&pdB), @ptrCast(&pU), @ptrCast(&pah0), @ptrCast(&paaw), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pdP), @ptrCast(&pdgw), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.q2d_chunk_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_chunk_prep_bwd");
                }
                {
                    var pp = d_dgw;
                    var pdst = self.ptrGradF32(self.lay.offBG(l_rev));
                    var pr = T;
                    var pc: u32 = 4;
                    var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pr), @ptrCast(&pc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, 1, 1, 1, 32, 1, 1, 0, eng.stream, &args, null), "q2d_red_bg");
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
        if (do_uoro) {
            var pstep = self.d_uoro_step;
            var args = [_]*anyopaque{@ptrCast(&pstep)};
            cu.checkCu(cu.cuLaunchKernel(eng.k.uoro_step_inc, 1, 1, 1, 1, 1, 1, 0, eng.stream, &args, null), "uoro_step_inc");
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
