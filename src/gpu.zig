//! Minimal CUDA Engine & Direct Multi-Chunk `C_CHUNK = 32` Compact WY Tensor-Core Solver (`src/gpu.zig`).
//!
//! Pure canonical `1D` Cayley + `2D` Householder + `0D` Q-GLU + Static Engram + Reversible FP32 `SO(4)` mHC + Born-Cayley `k=4` — zero `exp()`, zero clamps.
//! Any tile `C = 32 * n_ch` (`C = 32, 64, 128, 256, ...`) steps exact `32 x 32` Compact WY chunks directly with zero `m_h x m_h` tree expansion.

const std = @import("std");
pub const cu = @import("cuda.zig");
const ckpt = @import("ckpt.zig");
const cpu = @import("cpu.zig");
const quat = @import("quat.zig");

pub const C_CHUNK: u32 = 32;
pub const qhn_cubin = @embedFile("qhn_cubin");

pub const KernelSuite = struct {
    f32_to_bf16: cu.CUfunction = null,
    mhc_embed_pre0_fwd_bf16: cu.CUfunction = null,
    mhc_post_pre_fwd_bf16: cu.CUfunction = null,
    mhc_top_bwd_f32: cu.CUfunction = null,
    mhc_pre_post_bwd: cu.CUfunction = null,
    mhc_pre0_embed_bwd_f32: cu.CUfunction = null,
    embed_grad_tile_f32: cu.CUfunction = null,
    reduce_rows_add_f32: cu.CUfunction = null,
    softmax_ce_fwd_bwd: cu.CUfunction = null,
    hamilton_e_expand_bf16: cu.CUfunction = null,
    hamilton_de_fold_f32: cu.CUfunction = null,
    qglu_fwd_bf16: cu.CUfunction = null,
    qglu_bwd_bf16: cu.CUfunction = null,
    sparse_2d_advance_win: cu.CUfunction = null,
    sparse_2d_fwd_bf16: cu.CUfunction = null,
    sparse_2d_bwd_f32: cu.CUfunction = null,
    qfir_fwd_bf16: cu.CUfunction = null,
    qfir_bwd_f32: cu.CUfunction = null,

    quat_1d_fwd_fused: cu.CUfunction = null,
    quat_1d_bwd_fused: cu.CUfunction = null,

    q2d_prep_fwd_wy: cu.CUfunction = null,
    q2d_build_T_inv_L_and_QA: cu.CUfunction = null,
    q2d_wy_fwd_fused: cu.CUfunction = null,
    q2d_wy_bwd_fused: cu.CUfunction = null,
    q2d_readout_fwd: cu.CUfunction = null,
    q2d_readout_bwd: cu.CUfunction = null,
    q2d_bwd_slot_decay: cu.CUfunction = null,
    q2d_chunk_prep_bwd: cu.CUfunction = null,

    rtrl_q1d_fused_update: cu.CUfunction = null,
    rtrl_q2d_chunk_fused: cu.CUfunction = null,

    finalize_step_telemetry: cu.CUfunction = null,
    resolvent_adam_row_stats: cu.CUfunction = null,
    resolvent_adam_col_stats: cu.CUfunction = null,
    resolvent_adam_col_mean: cu.CUfunction = null,
    muon_nesterov_sq: cu.CUfunction = null,
    muon_norm_to_f16: cu.CUfunction = null,
    muon_syrk_f16: cu.CUfunction = null,
    muon_gemm_f16: cu.CUfunction = null,
    muon_radam_emb_bias: cu.CUfunction = null,
    sparse_2d_resolvent_upd: cu.CUfunction = null,

    pub fn load(cmod: cu.CUmodule) KernelSuite {
        var k = KernelSuite{};
        inline for (@typeInfo(KernelSuite).@"struct".field_names) |name| {
            cu.checkCu(cu.cuModuleGetFunction(&@field(k, name), cmod, name), name);
        }
        return k;
    }
};

pub fn estimatePermBytes(lay: ckpt.Layout, B: u32, extra_states: usize) usize {
    const b_u: usize = B;
    const state_bytes_1 = lay.stateFloats() * @sizeOf(f32);
    const param_bytes = lay.n_total * 2 * @sizeOf(f32) + lay.n_decay * @sizeOf(u16) + lay.nSparse2d() * lay.s_rows + 64;
    const muon_bytes = lay.n_dense * @sizeOf(f32) + (256 + lay.D + (lay.n_dense - lay.n_decay) + lay.nSparse2d() * lay.s_rows + 64) * @sizeOf(f32) + b_u * 4096 * 12;
    const n1d: usize = lay.n1d();
    const n2d: usize = lay.n2d();
    const h_u: usize = lay.nHeads();
    const mh_u: usize = lay.mHead();
    const rtrl_bytes = (n1d * b_u * lay.D * lay.D + n2d * h_u * mh_u * b_u * lay.D) * @sizeOf(u16) + 512;
    return param_bytes + muon_bytes + rtrl_bytes + state_bytes_1 * (b_u + extra_states) + 48 * 1024 * 1024;
}

pub fn estimateWorkBytes(lay: ckpt.Layout, B: u32, C: u32, for_training: bool) usize {
    const b_u: usize = B;
    const c_u: usize = C;
    const t_u: usize = b_u * c_u;
    const n_ch: usize = @max(@as(usize, 1), c_u / C_CHUNK);
    const h_u: usize = lay.nHeads();
    const mh_u: usize = lay.mHead();
    const dh_u: usize = lay.dHead();
    const bh_u: usize = b_u * h_u;
    const th_u: usize = t_u * h_u;
    const nch_u: usize = bh_u * n_ch;
    const n1d: usize = if (for_training) lay.n1d() else 1;
    const n2d: usize = if (for_training) lay.n2d() else 1;
    const nff: usize = if (for_training) lay.L else 1;
    const td_f32 = t_u * lay.D * @sizeOf(f32);

    const npj: usize = if (for_training) (2 * lay.L) else 1;
    var bytes: usize = npj * td_f32 + (2 * lay.L + 1) * (t_u * lay.D * @sizeOf(u16) + t_u * @sizeOf(f32)) + (lay.L + 1) * t_u * lay.D * @sizeOf(u16) + nff * (td_f32 + t_u * lay.D * @sizeOf(u16) + 3 * b_u * lay.D * @sizeOf(f32)) + @max(@as(usize, 1), lay.nSparse2d()) * t_u * lay.d_s * @sizeOf(u16) + 12 * td_f32;
    bytes += n1d * (t_u * 3 * lay.D * @sizeOf(f32) + td_f32 + b_u * lay.D * @sizeOf(f32));
    bytes += n2d * (3 * td_f32 + 6 * th_u * mh_u * @sizeOf(f32) + 4 * th_u * @sizeOf(f32) + nch_u * mh_u * @sizeOf(f32));
    bytes += n2d * (2 * nch_u * 1024 * @sizeOf(f32) + nch_u * mh_u * dh_u * @sizeOf(f32)) + 3 * td_f32;
    bytes += (bh_u + (if (n_ch > 1) nch_u else 0)) * mh_u * dh_u * @sizeOf(f32) + 2 * nch_u * 1024 * @sizeOf(f32) + t_u * (h_u + h_u * mh_u) * @sizeOf(f32) + th_u * mh_u * @sizeOf(f32);
    bytes += t_u * lay.P * @sizeOf(f32);
    if (for_training) {
        const mtp_bytes = t_u * 1024 * (@sizeOf(f32) + @sizeOf(u16)) + 1024 * lay.D * (@sizeOf(u16) + @sizeOf(f32));
        const n_ech: usize = (t_u + 127) / 128;
        const rtrl_work = (n1d + 2) * b_u * lay.D * @sizeOf(f32) + (2 * t_u * lay.D + b_u * mh_u * lay.D) * @sizeOf(u16) + 256;
        const bwd_bytes = n_ech * 256 * lay.D * @sizeOf(f32) + t_u * @max(lay.P, 3 * lay.D) * @sizeOf(u16) + 5 * td_f32 + 3 * th_u * mh_u * @sizeOf(f32) + rtrl_work;
        bytes += @max(mtp_bytes, bwd_bytes);
        const max_chunk: usize = if (lay.D >= 2048) 16 else 64;
        const max_mat: usize = @max(lay.D * lay.D, (lay.P - 2 * lay.D) * lay.D);
        const muon_work = max_chunk * max_mat * 8 + max_chunk * 64 + 1024;
        bytes = @max(bytes, muon_work);
    } else {
        bytes += t_u * 256 * @sizeOf(f32);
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
    rtrl_stream: cu.CUstream = null,
    blas: cu.cublasHandle_t = null,
    rtrl_blas: cu.cublasHandle_t = null,
    ev_rtrl_go: cu.CUevent = null,
    ev_rtrl_done: cu.CUevent = null,
    ev_rtrl_2d_done: cu.CUevent = null,
    ev_rtrl_k_done: [2]cu.CUevent = .{ null, null },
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
        cu.checkCu(cu.cuStreamCreate(&self.rtrl_stream, cu.CU_STREAM_NON_BLOCKING), "cuStreamCreate(rtrl)");
        cu.checkCu(cu.cuEventCreate(&self.ev_rtrl_go, cu.CU_EVENT_DISABLE_TIMING), "cuEventCreate(go)");
        cu.checkCu(cu.cuEventCreate(&self.ev_rtrl_done, cu.CU_EVENT_DISABLE_TIMING), "cuEventCreate(done)");
        cu.checkCu(cu.cuEventCreate(&self.ev_rtrl_2d_done, cu.CU_EVENT_DISABLE_TIMING), "cuEventCreate(2d)");
        for (&self.ev_rtrl_k_done) |*ev| cu.checkCu(cu.cuEventCreate(ev, cu.CU_EVENT_DISABLE_TIMING), "cuEventCreate(k)");
        cu.checkCu(cu.cublasCreate_v2(&self.blas), "cublasCreate_v2");
        cu.checkCu(cu.cublasSetStream_v2(self.blas, self.stream), "cublasSetStream_v2");
        cu.checkCu(cu.cublasCreate_v2(&self.rtrl_blas), "cublasCreate_v2(rtrl)");
        cu.checkCu(cu.cublasSetStream_v2(self.rtrl_blas, self.rtrl_stream), "cublasSetStream_v2(rtrl)");

        cu.checkCu(cu.cuModuleLoadData(&self.cmod, qhn_cubin.ptr), "cuModuleLoadData(qhn_cubin)");
        self.k = KernelSuite.load(self.cmod);

        self.perm_arena = cu.VramArena.init(perm_bytes);
        self.work_arena = cu.VramArena.init(work_bytes);
        if (perm_bytes >= 16 * 1024 * 1024) {
            const ws_bytes: usize = 4 * 1024 * 1024;
            const ws_ptr = self.perm_arena.alloc(ws_bytes);
            cu.checkCu(cu.cublasSetWorkspace_v2(self.blas, @ptrFromInt(@as(usize, @intCast(ws_ptr))), ws_bytes), "cublasSetWorkspace_v2");
            const ws_rtrl = self.perm_arena.alloc(ws_bytes);
            cu.checkCu(cu.cublasSetWorkspace_v2(self.rtrl_blas, @ptrFromInt(@as(usize, @intCast(ws_rtrl))), ws_bytes), "cublasSetWorkspace_v2(rtrl)");
        }
        return self;
    }

    pub fn deinit(self: *GpuEngine) void {
        if (self.stream != null) self.sync();
        if (self.rtrl_stream != null) _ = cu.cuStreamSynchronize(self.rtrl_stream);
        if (self.rtrl_blas != null) _ = cu.cublasDestroy_v2(self.rtrl_blas);
        if (self.blas != null) _ = cu.cublasDestroy_v2(self.blas);
        self.work_arena.deinit();
        self.perm_arena.deinit();
        for (self.ev_rtrl_k_done) |ev| if (ev != null) {
            _ = cu.cuEventDestroy_v2(ev);
        };
        if (self.ev_rtrl_2d_done != null) _ = cu.cuEventDestroy_v2(self.ev_rtrl_2d_done);
        if (self.ev_rtrl_done != null) _ = cu.cuEventDestroy_v2(self.ev_rtrl_done);
        if (self.ev_rtrl_go != null) _ = cu.cuEventDestroy_v2(self.ev_rtrl_go);
        if (self.rtrl_stream != null) _ = cu.cuStreamDestroy_v2(self.rtrl_stream);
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

pub const GpuModel = struct {
    lay: ckpt.Layout,
    opt_step: u64 = 0,
    d_W_f32: cu.CUdeviceptr,
    d_W_bf16: cu.CUdeviceptr,
    d_grad_f32: cu.CUdeviceptr,
    d_s2d_dirty: cu.CUdeviceptr = 0,
    // Optional logits capture buffer (`T * 256 * f32`) for S_5 / MQAR evaluation.
    out_scores_capture: cu.CUdeviceptr = 0,
    // Exact Zero-Noise RTRL (`Z_1D` [n1d, B, D, D] + real `Z_2D` [n2d, H, B, m_h, D], C = infinity).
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
            .d_s2d_dirty = eng.perm_arena.alloc(@max(@as(usize, 16), lay.nSparse2d() * lay.s_rows)),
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
        const pn: u32 = @intCast(self.lay.n_decay);
        cu.launch(eng.k.f32_to_bf16, .{ (pn + 255) / 256, 1, 1 }, 256, eng.stream, .{ self.d_W_f32, self.d_W_bf16, pn }, "W f32_to_bf16");
    }

    pub fn downloadWeights(self: *const GpuModel, eng: *const GpuEngine, out_W: []f32) void {
        std.debug.assert(out_W.len == self.lay.n_total);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(out_W.ptr, self.d_W_f32, self.lay.n_total * @sizeOf(f32), eng.stream), "download W");
        eng.sync();
    }

    pub fn zeroGrad(self: *const GpuModel, eng: *const GpuEngine) void {
        cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, self.lay.n_total, eng.stream), "zero grad");
        const n_srows = self.lay.nSparse2d() * self.lay.s_rows;
        if (n_srows > 0) cu.checkCu(cu.cuMemsetD8Async(self.d_s2d_dirty, 0, n_srows, eng.stream), "zero dirty");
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
        const h_u: usize = self.lay.nHeads();
        const mh_u: usize = self.lay.mHead();
        self.d_rtrl_z1d = eng.perm_arena.alloc(n1d * b_u * self.lay.D * self.lay.D * @sizeOf(u16));
        self.d_rtrl_z2d = eng.perm_arena.alloc(n2d * h_u * b_u * mh_u * self.lay.D * @sizeOf(u16));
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
        const h_u: usize = self.lay.nHeads();
        const mh_u: usize = self.lay.mHead();
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d, 0, n1d * b_u * self.lay.D * self.lay.D * @sizeOf(u16), eng.stream), "z rtrl1d");
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d, 0, n2d * h_u * b_u * mh_u * self.lay.D * @sizeOf(u16), eng.stream), "z rtrl2d");
    }

    pub fn resetLane(self: *const GpuModel, eng: *const GpuEngine, d_batch_state: cu.CUdeviceptr, B: u32, lane: u32) void {
        const b_u: usize = B;
        const ln: usize = lane;
        const h_u: usize = self.lay.nHeads();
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
            cu.checkCu(cu.cuMemsetD32Async(d_batch_state + (self.lay.offFirState(l) * b_u + ln * 3 * self.lay.D) * @sizeOf(f32), 0, 3 * self.lay.D, eng.stream), "rst sfir");
        }
        cu.checkCu(cu.cuMemsetD32Async(d_batch_state + (self.lay.offS2dWin() * b_u + ln * 6) * @sizeOf(f32), 0, 6, eng.stream), "rst swin");
        if (self.use_rtrl and B == self.rtrl_b_cap) {
            const n1d: usize = self.lay.n1d();
            const n2d: usize = self.lay.n2d();
            const dd = self.lay.D * self.lay.D;
            const z2_one = mh_u * self.lay.D;
            for (0..n1d) |i| {
                cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d + (i * b_u + ln) * dd * @sizeOf(u16), 0, dd * @sizeOf(u16), eng.stream), "rst z1d");
            }
            for (0..n2d) |i| {
                for (0..h_u) |h| {
                    cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d + ((i * h_u + h) * b_u + ln) * z2_one * @sizeOf(u16), 0, z2_one * @sizeOf(u16), eng.stream), "rst z2d");
                }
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

        self.enqueueForwardBackwardDevice(eng, d_seq, d_tgt, d_batch_state, B, C, do_backward, true, d_loss);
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
        accum_grad: bool,
        d_loss_out: cu.CUdeviceptr,
    ) void {
        const D: u32 = @intCast(self.lay.D);
        const L: u32 = @intCast(self.lay.L);
        const P: u32 = @intCast(self.lay.P);
        const H: u32 = @intCast(self.lay.nHeads());
        const m_h: u32 = @intCast(self.lay.mHead());
        const d_h: u32 = @intCast(self.lay.dHead());
        const qd: u32 = D >> 2;
        const qd_h: u32 = d_h >> 2;
        const n_ch: u32 = C / C_CHUNK;
        const B_h: u32 = B * H;
        const NC_h: u32 = B_h * n_ch;
        const T: u32 = B * C;
        const T_h: u32 = B_h * C;
        const c1d_ntc: u32 = (C + 31) / 32;

        std.debug.assert(D >= 16 and (D % 16) == 0);
        std.debug.assert(m_h >= 1 and m_h <= 128 and d_h >= 4 and (d_h % 4) == 0);
        std.debug.assert(C >= C_CHUNK and (C % C_CHUNK) == 0);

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
        const nff: usize = if (do_backward) l_u else 1;
        const n_s2d: usize = @max(@as(usize, 1), self.lay.nSparse2d());
        const d_s: u32 = @intCast(self.lay.d_s);
        const qds: u32 = d_s >> 2;
        const s_mask: u32 = @intCast(self.lay.s_rows - 1);
        const tds_bf16 = t_u * self.lay.d_s * @sizeOf(u16);
        const d_s2d_win = d_batch_state + self.lay.offS2dWin() * b_u * @sizeOf(f32);

        const td_f32 = t_u * d_u * @sizeOf(f32);
        const td_bf16 = t_u * d_u * @sizeOf(u16);
        const tmh_f32 = th_u * mh_u * @sizeOf(f32);
        const t_f32 = t_u * @sizeOf(f32);
        const th_f32 = th_u * @sizeOf(f32);
        const mhdh_bytes = mh_u * dh_u * @sizeOf(f32);
        const bd_bytes = b_u * d_u * @sizeOf(f32);
        const nch_mat = nch_u * 1024 * @sizeOf(f32);
        const nch_md = nch_u * mhdh_bytes;

        const st_32dh: usize = 32 * dh_u;
        const st_64dh: usize = 64 * dh_u;
        const st_32mh: usize = 32 * mh_u;
        const st_64mh: usize = 64 * mh_u;
        const st_mhdh: usize = mh_u * dh_u;
        const st_6432: usize = 2048;

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        // Forward buffers (Reversible FP32 `4`-stream SO(4) mHC: 1 L2-resident in-place `d_X4` + 1:1 `d_proj_all`)
        const td4_f32 = 4 * td_f32;
        const npj: usize = if (do_backward) (2 * l_u) else 1;
        const d_X4 = eng.work_arena.alloc(td4_f32);
        const d_proj_all = eng.work_arena.alloc(npj * td_f32);
        const d_Xn = eng.work_arena.alloc((2 * l_u + 1) * td_bf16);
        const d_Xfir = eng.work_arena.alloc(nff * td_bf16);
        const d_fir_prev = eng.work_arena.alloc(nff * 3 * bd_bytes);
        const d_rstd = eng.work_arena.alloc((2 * l_u + 1) * t_f32);
        const d_X_final = eng.work_arena.alloc(td_f32);
        const d_ff_gu = eng.work_arena.alloc(nff * 2 * td_bf16);
        const d_ff_h = eng.work_arena.alloc(td_bf16);
        const d_s2d_q = eng.work_arena.alloc((if (do_backward) n_s2d else 1) * tds_bf16);
        const d_P_tmp = eng.work_arena.alloc(t_u * p_u * @sizeOf(f32));
        const d_Y_bf16 = eng.work_arena.alloc(l_u * td_bf16);
        const d_proj = eng.work_arena.alloc(td_f32);
        const n_mtp: u32 = if (do_backward) 4 else 1;

        // 1D Cayley buffers
        const d_UG_1d = eng.work_arena.alloc(n1d * t_u * 3 * d_u * @sizeOf(f32));
        const d_H1d_f32 = eng.work_arena.alloc(n1d * td_f32);
        const d_h1d_init = eng.work_arena.alloc(n1d * bd_bytes);
        const q1d_grid: u32 = (qd + 31) / 32;
        const q1d_blk: u32 = @as(u32, @min(c1d_ntc, 8)) * 32;

        // 2D Multi-Head Compact WY buffers (head-major `bh = h * B + b`; `d_DU_pair` + `d_dB` double as fwd scratch)
        const d_Z_2d = eng.work_arena.alloc(n2d * td_f32);
        const d_Y2d_raw = eng.work_arena.alloc(n2d * td_f32);
        const d_A = eng.work_arena.alloc(n2d * tmh_f32);
        const d_Q = eng.work_arena.alloc(n2d * tmh_f32);
        const d_QA_init = eng.work_arena.alloc(n2d * 2 * tmh_f32);
        const d_A_end = eng.work_arena.alloc(n2d * tmh_f32);
        const d_a_rs = eng.work_arena.alloc(n2d * th_f32);
        const d_q_rs = eng.work_arena.alloc(n2d * th_f32);
        const d_d_2d = eng.work_arena.alloc(n2d * tmh_f32);
        const d_G_end = eng.work_arena.alloc(n2d * nch_u * mh_u * @sizeOf(f32));
        const d_g_2d = eng.work_arena.alloc(n2d * th_f32);
        const d_bt = eng.work_arena.alloc(n2d * th_f32);
        const d_TiL = eng.work_arena.alloc(n2d * nch_mat);
        const d_QA = eng.work_arena.alloc(n2d * nch_mat);
        const d_Hh = eng.work_arena.alloc(n2d * nch_md);
        const d_W_eff = eng.work_arena.alloc(n2d * td_f32);
        const d_DU_pair = eng.work_arena.alloc(2 * td_f32);
        const d_dB = eng.work_arena.alloc(td_f32);
        const d_dH0_2d = if (do_backward) eng.work_arena.alloc(bh_u * mhdh_bytes) else 0;
        const g_end_l_bytes = nch_u * mh_u * @sizeOf(f32);

        // 1. Embed -> 4 FP32 streams + fused pre(0) RMSNorm
        cu.launch(eng.k.mhc_embed_pre0_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ self.ptrWF32(self.lay.offE()), d_seq, self.ptrWF32(self.lay.offBHc(0)), d_X4, d_Xn, d_rstd, T, D }, "mhc_emb0");

        // 2. Forward Layers (in-place reversible FP32 `d_X4`, 1 fused kernel per sub-layer)
        for (0..l_u) |l| {
            const k0 = 2 * l;
            const k1 = k0 + 1;
            const d_Xn_l = d_Xn + k0 * td_bf16;
            const d_Xfir_l = d_Xfir + (if (do_backward) l else 0) * td_bf16;
            const d_fir_st_l = d_batch_state + self.lay.offFirState(l) * b_u * @sizeOf(f32);
            const d_fir_prev_l = d_fir_prev + (if (do_backward) l else 0) * 3 * bd_bytes;
            const d_Xn_m = d_Xn + k1 * td_bf16;
            const d_rstd_m = d_rstd + k1 * t_f32;
            const d_Yb_l = d_Y_bf16 + l * td_bf16;
            const d_st_l = d_batch_state + self.lay.offState(l) * b_u * @sizeOf(f32);

            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_fir_prev_l, d_fir_st_l, 3 * bd_bytes, eng.stream), "qfir_sv_hi");
            cu.launch(eng.k.qfir_fwd_bf16, .{ (qd + 31) / 32, B, (C + 15) / 16 }, 32, eng.stream, .{ d_Xn_l, d_fir_prev_l, d_fir_st_l, self.ptrWF32(self.lay.offWFir(l)), d_Xfir_l, B, C, D }, "qfir_fwd");

            if (self.lay.is1d(l)) {
                const idx1: usize = if (do_backward) self.lay.idx1d(l) else 0;
                const d_UG_l = d_UG_1d + idx1 * t_u * 3 * d_u * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_hi_l = d_h1d_init + idx1 * bd_bytes;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l));

                if (do_backward) {
                    cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_hi_l, d_st_l, bd_bytes, eng.stream), "q1d_sv_hi");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 3 * D, D, 1.0, d_Xfir_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_UG_l, cu.CUDA_R_32F);
                cu.launch(eng.k.quat_1d_fwd_fused, .{ q1d_grid, B, 1 }, q1d_blk, eng.stream, .{ d_UG_l, d_bg_l, d_st_l, d_H1_l, d_Yb_l, C, D, c1d_ntc }, "q1d_fwd");
            } else {
                const idx2: usize = if (do_backward) self.lay.idx2d(l) else 0;
                const d_A_l = d_A + idx2 * tmh_f32;
                const d_Q_l = d_Q + idx2 * tmh_f32;
                const d_QAi_l = d_QA_init + idx2 * 2 * tmh_f32;
                const d_A_end_l = d_A_end + idx2 * tmh_f32;
                const d_G_end_l = d_G_end + idx2 * g_end_l_bytes;
                const d_bt_l = d_bt + idx2 * th_f32;
                const d_TiL_l = d_TiL + idx2 * nch_mat;
                const d_QA_l = d_QA + idx2 * nch_mat;

                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P, D, 1.0, d_Xfir_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_P_tmp, cu.CUDA_R_32F);
                cu.launch(eng.k.q2d_prep_fwd_wy, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_P_tmp, self.ptrWF32(self.lay.offBG(l)), d_DU_pair, d_Z_2d + idx2 * td_f32, d_A_l, d_Q_l, d_a_rs + idx2 * th_f32, d_q_rs + idx2 * th_f32, d_g_2d + idx2 * th_f32, d_bt_l, d_d_2d + idx2 * tmh_f32, B, C, H, d_h, m_h, P }, "q2d_prep_fwd_wy");
                cu.launch(eng.k.q2d_build_T_inv_L_and_QA, .{ NC_h, 1, 1 }, 256, eng.stream, .{ d_A_l, d_Q_l, d_bt_l, d_d_2d + idx2 * tmh_f32, d_TiL_l, d_QA_l, d_QAi_l, d_A_end_l, d_G_end_l, NC_h, m_h }, "q2d_build_T_inv_L");
                cu.launch(eng.k.q2d_wy_fwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_DU_pair, d_QAi_l, d_A_end_l, d_G_end_l, d_TiL_l, d_QA_l, d_bt_l, d_st_l, if (do_backward) (d_Hh + idx2 * nch_md) else @as(cu.CUdeviceptr, 0), if (do_backward) (d_W_eff + idx2 * td_f32) else @as(cu.CUdeviceptr, 0), d_dB, n_ch, m_h, d_h }, "q2d_wy_fwd");
                cu.launch(eng.k.q2d_readout_fwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dB, d_Z_2d + idx2 * td_f32, d_Y2d_raw + idx2 * td_f32, d_Yb_l, T_h, d_h, H, B, C }, "q2d_ro_fwd");
            }

            const ff_slot: usize = if (do_backward) l else 0;
            const d_fgu_l = d_ff_gu + ff_slot * 2 * td_bf16;
            const is_last: u32 = if (l + 1 == l_u) 1 else 0;

            const p0_ptr = d_proj_all + (if (do_backward) k0 else 0) * td_f32;
            const p1_ptr = d_proj_all + (if (do_backward) k1 else 0) * td_f32;
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_Yb_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l)), cu.CUDA_R_16BF, 0.0, p0_ptr, cu.CUDA_R_32F);
            cu.launch(eng.k.mhc_post_pre_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, p0_ptr, self.ptrWF32(self.lay.offBHc(k0)), self.ptrWF32(self.lay.offBHc(k1)), d_Xn_m, d_rstd_m, @as(cu.CUdeviceptr, 0), T, D, @as(u32, 0) }, "mhc_pp0");

            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 2 * D, D, 1.0, d_Xn_m, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWGu(l)), cu.CUDA_R_16BF, 0.0, d_fgu_l, cu.CUDA_R_16BF);
            cu.launch(eng.k.qglu_fwd_bf16, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_fgu_l, d_ff_h, T, D }, "qglu_fwd");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_ff_h, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWDown(l)), cu.CUDA_R_16BF, 0.0, p1_ptr, cu.CUDA_R_32F);
            if (self.lay.isSparse2d(l)) {
                const si = self.lay.idxSparse2d(l);
                const d_sq_l = d_s2d_q + (if (do_backward) si else 0) * tds_bf16;
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, d_s, D, 1.0, d_Xn_m, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSq(si)), cu.CUDA_R_16BF, 0.0, d_sq_l, cu.CUDA_R_16BF);
                cu.launch(eng.k.sparse_2d_fwd_bf16, .{ (T * qds + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_seq, d_s2d_win, d_sq_l, self.ptrWF32(self.lay.offMS(si)), d_ff_h, T, C, d_s, s_mask }, "s2d_fwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, d_s, 1.0, d_ff_h, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSo(si)), cu.CUDA_R_16BF, 1.0, p1_ptr, cu.CUDA_R_32F);
            }
            cu.launch(eng.k.mhc_post_pre_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, p1_ptr, self.ptrWF32(self.lay.offBHc(k1)), if (is_last != 0) @as(cu.CUdeviceptr, 0) else self.ptrWF32(self.lay.offBHc(k1 + 1)), d_Xn + (k1 + 1) * td_bf16, d_rstd + (k1 + 1) * t_f32, if (is_last != 0) d_X_final else @as(cu.CUdeviceptr, 0), T, D, is_last }, "mhc_pp1");
        }

        // 3. Logits + Born-Cayley k=4 CE (zero exp; Hamilton-4 Native MTP when training: 0 extra params, 0 extra peak VRAM)
        const d_Xn_L = d_Xn + 2 * l_u * td_bf16;
        const d_rstd_L = d_rstd + 2 * l_u * t_f32;
        const mtp_mark = eng.work_arena.mark();
        const d_scores = eng.work_arena.alloc(t_u * @as(usize, n_mtp) * 256 * @sizeOf(f32));
        const d_dScores = if (do_backward) eng.work_arena.alloc(t_u * 1024 * @sizeOf(u16)) else 0;
        const d_E4 = if (do_backward) eng.work_arena.alloc(1024 * d_u * @sizeOf(u16)) else 0;
        const d_dE4 = if (do_backward) eng.work_arena.alloc(1024 * d_u * @sizeOf(f32)) else 0;
        if (do_backward) {
            cu.launch(eng.k.hamilton_e_expand_bf16, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ self.ptrWBf16(self.lay.offE()), d_E4, D }, "ham_e_exp");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 1024, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        } else {
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 256, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offE()), cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
            if (self.out_scores_capture != 0) {
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(self.out_scores_capture, d_scores, t_u * 256 * @sizeOf(f32), eng.stream), "cap scores");
            }
        }
        cu.launch(eng.k.softmax_ce_fwd_bwd, .{ (T * n_mtp + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_scores, d_tgt, d_loss_out, d_dScores, T, C, n_mtp, @as(u32, if (do_backward) 1 else 0), quat.MTP_WEIGHTS[1], quat.MTP_WEIGHTS[2], quat.MTP_WEIGHTS[3] }, "softmax_ce");
        if (!do_backward) {
            cu.launch(eng.k.sparse_2d_advance_win, .{ (B + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_seq, d_s2d_win, B, C }, "s2d_adv_win");
            return;
        }
        const grad_beta: f32 = if (accum_grad) 1.0 else 0.0;
        if (!accum_grad) {
            cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, 256 * d_u, eng.stream), "z dE");
            cu.checkCu(cu.cuMemsetD32Async(self.ptrGradF32(self.lay.n_decay), 0, self.lay.n_dense - self.lay.n_decay, eng.stream), "z dBG");
        }
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 1024, D, T, 1.0, d_dScores, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 0.0, d_dE4, cu.CUDA_R_32F);
        cu.launch(eng.k.hamilton_de_fold_f32, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dE4, self.ptrGradF32(self.lay.offE()), D }, "ham_de_fold");
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 1024, 1.0, d_dScores, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
        eng.work_arena.resetTo(mtp_mark);

        // 4. Backward Pass (in-place reversible FP32 `d_X4` + `d_dX4`, L2-resident!)
        const d_dX4 = eng.work_arena.alloc(td4_f32);
        const d_dX_bf16 = eng.work_arena.alloc(td_bf16);
        const d_dXn = eng.work_arena.alloc(td_f32);
        const d_dY = eng.work_arena.alloc(td_f32);
        const d_dA = eng.work_arena.alloc(tmh_f32);
        const d_dQA_i = eng.work_arena.alloc(2 * tmh_f32);
        const d_dH_hist = if (n_ch > 1) eng.work_arena.alloc(nch_md) else 0;
        const d_dQAA = eng.work_arena.alloc(2 * nch_mat);
        const d_dg_2d = eng.work_arena.alloc(t_u * (@as(usize, H) + @as(usize, H) * mh_u) * @sizeOf(f32));
        const d_dd_2d = eng.work_arena.alloc(tmh_f32);
        const d_dP_bf16 = eng.work_arena.alloc(t_u * @max(p_u, 3 * d_u) * @sizeOf(u16));
        const e_chunk: u32 = 128;
        const n_ech: u32 = (T + e_chunk - 1) / e_chunk;
        const d_de_part = eng.work_arena.alloc(@as(usize, n_ech) * 256 * d_u * @sizeOf(f32));
        const do_rtrl = self.use_rtrl and do_backward and (B == self.rtrl_b_cap);
        const d_rtrl_dh0 = if (do_rtrl) eng.work_arena.alloc(n1d * bd_bytes) else 0;
        const d_rtrl_P: [2]cu.CUdeviceptr = if (do_rtrl) .{ eng.work_arena.alloc(bd_bytes), eng.work_arena.alloc(bd_bytes) } else .{ 0, 0 };
        const d_rtrl_K: [2]cu.CUdeviceptr = if (do_rtrl) .{ eng.work_arena.alloc(td_bf16), eng.work_arena.alloc(td_bf16) } else .{ 0, 0 };
        const d_rtrl_tmp1 = if (do_rtrl) eng.work_arena.alloc(b_u * mh_u * d_u * @sizeOf(u16)) else 0;
        var rtrl_k_busy: [2]bool = .{ false, false };
        var rtrl_slot: usize = 0;
        var has_2d_rtrl = false;

        cu.launch(eng.k.mhc_top_bwd_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_proj, d_X_final, d_rstd_L, d_dX4, T, D }, "mhc_top_bwd");
        var has_pre_nxt: u32 = 0;

        var l_rev: usize = l_u;
        while (l_rev > 0) {
            l_rev -= 1;
            const k0 = 2 * l_rev;
            const k1 = k0 + 1;
            const d_Xn_l = d_Xn + k0 * td_bf16;
            const d_Xfir_l = d_Xfir + l_rev * td_bf16;
            const d_fir_prev_l = d_fir_prev + l_rev * 3 * bd_bytes;
            const d_Xn_m = d_Xn + k1 * td_bf16;
            const d_rstd_m = d_rstd + k1 * t_f32;
            const d_fgu_l = d_ff_gu + l_rev * 2 * td_bf16;
            const d_Yb_l = d_Y_bf16 + l_rev * td_bf16;

            // Fused in-place reversible pre(k1+1) + post(k1) backward -> 0D Q-GLU backward
            const b_nxt1: cu.CUdeviceptr = if (has_pre_nxt != 0) self.ptrWF32(self.lay.offBHc(k1 + 1)) else 0;
            const gb_nxt1: cu.CUdeviceptr = if (has_pre_nxt != 0) self.ptrGradF32(self.lay.offBHc(k1 + 1)) else 0;
            const rs_nxt1: cu.CUdeviceptr = if (has_pre_nxt != 0) d_rstd + (k1 + 1) * t_f32 else 0;
            cu.launch(eng.k.mhc_pre_post_bwd, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, d_proj_all + k1 * td_f32, self.ptrWF32(self.lay.offBHc(k1)), b_nxt1, if (has_pre_nxt != 0) d_dXn else @as(cu.CUdeviceptr, 0), rs_nxt1, d_dX4, d_dX_bf16, self.ptrGradF32(self.lay.offBHc(k1)), gb_nxt1, T, D, has_pre_nxt }, "mhc_ppb1");
            has_pre_nxt = 1;

            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWDown(l_rev)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);
            cu.launch(eng.k.qglu_bwd_bf16, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_fgu_l, d_dP_bf16, d_ff_h, T, D }, "qglu_bwd");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, 1.0, d_dX_bf16, cu.CUDA_R_16BF, d_ff_h, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWDown(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 2 * D, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_m, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWGu(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 2 * D, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWGu(l_rev)), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
            if (self.lay.isSparse2d(l_rev)) {
                const si = self.lay.idxSparse2d(l_rev);
                const d_sq_l = d_s2d_q + si * tds_bf16;
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, d_s, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSo(si)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);
                cu.launch(eng.k.sparse_2d_bwd_f32, .{ (T * qds + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_seq, d_s2d_win, d_sq_l, self.ptrWF32(self.lay.offMS(si)), d_dY, d_dP_bf16, d_ff_h, self.ptrGradF32(self.lay.offMS(si)), self.d_s2d_dirty + si * self.lay.s_rows, T, C, d_s, s_mask }, "s2d_bwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_s, D, T, 1.0, d_ff_h, cu.CUDA_R_16BF, d_dX_bf16, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWSo(si)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_s, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_m, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWSq(si)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, d_s, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSq(si)), cu.CUDA_R_16BF, 1.0, d_dXn, cu.CUDA_R_32F);
            }

            // Fused in-place reversible pre(k1) + post(k0) backward -> Recurrence backward
            cu.launch(eng.k.mhc_pre_post_bwd, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, d_proj_all + k0 * td_f32, self.ptrWF32(self.lay.offBHc(k0)), self.ptrWF32(self.lay.offBHc(k1)), d_dXn, d_rstd_m, d_dX4, d_dX_bf16, self.ptrGradF32(self.lay.offBHc(k0)), self.ptrGradF32(self.lay.offBHc(k1)), T, D, @as(u32, 1) }, "mhc_ppb0");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, 1.0, d_dX_bf16, cu.CUDA_R_16BF, d_Yb_l, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWOut(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l_rev)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);

            if (self.lay.is1d(l_rev)) {
                const idx1: usize = self.lay.idx1d(l_rev);
                const d_UG_l = d_UG_1d + idx1 * t_u * 3 * d_u * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_hi_l = d_h1d_init + idx1 * bd_bytes;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l_rev));
                const d_dh0_l: cu.CUdeviceptr = if (do_rtrl) d_rtrl_dh0 + idx1 * bd_bytes else 0;
                const d_p_sl: cu.CUdeviceptr = if (do_rtrl) d_rtrl_P[rtrl_slot] else 0;
                const d_k_sl: cu.CUdeviceptr = if (do_rtrl) d_rtrl_K[rtrl_slot] else 0;
                if (do_rtrl and rtrl_k_busy[rtrl_slot]) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_k_done[rtrl_slot], 0), "wait_k_sl");
                cu.launch(eng.k.quat_1d_bwd_fused, .{ q1d_grid, B, 1 }, q1d_blk, eng.stream, .{ d_UG_l, d_bg_l, d_H1_l, d_hi_l, d_dY, d_dP_bf16, self.ptrGradF32(self.lay.offBG(l_rev)), d_dh0_l, d_k_sl, d_p_sl, C, D, c1d_ntc }, "q1d_bwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 3 * D, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xfir_l, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                if (do_rtrl) {
                    const d_z1d_l = self.d_rtrl_z1d + idx1 * b_u * d_u * d_u * @sizeOf(u16);
                    const n_bz: u32 = if (D <= 256) @min(B, 8) else if (D <= 512) @min(B, 4) else @max(@as(u32, 1), @min(B / 8, 4));
                    cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_1d_go");
                    cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_1d_go");
                    cu.launch(eng.k.rtrl_q1d_fused_update, .{ (D + 63) / 64, (D + 31) / 32, n_bz }, 128, eng.rtrl_stream, .{ d_dh0_l, d_p_sl, d_k_sl, d_Xfir_l, d_z1d_l, self.ptrGradF32(self.lay.offWIn(l_rev)), B, C, D }, "rtrl_q1d_fused");
                    cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_k_done[rtrl_slot], eng.rtrl_stream), "ev_k_done");
                    rtrl_k_busy[rtrl_slot] = true;
                    rtrl_slot ^= 1;
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 3 * D, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
            } else {
                const idx2: usize = self.lay.idx2d(l_rev);
                const d_A_l = d_A + idx2 * tmh_f32;
                const d_Q_l = d_Q + idx2 * tmh_f32;
                const d_QAi_l = d_QA_init + idx2 * 2 * tmh_f32;
                const d_A_end_l = d_A_end + idx2 * tmh_f32;
                const d_G_end_l = d_G_end + idx2 * g_end_l_bytes;
                const d_bt_l = d_bt + idx2 * th_f32;
                const d_TiL_l = d_TiL + idx2 * nch_mat;
                const d_Hh_l = d_Hh + idx2 * nch_md;
                const d_W_l = d_W_eff + idx2 * td_f32;

                cu.launch(eng.k.q2d_readout_bwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_Y2d_raw + idx2 * td_f32, d_Z_2d + idx2 * td_f32, d_DU_pair, d_dP_bf16, T_h, d_h, H, B, C, P }, "q2d_ro_bwd");
                if (has_2d_rtrl) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_2d_done, 0), "wait_2d_q");
                cu.launch(eng.k.q2d_wy_bwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_QAi_l, d_A_end_l, d_G_end_l, d_TiL_l, d_QA + idx2 * nch_mat, d_bt_l, d_DU_pair, d_dB, d_dH_hist, if (do_rtrl) d_dH0_2d else @as(cu.CUdeviceptr, 0), n_ch, m_h, d_h }, "q2d_wy_bwd");
                if (n_ch > 1) {
                    for (0..n_ch_u - 1) |ch_a| {
                        cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, 1.0, d_W_l + ch_a * st_32dh * @sizeOf(f32), n_ch_u * st_32dh, d_dH_hist + ch_a * mhdh_bytes, n_ch_u * st_mhdh, 0.0, d_dA + ch_a * st_32mh * @sizeOf(f32), n_ch_u * st_32mh, B_h);
                    }
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 64, 32, d_h, 1.0, d_DU_pair, st_64dh, d_W_l, st_32dh, 0.0, d_dQAA, st_6432, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 64, m_h, d_h, 1.0, d_DU_pair, st_64dh, d_Hh_l, st_mhdh, 0.0, d_dQA_i, st_64mh, NC_h);
                cu.launch(eng.k.q2d_bwd_slot_decay, .{ NC_h, (m_h + 15) / 16, 1 }, 256, eng.stream, .{ d_dQAA, d_dQA_i, d_dA, d_A_l, d_Q_l, d_Hh_l, d_dH_hist, d_d_2d + idx2 * tmh_f32, d_dd_2d, NC_h, m_h, d_h, n_ch }, "q2d_bwd_slot");
                cu.launch(eng.k.q2d_chunk_prep_bwd, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dA, d_dQA_i, d_dB, d_W_l, d_A_l, d_Q_l, d_a_rs + idx2 * th_f32, d_q_rs + idx2 * th_f32, d_g_2d + idx2 * th_f32, d_dd_2d, d_dP_bf16, d_dg_2d, B, C, H, d_h, m_h, P }, "q2d_chunk_prep_bwd");
                const bg_cols_2d: u32 = H + H * m_h;
                cu.launch(eng.k.reduce_rows_add_f32, .{ (bg_cols_2d + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dg_2d, self.ptrGradF32(self.lay.offBG(l_rev)), T, bg_cols_2d }, "q2d_red_bg");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xfir_l, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                if (do_rtrl) {
                    const st_z2d: usize = mh_u * d_u;
                    const d_z2d_l = self.d_rtrl_z2d + idx2 * bh_u * st_z2d * @sizeOf(u16);
                    const n_dh0: u32 = B_h * m_h * d_h;
                    cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_2d_go");
                    cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_2d_go");
                    cu.launch(eng.k.f32_to_bf16, .{ (n_dh0 + 255) / 256, 1, 1 }, 256, eng.rtrl_stream, .{ d_dH0_2d, d_rtrl_tmp1, n_dh0 }, "rtrl_2d_dh0_bf16");
                    cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_2d_done, eng.rtrl_stream), "ev_2d_q");
                    has_2d_rtrl = true;
                    cu.gemmStridedBatchedRowMajor(eng.rtrl_blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_h, D, B * m_h, 1.0, d_rtrl_tmp1, cu.CUDA_R_16BF, b_u * mh_u * dh_u, d_z2d_l, cu.CUDA_R_16BF, b_u * mh_u * d_u, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F, dh_u * d_u, H);
                    cu.launch(eng.k.rtrl_q2d_chunk_fused, .{ (D + 63) / 64, B_h, 1 }, 128, eng.rtrl_stream, .{ d_QAi_l, d_A_end_l, d_G_end_l, d_TiL_l, d_bt_l, d_Xfir_l, d_z2d_l, B, n_ch, m_h, D }, "rtrl_q2d_fused");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
            }
            cu.launch(eng.k.qfir_bwd_f32, .{ (qd + 31) / 32, B, (C + 15) / 16 }, 32, eng.stream, .{ d_proj, d_Xn_l, d_fir_prev_l, self.ptrWF32(self.lay.offWFir(l_rev)), d_dXn, self.ptrGradF32(self.lay.offWFir(l_rev)), B, C, D }, "qfir_bwd");
        }

        // 5. Fused pre(0) + Embedding backward
        cu.launch(eng.k.mhc_pre0_embed_bwd_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dXn, d_X4, self.ptrWF32(self.lay.offBHc(0)), d_rstd, d_dX4, d_proj, self.ptrGradF32(self.lay.offBHc(0)), T, D }, "mhc_emb_bwd");
        cu.launch(eng.k.embed_grad_tile_f32, .{ (D + 255) / 256, n_ech, 8 }, 256, eng.stream, .{ d_proj, d_seq, d_de_part, T, D, e_chunk }, "emb_bwd");
        cu.launch(eng.k.reduce_rows_add_f32, .{ (256 * D + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_de_part, self.ptrGradF32(self.lay.offE()), n_ech, 256 * D }, "red_dE");
        cu.launch(eng.k.sparse_2d_advance_win, .{ (B + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_seq, d_s2d_win, B, C }, "s2d_adv_win");
        if (do_rtrl) {
            cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_done, eng.rtrl_stream), "ev_rtrl_done");
            cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_done, 0), "wait_rtrl_done");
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
