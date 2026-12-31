//! Minimal CUDA Engine & Direct Multi-Chunk `C_CHUNK = 32` Compact WY Tensor-Core Solver (`src/gpu.zig`).
//!
//! Pure canonical `k=4` Quaternion FIR + `1D` Cayley + Fractal `3:1` Period-16 `L2D` Householder / `Q2D` KV Bank + `0D` Q-GLU + Static+Episodic Engram + Reversible FP32 `SO(4)` mHC + untied Born-Cayley `k=4` — zero `exp()`, zero clamps.
//! Any tile `C = 32 * n_ch` (`C = 32, 64, 128, 256, ...`) steps exact `32 x 32` Compact WY chunks directly with zero `m_h x m_h` tree expansion.

const std = @import("std");
pub const cu = @import("cuda.zig");
const ckpt = @import("ckpt.zig");
const cpu = @import("cpu.zig");
const quat = @import("quat.zig");

pub const C_CHUNK: u32 = 32;
pub const WY_CHUNK: u32 = 16;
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
    born_cayley_ce_fwd_bwd: cu.CUfunction = null,
    hamilton_e_expand_bf16: cu.CUfunction = null,
    hamilton_de_fold_f32: cu.CUfunction = null,
    qglu_fwd_bf16: cu.CUfunction = null,
    qglu_bwd_bf16: cu.CUfunction = null,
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

    hq2d_prep_fwd: cu.CUfunction = null,
    hq2d_bank_sim_fwd: cu.CUfunction = null,
    hq2d_build_Wr_fwd: cu.CUfunction = null,
    hq2d_read_bwd: cu.CUfunction = null,
    hq2d_bank_sim_bwd: cu.CUfunction = null,
    hq2d_prep_bwd: cu.CUfunction = null,
    hq2d_rtrl_update_x: cu.CUfunction = null,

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

    pub fn load(cmod: cu.CUmodule) KernelSuite {
        var k = KernelSuite{};
        inline for (@typeInfo(KernelSuite).@"struct".field_names) |name| {
            cu.checkCu(cu.cuModuleGetFunction(&@field(k, name), cmod, name), name);
        }
        return k;
    }
};

fn allocN(arena: *cu.VramArena, comptime N: usize, cond: bool, bytes: usize) [N]cu.CUdeviceptr {
    var out: [N]cu.CUdeviceptr = @splat(0);
    if (cond) for (&out) |*p| {
        p.* = arena.alloc(bytes);
    };
    return out;
}

const Q2Sizes = struct {
    q_c: u32,
    n_qch: u32,
    pc: usize,
    qa_rows: usize,
    th_ch: usize,
    ap_b: usize,
    up_b: usize,
    g_b: usize,
    wr_b: usize,
    em_b: usize,
    sm_b: usize,
    e0_b: usize,
    fn compute(lay: ckpt.Layout, bh_u: usize, c_u: usize) Q2Sizes {
        const mh_u, const q_c: u32 = .{ lay.mHead(), if ((c_u & 127) == 0) 128 else if ((c_u & 63) == 0) 64 else 32 };
        const qc_u: usize = q_c;
        const pc, const qr, const th_ch = .{ mh_u + qc_u, mh_u + 2 * qc_u, bh_u * qc_u };
        return .{ .q_c = q_c, .n_qch = @intCast(c_u / q_c), .pc = pc, .qa_rows = qr, .th_ch = th_ch, .ap_b = bh_u * qr * mh_u * 2, .up_b = bh_u * pc * lay.dHead() * 2, .g_b = bh_u * 2 * qc_u * pc * 2, .wr_b = bh_u * qc_u * pc * 2, .em_b = th_ch * mh_u * 4, .sm_b = th_ch * mh_u * 2, .e0_b = bh_u * mh_u * 4 };
    }
};

pub fn estimatePermBytes(lay: ckpt.Layout, B: u32, extra_states: usize) usize {
    const b_u: usize = B;
    const param_bytes = lay.n_dense * 8 + lay.n_decay * 2 + 64;
    const muon_bytes = lay.n_dense * 4 + (512 + 2 * lay.D + (lay.n_dense - lay.n_decay) + 64) * 4 + b_u * 4096 * (12 + 2 * lay.nSparse2d() * 4 * lay.d_s);
    const rtrl_bytes = (lay.n1d() * b_u * lay.D * lay.D + lay.n2d() * lay.nHeads() * lay.mHead() * b_u * lay.D + lay.nQ2d() * b_u * lay.M * lay.D) * 2 + 512;
    return param_bytes + muon_bytes + rtrl_bytes + lay.stateFloats() * 4 * (b_u + extra_states) + 48 * 1024 * 1024;
}

pub fn estimateWorkBytes(lay: ckpt.Layout, B: u32, C: u32, for_training: bool) usize {
    const b_u: usize = B;
    const c_u: usize = C;
    const t_u: usize = b_u * c_u;
    const n_ch: usize = @max(@as(usize, 1), c_u / WY_CHUNK);
    const h_u, const mh_u, const dh_u = .{ lay.nHeads(), lay.mHead(), lay.dHead() };
    const bh_u, const th_u, const nch_u = .{ b_u * h_u, t_u * h_u, b_u * h_u * n_ch };
    const n1d: usize = if (for_training) lay.n1d() else 1;
    const n2d: usize = if (for_training) @max(@as(usize, 1), lay.n2d()) else 1;
    const n_q2d: usize = if (lay.nQ2d() == 0) 0 else if (for_training) lay.nQ2d() else 1;
    const nff: usize = if (for_training) lay.L else 1;
    const td_f32 = t_u * lay.D * 4;
    const q2 = Q2Sizes.compute(lay, bh_u, c_u);

    var bytes: usize = (if (for_training) 2 * lay.L else 1) * td_f32 + (2 * lay.L + 1) * (t_u * lay.D * 2 + t_u * 4) + (lay.L + 1) * t_u * lay.D * 2 + nff * (td_f32 + t_u * lay.D * 2 + 12 * b_u * lay.D) + @max(@as(usize, 1), lay.nSparse2d()) * t_u * lay.d_s * 2 + lay.nSparse2d() * t_u * 4 * lay.d_s * (if (for_training) @as(usize, 2) else 1) + 12 * td_f32;
    bytes += n1d * (12 * t_u * lay.D + td_f32 + 4 * b_u * lay.D);
    bytes += n2d * (5 * t_u * lay.D * 2 + 20 * th_u * mh_u + 52 * th_u + 4 * nch_u * mh_u + 6144 * nch_u + 2 * nch_u * mh_u * dh_u) + 5 * td_f32;
    if (n_q2d > 0) {
        const nq_sv: usize = if (for_training) n_q2d * q2.n_qch else 1;
        bytes += n_q2d * td_f32 + nq_sv * (18 * q2.th_ch + q2.ap_b + q2.up_b + q2.g_b + q2.wr_b + q2.em_b + q2.sm_b + q2.e0_b);
        if (for_training) bytes += q2.wr_b + q2.g_b + 2 * q2.up_b + bh_u * q2.pc * mh_u * 4 + 8 * q2.th_ch * mh_u + q2.em_b + 8 * q2.th_ch + (if (q2.n_qch > 1) bh_u * (8 * mh_u * dh_u + 8 * mh_u * mh_u + 4 * mh_u) else 0);
    }
    bytes += (4 * bh_u + 2 * (if (n_ch > 1) nch_u else 0)) * mh_u * dh_u + 6144 * nch_u + 4 * t_u * (h_u + h_u * mh_u) + 16 * th_u + 36 * th_u * mh_u + 4 * t_u * @max(lay.P, lay.P_q2d);
    if (for_training) {
        const mtp_bytes = t_u * 1024 * 6 + 1024 * lay.D * 6;
        const rtrl_work = 4 * (n1d + 2) * b_u * lay.D + 2 * (2 * t_u * lay.D + b_u * mh_u * lay.D) + 256;
        const bwd_bytes = ((t_u + 127) / 128) * 1024 * lay.D + 2 * t_u * @max(lay.P, 3 * lay.D) + 5 * td_f32 + 12 * th_u * mh_u + rtrl_work;
        const max_chunk: usize = if (lay.D >= 2048) 16 else 64;
        const muon_work = max_chunk * @max(lay.D * lay.D, (lay.P - 2 * lay.D) * lay.D) * 8 + max_chunk * 64 + 1024;
        bytes = @max(bytes + @max(mtp_bytes, bwd_bytes), muon_work);
    } else bytes += t_u * 1024;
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
    copy_stream: cu.CUstream = null,
    blas: cu.cublasHandle_t = null,
    rtrl_blas: cu.cublasHandle_t = null,
    ev_rtrl_go: cu.CUevent = null,
    ev_rtrl_done: cu.CUevent = null,
    ev_rtrl_2d_done: cu.CUevent = null,
    ev_rtrl_k_done: [2]cu.CUevent = .{ null, null },
    ev_fb_done: cu.CUevent = null,
    ev_h2d_done: cu.CUevent = null,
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

        for ([_]*cu.CUstream{ &self.stream, &self.rtrl_stream, &self.copy_stream }) |st| cu.checkCu(cu.cuStreamCreate(st, cu.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        for ([_]*cu.CUevent{ &self.ev_rtrl_go, &self.ev_rtrl_done, &self.ev_rtrl_2d_done, &self.ev_rtrl_k_done[0], &self.ev_rtrl_k_done[1], &self.ev_fb_done, &self.ev_h2d_done }) |ev| cu.checkCu(cu.cuEventCreate(ev, cu.CU_EVENT_DISABLE_TIMING), "cuEventCreate");
        for ([_]struct { bh: *cu.cublasHandle_t, st: cu.CUstream }{ .{ .bh = &self.blas, .st = self.stream }, .{ .bh = &self.rtrl_blas, .st = self.rtrl_stream } }) |b| {
            cu.checkCu(cu.cublasCreate_v2(b.bh), "cublasCreate_v2");
            cu.checkCu(cu.cublasSetStream_v2(b.bh.*, b.st), "cublasSetStream_v2");
        }

        cu.checkCu(cu.cuModuleLoadData(&self.cmod, qhn_cubin.ptr), "cuModuleLoadData(qhn_cubin)");
        self.k = KernelSuite.load(self.cmod);

        self.perm_arena = cu.VramArena.init(perm_bytes);
        self.work_arena = cu.VramArena.init(work_bytes);
        if (perm_bytes >= 16 * 1024 * 1024) {
            const ws_bytes: usize = 4 * 1024 * 1024;
            for ([_]cu.cublasHandle_t{ self.blas, self.rtrl_blas }) |bh| cu.checkCu(cu.cublasSetWorkspace_v2(bh, @ptrFromInt(@as(usize, @intCast(self.perm_arena.alloc(ws_bytes)))), ws_bytes), "cublasSetWorkspace_v2");
        }
        return self;
    }

    pub fn deinit(self: *GpuEngine) void {
        for ([_]cu.CUstream{ self.stream, self.rtrl_stream, self.copy_stream }) |st| if (st != null) {
            _ = cu.cuStreamSynchronize(st);
        };
        for ([_]cu.cublasHandle_t{ self.rtrl_blas, self.blas }) |bh| if (bh != null) {
            _ = cu.cublasDestroy_v2(bh);
        };
        self.work_arena.deinit();
        self.perm_arena.deinit();
        for ([_]cu.CUevent{ self.ev_h2d_done, self.ev_fb_done, self.ev_rtrl_k_done[0], self.ev_rtrl_k_done[1], self.ev_rtrl_2d_done, self.ev_rtrl_done, self.ev_rtrl_go }) |ev| if (ev != null) {
            _ = cu.cuEventDestroy_v2(ev);
        };
        for ([_]cu.CUstream{ self.copy_stream, self.rtrl_stream, self.stream }) |st| if (st != null) {
            _ = cu.cuStreamDestroy_v2(st);
        };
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

inline fn f32ToBf16Vec(comptime N: comptime_int, v: @Vector(N, f32)) @Vector(N, u16) {
    const u: @Vector(N, u32) = @bitCast(v);
    return @intCast((u + @as(@Vector(N, u32), @splat(0x7FFF)) + ((u >> @splat(16)) & @as(@Vector(N, u32), @splat(1)))) >> @splat(16));
}
inline fn bf16ToF32Vec(comptime N: comptime_int, v: @Vector(N, u16)) @Vector(N, f32) {
    return @bitCast(@as(@Vector(N, u32), v) << @splat(16));
}

const WinSlot = struct {
    ptr: cu.CUdeviceptr = 0,
    wins: []u64 = &.{},
    wlens: []u8 = &.{},
    eps: []quat.EpisodicCache = &.{},
    fn free(self: *WinSlot, gpa: std.mem.Allocator) void {
        if (self.wins.len == 0) return;
        for (self.eps) |*ep| ep.deinit(gpa);
        gpa.free(self.eps);
        gpa.free(self.wlens);
        gpa.free(self.wins);
        self.* = .{};
    }
    fn resetAll(self: *WinSlot) void {
        @memset(self.wins, 0);
        @memset(self.wlens, 0);
        for (self.eps) |*ep| ep.reset();
    }
};

pub const CpuEngram = struct {
    ms_f32: []f32 = &.{},
    vs_f32: []f32 = &.{},
    ms_grad: []f32 = &.{},
    win_slots: [8]WinSlot = @splat(.{}),
    row_to_slot: []u32 = &.{},
    scratch_u32: []u32 = &.{},
    kv_stage: []u16 = &.{},
    dkv_stage: []u16 = &.{},
    stage_pinned: bool = false,
    tok_cap: usize = 0,
    max_u: usize = 0,
    n_uniq: usize = 0,

    pub fn init(gpa: std.mem.Allocator, lay: ckpt.Layout, host_ms: []const f32) !CpuEngram {
        const n_eng = lay.n_total - lay.n_dense;
        if (n_eng == 0) return .{};
        const ms = try gpa.alloc(f32, n_eng);
        errdefer gpa.free(ms);
        const vs = try gpa.alloc(f32, lay.nSparse2d() * lay.sTotalRows());
        @memcpy(ms, host_ms);
        @memset(vs, 0.0);
        return .{ .ms_f32 = ms, .vs_f32 = vs };
    }

    fn freeStage(self: *CpuEngram, gpa: std.mem.Allocator) void {
        if (self.kv_stage.len == 0) return;
        if (self.stage_pinned) {
            _ = cu.cuMemFreeHost(self.kv_stage.ptr);
            _ = cu.cuMemFreeHost(self.dkv_stage.ptr);
        } else {
            gpa.free(self.kv_stage);
            gpa.free(self.dkv_stage);
        }
        self.kv_stage = &.{};
        self.dkv_stage = &.{};
        self.stage_pinned = false;
    }

    pub fn deinit(self: *CpuEngram, gpa: std.mem.Allocator) void {
        self.freeStage(gpa);
        for (&self.win_slots) |*ws| ws.free(gpa);
        for ([_][]u32{ self.row_to_slot, self.scratch_u32 }) |s| if (s.len > 0) gpa.free(s);
        for ([_][]f32{ self.ms_grad, self.vs_f32, self.ms_f32 }) |s| if (s.len > 0) gpa.free(s);
        self.* = .{};
    }

    fn getWinSlot(self: *CpuEngram, gpa: std.mem.Allocator, ptr: cu.CUdeviceptr, B: u32, zero_it: bool) *WinSlot {
        var slot: ?*WinSlot = null;
        for (&self.win_slots) |*ws| {
            if (ws.ptr == ptr and ws.wins.len > 0) {
                slot = ws;
                break;
            }
            if (slot == null and ws.wins.len == 0) slot = ws;
        }
        const ws = slot orelse @panic("CpuEngram: >8 concurrent batch states");
        if (ws.wins.len != B) {
            ws.free(gpa);
            ws.ptr = ptr;
            ws.wins = gpa.alloc(u64, B) catch @panic("CpuEngram win OOM");
            ws.wlens = gpa.alloc(u8, B) catch @panic("CpuEngram wlen OOM");
            ws.eps = gpa.alloc(quat.EpisodicCache, B) catch @panic("CpuEngram ep OOM");
            for (ws.eps) |*ep| ep.* = quat.EpisodicCache.init(gpa) catch @panic("CpuEngram ep slot OOM");
            @memset(ws.wins, 0);
            @memset(ws.wlens, 0);
        } else if (zero_it) ws.resetAll();
        return ws;
    }

    fn ensureScratch(self: *CpuEngram, gpa: std.mem.Allocator, lay: ckpt.Layout, t_step: usize) void {
        if (self.row_to_slot.len == 0) {
            self.row_to_slot = gpa.alloc(u32, lay.sTotalRows()) catch @panic("CpuEngram r2s OOM");
            @memset(self.row_to_slot, 0xFFFF_FFFF);
        }
        if (t_step <= self.tok_cap) return;
        if (self.scratch_u32.len > 0) gpa.free(self.scratch_u32);
        self.freeStage(gpa);
        self.max_u = @min(lay.sTotalRows(), t_step * 8);
        self.scratch_u32 = gpa.alloc(u32, t_step * 16 + self.max_u * 2 + 1) catch @panic("CpuEngram scratch OOM");
        const elems = lay.nSparse2d() * t_step * 2 * lay.d_s;
        var p1: ?*anyopaque, var p2: ?*anyopaque = .{ null, null };
        if (cu.cuMemAllocHost_v2(&p1, elems * 2) == 0 and cu.cuMemAllocHost_v2(&p2, elems * 2) == 0) {
            self.kv_stage, self.dkv_stage, self.stage_pinned = .{ @as([*]u16, @ptrCast(@alignCast(p1.?)))[0..elems], @as([*]u16, @ptrCast(@alignCast(p2.?)))[0..elems], true };
        } else {
            if (p1 != null) _ = cu.cuMemFreeHost(p1);
            if (p2 != null) _ = cu.cuMemFreeHost(p2);
            self.kv_stage = gpa.alloc(u16, elems) catch @panic("CpuEngram kv OOM");
            self.dkv_stage = gpa.alloc(u16, elems) catch @panic("CpuEngram dkv OOM");
        }
        self.tok_cap = t_step;
    }

    inline fn csrSlices(self: *const CpuEngram) struct { tr: []u32, ur: []u32, off: []u32, tok: []u32 } {
        const e8 = self.tok_cap * 8;
        const mu = self.max_u;
        return .{ .tr = self.scratch_u32[0..e8], .ur = self.scratch_u32[e8 .. e8 + mu], .off = self.scratch_u32[e8 + mu .. e8 + 2 * mu + 1], .tok = self.scratch_u32[e8 + 2 * mu + 1 ..][0..e8] };
    }

    fn runParallel(n_tasks: usize, work: usize, comptime worker: anytype, ctx: anytype, out_sqs: *[16]f64) void {
        const nw: usize = if (n_tasks > 1 and work >= 32_768) @min(n_tasks, 16) else 1;
        var threads: [15]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..nw) |w| {
            const t0 = (w * n_tasks) / nw;
            const t1 = ((w + 1) * n_tasks) / nw;
            if (std.Thread.spawn(.{}, worker, .{ ctx, t0, t1, &out_sqs[w] })) |th| {
                threads[spawned] = th;
                spawned += 1;
            } else |_| worker(ctx, t0, t1, &out_sqs[w]);
        }
        worker(ctx, 0, n_tasks / nw, &out_sqs[0]);
        for (threads[0..spawned]) |th| th.join();
    }

    fn gatherWorker(c: anytype, tk0: usize, tk1: usize, _: *f64) void {
        if ((c.re & 7) == 0) gatherLoop(8, c, tk0, tk1) else gatherLoop(4, c, tk0, tk1);
    }
    fn gatherLoop(comptime W: comptime_int, c: anytype, tk0: usize, tk1: usize) void {
        const half: @Vector(W, f32) = @splat(0.5);
        for (tk0..tk1) |tk| {
            const si, const part = .{ tk / c.sub, tk % c.sub };
            const t0, const t1 = .{ (part * c.ts) / c.sub, ((part + 1) * c.ts) / c.sub };
            const ms_b, const kv_b = .{ c.ms[si * c.sr * c.re ..], c.kv[si * c.ts * c.re ..] };
            for (t0..t1) |t| {
                if (t + 2 < t1) inline for (0..4) |bk| @prefetch(&ms_b[@as(usize, c.tr[(t + 2) * 8 + bk]) * c.re], .{ .rw = .read, .locality = 1 });
                const tr, const dst = .{ c.tr[t * 8 ..][0..8], kv_b[t * c.re ..] };
                var j: usize = 0;
                while (j < c.re) : (j += W) {
                    var s: @Vector(W, f32) = @splat(0.0);
                    inline for (0..4) |bk| s += @as(@Vector(W, f32), ms_b[@as(usize, tr[bk]) * c.re + j ..][0..W].*);
                    inline for (4..8) |bk| if (tr[bk] != 0xFFFF_FFFF) {
                        s += @as(@Vector(W, f32), ms_b[@as(usize, tr[bk]) * c.re + j ..][0..W].*);
                    };
                    dst[j..][0..W].* = f32ToBf16Vec(W, s * half);
                }
            }
        }
    }

    fn hashLaneWorker(c: anytype, b0: usize, b1: usize, _: *f64) void {
        for (b0..b1) |bi| {
            var win, var wlen, const ep = .{ c.ws.wins[bi], c.ws.wlens[bi], &c.ws.eps[bi] };
            for (0..c.K) |ki| for (0..c.C) |ci| {
                const t = (ki * c.B + bi) * c.C + ci;
                const s = c.seq[t];
                const b_val: u8 = if (s >= 0 and s < 256) @intCast(s) else 0;
                const prev_w, const prev_l = .{ win, wlen };
                win = (win << 8) | @as(u64, b_val);
                wlen = @min(wlen + 1, 8);
                const hits = ep.stepWriteRead(prev_w, prev_l, win, wlen, b_val);
                inline for (0..quat.S2D_BANKS) |bk| c.tr[t * 8 + bk] = quat.hashByteSuffix(win, quat.S2D_LENS[bk], quat.S2D_SEEDS[bk], c.s_mask);
                inline for (0..quat.EP_BANKS) |bk| c.tr[t * 8 + 4 + bk] = if (hits[bk] != 0xFFFF) (c.sr_u32 + @as(u32, hits[bk])) else 0xFFFF_FFFF;
            };
            c.ws.wins[bi] = win;
            c.ws.wlens[bi] = wlen;
        }
    }

    pub fn prepareGather(self: *CpuEngram, gpa: std.mem.Allocator, lay: ckpt.Layout, d_state: cu.CUdeviceptr, seq: []const i16, B: u32, C: u32, K: u32, build_csr: bool) void {
        const n_s2d = lay.nSparse2d();
        if (n_s2d == 0) return;
        const t_step: usize = @as(usize, B) * @as(usize, C) * @as(usize, K);
        const s_mask: u32, const s_rows_u32: u32 = .{ @intCast(lay.s_rows - 1), @intCast(lay.s_rows) };
        const ws = self.getWinSlot(gpa, d_state, B, false);
        self.ensureScratch(gpa, lay, t_step);
        const sl = self.csrSlices();
        var dummy: [16]f64 = @splat(0.0);
        runParallel(B, t_step * 64, hashLaneWorker, .{ .ws = ws, .seq = seq, .tr = sl.tr, .B = @as(usize, B), .C = @as(usize, C), .K = @as(usize, K), .s_mask = s_mask, .sr_u32 = s_rows_u32 }, &dummy);
        if (build_csr) {
            var nu: usize = 0;
            for (sl.tr[0 .. t_step * 8]) |r| if (r != 0xFFFF_FFFF) {
                var u = self.row_to_slot[r];
                if (u == 0xFFFF_FFFF) {
                    u = @intCast(nu);
                    self.row_to_slot[r], sl.ur[nu], sl.off[nu] = .{ u, r, 0 };
                    nu += 1;
                }
                sl.off[u] += 1;
            };
            var sum: u32 = 0;
            for (0..nu) |u| {
                const cnt = sl.off[u];
                sl.off[u] = sum;
                sum += cnt;
            }
            sl.off[nu] = sum;
            for (0..t_step) |t| inline for (0..8) |bk| {
                const r = sl.tr[t * 8 + bk];
                if (r != 0xFFFF_FFFF) {
                    const u = self.row_to_slot[r];
                    sl.tok[sl.off[u]] = @intCast(t);
                    sl.off[u] += 1;
                }
            };
            var u_rev: usize = nu;
            while (u_rev > 0) {
                u_rev -= 1;
                sl.off[u_rev] = if (u_rev == 0) 0 else sl.off[u_rev - 1];
                self.row_to_slot[sl.ur[u_rev]] = 0xFFFF_FFFF;
            }
            self.n_uniq = nu;
        }
        const sub: usize = if (n_s2d <= 8 and t_step >= 1024) 2 else 1;
        runParallel(n_s2d * sub, t_step * 2 * lay.d_s, gatherWorker, .{ .ms = self.ms_f32, .tr = sl.tr, .kv = self.kv_stage, .sr = lay.sTotalRows(), .re = 2 * lay.d_s, .ts = t_step, .sub = sub }, &dummy);
    }

    fn resolventWorker(c: anytype, tk0: usize, tk1: usize, out_sq: *f64) void {
        out_sq.* = if ((c.re & 7) == 0) resolventLoop(8, c, tk0, tk1) else resolventLoop(4, c, tk0, tk1);
    }
    fn resolventLoop(comptime W: comptime_int, c: anytype, tk0: usize, tk1: usize) f64 {
        var g_buf: [4096]f32 = undefined;
        const g_row = g_buf[0..c.re];
        const inv_v: @Vector(W, f32), const inv_re: f32 = .{ @splat(c.inv_t), 1.0 / @as(f32, @floatFromInt(c.re)) };
        var tot_sq: f64 = 0.0;
        for (tk0..tk1) |tk| {
            const si, const part = .{ tk / c.sub, tk % c.sub };
            const r0, const r1 = .{ (part * c.ur.len) / c.sub, ((part + 1) * c.ur.len) / c.sub };
            const ms_b, const vs_b, const dkv_b = .{ c.ms[si * c.sr * c.re ..], c.vs[si * c.sr ..], c.dkv[si * c.ts * c.re ..] };
            for (r0..r1) |u| {
                const row = c.ur[u];
                if (u + 2 < r1) @prefetch(&ms_b[@as(usize, c.ur[u + 2]) * c.re], .{ .rw = .write, .locality = 1 });
                const p0, const p1 = .{ c.off[u], c.off[u + 1] };
                const s0 = dkv_b[@as(usize, c.tok[p0]) * c.re ..];
                var j: usize = 0;
                while (j < c.re) : (j += W) g_row[j..][0..W].* = bf16ToF32Vec(W, s0[j..][0..W].*);
                for (c.tok[p0 + 1 .. p1]) |t| {
                    const st = dkv_b[@as(usize, t) * c.re ..];
                    j = 0;
                    while (j < c.re) : (j += W) g_row[j..][0..W].* = @as(@Vector(W, f32), g_row[j..][0..W].*) + bf16ToF32Vec(W, st[j..][0..W].*);
                }
                var sq_v: @Vector(W, f32) = @splat(0.0);
                j = 0;
                while (j < c.re) : (j += W) {
                    const gv = @as(@Vector(W, f32), g_row[j..][0..W].*) * inv_v;
                    sq_v = @mulAdd(@Vector(W, f32), gv, gv, sq_v);
                }
                const sq_s: f32 = @reduce(.Add, sq_v);
                if (sq_s == 0.0) continue;
                const g_ms = sq_s * inv_re;
                const v_new = @mulAdd(f32, c.b2, vs_b[row], (1.0 - c.b2) * g_ms);
                vs_b[row] = v_new;
                tot_sq += @as(f64, sq_s);
                const step_v: @Vector(W, f32) = @splat((-c.lr / @sqrt(g_ms + v_new + c.s0)) * c.inv_t);
                const dst = ms_b[@as(usize, row) * c.re ..];
                j = 0;
                while (j < c.re) : (j += W) dst[j..][0..W].* = @mulAdd(@Vector(W, f32), step_v, g_row[j..][0..W].*, dst[j..][0..W].*);
            }
        }
        return tot_sq;
    }

    pub fn applyResolvent(self: *CpuEngram, lay: ckpt.Layout, t_step: usize, inv_toks: f32, lr_s: f32, beta2: f32, sigma0_sq: f32) f64 {
        const n_s2d = lay.nSparse2d();
        if (n_s2d == 0 or self.n_uniq == 0) return 0.0;
        const sl = self.csrSlices();
        var sqs: [16]f64 = @splat(0.0);
        const sub: usize = if (n_s2d <= 8 and self.n_uniq >= 1024) 2 else 1;
        runParallel(n_s2d * sub, self.n_uniq * 2 * lay.d_s, resolventWorker, .{ .ms = self.ms_f32, .vs = self.vs_f32, .dkv = self.dkv_stage, .ur = sl.ur[0..self.n_uniq], .off = sl.off, .tok = sl.tok, .sr = lay.sTotalRows(), .re = 2 * lay.d_s, .ts = t_step, .inv_t = inv_toks, .lr = lr_s, .b2 = beta2, .s0 = sigma0_sq, .sub = sub }, &sqs);
        var sum: f64 = 0.0;
        for (sqs) |v| sum += v;
        return sum;
    }

    pub fn accumGradDense(self: *CpuEngram, gpa: std.mem.Allocator, lay: ckpt.Layout, t_step: usize) void {
        const n_s2d = lay.nSparse2d();
        if (n_s2d == 0) return;
        if (self.ms_grad.len == 0) {
            self.ms_grad = gpa.alloc(f32, self.ms_f32.len) catch @panic("CpuEngram ms_grad OOM");
            @memset(self.ms_grad, 0.0);
        }
        const re = 2 * lay.d_s;
        const sl = self.csrSlices();
        for (0..n_s2d) |si| {
            const g_b = self.ms_grad[si * lay.sTotalRows() * re ..];
            const dkv_b = self.dkv_stage[si * t_step * re ..];
            for (0..t_step) |t| {
                const src = dkv_b[t * re ..];
                inline for (0..8) |bk| {
                    const r = sl.tr[t * 8 + bk];
                    if (r != 0xFFFF_FFFF) {
                        const dst = g_b[@as(usize, r) * re ..];
                        var j: usize = 0;
                        while (j < re) : (j += 4) dst[j..][0..4].* = @as(@Vector(4, f32), dst[j..][0..4].*) + bf16ToF32Vec(4, src[j..][0..4].*);
                    }
                }
            }
        }
    }
};

pub const GpuModel = struct {
    gpa: std.mem.Allocator = undefined,
    lay: ckpt.Layout,
    opt_step: u64 = 0,
    d_W_f32: cu.CUdeviceptr,
    d_W_bf16: cu.CUdeviceptr,
    d_grad_f32: cu.CUdeviceptr,
    engram: CpuEngram = .{},
    // Optional logits capture buffer (`T * 256 * f32`) for S_5 / MQAR evaluation.
    out_scores_capture: cu.CUdeviceptr = 0,
    // Exact Zero-Noise RTRL (`Z_1D` [n1d, B, D, D] + real `Z_2D` [n2d, H, B, m_h, D] + `X_q2d` [nQ2d, B, M, D], C = infinity).
    use_rtrl: bool = false,
    rtrl_b_cap: u32 = 0,
    d_rtrl_z1d: cu.CUdeviceptr = 0,
    d_rtrl_z2d: cu.CUdeviceptr = 0,
    d_rtrl_xq2d: cu.CUdeviceptr = 0,

    pub fn initFromHost(gpa: std.mem.Allocator, eng: *GpuEngine, lay: ckpt.Layout, opt_step: u64, host_W: []const f32) !GpuModel {
        std.debug.assert(host_W.len == lay.n_total);
        var self = GpuModel{
            .gpa = gpa,
            .lay = lay,
            .opt_step = opt_step,
            .d_W_f32 = eng.perm_arena.alloc(lay.n_dense * @sizeOf(f32)),
            .d_W_bf16 = eng.perm_arena.alloc(lay.n_decay * @sizeOf(u16)),
            .d_grad_f32 = eng.perm_arena.alloc(lay.n_dense * @sizeOf(f32)),
            .engram = try CpuEngram.init(gpa, lay, host_W[lay.n_dense..]),
        };
        self.uploadWeights(eng, host_W);
        self.zeroGrad(eng);
        return self;
    }

    pub fn initFromCpu(gpa: std.mem.Allocator, eng: *GpuEngine, m: *const cpu.CpuModel) !GpuModel {
        return initFromHost(gpa, eng, m.lay, m.opt_step, m.W);
    }

    pub fn deinit(self: *GpuModel) void {
        self.engram.deinit(self.gpa);
    }

    pub fn uploadWeights(self: *GpuModel, eng: *const GpuEngine, host_W: []const f32) void {
        std.debug.assert(host_W.len == self.lay.n_total);
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_W_f32, host_W.ptr, self.lay.n_dense * @sizeOf(f32), eng.stream), "upload W");
        var off: usize = 0;
        while (off < self.lay.n_decay) {
            const n: u32 = @intCast(@min(@as(usize, 1 << 28), self.lay.n_decay - off));
            const nq = n >> 2;
            cu.launch(eng.k.f32_to_bf16, .{ (nq + 255) / 256, 1, 1 }, 256, eng.stream, .{ self.d_W_f32 + off * @sizeOf(f32), self.d_W_bf16 + off * @sizeOf(u16), @as(u32, 1), nq, nq }, "W f32_to_bf16");
            off += n;
        }
        if (self.engram.ms_f32.len > 0) @memcpy(self.engram.ms_f32, host_W[self.lay.n_dense..]);
    }

    fn downloadF32(eng: *const GpuEngine, src: cu.CUdeviceptr, out: []f32, comptime label: []const u8) void {
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(out.ptr, src, out.len * @sizeOf(f32), eng.stream), label);
        eng.sync();
    }

    pub fn downloadWeights(self: *const GpuModel, eng: *const GpuEngine, out_W: []f32) void {
        std.debug.assert(out_W.len == self.lay.n_total);
        downloadF32(eng, self.d_W_f32, out_W[0..self.lay.n_dense], "download W");
        if (self.engram.ms_f32.len > 0) @memcpy(out_W[self.lay.n_dense..], self.engram.ms_f32);
    }

    pub fn zeroGrad(self: *GpuModel, eng: *const GpuEngine) void {
        cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, self.lay.n_dense, eng.stream), "zero grad");
        if (self.engram.ms_grad.len > 0) @memset(self.engram.ms_grad, 0.0);
    }

    pub fn downloadGrad(self: *const GpuModel, eng: *const GpuEngine, out_grad: []f32) void {
        std.debug.assert(out_grad.len == self.lay.n_total);
        downloadF32(eng, self.d_grad_f32, out_grad[0..self.lay.n_dense], "download grad");
        if (self.engram.ms_grad.len > 0) @memcpy(out_grad[self.lay.n_dense..], self.engram.ms_grad) else @memset(out_grad[self.lay.n_dense..], 0.0);
    }

    pub fn allocBatchState(self: *GpuModel, eng: *GpuEngine, B: u32) cu.CUdeviceptr {
        const ptr = eng.perm_arena.alloc(self.lay.stateFloats() * @as(usize, B) * @sizeOf(f32));
        self.zeroBatchState(eng, ptr, B);
        return ptr;
    }

    pub fn zeroBatchState(self: *GpuModel, eng: *const GpuEngine, d_state: cu.CUdeviceptr, B: u32) void {
        cu.checkCu(cu.cuMemsetD32Async(d_state, 0, self.lay.stateFloats() * @as(usize, B), eng.stream), "zero state");
        if (self.lay.nSparse2d() > 0) _ = self.engram.getWinSlot(self.gpa, d_state, B, true);
    }

    pub fn downloadBatchState(self: *const GpuModel, eng: *const GpuEngine, d_state: cu.CUdeviceptr, out_state: []f32, B: u32) void {
        std.debug.assert(out_state.len == self.lay.stateFloats() * @as(usize, B));
        downloadF32(eng, d_state, out_state, "download state");
        for (self.engram.win_slots) |ws| if (ws.ptr == d_state and ws.wins.len == B) {
            const wbase = self.lay.offS2dWin() * @as(usize, B);
            for (ws.wins, ws.wlens, 0..) |w, wl, b| quat.stWin8(out_state[wbase + b * 9 ..][0..9], w, wl);
            break;
        };
    }

    fn rtrlBytes(self: *const GpuModel, B: u32) struct { z1: usize, z2: usize, xq: usize } {
        const b_u: usize = B;
        return .{
            .z1 = self.lay.n1d() * b_u * self.lay.D * self.lay.D * @sizeOf(u16),
            .z2 = self.lay.n2d() * self.lay.nHeads() * b_u * self.lay.mHead() * self.lay.D * @sizeOf(u16),
            .xq = self.lay.nQ2d() * b_u * self.lay.M * self.lay.D * @sizeOf(u16),
        };
    }

    pub fn enableRtrl(self: *GpuModel, eng: *GpuEngine, B: u32) void {
        if (self.use_rtrl) {
            std.debug.assert(self.rtrl_b_cap == B);
            return;
        }
        const sz = self.rtrlBytes(B);
        self.d_rtrl_z1d = eng.perm_arena.alloc(sz.z1);
        self.d_rtrl_z2d = eng.perm_arena.alloc(sz.z2);
        self.d_rtrl_xq2d = if (sz.xq > 0) eng.perm_arena.alloc(sz.xq) else 0;
        self.rtrl_b_cap = B;
        self.use_rtrl = true;
        self.zeroRtrlState(eng);
        eng.sync();
    }

    pub fn zeroRtrlState(self: *const GpuModel, eng: *const GpuEngine) void {
        if (!self.use_rtrl) return;
        const sz = self.rtrlBytes(self.rtrl_b_cap);
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d, 0, sz.z1, eng.stream), "z rtrl1d");
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d, 0, sz.z2, eng.stream), "z rtrl2d");
        if (sz.xq > 0) cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_xq2d, 0, sz.xq, eng.stream), "z rtrlq2d");
    }

    pub fn resetLane(self: *GpuModel, eng: *const GpuEngine, d_batch_state: cu.CUdeviceptr, B: u32, lane: u32) void {
        const b_u: usize, const ln: usize, const h_u: usize, const mh_u: usize = .{ B, lane, self.lay.nHeads(), self.lay.mHead() };
        const mhdh = mh_u * self.lay.dHead();
        for (0..self.lay.L) |l| {
            const base_st = self.lay.offState(l) * b_u;
            if (self.lay.is1d(l)) {
                cu.checkCu(cu.cuMemsetD32Async(d_batch_state + (base_st + ln * self.lay.D) * 4, 0, self.lay.D, eng.stream), "rst st1d");
            } else if (self.lay.is2d(l)) {
                for (0..h_u) |h| cu.checkCu(cu.cuMemsetD32Async(d_batch_state + (base_st + (h * b_u + ln) * mhdh) * 4, 0, mhdh, eng.stream), "rst st2d");
            } else {
                const qsf = self.lay.q2dStateFloats();
                cu.checkCu(cu.cuMemsetD32Async(d_batch_state + (base_st + ln * qsf) * 4, 0, qsf, eng.stream), "rst stq2d");
            }
            cu.checkCu(cu.cuMemsetD32Async(d_batch_state + (self.lay.offFirState(l) * b_u + ln * 3 * self.lay.D) * 4, 0, 3 * self.lay.D, eng.stream), "rst sfir");
        }
        if (self.lay.nSparse2d() > 0) {
            const ws = self.engram.getWinSlot(self.gpa, d_batch_state, B, false);
            ws.wins[ln] = 0;
            ws.wlens[ln] = 0;
            ws.eps[ln].reset();
        }
        if (self.use_rtrl and B == self.rtrl_b_cap) {
            const dd, const z2_one = .{ self.lay.D * self.lay.D, mh_u * self.lay.D };
            for (0..self.lay.n1d()) |i| cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d + (i * b_u + ln) * dd * 2, 0, dd * 2, eng.stream), "rst z1d");
            for (0..self.lay.n2d()) |i| for (0..h_u) |h| cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d + ((i * h_u + h) * b_u + ln) * z2_one * 2, 0, z2_one * 2, eng.stream), "rst z2d");
            for (0..self.lay.nQ2d()) |i| for (0..h_u) |h| cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_xq2d + ((i * h_u + h) * b_u + ln) * z2_one * 2, 0, z2_one * 2, eng.stream), "rst xq2d");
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

    inline fn bf16Gemm(eng: *const GpuEngine, opA: c_int, opB: c_int, m: u32, n: u32, k: u32, a: cu.CUdeviceptr, b: cu.CUdeviceptr, beta: f32, c: cu.CUdeviceptr, typeC: c_int) void {
        cu.gemmRowMajor(eng.blas, opA, opB, m, n, k, 1.0, a, cu.CUDA_R_16BF, b, cu.CUDA_R_16BF, beta, c, typeC);
    }
    inline fn q2GemmBf16(eng: *const GpuEngine, opA: c_int, opB: c_int, m: u32, n: u32, k: u32, a: cu.CUdeviceptr, sa: usize, b: cu.CUdeviceptr, sb: usize, c: cu.CUdeviceptr, typeC: c_int, sc: usize, bh: u32) void {
        cu.gemmStridedBatchedRowMajor(eng.blas, opA, opB, m, n, k, 1.0, a, cu.CUDA_R_16BF, sa, b, cu.CUDA_R_16BF, sb, 0.0, c, typeC, sc, bh);
    }
    inline fn rtrl2dGradAccum(self: *const GpuModel, eng: *const GpuEngine, d_src_f32: cu.CUdeviceptr, d_tmp_bf16: cu.CUdeviceptr, d_z_bf16: cu.CUdeviceptr, l_rev: usize, B: u32, H: u32, m_h: u32, d_h: u32, n_rows: u32, row_q: u32, src_stride_q: u32) void {
        const b_u: usize, const mh_u: usize, const dh_u: usize, const d_u: usize = .{ B, m_h, d_h, self.lay.D };
        cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_rtrl2_go");
        cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_rtrl2_go");
        cu.launch(eng.k.f32_to_bf16, .{ (n_rows * row_q + 255) / 256, 1, 1 }, 256, eng.rtrl_stream, .{ d_src_f32, d_tmp_bf16, n_rows, row_q, src_stride_q }, "rtrl_2d_f2b");
        cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_2d_done, eng.rtrl_stream), "ev_rtrl2_q");
        cu.gemmStridedBatchedRowMajor(eng.rtrl_blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_h, @intCast(d_u), B * m_h, 1.0, d_tmp_bf16, cu.CUDA_R_16BF, b_u * mh_u * dh_u, d_z_bf16, cu.CUDA_R_16BF, b_u * mh_u * d_u, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F, dh_u * d_u, H);
    }

    pub fn forwardBackwardBatch(self: *GpuModel, eng: *GpuEngine, seq: []const i16, tgt: []const i32, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, do_backward: bool, host_loss_out: []f32) void {
        const t_u: usize = @as(usize, B) * @as(usize, C);
        std.debug.assert(seq.len == t_u and tgt.len == t_u and host_loss_out.len == t_u);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const n_s2d, const blk_stride = .{ self.lay.nSparse2d(), t_u * 2 * self.lay.d_s };
        const kv_bytes = n_s2d * blk_stride * 2;
        const d_seq, const d_tgt, const d_loss = .{ eng.work_arena.alloc(t_u * 2), eng.work_arena.alloc(t_u * 4), eng.work_arena.alloc(t_u * 4) };
        const d_s2d_kv, const d_s2d_dkv = .{ allocN(&eng.work_arena, 1, kv_bytes > 0, kv_bytes)[0], allocN(&eng.work_arena, 1, do_backward and kv_bytes > 0, kv_bytes)[0] };
        if (n_s2d > 0) {
            self.engram.prepareGather(self.gpa, self.lay, d_batch_state, seq, B, C, 1, false);
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_s2d_kv, self.engram.kv_stage.ptr, kv_bytes, eng.stream), "up s2d kv");
        }
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, seq.ptr, t_u * 2, eng.stream), "up seq");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, tgt.ptr, t_u * 4, eng.stream), "up tgt");

        self.enqueueForwardBackwardDevice(eng, d_seq, d_tgt, d_s2d_kv, d_s2d_dkv, blk_stride, d_batch_state, B, C, do_backward, true, d_loss);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(host_loss_out.ptr, d_loss, t_u * 4, eng.stream), "dl loss");
        if (do_backward and n_s2d > 0) cu.checkCu(cu.cuMemcpyDtoHAsync_v2(self.engram.dkv_stage.ptr, d_s2d_dkv, kv_bytes, eng.stream), "dl s2d dkv");
        eng.sync();
        if (do_backward and n_s2d > 0) self.engram.accumGradDense(self.gpa, self.lay, t_u);
    }

    pub fn enqueueForwardBackwardDevice(self: *const GpuModel, eng: *GpuEngine, d_seq: cu.CUdeviceptr, d_tgt: cu.CUdeviceptr, d_s2d_kv: cu.CUdeviceptr, d_s2d_dkv: cu.CUdeviceptr, s2d_blk_stride_elems: usize, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, do_backward: bool, accum_grad: bool, d_loss_out: cu.CUdeviceptr) void {
        const d_u, const l_u, const p_u = .{ self.lay.D, self.lay.L, self.lay.P };
        const mh_u, const dh_u, const p_q2d_u = .{ self.lay.mHead(), self.lay.dHead(), self.lay.P_q2d };
        const D: u32, const P: u32, const P_q2d: u32, const H: u32 = .{ @intCast(d_u), @intCast(p_u), @intCast(p_q2d_u), @intCast(self.lay.nHeads()) };
        const m_h: u32, const d_h: u32, const qd: u32, const qd_h: u32 = .{ @intCast(mh_u), @intCast(dh_u), D >> 2, @as(u32, @intCast(dh_u)) >> 2 };
        const n_ch: u32, const B_h: u32, const T: u32, const c1d_ntc: u32 = .{ C / WY_CHUNK, B * H, B * C, (C + 31) / 32 };
        const NC_h: u32, const T_h: u32 = .{ B_h * n_ch, B_h * C };
        std.debug.assert(D >= 16 and (D % 16) == 0 and m_h >= 1 and m_h <= 128 and d_h >= 4 and (d_h % 4) == 0 and C >= C_CHUNK and (C % C_CHUNK) == 0);

        const t_u: usize, const th_u: usize, const b_u: usize, const bh_u: usize, const nch_u: usize = .{ T, T_h, B, B_h, NC_h };
        const n1d: usize = if (do_backward) self.lay.n1d() else 1;
        const n2d: usize = if (do_backward) @max(@as(usize, 1), self.lay.n2d()) else 1;
        const has_q2d = self.lay.nQ2d() > 0;
        const n_q2d: usize = if (!has_q2d) 0 else if (do_backward) self.lay.nQ2d() else 1;
        const q2d_hf: u32, const q2d_sf: u32 = .{ @intCast(self.lay.q2dHeadFloats()), @intCast(self.lay.q2dStateFloats()) };
        const q2 = Q2Sizes.compute(self.lay, bh_u, C);
        const Q2_PC: u32, const q2_sim_blk: u32, const q_c: u32, const n_qch: usize = .{ @intCast(q2.pc), @max(@as(u32, 32), (m_h + 31) & ~@as(u32, 31)), q2.q_c, q2.n_qch };
        const th_qch: u32 = @intCast(q2.th_ch);
        const nff: usize, const n_s2d: usize = .{ if (do_backward) l_u else 1, @max(@as(usize, 1), self.lay.nSparse2d()) };
        const d_s: u32 = @intCast(self.lay.d_s);
        const qds: u32 = d_s >> 2;
        const tds_bf16, const s2d_blk_bytes = .{ t_u * self.lay.d_s * 2, s2d_blk_stride_elems * 2 };
        const td_f32, const td_bf16, const tmh_f32 = .{ t_u * d_u * 4, t_u * d_u * 2, th_u * mh_u * 4 };
        const t_f32, const th_f32, const mhdh_bytes, const bd_bytes = .{ t_u * 4, th_u * 4, mh_u * dh_u * 4, b_u * d_u * 4 };
        const nch_mat, const nch_md = .{ nch_u * 1024 * 4, nch_u * mh_u * dh_u * 2 };

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_X4, const d_proj_all = .{ eng.work_arena.alloc(4 * td_f32), eng.work_arena.alloc((if (do_backward) (2 * l_u) else 1) * td_f32) };
        const d_Xn, const d_Xfir, const d_fir_prev, const d_rstd = .{ eng.work_arena.alloc((2 * l_u + 1) * td_bf16), eng.work_arena.alloc(nff * td_bf16), eng.work_arena.alloc(nff * 3 * bd_bytes), eng.work_arena.alloc((2 * l_u + 1) * t_f32) };
        const d_X_final, const d_proj = allocN(&eng.work_arena, 2, true, td_f32);
        const d_ff_gu, const d_ff_h = .{ eng.work_arena.alloc(nff * 2 * td_bf16), eng.work_arena.alloc(td_bf16) };
        const d_s2d_q, const d_P_tmp, const d_Y_bf16 = .{ eng.work_arena.alloc((if (do_backward) n_s2d else 1) * tds_bf16), eng.work_arena.alloc(t_u * @max(p_u, p_q2d_u) * 4), eng.work_arena.alloc(l_u * td_bf16) };
        const d_UG_1d, const d_H1d_f32, const d_h1d_init = .{ eng.work_arena.alloc(n1d * t_u * 3 * d_u * 4), eng.work_arena.alloc(n1d * td_f32), eng.work_arena.alloc(n1d * bd_bytes) };
        const q1d_grid: u32, const q1d_blk: u32 = .{ (qd + 31) / 32, @as(u32, @min(c1d_ntc, 8)) * 32 };

        const d_Z_2d, const d_Y2d_raw, const d_U_2d = allocN(&eng.work_arena, 3, true, n2d * td_bf16);
        const d_W_eff = eng.work_arena.alloc(n2d * 2 * td_bf16);
        const d_A, const d_Q, const d_d_2d = allocN(&eng.work_arena, 3, true, n2d * tmh_f32);
        const d_V_init, const d_V_end = allocN(&eng.work_arena, 2, true, n2d * tmh_f32);
        const d_a_rs, const d_q_rs, const d_g_2d, const d_tau_2d, const d_bt = allocN(&eng.work_arena, 5, true, n2d * th_f32);
        const d_Mp = eng.work_arena.alloc(n2d * 8 * th_f32);
        const d_G_end, const d_TiL, const d_C_2d, const d_Hh, const d_dY_pad = .{ eng.work_arena.alloc(n2d * nch_u * mh_u * 4), eng.work_arena.alloc(n2d * (nch_mat / 2)), eng.work_arena.alloc(n2d * nch_mat), eng.work_arena.alloc(n2d * nch_md), eng.work_arena.alloc(td_f32) };
        const d_dRB, const d_dB = allocN(&eng.work_arena, 2, true, 2 * td_f32);
        const d_dH0_2d = allocN(&eng.work_arena, 1, do_backward, bh_u * mhdh_bytes)[0];

        // Multi-Head Chunked Scalar-Erosion Gated Quadratic 2D Householder buffers (`Q2D`, O(C) scaling, zero cuMemset)
        const q2_on, const nq_sv: usize = .{ n_q2d > 0, if (do_backward) n_q2d * n_qch else @min(n_q2d, 1) };
        const d_Q2_qrs, const d_Q2_ars, const d_Q2_g, const d_Q2_beta = allocN(&eng.work_arena, 4, q2_on, nq_sv * q2.th_ch * 4);
        const d_Q2_Z, const d_Q2_Yraw = allocN(&eng.work_arena, 2, q2_on, n_q2d * td_bf16);
        const d_Q2_Ap, const d_Q2_Up, const d_Q2_G, const d_Q2_Wr, const d_Q2_eo, const d_Q2_so, const d_Q2_e0, const d_Q2_wr = .{
            if (q2_on) eng.work_arena.alloc(nq_sv * q2.ap_b) else 0, if (q2_on) eng.work_arena.alloc(nq_sv * q2.up_b) else 0,
            if (q2_on) eng.work_arena.alloc(nq_sv * q2.g_b) else 0,  if (q2_on) eng.work_arena.alloc(nq_sv * q2.wr_b) else 0,
            if (q2_on) eng.work_arena.alloc(nq_sv * q2.em_b) else 0, if (q2_on) eng.work_arena.alloc(nq_sv * q2.sm_b) else 0,
            if (q2_on) eng.work_arena.alloc(nq_sv * q2.e0_b) else 0, if (q2_on) eng.work_arena.alloc(nq_sv * q2.th_ch * 2) else 0,
        };

        // 1. Embed -> 4 FP32 streams + fused pre(0) RMSNorm
        cu.launch(eng.k.mhc_embed_pre0_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ self.ptrWF32(self.lay.offE()), d_seq, self.ptrWF32(self.lay.offBHc(0)), d_X4, d_Xn, d_rstd, T, D }, "mhc_emb0");

        // 2. Forward Layers (in-place reversible FP32 `d_X4`, 1 fused kernel per sub-layer)
        for (0..l_u) |l| {
            const k0 = 2 * l;
            const k1 = k0 + 1;
            const d_Xfir_l = d_Xfir + (if (do_backward) l else 0) * td_bf16;
            const d_fir_st_l = d_batch_state + self.lay.offFirState(l) * b_u * @sizeOf(f32);
            const d_fir_prev_l = d_fir_prev + (if (do_backward) l else 0) * 3 * bd_bytes;
            const d_Xn_m = d_Xn + k1 * td_bf16;
            const d_Yb_l = d_Y_bf16 + l * td_bf16;
            const d_st_l = d_batch_state + self.lay.offState(l) * b_u * @sizeOf(f32);

            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_fir_prev_l, d_fir_st_l, 3 * bd_bytes, eng.stream), "qfir_sv_hi");
            cu.launch(eng.k.qfir_fwd_bf16, .{ (qd + 31) / 32, B, (C + 15) / 16 }, 32, eng.stream, .{ d_Xn + k0 * td_bf16, d_fir_prev_l, d_fir_st_l, self.ptrWF32(self.lay.offWFir(l)), d_Xfir_l, B, C, D }, "qfir_fwd");

            if (self.lay.is1d(l)) {
                const idx1: usize = if (do_backward) self.lay.idx1d(l) else 0;
                const d_UG_l = d_UG_1d + idx1 * t_u * 3 * d_u * @sizeOf(f32);
                if (do_backward) cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_h1d_init + idx1 * bd_bytes, d_st_l, bd_bytes, eng.stream), "q1d_sv_hi");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 3 * D, D, 1.0, d_Xfir_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_UG_l, cu.CUDA_R_32F);
                cu.launch(eng.k.quat_1d_fwd_fused, .{ q1d_grid, B, 1 }, q1d_blk, eng.stream, .{ d_UG_l, self.ptrWF32(self.lay.offBG(l)), d_st_l, d_H1d_f32 + idx1 * td_f32, d_Yb_l, C, D, c1d_ntc }, "q1d_fwd");
            } else if (self.lay.is2d(l)) {
                const idx2: usize = if (do_backward) self.lay.idx2d(l) else 0;
                const g_end_l = d_G_end + idx2 * nch_u * mh_u * @sizeOf(f32);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P, D, 1.0, d_Xfir_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_P_tmp, cu.CUDA_R_32F);
                cu.launch(eng.k.q2d_prep_fwd_wy, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_P_tmp, self.ptrWF32(self.lay.offBG(l)), d_dY_pad, d_U_2d + idx2 * td_bf16, d_Z_2d + idx2 * td_bf16, d_A + idx2 * tmh_f32, d_Q + idx2 * tmh_f32, d_a_rs + idx2 * th_f32, d_q_rs + idx2 * th_f32, d_g_2d + idx2 * th_f32, d_tau_2d + idx2 * th_f32, d_bt + idx2 * th_f32, d_d_2d + idx2 * tmh_f32, B, C, H, d_h, m_h, P }, "q2d_prep_fwd_wy");
                cu.launch(eng.k.q2d_build_T_inv_L_and_QA, .{ NC_h, 1, 1 }, 256, eng.stream, .{ d_A + idx2 * tmh_f32, d_Q + idx2 * tmh_f32, d_bt + idx2 * th_f32, d_tau_2d + idx2 * th_f32, d_d_2d + idx2 * tmh_f32, d_TiL + idx2 * (nch_mat / 2), d_C_2d + idx2 * nch_mat, d_Mp + idx2 * 8 * th_f32, d_V_init + idx2 * tmh_f32, d_V_end + idx2 * tmh_f32, g_end_l, NC_h, m_h }, "q2d_build_T_inv_L");
                cu.launch(eng.k.q2d_wy_fwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_dY_pad, d_V_init + idx2 * tmh_f32, d_V_end + idx2 * tmh_f32, g_end_l, d_TiL + idx2 * (nch_mat / 2), d_C_2d + idx2 * nch_mat, d_Mp + idx2 * 8 * th_f32, d_st_l, if (do_backward) (d_Hh + idx2 * nch_md) else @as(cu.CUdeviceptr, 0), if (do_backward) (d_W_eff + idx2 * 2 * td_bf16) else @as(cu.CUdeviceptr, 0), d_dB, n_ch, m_h, d_h }, "q2d_wy_fwd");
                cu.launch(eng.k.q2d_readout_fwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dB, d_Z_2d + idx2 * td_bf16, d_Y2d_raw + idx2 * td_bf16, d_Yb_l, T_h, d_h, H, B, C }, "q2d_ro_fwd");
            } else {
                const iq: usize = if (do_backward) self.lay.idxQ2d(l) else 0;
                bf16Gemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P_q2d, D, d_Xfir_l, self.ptrWBf16(self.lay.offWIn(l)), 0.0, d_P_tmp, cu.CUDA_R_16BF);
                for (0..n_qch) |qc| {
                    const cs: usize = if (do_backward) iq * n_qch + qc else 0;
                    const d_Ap_c, const d_Up_c, const d_G_c, const d_Wr_c = .{ d_Q2_Ap + cs * q2.ap_b, d_Q2_Up + cs * q2.up_b, d_Q2_G + cs * q2.g_b, d_Q2_Wr + cs * q2.wr_b };
                    const d_eo_c, const d_so_c, const d_wr_c, const d_bt_c = .{ d_Q2_eo + cs * q2.em_b, d_Q2_so + cs * q2.sm_b, d_Q2_wr + cs * q2.th_ch * 2, d_Q2_beta + cs * q2.th_ch * 4 };
                    cu.launch(eng.k.hq2d_prep_fwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_P_tmp, self.ptrWF32(self.lay.offBG(l)), d_st_l, d_Q2_qrs + cs * q2.th_ch * 4, d_Ap_c, d_Q2_ars + cs * q2.th_ch * 4, d_Up_c, d_Q2_Z + iq * td_bf16, d_Q2_g + cs * q2.th_ch * 4, d_bt_c, B, q_c, C, @as(u32, @intCast(qc)) * q_c, H, m_h, d_h, P_q2d, q2d_hf, q2d_sf }, "hq2d_prep_fwd");
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 2 * q_c, Q2_PC, m_h, d_Ap_c + mh_u * mh_u * 2, q2.qa_rows * mh_u, d_Ap_c, q2.qa_rows * mh_u, d_G_c, cu.CUDA_R_16BF, 2 * @as(usize, q_c) * q2.pc, B_h);
                    cu.launch(eng.k.hq2d_bank_sim_fwd, .{ B_h, 1, 1 }, q2_sim_blk, eng.stream, .{ d_G_c, d_bt_c, d_st_l, d_Q2_e0 + cs * q2.e0_b, d_eo_c, d_so_c, d_wr_c, B, q_c, m_h, d_h, q2d_hf, q2d_sf }, "hq2d_sim_fwd");
                    cu.launch(eng.k.hq2d_build_Wr_fwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_G_c, d_eo_c, d_so_c, d_wr_c, d_bt_c, d_Ap_c, d_Up_c, d_st_l, d_Wr_c, B, q_c, H, m_h, d_h, q2d_hf, q2d_sf }, "hq2d_wr_fwd");
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, q_c, d_h, Q2_PC, d_Wr_c, @as(usize, q_c) * q2.pc, d_Up_c, q2.pc * dh_u, d_dB + qc * @as(usize, q_c) * dh_u * 4, cu.CUDA_R_32F, @as(usize, C) * dh_u, B_h);
                }
                cu.launch(eng.k.q2d_readout_fwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dB, d_Q2_Z + iq * td_bf16, d_Q2_Yraw + iq * td_bf16, d_Yb_l, T_h, d_h, H, B, C }, "hq2d_ro_fwd");
            }

            const d_fgu_l = d_ff_gu + (if (do_backward) l else 0) * 2 * td_bf16;
            const is_last: u32 = if (l + 1 == l_u) 1 else 0;
            const p0_ptr = d_proj_all + (if (do_backward) k0 else 0) * td_f32;
            const p1_ptr = d_proj_all + (if (do_backward) k1 else 0) * td_f32;
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_Yb_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l)), cu.CUDA_R_16BF, 0.0, p0_ptr, cu.CUDA_R_32F);
            cu.launch(eng.k.mhc_post_pre_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, p0_ptr, self.ptrWF32(self.lay.offBHc(k0)), self.ptrWF32(self.lay.offBHc(k1)), d_Xn_m, d_rstd + k1 * t_f32, @as(cu.CUdeviceptr, 0), T, D, @as(u32, 0) }, "mhc_pp0");

            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 2 * D, D, 1.0, d_Xn_m, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWGu(l)), cu.CUDA_R_16BF, 0.0, d_fgu_l, cu.CUDA_R_16BF);
            cu.launch(eng.k.qglu_fwd_bf16, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_fgu_l, d_ff_h, T, D }, "qglu_fwd");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_ff_h, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWDown(l)), cu.CUDA_R_16BF, 0.0, p1_ptr, cu.CUDA_R_32F);
            if (self.lay.isSparse2d(l)) {
                const si = self.lay.idxSparse2d(l);
                const d_sq_l = d_s2d_q + (if (do_backward) si else 0) * tds_bf16;
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, d_s, D, 1.0, d_Xn_m, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSq(si)), cu.CUDA_R_16BF, 0.0, d_sq_l, cu.CUDA_R_16BF);
                cu.launch(eng.k.sparse_2d_fwd_bf16, .{ (T * qds + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_sq_l, d_s2d_kv + si * s2d_blk_bytes, d_ff_h, T, d_s }, "s2d_fwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, d_s, 1.0, d_ff_h, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSo(si)), cu.CUDA_R_16BF, 1.0, p1_ptr, cu.CUDA_R_32F);
            }
            cu.launch(eng.k.mhc_post_pre_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, p1_ptr, self.ptrWF32(self.lay.offBHc(k1)), if (is_last != 0) @as(cu.CUdeviceptr, 0) else self.ptrWF32(self.lay.offBHc(k1 + 1)), d_Xn + (k1 + 1) * td_bf16, d_rstd + (k1 + 1) * t_f32, if (is_last != 0) d_X_final else @as(cu.CUdeviceptr, 0), T, D, is_last }, "mhc_pp1");
        }

        // 3. Logits + Born-Cayley k=4 CE (zero exp; Hamilton-4 Native MTP when training: 0 extra params, 0 extra peak VRAM)
        const n_mtp: u32 = if (do_backward) 4 else 1;
        const d_Xn_L = d_Xn + 2 * l_u * td_bf16;
        const mtp_mark = eng.work_arena.mark();
        const d_scores = eng.work_arena.alloc(t_u * @as(usize, n_mtp) * 256 * @sizeOf(f32));
        const d_dScores = if (do_backward) eng.work_arena.alloc(t_u * 1024 * @sizeOf(u16)) else 0;
        const d_E4 = if (do_backward) eng.work_arena.alloc(1024 * d_u * @sizeOf(u16)) else 0;
        const d_dE4 = if (do_backward) eng.work_arena.alloc(1024 * d_u * @sizeOf(f32)) else 0;
        if (do_backward) {
            cu.launch(eng.k.hamilton_e_expand_bf16, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ self.ptrWBf16(self.lay.offWHead()), d_E4, D }, "ham_e_exp");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 1024, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        } else cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 256, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWHead()), cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        const grad_beta: f32 = if (accum_grad) 1.0 else 0.0;
        if (do_backward and !accum_grad) {
            cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, 512 * d_u, eng.stream), "z dE");
            cu.checkCu(cu.cuMemsetD32Async(self.ptrGradF32(self.lay.n_decay), 0, self.lay.n_dense - self.lay.n_decay, eng.stream), "z dBG");
        }
        cu.launch(eng.k.born_cayley_ce_fwd_bwd, .{ @min((T * n_mtp + 3) / 4, @as(u32, 256)), 1, 1 }, 128, eng.stream, .{ d_scores, self.ptrWF32(self.lay.offBOut()), d_tgt, d_loss_out, d_dScores, if (do_backward) self.ptrGradF32(self.lay.offBOut()) else @as(cu.CUdeviceptr, 0), T, C, n_mtp, @as(u32, if (do_backward) 1 else 0), quat.MTP_WEIGHTS[1], quat.MTP_WEIGHTS[2], quat.MTP_WEIGHTS[3] }, "born_ce");
        if (!do_backward) {
            if (self.out_scores_capture != 0) cu.checkCu(cu.cuMemcpyDtoDAsync_v2(self.out_scores_capture, d_scores, t_u * 256 * @sizeOf(f32), eng.stream), "cap scores");
            return;
        }
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 1024, D, T, 1.0, d_dScores, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 0.0, d_dE4, cu.CUDA_R_32F);
        cu.launch(eng.k.hamilton_de_fold_f32, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dE4, self.ptrGradF32(self.lay.offWHead()), D }, "ham_de_fold");
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 1024, 1.0, d_dScores, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
        eng.work_arena.resetTo(mtp_mark);

        // 4. Backward Pass (in-place reversible FP32 `d_X4` + `d_dX4`, L2-resident!)
        const d_dX4, const d_dX_bf16 = .{ eng.work_arena.alloc(4 * td_f32), eng.work_arena.alloc(td_bf16) };
        const d_dXn, const d_dY = allocN(&eng.work_arena, 2, true, td_f32);
        const d_dA, const d_dQ, const d_dd_2d = allocN(&eng.work_arena, 3, true, tmh_f32);
        const d_dV_end, const d_dV_init_BH, const d_dH_hist = .{ eng.work_arena.alloc(2 * tmh_f32), eng.work_arena.alloc(4 * tmh_f32), allocN(&eng.work_arena, 1, n_ch > 1, nch_md)[0] };
        const d_dQA, const d_dBW, const d_dM = .{ eng.work_arena.alloc(nch_mat / 2), eng.work_arena.alloc(nch_mat), eng.work_arena.alloc(4 * th_f32) };
        const d_dg_2d, const d_dP_bf16 = .{ eng.work_arena.alloc(t_u * (@as(usize, H) + @as(usize, H) * mh_u) * 4), eng.work_arena.alloc(t_u * @max(@max(p_u, p_q2d_u), 3 * d_u) * 2) };
        const q2_mc = has_q2d and n_qch > 1;
        const d_Q2_dbr, const d_Q2_dg = allocN(&eng.work_arena, 2, has_q2d, q2.th_ch * 4);
        const d_Q2_dUb, const d_Q2_dAb = .{ allocN(&eng.work_arena, 2, q2_mc, bh_u * mhdh_bytes), allocN(&eng.work_arena, 2, q2_mc, bh_u * mh_u * mh_u * 4) };
        const d_Q2_dWr, const d_Q2_dG, const d_Q2_dUp, const d_Q2_dAp, const d_Q2_dAQ, const d_Q2_der, const d_Q2_dec = .{
            if (has_q2d) eng.work_arena.alloc(q2.wr_b) else 0,                 if (has_q2d) eng.work_arena.alloc(q2.g_b) else 0,
            if (has_q2d) eng.work_arena.alloc(2 * q2.up_b) else 0,             if (has_q2d) eng.work_arena.alloc(bh_u * q2.pc * mh_u * 4) else 0,
            if (has_q2d) eng.work_arena.alloc(2 * q2.th_ch * mh_u * 4) else 0, if (has_q2d) eng.work_arena.alloc(q2.em_b) else 0,
            if (q2_mc) eng.work_arena.alloc(bh_u * mh_u * 4) else 0,
        };
        const n_ech: u32 = (T + 127) / 128;
        const d_de_part = eng.work_arena.alloc(@as(usize, n_ech) * 256 * d_u * 4);
        const do_rtrl = self.use_rtrl and do_backward and (B == self.rtrl_b_cap);
        const d_rtrl_dh0, const d_rtrl_tmp1 = .{ allocN(&eng.work_arena, 1, do_rtrl, n1d * bd_bytes)[0], allocN(&eng.work_arena, 1, do_rtrl, b_u * mh_u * d_u * 2)[0] };
        const d_rtrl_P, const d_rtrl_K = .{ allocN(&eng.work_arena, 2, do_rtrl, bd_bytes), allocN(&eng.work_arena, 2, do_rtrl, td_bf16) };
        var rtrl_k_busy: [2]bool, var rtrl_slot: usize, var has_2d_rtrl = .{ .{ false, false }, 0, false };

        cu.launch(eng.k.mhc_top_bwd_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_proj, d_X_final, d_rstd + 2 * l_u * t_f32, d_dX4, T, D }, "mhc_top_bwd");
        var has_pre_nxt: u32 = 0;
        const mhc_bwd_grid: u32 = @min((T + 3) / 4, @as(u32, 512));

        var l_rev: usize = l_u;
        while (l_rev > 0) {
            l_rev -= 1;
            const k0 = 2 * l_rev;
            const k1 = k0 + 1;
            const d_Xfir_l = d_Xfir + l_rev * td_bf16;
            const d_Xn_m = d_Xn + k1 * td_bf16;

            // Fused in-place reversible pre(k1+1) + post(k1) backward -> 0D Q-GLU backward
            cu.launch(eng.k.mhc_pre_post_bwd, .{ mhc_bwd_grid, 1, 1 }, 128, eng.stream, .{ d_X4, d_proj_all + k1 * td_f32, self.ptrWF32(self.lay.offBHc(k1)), if (has_pre_nxt != 0) self.ptrWF32(self.lay.offBHc(k1 + 1)) else @as(cu.CUdeviceptr, 0), if (has_pre_nxt != 0) d_dXn else @as(cu.CUdeviceptr, 0), if (has_pre_nxt != 0) d_Xn + (k1 + 1) * td_bf16 else @as(cu.CUdeviceptr, 0), if (has_pre_nxt != 0) d_rstd + (k1 + 1) * t_f32 else @as(cu.CUdeviceptr, 0), d_dX4, d_dX_bf16, self.ptrGradF32(self.lay.offBHc(k1)), if (has_pre_nxt != 0) self.ptrGradF32(self.lay.offBHc(k1 + 1)) else @as(cu.CUdeviceptr, 0), T, D, has_pre_nxt }, "mhc_ppb1");
            has_pre_nxt = 1;

            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWDown(l_rev)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);
            cu.launch(eng.k.qglu_bwd_bf16, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_ff_gu + l_rev * 2 * td_bf16, d_dP_bf16, d_ff_h, T, D }, "qglu_bwd");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, 1.0, d_dX_bf16, cu.CUDA_R_16BF, d_ff_h, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWDown(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 2 * D, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_m, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWGu(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 2 * D, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWGu(l_rev)), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
            if (self.lay.isSparse2d(l_rev)) {
                const si = self.lay.idxSparse2d(l_rev);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, d_s, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSo(si)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);
                cu.launch(eng.k.sparse_2d_bwd_f32, .{ (T * qds + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_s2d_q + si * tds_bf16, d_s2d_kv + si * s2d_blk_bytes, d_dY, d_dP_bf16, d_ff_h, d_s2d_dkv + si * s2d_blk_bytes, T, d_s }, "s2d_bwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_s, D, T, 1.0, d_ff_h, cu.CUDA_R_16BF, d_dX_bf16, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWSo(si)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_s, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_m, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWSq(si)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, d_s, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWSq(si)), cu.CUDA_R_16BF, 1.0, d_dXn, cu.CUDA_R_32F);
            }

            // Fused in-place reversible pre(k1) + post(k0) backward -> Recurrence backward
            cu.launch(eng.k.mhc_pre_post_bwd, .{ mhc_bwd_grid, 1, 1 }, 128, eng.stream, .{ d_X4, d_proj_all + k0 * td_f32, self.ptrWF32(self.lay.offBHc(k0)), self.ptrWF32(self.lay.offBHc(k1)), d_dXn, d_Xn_m, d_rstd + k1 * t_f32, d_dX4, d_dX_bf16, self.ptrGradF32(self.lay.offBHc(k0)), self.ptrGradF32(self.lay.offBHc(k1)), T, D, @as(u32, 1) }, "mhc_ppb0");
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, 1.0, d_dX_bf16, cu.CUDA_R_16BF, d_Y_bf16 + l_rev * td_bf16, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWOut(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l_rev)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);

            if (self.lay.is1d(l_rev)) {
                const idx1: usize = self.lay.idx1d(l_rev);
                const d_dh0_l: cu.CUdeviceptr = if (do_rtrl) d_rtrl_dh0 + idx1 * bd_bytes else 0;
                if (do_rtrl and rtrl_k_busy[rtrl_slot]) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_k_done[rtrl_slot], 0), "wait_k_sl");
                cu.launch(eng.k.quat_1d_bwd_fused, .{ q1d_grid, B, 1 }, q1d_blk, eng.stream, .{ d_UG_1d + idx1 * t_u * 3 * d_u * @sizeOf(f32), self.ptrWF32(self.lay.offBG(l_rev)), d_H1d_f32 + idx1 * td_f32, d_h1d_init + idx1 * bd_bytes, d_dY, d_dP_bf16, self.ptrGradF32(self.lay.offBG(l_rev)), d_dh0_l, if (do_rtrl) d_rtrl_K[rtrl_slot] else @as(cu.CUdeviceptr, 0), if (do_rtrl) d_rtrl_P[rtrl_slot] else @as(cu.CUdeviceptr, 0), C, D, c1d_ntc }, "q1d_bwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 3 * D, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xfir_l, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                if (do_rtrl) {
                    const n_bz: u32 = if (D <= 256) @min(B, 8) else if (D <= 512) @min(B, 4) else @max(@as(u32, 1), @min(B / 8, 4));
                    cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_1d_go");
                    cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_1d_go");
                    cu.launch(eng.k.rtrl_q1d_fused_update, .{ (D + 63) / 64, (D + 31) / 32, n_bz }, 128, eng.rtrl_stream, .{ d_dh0_l, d_rtrl_P[rtrl_slot], d_rtrl_K[rtrl_slot], d_Xfir_l, self.d_rtrl_z1d + idx1 * b_u * d_u * d_u * @sizeOf(u16), self.ptrGradF32(self.lay.offWIn(l_rev)), B, C, D }, "rtrl_q1d_fused");
                    cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_k_done[rtrl_slot], eng.rtrl_stream), "ev_k_done");
                    rtrl_k_busy[rtrl_slot] = true;
                    rtrl_slot ^= 1;
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 3 * D, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
            } else if (self.lay.is2d(l_rev)) {
                const idx2: usize = self.lay.idx2d(l_rev);
                const g_end_l = d_G_end + idx2 * nch_u * mh_u * @sizeOf(f32);
                cu.launch(eng.k.q2d_readout_bwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_Y2d_raw + idx2 * td_bf16, d_Z_2d + idx2 * td_bf16, d_dY_pad, d_dP_bf16, T_h, d_h, H, B, C, P }, "q2d_ro_bwd");
                if (has_2d_rtrl) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_2d_done, 0), "wait_2d_q");
                cu.launch(eng.k.q2d_wy_bwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_V_init + idx2 * tmh_f32, d_V_end + idx2 * tmh_f32, g_end_l, d_TiL + idx2 * (nch_mat / 2), d_C_2d + idx2 * nch_mat, d_Mp + idx2 * 8 * th_f32, d_dY_pad, d_dRB, d_dB, d_dH_hist, if (do_rtrl) d_dH0_2d else @as(cu.CUdeviceptr, 0), n_ch, m_h, d_h }, "q2d_wy_bwd");
                if (n_ch > 1) q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, d_W_eff + idx2 * 2 * td_bf16, 32 * dh_u, d_dH_hist, mh_u * dh_u, d_dV_end, cu.CUDA_R_32F, 32 * mh_u, NC_h);
                q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 16, 32, d_h, d_dY_pad, 16 * dh_u, d_W_eff + idx2 * 2 * td_bf16, 32 * dh_u, d_dQA, cu.CUDA_R_32F, 512, NC_h);
                q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, d_h, d_dRB + 32 * dh_u * 2, 64 * dh_u, d_W_eff + idx2 * 2 * td_bf16, 32 * dh_u, d_dBW, cu.CUDA_R_32F, 1024, NC_h);
                q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 64, m_h, d_h, d_dRB, 64 * dh_u, d_Hh + idx2 * nch_md, mh_u * dh_u, d_dV_init_BH, cu.CUDA_R_32F, 64 * mh_u, NC_h);
                cu.launch(eng.k.q2d_bwd_slot_decay, .{ NC_h, (m_h + 15) / 16, 1 }, 256, eng.stream, .{ d_dQA, d_dBW, d_C_2d + idx2 * nch_mat, d_Mp + idx2 * 8 * th_f32, d_V_init + idx2 * tmh_f32, d_dV_init_BH, d_dV_end, d_A + idx2 * tmh_f32, d_Q + idx2 * tmh_f32, d_Hh + idx2 * nch_md, d_dH_hist, d_d_2d + idx2 * tmh_f32, d_dA, d_dQ, d_dd_2d, d_dM, NC_h, m_h, d_h, n_ch }, "q2d_bwd_slot");
                cu.launch(eng.k.q2d_chunk_prep_bwd, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dA, d_dQ, d_dB, d_U_2d + idx2 * td_bf16, d_dM, d_Mp + idx2 * 8 * th_f32, d_A + idx2 * tmh_f32, d_Q + idx2 * tmh_f32, d_a_rs + idx2 * th_f32, d_q_rs + idx2 * th_f32, d_g_2d + idx2 * th_f32, d_tau_2d + idx2 * th_f32, d_dd_2d, d_dP_bf16, d_dg_2d, B, C, H, d_h, m_h, P }, "q2d_chunk_prep_bwd");
                cu.launch(eng.k.reduce_rows_add_f32, .{ (H + H * m_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dg_2d, self.ptrGradF32(self.lay.offBG(l_rev)), T, H + H * m_h }, "q2d_red_bg");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xfir_l, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                if (do_rtrl) {
                    const d_z2d_l = self.d_rtrl_z2d + idx2 * bh_u * mh_u * d_u * @sizeOf(u16);
                    self.rtrl2dGradAccum(eng, d_dH0_2d, d_rtrl_tmp1, d_z2d_l, l_rev, B, H, m_h, d_h, 1, B_h * m_h * qd_h, B_h * m_h * qd_h);
                    has_2d_rtrl = true;
                    cu.launch(eng.k.rtrl_q2d_chunk_fused, .{ (D + 63) / 64, B_h, 1 }, 128, eng.rtrl_stream, .{ d_V_init + idx2 * tmh_f32, d_V_end + idx2 * tmh_f32, g_end_l, d_TiL + idx2 * (nch_mat / 2), d_Mp + idx2 * 8 * th_f32, d_Xfir_l, d_z2d_l, B, n_ch, m_h, D }, "rtrl_q2d_fused");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
            } else {
                const iq: usize = self.lay.idxQ2d(l_rev);
                cu.launch(eng.k.q2d_readout_bwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_Q2_Yraw + iq * td_bf16, d_Q2_Z + iq * td_bf16, d_dB, d_dP_bf16, T_h, d_h, H, B, C, P_q2d }, "hq2d_ro_bwd");
                if (has_2d_rtrl) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_2d_done, 0), "wait q2_rtrl");
                var qc_rev: usize = n_qch;
                var b_slot: usize = 0;
                while (qc_rev > 0) {
                    qc_rev -= 1;
                    const cs: usize, const has_nxt: u32, const sv_prv: u32 = .{ iq * n_qch + qc_rev, @intFromBool(qc_rev + 1 < n_qch), @intFromBool(qc_rev > 0) };
                    const d_Ap_c, const d_Up_c, const d_G_c, const d_Wr_c = .{ d_Q2_Ap + cs * q2.ap_b, d_Q2_Up + cs * q2.up_b, d_Q2_G + cs * q2.g_b, d_Q2_Wr + cs * q2.wr_b };
                    const d_eo_c, const d_so_c, const d_wr_c, const d_bt_c = .{ d_Q2_eo + cs * q2.em_b, d_Q2_so + cs * q2.sm_b, d_Q2_wr + cs * q2.th_ch * 2, d_Q2_beta + cs * q2.th_ch * 4 };
                    const d_dY_c = d_dB + qc_rev * @as(usize, q_c) * dh_u * 2;
                    q2GemmBf16(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, Q2_PC, d_h, q_c, d_Wr_c, @as(usize, q_c) * q2.pc, d_dY_c, @as(usize, C) * dh_u, d_Q2_dUp, cu.CUDA_R_32F, q2.pc * dh_u, B_h);
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, q_c, Q2_PC, d_h, d_dY_c, @as(usize, C) * dh_u, d_Up_c, q2.pc * dh_u, d_Q2_dWr, cu.CUDA_R_16BF, @as(usize, q_c) * q2.pc, B_h);
                    cu.launch(eng.k.hq2d_read_bwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_Q2_dWr, d_G_c, d_eo_c, d_so_c, d_wr_c, d_bt_c, d_Q2_dG, d_Q2_der, d_Q2_dbr, th_qch, q_c, m_h }, "hq2d_read_bwd");
                    cu.launch(eng.k.hq2d_bank_sim_bwd, .{ B_h, 1, 1 }, q2_sim_blk, eng.stream, .{ d_G_c, d_Q2_e0 + cs * q2.e0_b, d_eo_c, d_so_c, d_wr_c, d_bt_c, d_Q2_g + cs * q2.th_ch * 4, d_Q2_der, d_Q2_dbr, d_Q2_dG, d_Q2_dg, self.ptrGradF32(self.lay.offBG(l_rev)), d_Q2_dec, B, q_c, m_h, has_nxt, sv_prv }, "hq2d_sim_bwd");
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 2 * q_c, m_h, Q2_PC, d_Q2_dG, 2 * @as(usize, q_c) * q2.pc, d_Ap_c, q2.qa_rows * mh_u, d_Q2_dAQ, cu.CUDA_R_32F, 2 * @as(usize, q_c) * mh_u, B_h);
                    q2GemmBf16(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, Q2_PC, m_h, 2 * q_c, d_Q2_dG, 2 * @as(usize, q_c) * q2.pc, d_Ap_c + mh_u * mh_u * 2, q2.qa_rows * mh_u, d_Q2_dAp, cu.CUDA_R_32F, q2.pc * mh_u, B_h);
                    cu.launch(eng.k.hq2d_prep_bwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_Ap_c, d_so_c, d_Q2_qrs + cs * q2.th_ch * 4, d_Q2_ars + cs * q2.th_ch * 4, d_Q2_dAp, d_Q2_dAQ, d_Q2_dUp, d_Q2_dg, d_Q2_dUb[b_slot], d_Q2_dUb[b_slot ^ 1], d_Q2_dAb[b_slot], d_Q2_dAb[b_slot ^ 1], d_dP_bf16, B, q_c, C, @as(u32, @intCast(qc_rev)) * q_c, H, m_h, d_h, P_q2d, has_nxt, sv_prv }, "hq2d_prep_bwd");
                    b_slot ^= 1;
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P_q2d, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xfir_l, cu.CUDA_R_16BF, grad_beta, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                if (do_rtrl) {
                    const d_xq_l = self.d_rtrl_xq2d + iq * bh_u * mh_u * d_u * @sizeOf(u16);
                    self.rtrl2dGradAccum(eng, d_Q2_dUp, d_rtrl_tmp1, d_xq_l, l_rev, B, H, m_h, d_h, B_h, m_h * qd_h, Q2_PC * qd_h);
                    has_2d_rtrl = true;
                    for (0..n_qch) |qc| cu.launch(eng.k.hq2d_rtrl_update_x, .{ m_h, B_h, 1 }, 256, eng.rtrl_stream, .{ d_Q2_so + (iq * n_qch + qc) * q2.sm_b, d_Xfir_l, d_xq_l, B, q_c, C, @as(u32, @intCast(qc)) * q_c, m_h, D }, "hq2d_rtrl_upx");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P_q2d, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
            }
            cu.launch(eng.k.qfir_bwd_f32, .{ (qd + 63) / 64, B, (C + 31) / 32 }, 64, eng.stream, .{ d_proj, d_Xn + k0 * td_bf16, d_fir_prev + l_rev * 3 * bd_bytes, self.ptrWF32(self.lay.offWFir(l_rev)), d_dXn, self.ptrGradF32(self.lay.offWFir(l_rev)), B, C, D }, "qfir_bwd");
        }

        // 5. Fused pre(0) + Embedding backward
        cu.launch(eng.k.mhc_pre0_embed_bwd_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dXn, d_X4, self.ptrWF32(self.lay.offBHc(0)), d_rstd, d_dX4, d_proj, self.ptrGradF32(self.lay.offBHc(0)), T, D }, "mhc_emb_bwd");
        cu.launch(eng.k.embed_grad_tile_f32, .{ (D + 255) / 256, n_ech, 8 }, 256, eng.stream, .{ d_proj, d_seq, d_de_part, T, D, @as(u32, 128) }, "emb_bwd");
        cu.launch(eng.k.reduce_rows_add_f32, .{ (256 * D + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_de_part, self.ptrGradF32(self.lay.offE()), n_ech, 256 * D }, "red_dE");
        if (do_rtrl) {
            cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_done, eng.rtrl_stream), "ev_rtrl_done");
            cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_done, 0), "wait_rtrl_done");
        }
    }

    pub fn evalBytesBpb(self: *GpuModel, eng: *GpuEngine, data: []const u8) f64 {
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
                seq_buf[i] = if (pos + i < n_pred) data[pos + i] else 0;
                tgt_buf[i] = if (pos + i < n_pred) data[pos + i + 1] else -1;
            }
            self.forwardBackwardBatch(eng, &seq_buf, &tgt_buf, d_state, 1, C_CHUNK, false, &loss_buf);
            for (0..C_CHUNK) |i| if (pos + i < n_pred) {
                nats_sum += @as(f64, loss_buf[i]);
            };
        }
        return (nats_sum / @log(2.0)) / @as(f64, @floatFromInt(n_pred));
    }
};
