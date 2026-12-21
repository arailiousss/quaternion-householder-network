//! Resolvent Muon (`NS-5`) + Spectral-uP + `phi^(-age_l)` Depth-Geometric LR + Factored Resolvent Adam (`E`, `b_g`).
//! Zero warmup, zero gradient clipping, zero `b_g` clamps.

const std = @import("std");
const build_options = @import("build_options");
const ckpt = @import("ckpt.zig");

pub const PHI: f64 = 1.618033988749895;
pub const PHI_INV: f64 = 0.6180339887498949;
pub const CANONICAL_LR: f32 = 1.0e-3;
pub const CANONICAL_WD: f32 = 0.05;
pub const NS_STEPS: usize = 5;
/// 5-step BF16-safe Polar Express Remez minimax quintic schedule (Amsel et al., 2025; `1.01` cushion + `1.02` Frobenius pre-scale).
pub const POLAR_EXPRESS_COEFFS: [NS_STEPS][3]f32 = .{
    .{ 8.156554524902461, -22.48329292557795, 15.878769915207462 },
    .{ 4.042929935166739, -2.808917465908714, 0.5000178451051316 },
    .{ 3.8916678022926607, -2.772484153217685, 0.5060648178503393 },
    .{ 3.285753657755655, -2.3681294933425376, 0.46449024233003106 },
    .{ 2.3465413258596377, -1.7097828382687081, 0.42323551169305323 },
};

pub const MuonConfig = struct {
    lr: f32 = CANONICAL_LR,
    wd: f32 = CANONICAL_WD,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1.0e-8,
};

pub const StepTelemetry = struct {
    step_bpb: f32 = 0.0,
    ema_bpb: f32 = 0.0,
    grad_norm: f32 = 0.0,
};

/// Computes Golden-ratio depth-geometric LR decay `phi^(-age_l)` across `L` layers; returns `emb_mult`.
pub fn computeDepthLrDecay(L: usize, out_layer_mults: []f32) f32 {
    std.debug.assert(out_layer_mults.len >= L);
    const k_tiers: u32 = if (L > 4 and (L & 3) == 0) @intCast(@ctz(L) - 2) else 0;
    const emb_mult: f32 = @floatCast(std.math.pow(f64, PHI_INV, @floatFromInt(k_tiers)));
    for (0..L) |li| {
        const age: u32 = if (li < 4) k_tiers else (k_tiers - @min(k_tiers, (31 - @clz(@as(u32, @intCast(li)))) - 1));
        out_layer_mults[li] = @floatCast(std.math.pow(f64, PHI_INV, @floatFromInt(age)));
    }
    return emb_mult;
}

/// Estimates `stable_rank(W) = ||W||_F^2 / ||W||_op^2` via deterministic 24-step power iteration on `W^T W`.
pub fn stableRank(mat: []const f32, rows: usize, cols: usize) f64 {
    std.debug.assert(cols <= 4096 and mat.len >= rows * cols);
    var frob_sq: f64 = 0.0;
    for (mat[0 .. rows * cols]) |v| frob_sq += @as(f64, v) * @as(f64, v);
    if (frob_sq <= 1.0e-24) return 0.0;

    var v_buf: [4096]f64 = undefined;
    var tmp_buf: [4096]f64 = undefined;
    const v = v_buf[0..cols];
    const tmp = tmp_buf[0..cols];
    const inv_sqrt_c = 1.0 / @sqrt(@as(f64, @floatFromInt(cols)));
    for (0..cols) |j| v[j] = if ((j & 1) == 0) inv_sqrt_c else -inv_sqrt_c;

    var sigma_sq: f64 = 0.0;
    for (0..24) |_| {
        @memset(tmp, 0.0);
        for (0..rows) |r| {
            const wrow = mat[r * cols ..][0..cols];
            var dot: f64 = 0.0;
            for (0..cols) |c| dot += @as(f64, wrow[c]) * v[c];
            for (0..cols) |c| tmp[c] += @as(f64, wrow[c]) * dot;
        }
        var n_sq: f64 = 0.0;
        for (tmp) |tv| n_sq += tv * tv;
        if (n_sq <= 1.0e-24) return 0.0;
        sigma_sq = @sqrt(n_sq);
        const inv_n = 1.0 / sigma_sq;
        for (0..cols) |c| v[c] = tmp[c] * inv_n;
    }
    return if (sigma_sq > 1.0e-24) frob_sq / sigma_sq else 0.0;
}

pub fn meanWOutStableRankRatio(W: []const f32, lay: ckpt.Layout) f64 {
    const D = lay.D;
    var sum_sr: f64 = 0.0;
    for (0..lay.L) |l| {
        const wout = W[lay.offWOut(l) .. lay.offWOut(l) + D * D];
        sum_sr += stableRank(wout, D, D) / @as(f64, @floatFromInt(D));
    }
    return sum_sr / @as(f64, @floatFromInt(lay.L));
}

pub const MuonOptimizer = if (build_options.enable_cuda) GpuMuonOptimizer else struct {};

const GpuMuonOptimizer = struct {
    const cu = @import("cuda.zig");
    const gpu = @import("gpu.zig");

    lay: ckpt.Layout,
    d_m_f32: cu.CUdeviceptr,
    d_r_state: cu.CUdeviceptr,
    d_c_state: cu.CUdeviceptr,
    d_inv_mean_c: cu.CUdeviceptr,
    d_vb_state: cu.CUdeviceptr,
    d_partial_sq: cu.CUdeviceptr,
    d_scale_norm: cu.CUdeviceptr,
    d_sq_offs: cu.CUdeviceptr,
    d_sq_mults: cu.CUdeviceptr,
    n_sq: u32,
    d_rc_offs: cu.CUdeviceptr,
    d_rc_mults: cu.CUdeviceptr,
    n_rc: u32,
    d_layer_mults: cu.CUdeviceptr,
    emb_lr_mult: f32 = 1.0,

    d_step_seq: cu.CUdeviceptr,
    d_step_tgt: cu.CUdeviceptr,
    d_step_loss: cu.CUdeviceptr,
    step_tok_cap: usize,
    pinned_telem_raw: ?*anyopaque = null,

    graph_exec: cu.CUgraphExec = null,
    graph_B: u32 = 0,
    graph_C: u32 = 0,
    graph_K: u32 = 0,
    graph_state: cu.CUdeviceptr = 0,
    graph_cfg: MuonConfig = .{},

    pub fn init(gpa: std.mem.Allocator, eng: *gpu.GpuEngine, lay: ckpt.Layout, max_batch_tokens: usize) !GpuMuonOptimizer {
        const cap_toks = @max(@as(usize, 1), max_batch_tokens);
        const sq_offs = try gpa.alloc(u64, 3 * lay.L + 4);
        defer gpa.free(sq_offs);
        const rc_offs = try gpa.alloc(u64, lay.L + 2);
        defer gpa.free(rc_offs);
        var n_sq: u32 = 0;
        var n_rc: u32 = 0;
        const dd = lay.D * lay.D;
        for (0..lay.L) |l| {
            sq_offs[n_sq] = @intCast(lay.offWOut(l));
            n_sq += 1;
            const wo = lay.offWIn(l);
            if (lay.is1d(l)) {
                sq_offs[n_sq] = @intCast(wo);
                n_sq += 1;
                sq_offs[n_sq] = @intCast(wo + dd);
                n_sq += 1;
            } else {
                sq_offs[n_sq] = @intCast(wo);
                n_sq += 1;
                rc_offs[n_rc] = @intCast(wo + dd);
                n_rc += 1;
            }
        }

        var self = GpuMuonOptimizer{
            .lay = lay,
            .d_m_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32)),
            .d_r_state = eng.perm_arena.alloc(256 * @sizeOf(f32)),
            .d_c_state = eng.perm_arena.alloc(lay.D * @sizeOf(f32)),
            .d_inv_mean_c = eng.perm_arena.alloc(4 * @sizeOf(f32)),
            .d_vb_state = eng.perm_arena.alloc(lay.L * lay.D * @sizeOf(f32)),
            .d_partial_sq = eng.perm_arena.alloc(256 * @sizeOf(f32)),
            .d_scale_norm = eng.perm_arena.alloc(8 * @sizeOf(f32)),
            .d_sq_offs = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_sq)) * @sizeOf(u64)),
            .d_sq_mults = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_sq)) * @sizeOf(f32)),
            .n_sq = n_sq,
            .d_rc_offs = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_rc)) * @sizeOf(u64)),
            .d_rc_mults = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_rc)) * @sizeOf(f32)),
            .n_rc = n_rc,
            .d_layer_mults = eng.perm_arena.alloc(lay.L * @sizeOf(f32)),
            .d_step_seq = eng.perm_arena.alloc(cap_toks * @sizeOf(i16)),
            .d_step_tgt = eng.perm_arena.alloc(cap_toks * @sizeOf(i32)),
            .d_step_loss = eng.perm_arena.alloc(cap_toks * @sizeOf(f32)),
            .step_tok_cap = cap_toks,
        };
        cu.checkCu(cu.cuMemAllocHost_v2(&self.pinned_telem_raw, 8 * @sizeOf(f32)), "alloc muon telem");
        if (n_sq > 0) cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_sq_offs, sq_offs.ptr, @as(usize, n_sq) * @sizeOf(u64), eng.stream), "up sq_offs");
        if (n_rc > 0) cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_rc_offs, rc_offs.ptr, @as(usize, n_rc) * @sizeOf(u64), eng.stream), "up rc_offs");
        self.zeroState(eng);
        try self.applyCanonicalDepthLrDecay(gpa, eng);
        return self;
    }

    pub fn deinit(self: *GpuMuonOptimizer) void {
        if (self.graph_exec != null) {
            _ = cu.cuGraphExecDestroy(self.graph_exec);
            self.graph_exec = null;
        }
        if (self.pinned_telem_raw != null) {
            _ = cu.cuMemFreeHost(self.pinned_telem_raw);
            self.pinned_telem_raw = null;
        }
    }

    pub fn zeroState(self: *GpuMuonOptimizer, eng: *const gpu.GpuEngine) void {
        cu.checkCu(cu.cuMemsetD32Async(self.d_m_f32, 0, self.lay.n_total, eng.stream), "z muon m");
        cu.checkCu(cu.cuMemsetD32Async(self.d_r_state, 0, 256, eng.stream), "z muon r");
        cu.checkCu(cu.cuMemsetD32Async(self.d_c_state, 0, self.lay.D, eng.stream), "z muon c");
        cu.checkCu(cu.cuMemsetD32Async(self.d_inv_mean_c, 0, 4, eng.stream), "z muon im");
        cu.checkCu(cu.cuMemsetD32Async(self.d_vb_state, 0, self.lay.L * self.lay.D, eng.stream), "z muon vb");
        cu.checkCu(cu.cuMemsetD32Async(self.d_scale_norm, 0, 8, eng.stream), "z muon sn");
    }

    pub fn setDepthLrDecay(self: *GpuMuonOptimizer, gpa: std.mem.Allocator, eng: *const gpu.GpuEngine, emb_mult: f32, layer_mults: []const f32) !void {
        std.debug.assert(layer_mults.len >= self.lay.L);
        if (emb_mult != self.emb_lr_mult and self.graph_exec != null) {
            _ = cu.cuGraphExecDestroy(self.graph_exec);
            self.graph_exec = null;
        }
        self.emb_lr_mult = emb_mult;
        const sq_m = try gpa.alloc(f32, @max(@as(usize, 1), @as(usize, self.n_sq)));
        defer gpa.free(sq_m);
        const rc_m = try gpa.alloc(f32, @max(@as(usize, 1), @as(usize, self.n_rc)));
        defer gpa.free(rc_m);
        var si: usize = 0;
        var ri: usize = 0;
        for (0..self.lay.L) |l| {
            const lm = layer_mults[l];
            sq_m[si] = lm;
            si += 1;
            if (self.lay.is1d(l)) {
                sq_m[si] = lm;
                si += 1;
                sq_m[si] = lm;
                si += 1;
            } else {
                sq_m[si] = lm;
                si += 1;
                rc_m[ri] = lm;
                ri += 1;
            }
        }
        if (si > 0) cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_sq_mults, sq_m.ptr, si * @sizeOf(f32), eng.stream), "up sq_m");
        if (ri > 0) cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_rc_mults, rc_m.ptr, ri * @sizeOf(f32), eng.stream), "up rc_m");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_layer_mults, layer_mults.ptr, self.lay.L * @sizeOf(f32), eng.stream), "up l_m");
        eng.sync();
    }

    pub fn applyCanonicalDepthLrDecay(self: *GpuMuonOptimizer, gpa: std.mem.Allocator, eng: *const gpu.GpuEngine) !void {
        const lm = try gpa.alloc(f32, self.lay.L);
        defer gpa.free(lm);
        const emb_mult = computeDepthLrDecay(self.lay.L, lm);
        try self.setDepthLrDecay(gpa, eng, emb_mult, lm);
    }

    fn runRectBatch(
        self: *const GpuMuonOptimizer,
        eng: *const gpu.GpuEngine,
        model: *const gpu.GpuModel,
        d_mat_offs: cu.CUdeviceptr,
        d_mat_mults: cu.CUdeviceptr,
        n_mat: u32,
        R: u32,
        C: u32,
        cfg: MuonConfig,
        d_X_f32: cu.CUdeviceptr,
        d_A_f32: cu.CUdeviceptr,
        d_A2_f32: cu.CUdeviceptr,
        d_X_bf16: cu.CUdeviceptr,
        d_A_bf16: cu.CUdeviceptr,
        d_B_bf16: cu.CUdeviceptr,
        d_psq: cu.CUdeviceptr,
    ) void {
        const mat_elems: u32 = R * C;
        const tot_mat_elems: u32 = n_mat * mat_elems;
        const mu_beta: f32 = 0.95;
        {
            var pg = model.d_grad_f32;
            var pm = self.d_m_f32;
            var psn = self.d_scale_norm;
            var poffs = d_mat_offs;
            var px = d_X_f32;
            var ppsq = d_psq;
            var pme = mat_elems;
            var pb = mu_beta;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&pm), @ptrCast(&psn), @ptrCast(&poffs), @ptrCast(&px), @ptrCast(&ppsq), @ptrCast(&pme), @ptrCast(&pb) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.muon_nesterov_sq, n_mat, 16, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_nest");
        }
        {
            var px = d_X_f32;
            var ppsq = d_psq;
            var pxb = d_X_bf16;
            var pme = mat_elems;
            var args = [_]*anyopaque{ @ptrCast(&px), @ptrCast(&ppsq), @ptrCast(&pxb), @ptrCast(&pme) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.muon_norm_to_bf16, n_mat, 16, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_norm");
        }

        const st_x: usize = @as(usize, R) * @as(usize, C);
        const blks_x: u32 = (tot_mat_elems + 255) / 256;
        if (R >= C) {
            const st_a: usize = @as(usize, C) * @as(usize, C);
            const tot_a: u32 = n_mat * C * C;
            const blks_a: u32 = (tot_a + 255) / 256;
            for (POLAR_EXPRESS_COEFFS) |pe| {
                var ca = pe[0];
                var cb = pe[1];
                var cc = pe[2];
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, C, C, R, 1.0, d_X_bf16, cu.CUDA_R_16BF, st_x, d_X_bf16, cu.CUDA_R_16BF, st_x, 0.0, d_A_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var psrc = d_A_f32;
                    var pdst = d_A_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&psrc), @ptrCast(&pdst), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_a2bf16");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, C, C, C, 1.0, d_A_bf16, cu.CUDA_R_16BF, st_a, d_A_bf16, cu.CUDA_R_16BF, st_a, 0.0, d_A2_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var pa = d_A_f32;
                    var pa2 = d_A2_f32;
                    var pb = d_B_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pa2), @ptrCast(&pb), @ptrCast(&pn), @ptrCast(&cb), @ptrCast(&cc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.muon_ns_combine, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_comb");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, R, C, C, 1.0, d_X_bf16, cu.CUDA_R_16BF, st_x, d_B_bf16, cu.CUDA_R_16BF, st_a, 0.0, d_X_f32, cu.CUDA_R_32F, st_x, n_mat);
                {
                    var px = d_X_bf16;
                    var pxb = d_X_f32;
                    var pn = tot_mat_elems;
                    var args = [_]*anyopaque{ @ptrCast(&px), @ptrCast(&pxb), @ptrCast(&pn), @ptrCast(&ca) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.muon_ns_step_bf16, blks_x, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_step");
                }
            }
        } else {
            const st_a: usize = @as(usize, R) * @as(usize, R);
            const tot_a: u32 = n_mat * R * R;
            const blks_a: u32 = (tot_a + 255) / 256;
            for (POLAR_EXPRESS_COEFFS) |pe| {
                var ca = pe[0];
                var cb = pe[1];
                var cc = pe[2];
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, R, R, C, 1.0, d_X_bf16, cu.CUDA_R_16BF, st_x, d_X_bf16, cu.CUDA_R_16BF, st_x, 0.0, d_A_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var psrc = d_A_f32;
                    var pdst = d_A_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&psrc), @ptrCast(&pdst), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_a2bf16_w");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, R, R, R, 1.0, d_A_bf16, cu.CUDA_R_16BF, st_a, d_A_bf16, cu.CUDA_R_16BF, st_a, 0.0, d_A2_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var pa = d_A_f32;
                    var pa2 = d_A2_f32;
                    var pb = d_B_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pa2), @ptrCast(&pb), @ptrCast(&pn), @ptrCast(&cb), @ptrCast(&cc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.muon_ns_combine, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_comb_w");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, R, C, R, 1.0, d_B_bf16, cu.CUDA_R_16BF, st_a, d_X_bf16, cu.CUDA_R_16BF, st_x, 0.0, d_X_f32, cu.CUDA_R_32F, st_x, n_mat);
                {
                    var px = d_X_bf16;
                    var pxb = d_X_f32;
                    var pn = tot_mat_elems;
                    var args = [_]*anyopaque{ @ptrCast(&px), @ptrCast(&pxb), @ptrCast(&pn), @ptrCast(&ca) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.muon_ns_step_bf16, blks_x, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_step_w");
                }
            }
        }
        const lr_muon: f32 = cfg.lr * @sqrt(@as(f32, @floatFromInt(R)) / @as(f32, @floatFromInt(C))) / @sqrt(@as(f32, @floatFromInt(self.lay.L)));
        const lr_wd: f32 = lr_muon * cfg.wd;
        {
            var pwf = model.d_W_f32;
            var pwb = model.d_W_bf16;
            var poffs = d_mat_offs;
            var pmults = d_mat_mults;
            var px = d_X_bf16;
            var pme = mat_elems;
            var plrm = lr_muon;
            var plrw = lr_wd;
            var args = [_]*anyopaque{ @ptrCast(&pwf), @ptrCast(&pwb), @ptrCast(&poffs), @ptrCast(&pmults), @ptrCast(&px), @ptrCast(&pme), @ptrCast(&plrm), @ptrCast(&plrw) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.muon_apply_update, n_mat, 16, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_apply");
        }
    }

    pub fn enqueueMuonUpdate(self: *const GpuMuonOptimizer, eng: *gpu.GpuEngine, model: *const gpu.GpuModel, cfg: MuonConfig) void {
        const D: u32 = @intCast(self.lay.D);
        const L: u32 = @intCast(self.lay.L);
        const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D));
        const sigma0_sq: f32 = cfg.eps * cfg.eps;
        const n_emb: u32 = 256 * D;
        const n_dec: u32 = @intCast(self.lay.n_decay);
        const n_bias: u32 = @intCast(self.lay.n_total - self.lay.n_decay);

        // 1. Factored Resolvent Adam on E[256, D] and b_g[L, D] (zero clamps)
        {
            var pg = model.d_grad_f32;
            var psn = self.d_scale_norm;
            var pr = self.d_r_state;
            var pnr: u32 = 256;
            var pd = D;
            var pid = inv_D;
            var pb2 = cfg.beta2;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&psn), @ptrCast(&pr), @ptrCast(&pnr), @ptrCast(&pd), @ptrCast(&pid), @ptrCast(&pb2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_adam_row_stats, 64, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "radam_r");
        }
        {
            var pg = model.d_grad_f32;
            var psn = self.d_scale_norm;
            var pc = self.d_c_state;
            var pd = D;
            var pid = inv_D;
            var pb2 = cfg.beta2;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&psn), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pid), @ptrCast(&pb2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_adam_col_stats, 1, (D + 31) / 32, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_c");
        }
        {
            var pc = self.d_c_state;
            var pim = self.d_inv_mean_c;
            var pd = D;
            var pid = inv_D;
            var ps0 = sigma0_sq;
            var args = [_]*anyopaque{ @ptrCast(&pc), @ptrCast(&pim), @ptrCast(&pd), @ptrCast(&pid), @ptrCast(&ps0) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_adam_col_mean, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_cm");
        }
        {
            var pwf = model.d_W_f32;
            var pwb = model.d_W_bf16;
            var pg = model.d_grad_f32;
            var pm = self.d_m_f32;
            var pr = self.d_r_state;
            var pc = self.d_c_state;
            var pim = self.d_inv_mean_c;
            var pvb = self.d_vb_state;
            var psn = self.d_scale_norm;
            var pne = n_emb;
            var pnd = n_dec;
            var pnb = n_bias;
            var pd = D;
            var plr_e: f32 = cfg.lr / @sqrt(@as(f32, @floatFromInt(D)));
            var plr_b: f32 = cfg.lr / @sqrt(@as(f32, @floatFromInt(L)));
            var pb1 = cfg.beta1;
            var pb2 = cfg.beta2;
            var ps0 = sigma0_sq;
            var pwd = cfg.wd;
            var pem = self.emb_lr_mult;
            var plm = self.d_layer_mults;
            var args = [_]*anyopaque{
                @ptrCast(&pwf),   @ptrCast(&pwb), @ptrCast(&pg),  @ptrCast(&pm),
                @ptrCast(&pr),    @ptrCast(&pc),  @ptrCast(&pim), @ptrCast(&pvb),
                @ptrCast(&psn),   @ptrCast(&pne), @ptrCast(&pnd), @ptrCast(&pnb),
                @ptrCast(&pd),    @ptrCast(&plr_e), @ptrCast(&plr_b), @ptrCast(&pb1),
                @ptrCast(&pb2),   @ptrCast(&ps0), @ptrCast(&pwd), @ptrCast(&pem),
                @ptrCast(&plm),
            };
            cu.checkCu(cu.cuLaunchKernel(eng.k.muon_radam_emb_bias, (n_emb + n_bias + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_upd");
        }

        // 2. Chunked NS-5 orthogonalization on all 2D operator matrices
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const max_chunk: u32 = if (D >= 2048) 16 else 64;
        const r_aqb_u: usize = self.lay.P - self.lay.D;
        const max_sq_batch: usize = @min(@max(@as(usize, self.n_sq), @as(usize, 1)), @as(usize, max_chunk));
        const max_rc_batch: usize = @min(@max(@as(usize, self.n_rc), @as(usize, 1)), @as(usize, max_chunk));
        const max_elems: usize = @max(max_sq_batch * self.lay.D * self.lay.D, max_rc_batch * r_aqb_u * self.lay.D);
        const max_a_elems: usize = @max(max_sq_batch, max_rc_batch) * self.lay.D * self.lay.D;
        const d_X_f32 = eng.work_arena.alloc(max_elems * @sizeOf(f32));
        const d_A_f32 = eng.work_arena.alloc(max_a_elems * @sizeOf(f32));
        const d_A2_f32 = eng.work_arena.alloc(max_a_elems * @sizeOf(f32));
        const d_X_bf16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_A_bf16 = eng.work_arena.alloc(max_a_elems * @sizeOf(u16));
        const d_B_bf16 = eng.work_arena.alloc(max_a_elems * @sizeOf(u16));
        const d_psq = eng.work_arena.alloc(@max(max_sq_batch, max_rc_batch) * 16 * @sizeOf(f32));

        var sq_i: u32 = 0;
        while (sq_i < self.n_sq) : (sq_i += max_chunk) {
            const cnt = @min(max_chunk, self.n_sq - sq_i);
            self.runRectBatch(eng, model, self.d_sq_offs + @as(u64, sq_i) * @sizeOf(u64), self.d_sq_mults + @as(u64, sq_i) * @sizeOf(f32), cnt, D, D, cfg, d_X_f32, d_A_f32, d_A2_f32, d_X_bf16, d_A_bf16, d_B_bf16, d_psq);
        }
        const r_aqb: u32 = @intCast(self.lay.P - self.lay.D);
        var rc_i: u32 = 0;
        while (rc_i < self.n_rc) : (rc_i += max_chunk) {
            const cnt = @min(max_chunk, self.n_rc - rc_i);
            self.runRectBatch(eng, model, self.d_rc_offs + @as(u64, rc_i) * @sizeOf(u64), self.d_rc_mults + @as(u64, rc_i) * @sizeOf(f32), cnt, r_aqb, D, cfg, d_X_f32, d_A_f32, d_A2_f32, d_X_bf16, d_A_bf16, d_B_bf16, d_psq);
        }
    }

    fn enqueueTrainStepBody(
        self: *const GpuMuonOptimizer,
        eng: *gpu.GpuEngine,
        model: *const gpu.GpuModel,
        d_seq: cu.CUdeviceptr,
        d_tgt: cu.CUdeviceptr,
        d_batch_state: cu.CUdeviceptr,
        d_loss: cu.CUdeviceptr,
        B: u32,
        C: u32,
        K: u32,
        cfg: MuonConfig,
    ) void {
        const tile_toks: usize = @as(usize, B) * @as(usize, C);
        const t_u32: u32 = B * C * K;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(t_u32));
        const n_tot: u32 = @intCast(self.lay.n_total);
        const n_blk: u32 = @min(@as(u32, 256), (n_tot + 255) / 256);

        model.zeroGrad(eng);
        for (0..K) |ki| {
            const off = ki * tile_toks;
            model.enqueueForwardBackwardDevice(
                eng,
                d_seq + off * @sizeOf(i16),
                d_tgt + off * @sizeOf(i32),
                d_batch_state,
                B,
                C,
                true,
                d_loss + off * @sizeOf(f32),
            );
        }
        {
            var pg = model.d_grad_f32;
            var psq = self.d_partial_sq;
            var pnt = n_tot;
            var pinv = inv_toks;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&psq), @ptrCast(&pnt), @ptrCast(&pinv) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.grad_norm_partial_sq, n_blk, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gnorm");
        }
        {
            var psq = self.d_partial_sq;
            var pls = d_loss;
            var psn = self.d_scale_norm;
            var pnb = n_blk;
            var plt = t_u32;
            var pinv = inv_toks;
            var args = [_]*anyopaque{ @ptrCast(&psq), @ptrCast(&pls), @ptrCast(&psn), @ptrCast(&pnb), @ptrCast(&plt), @ptrCast(&pinv) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.finalize_step_telemetry, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "telem");
        }
        self.enqueueMuonUpdate(eng, model, cfg);
    }

    pub fn stepBatch(
        self: *GpuMuonOptimizer,
        eng: *gpu.GpuEngine,
        model: *gpu.GpuModel,
        seq: []const i16,
        tgt: []const i32,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        cfg: MuonConfig,
        sync_telemetry: bool,
    ) StepTelemetry {
        return self.stepBatchTiles(eng, model, seq, tgt, d_batch_state, B, C, 1, cfg, sync_telemetry);
    }

    /// Runs `K` consecutive streaming `C`-byte RTRL tiles (packed `[K, B, C]`) accumulating exact gradients
    /// into `d_grad_f32` before applying a single full-rank Resolvent Muon update (all captured in 1 CUDA Graph).
    pub fn stepBatchTiles(
        self: *GpuMuonOptimizer,
        eng: *gpu.GpuEngine,
        model: *gpu.GpuModel,
        seq: []const i16,
        tgt: []const i32,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        K: u32,
        cfg: MuonConfig,
        sync_telemetry: bool,
    ) StepTelemetry {
        std.debug.assert(K >= 1);
        const t_u: usize = @as(usize, B) * @as(usize, C) * @as(usize, K);
        std.debug.assert(seq.len == t_u and tgt.len == t_u and t_u <= self.step_tok_cap);
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_step_seq, seq.ptr, t_u * @sizeOf(i16), eng.stream), "up step seq");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_step_tgt, tgt.ptr, t_u * @sizeOf(i32), eng.stream), "up step tgt");

        model.opt_step += 1;
        const can_graph = (model.opt_step >= 2) and (C >= gpu.C_CHUNK) and ((C % gpu.C_CHUNK) == 0);
        if (can_graph) {
            const cfg_match = (self.graph_cfg.lr == cfg.lr and self.graph_cfg.wd == cfg.wd and self.graph_cfg.beta1 == cfg.beta1 and self.graph_cfg.beta2 == cfg.beta2 and self.graph_cfg.eps == cfg.eps);
            if (self.graph_exec == null or self.graph_B != B or self.graph_C != C or self.graph_K != K or self.graph_state != d_batch_state or !cfg_match) {
                cu.checkCu(cu.cuCtxSetCurrent(eng.ctx), "graph_ctx");
                if (self.graph_exec != null) {
                    _ = cu.cuGraphExecDestroy(self.graph_exec);
                    self.graph_exec = null;
                }
                cu.checkCu(cu.cuStreamBeginCapture_v2(eng.stream, cu.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "graph_beg");
                self.enqueueTrainStepBody(eng, model, self.d_step_seq, self.d_step_tgt, d_batch_state, self.d_step_loss, B, C, K, cfg);
                var g: cu.CUgraph = null;
                cu.checkCu(cu.cuStreamEndCapture(eng.stream, &g), "graph_end");
                cu.checkCu(cu.cuGraphInstantiateWithFlags(&self.graph_exec, g, 0), "graph_inst");
                _ = cu.cuGraphDestroy(g);
                self.graph_B = B;
                self.graph_C = C;
                self.graph_K = K;
                self.graph_state = d_batch_state;
                self.graph_cfg = cfg;
            }
            cu.checkCu(cu.cuGraphLaunch(self.graph_exec, eng.stream), "graph_launch");
        } else {
            self.enqueueTrainStepBody(eng, model, self.d_step_seq, self.d_step_tgt, d_batch_state, self.d_step_loss, B, C, K, cfg);
        }

        if (sync_telemetry) {
            const telem: *[8]f32 = @ptrCast(@alignCast(self.pinned_telem_raw.?));
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&telem[0], self.d_scale_norm, 5 * @sizeOf(f32), eng.stream), "dl telem");
            eng.sync();
            return .{ .step_bpb = telem[2], .ema_bpb = telem[3], .grad_norm = telem[1] };
        }
        return .{};
    }
};
