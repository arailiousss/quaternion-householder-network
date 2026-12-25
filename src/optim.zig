//! Resolvent Muon (`PE-3+1`: 3x Quintic + 1x Cubic, `15 D^3`) + Spectral-uP + `phi^(-age_l)` Depth-Geometric LR + Factored Resolvent Adam (`E`, `b_g`, `b_hc`) + Sparse Adagrad (`M_s`).
//! Zero warmup, zero gradient clipping, zero `b_g` clamps.

const std = @import("std");
const build_options = @import("build_options");
const ckpt = @import("ckpt.zig");

pub const PHI: f64 = 1.618033988749895;
pub const PHI_INV: f64 = 0.6180339887498949;
pub const CANONICAL_LR: f32 = 1.0e-3;
pub const CANONICAL_WD: f32 = 0.05;
pub const NS_STEPS: usize = 4;
/// 4-step (`3x` quintic + `1x` cubic, `15 D^3`) FP16-safe Polar Express Remez minimax schedule on `[4e-3, 1.0]` (`1.01` cushion + `1.02` Frobenius pre-scale).
pub const POLAR_EXPRESS_COEFFS: [NS_STEPS][3]f32 = .{
    .{ 8.258396701015815, -23.873962918995183, 17.338582871956940 },
    .{ 3.941784536815167, -2.881393650085597, 0.537524707629641 },
    .{ 3.309762516970297, -2.436136638006949, 0.488665759469510 },
    .{ 1.813381407030408, -0.546935618299095, 0.000000000000000 },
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

const MatGroup = struct {
    R: u32 = 0,
    n: u32 = 0,
    d_offs: u64 = 0,
    d_mults: u64 = 0,
};

const GpuMuonOptimizer = struct {
    const cu = @import("cuda.zig");
    const gpu = @import("gpu.zig");
    const MAX_GROUPS: usize = 8;

    lay: ckpt.Layout,
    d_m_f32: cu.CUdeviceptr,
    d_r_state: cu.CUdeviceptr,
    d_c_state: cu.CUdeviceptr,
    d_inv_mean_c: cu.CUdeviceptr,
    d_vb_state: cu.CUdeviceptr,
    d_vs_state: cu.CUdeviceptr,
    d_partial_sq: cu.CUdeviceptr,
    d_scale_norm: cu.CUdeviceptr,
    groups: [MAX_GROUPS]MatGroup = @splat(.{}),
    n_groups: usize = 0,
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

    fn collectOps(lay: ckpt.Layout, op_R: []u32, op_off: []u64, op_layer: []usize) usize {
        const D = lay.D;
        const dd = D * D;
        const qd = D >> 2;
        const M = lay.M;
        var k: usize = 0;
        const push = struct {
            fn go(r_buf: []u32, o_buf: []u64, l_buf: []usize, idx: *usize, R: usize, off: usize, l: usize) void {
                r_buf[idx.*] = @intCast(R);
                o_buf[idx.*] = @intCast(off);
                l_buf[idx.*] = l;
                idx.* += 1;
            }
        }.go;
        for (0..lay.L) |l| {
            push(op_R, op_off, op_layer, &k, D, lay.offWOut(l), l);
            push(op_R, op_off, op_layer, &k, D, lay.offWGate(l), l);
            push(op_R, op_off, op_layer, &k, D, lay.offWUp(l), l);
            push(op_R, op_off, op_layer, &k, D, lay.offWDown(l), l);
            if (lay.isSparse2d(l)) {
                const si = lay.idxSparse2d(l);
                push(op_R, op_off, op_layer, &k, lay.d_s, lay.offWSq(si), l);
                push(op_R, op_off, op_layer, &k, lay.d_s, lay.offWSo(si), l);
            }
            const wo = lay.offWIn(l);
            if (lay.is1d(l)) {
                push(op_R, op_off, op_layer, &k, D, wo, l);
                for (0..4) |p| push(op_R, op_off, op_layer, &k, qd, wo + (D + p * qd) * D, l);
                push(op_R, op_off, op_layer, &k, D, wo + 2 * dd, l);
            } else {
                const H = lay.nHeads();
                const wg_r = lay.wgRows();
                const d_h = lay.dHead();
                const m_h = lay.mHead();
                const split_m = (m_h >= 8 and (m_h & 7) == 0);
                for (0..H) |h| push(op_R, op_off, op_layer, &k, d_h, wo + h * d_h * D, l);
                push(op_R, op_off, op_layer, &k, D, wo + dd, l);
                if (split_m) {
                    for (0..H) |h| push(op_R, op_off, op_layer, &k, m_h, wo + (2 * D + h * m_h) * D, l);
                    for (0..H) |h| push(op_R, op_off, op_layer, &k, m_h, wo + (2 * D + M + h * m_h) * D, l);
                } else {
                    push(op_R, op_off, op_layer, &k, M, wo + 2 * dd, l);
                    push(op_R, op_off, op_layer, &k, M, wo + (2 * D + M) * D, l);
                }
                push(op_R, op_off, op_layer, &k, wg_r, wo + (2 * D + 2 * M) * D, l);
                if (split_m) {
                    for (0..H) |h| push(op_R, op_off, op_layer, &k, m_h, wo + (2 * D + 2 * M + wg_r + h * m_h) * D, l);
                } else {
                    push(op_R, op_off, op_layer, &k, M, wo + (2 * D + 2 * M + wg_r) * D, l);
                }
            }
        }
        return k;
    }

    pub fn init(gpa: std.mem.Allocator, eng: *gpu.GpuEngine, lay: ckpt.Layout, max_batch_tokens: usize) !GpuMuonOptimizer {
        const cap_toks = @max(@as(usize, 1), max_batch_tokens);
        const max_ops = (12 + 4 * lay.nHeads()) * lay.L + 8;
        const op_R = try gpa.alloc(u32, max_ops);
        defer gpa.free(op_R);
        const op_off = try gpa.alloc(u64, max_ops);
        defer gpa.free(op_off);
        const op_layer = try gpa.alloc(usize, max_ops);
        defer gpa.free(op_layer);
        const n_ops = collectOps(lay, op_R, op_off, op_layer);

        var groups: [MAX_GROUPS]MatGroup = @splat(.{});
        var n_groups: usize = 0;
        for (0..n_ops) |i| {
            var found: ?usize = null;
            for (0..n_groups) |g| if (groups[g].R == op_R[i]) {
                found = g;
                break;
            };
            const gi = found orelse blk: {
                const ng = n_groups;
                groups[ng].R = op_R[i];
                n_groups += 1;
                break :blk ng;
            };
            groups[gi].n += 1;
        }

        const tmp_offs = try gpa.alloc(u64, n_ops);
        defer gpa.free(tmp_offs);
        for (0..n_groups) |g| {
            const cnt: usize = groups[g].n;
            groups[g].d_offs = eng.perm_arena.alloc(cnt * @sizeOf(u64));
            groups[g].d_mults = eng.perm_arena.alloc(cnt * @sizeOf(f32));
            var j: usize = 0;
            for (0..n_ops) |i| {
                if (op_R[i] == groups[g].R) {
                    tmp_offs[j] = op_off[i];
                    j += 1;
                }
            }
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(groups[g].d_offs, tmp_offs.ptr, cnt * @sizeOf(u64), eng.stream), "up grp_offs");
        }

        var self = GpuMuonOptimizer{
            .lay = lay,
            .d_m_f32 = eng.perm_arena.alloc(lay.n_dense * @sizeOf(f32)),
            .d_r_state = eng.perm_arena.alloc(256 * @sizeOf(f32)),
            .d_c_state = eng.perm_arena.alloc(lay.D * @sizeOf(f32)),
            .d_inv_mean_c = eng.perm_arena.alloc(4 * @sizeOf(f32)),
            .d_vb_state = eng.perm_arena.alloc((lay.n_dense - lay.n_decay) * @sizeOf(f32)),
            .d_vs_state = eng.perm_arena.alloc(@max(@as(usize, 1), lay.nSparse2d() * lay.s_rows) * @sizeOf(f32)),
            .d_partial_sq = eng.perm_arena.alloc(256 * @sizeOf(f32)),
            .d_scale_norm = eng.perm_arena.alloc(8 * @sizeOf(f32)),
            .groups = groups,
            .n_groups = n_groups,
            .d_layer_mults = eng.perm_arena.alloc(lay.L * @sizeOf(f32)),
            .d_step_seq = eng.perm_arena.alloc(cap_toks * @sizeOf(i16)),
            .d_step_tgt = eng.perm_arena.alloc(cap_toks * @sizeOf(i32)),
            .d_step_loss = eng.perm_arena.alloc(cap_toks * @sizeOf(f32)),
            .step_tok_cap = cap_toks,
        };
        cu.checkCu(cu.cuMemAllocHost_v2(&self.pinned_telem_raw, 8 * @sizeOf(f32)), "alloc muon telem");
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
        cu.checkCu(cu.cuMemsetD32Async(self.d_m_f32, 0, self.lay.n_dense, eng.stream), "z muon m");
        cu.checkCu(cu.cuMemsetD32Async(self.d_r_state, 0, 256, eng.stream), "z muon r");
        cu.checkCu(cu.cuMemsetD32Async(self.d_c_state, 0, self.lay.D, eng.stream), "z muon c");
        cu.checkCu(cu.cuMemsetD32Async(self.d_inv_mean_c, 0, 4, eng.stream), "z muon im");
        cu.checkCu(cu.cuMemsetD32Async(self.d_vb_state, 0, self.lay.n_dense - self.lay.n_decay, eng.stream), "z muon vb");
        cu.checkCu(cu.cuMemsetD32Async(self.d_vs_state, 0, @max(@as(usize, 1), self.lay.nSparse2d() * self.lay.s_rows), eng.stream), "z muon vs");
        cu.checkCu(cu.cuMemsetD32Async(self.d_scale_norm, 0, 8, eng.stream), "z muon sn");
    }

    pub fn setDepthLrDecay(self: *GpuMuonOptimizer, gpa: std.mem.Allocator, eng: *const gpu.GpuEngine, emb_mult: f32, layer_mults: []const f32) !void {
        std.debug.assert(layer_mults.len >= self.lay.L);
        if (emb_mult != self.emb_lr_mult and self.graph_exec != null) {
            _ = cu.cuGraphExecDestroy(self.graph_exec);
            self.graph_exec = null;
        }
        self.emb_lr_mult = emb_mult;
        const max_ops = (12 + 4 * self.lay.nHeads()) * self.lay.L + 8;
        const op_R = try gpa.alloc(u32, max_ops);
        defer gpa.free(op_R);
        const op_off = try gpa.alloc(u64, max_ops);
        defer gpa.free(op_off);
        const op_layer = try gpa.alloc(usize, max_ops);
        defer gpa.free(op_layer);
        const n_ops = collectOps(self.lay, op_R, op_off, op_layer);
        const tmp_m = try gpa.alloc(f32, n_ops);
        defer gpa.free(tmp_m);
        for (0..self.n_groups) |g| {
            var j: usize = 0;
            for (0..n_ops) |i| {
                if (op_R[i] == self.groups[g].R) {
                    tmp_m[j] = layer_mults[op_layer[i]];
                    j += 1;
                }
            }
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.groups[g].d_mults, tmp_m.ptr, j * @sizeOf(f32), eng.stream), "up grp_m");
        }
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
        inv_toks: f32,
        cfg: MuonConfig,
        d_scratch: cu.CUdeviceptr,
        d_X0_16: cu.CUdeviceptr,
        d_X1_16: cu.CUdeviceptr,
        d_psq: cu.CUdeviceptr,
    ) void {
        std.debug.assert(R <= C);
        const mat_elems: u32 = R * C;
        const mu_beta: f32 = 0.95;
        const l2_sub: u32 = @max(@as(u32, 1), (8 * 1024 * 1024) / mat_elems);
        var mi: u32 = 0;
        while (mi < n_mat) : (mi += l2_sub) {
            const sc: u32 = @min(l2_sub, n_mat - mi);
            const n_by: u32 = @min(@as(u32, 256), @max(@as(u32, 16), (512 + sc - 1) / sc));
            const sub_offs = d_mat_offs + @as(u64, mi) * @sizeOf(u64);
            cu.launch(eng.k.muon_nesterov_sq, .{ sc, n_by, 1 }, 256, eng.stream, .{ model.d_grad_f32, self.d_m_f32, inv_toks, sub_offs, d_psq, self.d_partial_sq, mat_elems, mu_beta, n_by }, "muon_nest");
            cu.launch(eng.k.muon_norm_to_f16, .{ sc, n_by, 1 }, 256, eng.stream, .{ model.d_grad_f32, self.d_m_f32, inv_toks, sub_offs, d_psq, d_X0_16 + @as(u64, mi) * @as(u64, mat_elems) * @sizeOf(u16), mat_elems, mu_beta, n_by }, "muon_norm");
        }

        const st_a: usize = @as(usize, R) * @as(usize, R);
        const tot_a: usize = @as(usize, n_mat) * st_a;
        const d_A_16 = d_scratch;
        const d_B_16 = d_scratch + ((tot_a * @sizeOf(u16) + 255) & ~@as(usize, 255));
        const n_blk: u32 = (R + 127) >> 7;
        const n_tri: u32 = n_blk * (n_blk + 1) / 2;
        const n_gblks: u32 = n_blk * ((C + 127) >> 7);
        const lr_muon: f32 = cfg.lr * @sqrt(@as(f32, @floatFromInt(R)) / @as(f32, @floatFromInt(C))) / @sqrt(@as(f32, @floatFromInt(self.lay.L)));
        const lr_wd: f32 = lr_muon * cfg.wd;
        var d_cur = d_X0_16;
        var d_nxt = d_X1_16;
        for (POLAR_EXPRESS_COEFFS, 0..) |pe, si| {
            if (pe[2] == 0.0) {
                cu.launch(eng.k.muon_syrk_f16, .{ n_tri, n_mat, 1 }, 256, eng.stream, .{ d_cur, @as(cu.CUdeviceptr, 0), d_B_16, R, C, pe[1], @as(f32, 0.0), pe[0] }, "muon_syrk_c");
            } else {
                cu.launch(eng.k.muon_syrk_f16, .{ n_tri, n_mat, 1 }, 256, eng.stream, .{ d_cur, @as(cu.CUdeviceptr, 0), d_A_16, R, C, @as(f32, 1.0), @as(f32, 0.0), @as(f32, 0.0) }, "muon_syrk_a");
                cu.launch(eng.k.muon_syrk_f16, .{ n_tri, n_mat, 1 }, 256, eng.stream, .{ d_A_16, d_A_16, d_B_16, R, R, pe[2], pe[1], pe[0] }, "muon_syrk_b");
            }
            if (si + 1 == NS_STEPS) {
                cu.launch(eng.k.muon_gemm_f16, .{ n_gblks, n_mat, 1 }, 256, eng.stream, .{ d_B_16, d_cur, @as(cu.CUdeviceptr, 0), model.d_W_f32, model.d_W_bf16, d_mat_offs, d_mat_mults, R, C, lr_muon, lr_wd }, "muon_gemm_apply");
            } else {
                cu.launch(eng.k.muon_gemm_f16, .{ n_gblks, n_mat, 1 }, 256, eng.stream, .{ d_B_16, d_cur, d_nxt, @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), R, C, @as(f32, 0.0), @as(f32, 0.0) }, "muon_gemm");
                std.mem.swap(cu.CUdeviceptr, &d_cur, &d_nxt);
            }
        }
    }

    pub fn enqueueMuonUpdate(self: *const GpuMuonOptimizer, eng: *gpu.GpuEngine, model: *const gpu.GpuModel, inv_toks: f32, cfg: MuonConfig) void {
        const D: u32 = @intCast(self.lay.D);
        const L: u32 = @intCast(self.lay.L);
        const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D));
        const sigma0_sq: f32 = cfg.eps * cfg.eps;
        const n_emb: u32 = 256 * D;
        const n_dec: u32 = @intCast(self.lay.n_decay);
        const n_bias: u32 = @intCast(self.lay.n_dense - self.lay.n_decay);
        const lr_e: f32 = cfg.lr / @sqrt(@as(f32, @floatFromInt(D)));
        const lr_b: f32 = cfg.lr / @sqrt(@as(f32, @floatFromInt(L)));

        // 1. Factored Resolvent Adam on E[256, D], b_g[L, D], b_hc[2L, 16] + Sparse Row-Wise Adagrad on M_s
        cu.checkCu(cu.cuMemsetD32Async(self.d_partial_sq, 0, 256, eng.stream), "z gsq");
        cu.launch(eng.k.resolvent_adam_row_stats, .{ 64, 1, 1 }, 128, eng.stream, .{ model.d_grad_f32, inv_toks, self.d_r_state, @as(u32, 256), D, inv_D, cfg.beta2 }, "radam_r");
        cu.launch(eng.k.resolvent_adam_col_stats, .{ (D + 31) / 32, 1, 1 }, 256, eng.stream, .{ model.d_grad_f32, inv_toks, self.d_c_state, D, cfg.beta2 }, "radam_c");
        cu.launch(eng.k.resolvent_adam_col_mean, .{ 1, 1, 1 }, 256, eng.stream, .{ self.d_c_state, self.d_inv_mean_c, D, inv_D, sigma0_sq }, "radam_cm");
        cu.launch(eng.k.muon_radam_emb_bias, .{ (n_emb + n_bias + 255) / 256, 1, 1 }, 256, eng.stream, .{ model.d_W_f32, model.d_W_bf16, model.d_grad_f32, self.d_m_f32, self.d_r_state, self.d_c_state, self.d_inv_mean_c, self.d_vb_state, inv_toks, self.d_partial_sq, n_emb, n_dec, n_bias, D, L, lr_e, lr_b, cfg.beta1, cfg.beta2, sigma0_sq, cfg.wd, self.emb_lr_mult, self.d_layer_mults }, "radam_upd");
        const n_srows: u32 = @intCast(self.lay.nSparse2d() * self.lay.s_rows);
        if (n_srows > 0) {
            cu.launch(eng.k.sparse_2d_adagrad_upd, .{ (n_srows + 3) / 4, 1, 1 }, 128, eng.stream, .{ model.d_W_f32 + self.lay.n_dense * @sizeOf(f32), model.d_grad_f32 + self.lay.n_dense * @sizeOf(f32), self.d_vs_state, inv_toks, self.d_partial_sq, n_srows, @as(u32, @intCast(2 * self.lay.d_s)), 5.0 * cfg.lr, @as(f32, 1.0e-8) }, "s2d_adagrad");
        }

        // 2. Element-budgeted PE-3+1 (`15 D^3`) orthogonalization per independent geometric operator block
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const target_elems: usize = @as(usize, if (D >= 2048) 16 else 64) * self.lay.D * self.lay.D;
        var max_elems: usize = 1;
        var max_a_elems: usize = 1;
        var max_batch: usize = 1;
        for (self.groups[0..self.n_groups]) |grp| {
            const r_u: usize = grp.R;
            const chunk_cap: usize = @max(@as(usize, 1), target_elems / (r_u * self.lay.D));
            const b_cnt: usize = @min(@as(usize, grp.n), chunk_cap);
            max_elems = @max(max_elems, b_cnt * r_u * self.lay.D);
            max_a_elems = @max(max_a_elems, b_cnt * r_u * r_u);
            max_batch = @max(max_batch, b_cnt);
        }
        const d_scratch = eng.work_arena.alloc(max_a_elems * 2 * @sizeOf(u16) + 256);
        const d_X0_16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_X1_16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_psq = eng.work_arena.alloc(@max(max_batch * 32, @as(usize, 1024)) * @sizeOf(f32));

        for (self.groups[0..self.n_groups]) |grp| {
            const chunk_cap: u32 = @intCast(@max(@as(usize, 1), target_elems / (@as(usize, grp.R) * self.lay.D)));
            var gi: u32 = 0;
            while (gi < grp.n) : (gi += chunk_cap) {
                const cnt = @min(chunk_cap, grp.n - gi);
                self.runRectBatch(eng, model, grp.d_offs + @as(u64, gi) * @sizeOf(u64), grp.d_mults + @as(u64, gi) * @sizeOf(f32), cnt, grp.R, D, inv_toks, cfg, d_scratch, d_X0_16, d_X1_16, d_psq);
            }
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

        for (0..K) |ki| {
            const off = ki * tile_toks;
            model.enqueueForwardBackwardDevice(eng, d_seq + off * @sizeOf(i16), d_tgt + off * @sizeOf(i32), d_batch_state, B, C, true, ki > 0, d_loss + off * @sizeOf(f32));
        }
        self.enqueueMuonUpdate(eng, model, inv_toks, cfg);
        cu.launch(eng.k.finalize_step_telemetry, .{ 1, 1, 1 }, 256, eng.stream, .{ self.d_partial_sq, d_loss, self.d_scale_norm, @as(u32, 256), t_u32, inv_toks }, "telem");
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
