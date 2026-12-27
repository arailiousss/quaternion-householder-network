//! Residual- and logit-aligned `4:1` block-diagonal dyadic expansion (`T_k -> T_{k+1}`).
//!
//! Maps four tier-`k` checkpoints `(lo_a, lo_b, hi_a, hi_b)` at `(D, L, M)` into
//! one tier-`(k+1)` checkpoint at `(2D, 2L, 2M)` with exact dyadic scale alignment:
//!   - `E = 0.5 * [E_{lo_a} || E_{lo_b}]`, `W_head = 0.5 * [W_{lo_a} || W_{lo_b}]`, `b_out = 0.5 * (b_{lo_a} + b_{lo_b})` (`2 * 0.5 = 1.0` exact logit temperature)
//!   - Lower half `0 .. L-1`:    `lo_a (+) lo_b` with `W_out/W_down/W_so *= 0.5`, concatenated `W_fir`, averaged `SO(4)` `b_hc`, modulo-doubled `M_s`
//!   - Upper half `L .. 2L-1`:   `hi_a (+) hi_b` with `W_out/W_down/W_so *= 0.25`, concatenated `W_fir`, identity `SO(4)` `b_hc = 0`, modulo-doubled `M_s`

const std = @import("std");
const ckpt = @import("ckpt.zig");
const cpu = @import("cpu.zig");

fn copySplitRows(dst: []f32, d_off: usize, db: usize, a: []const f32, a_off: usize, b: []const f32, b_off: usize, ds: usize, row_a: usize, row_b: usize, s_row: usize, rows: usize, sc: f32) void {
    for (0..rows) |r| for (0..ds) |c| {
        dst[d_off + (row_a + r) * db + c] = a[a_off + (s_row + r) * ds + c] * sc;
        dst[d_off + (row_b + r) * db + (ds + c)] = b[b_off + (s_row + r) * ds + c] * sc;
    };
}

fn copyBlockDiag(dst: []f32, d_off: usize, db: usize, a: []const f32, a_off: usize, b: []const f32, b_off: usize, ds: usize, rows: usize, sc: f32) void {
    copySplitRows(dst, d_off, db, a, a_off, b, b_off, ds, 0, rows, 0, rows, sc);
}

fn copyPairSlice(dst: []f32, d0: usize, d1: usize, a: []const f32, a0: usize, b: []const f32, b0: usize, n: usize) void {
    @memcpy(dst[d0..][0..n], a[a0..][0..n]);
    @memcpy(dst[d1..][0..n], b[b0..][0..n]);
}

fn writeBlockDiagLayer(src_a: *const cpu.CpuModel, src_b: *const cpu.CpuModel, dst: *cpu.CpuModel, sl: usize, dl: usize, wout_scale: f32) void {
    const ds = src_a.lay.D;
    const db = dst.lay.D;
    const a_win = src_a.lay.offWIn(sl);
    const b_win = src_b.lay.offWIn(sl);
    const d_win = dst.lay.offWIn(dl);
    const d_wout = dst.lay.offWOut(dl);
    const d_ff = dst.lay.offWGu(dl);
    @memset(dst.W[d_win .. d_win + dst.lay.wInRows(dl) * db], 0.0);
    @memset(dst.W[d_wout .. d_wout + db * db], 0.0);
    @memset(dst.W[d_ff .. d_ff + 3 * db * db], 0.0);

    for (0..3) |p| copyBlockDiag(dst.W, d_ff + p * db * db, db, src_a.W, src_a.lay.offWGu(sl) + p * ds * ds, src_b.W, src_b.lay.offWGu(sl) + p * ds * ds, ds, ds, if (p == 2) wout_scale else 1.0);
    for (0..2) |sub| {
        const sc_hc: f32 = if (wout_scale < 0.4) 0.0 else 0.5;
        for (0..14) |r| dst.W[dst.lay.offBHc(2 * dl + sub) + r] = sc_hc * (src_a.W[src_a.lay.offBHc(2 * sl + sub) + r] + src_b.W[src_b.lay.offBHc(2 * sl + sub) + r]);
    }
    for (0..4) |tau| copyPairSlice(dst.W, dst.lay.offWFir(dl) + tau * db, dst.lay.offWFir(dl) + tau * db + ds, src_a.W, src_a.lay.offWFir(sl) + tau * ds, src_b.W, src_b.lay.offWFir(sl) + tau * ds, ds);
    if (src_a.lay.isSparse2d(sl)) {
        const ss = src_a.lay.idxSparse2d(sl);
        const ds_idx = dst.lay.idxSparse2d(dl);
        const dss = src_a.lay.d_s;
        const dsb = dst.lay.d_s;
        std.debug.assert(dsb == 2 * dss);
        const d_sq = dst.lay.offWSq(ds_idx);
        @memset(dst.W[d_sq .. d_sq + 2 * dsb * db], 0.0);
        copyBlockDiag(dst.W, d_sq, db, src_a.W, src_a.lay.offWSq(ss), src_b.W, src_b.lay.offWSq(ss), ds, dss, 1.0);
        copyBlockDiag(dst.W, dst.lay.offWSo(ds_idx), db, src_a.W, src_a.lay.offWSo(ss), src_b.W, src_b.lay.offWSo(ss), ds, dss, wout_scale);
        const sr_s = src_a.lay.s_rows;
        for (0..sr_s) |row| for (0..2) |dup| {
            const dst_row = dst.lay.offMS(ds_idx) + (dup * sr_s + row) * 2 * dsb;
            const ar = src_a.lay.offMS(ss) + row * 2 * dss;
            const br = src_b.lay.offMS(ss) + row * 2 * dss;
            copyPairSlice(dst.W, dst_row, dst_row + dss, src_a.W, ar, src_b.W, br, dss);
            copyPairSlice(dst.W, dst_row + dsb, dst_row + dsb + dss, src_a.W, ar + dss, src_b.W, br + dss, dss);
        };
    }

    const a_bg = src_a.lay.offBG(sl);
    const b_bg = src_b.lay.offBG(sl);
    const d_bg = dst.lay.offBG(dl);
    if (src_a.lay.is1d(sl)) {
        copyBlockDiag(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, ds, 1.0);
        copyBlockDiag(dst.W, d_win + 2 * db * db, db, src_a.W, a_win + 2 * ds * ds, src_b.W, b_win + 2 * ds * ds, ds, ds, 1.0);
        copyBlockDiag(dst.W, d_wout, db, src_a.W, src_a.lay.offWOut(sl), src_b.W, src_b.lay.offWOut(sl), ds, ds, wout_scale);
        const qds = ds >> 2;
        const qdb = db >> 2;
        for (0..4) |part| {
            copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, db + part * qdb, db + part * qdb + qds, ds + part * qds, qds, 1.0);
            copyPairSlice(dst.W, d_bg + part * qdb, d_bg + part * qdb + qds, src_a.W, a_bg + part * qds, src_b.W, b_bg + part * qds, qds);
        }
    } else {
        const H_s = src_a.lay.nHeads();
        const H_b = dst.lay.nHeads();
        const d_hs = src_a.lay.dHead();
        const d_hb = dst.lay.dHead();
        const m_hs = src_a.lay.mHead();
        const m_hb = dst.lay.mHead();
        const hm_s = H_s * m_hs;
        const hm_b = H_b * m_hb;
        const wg_s = src_a.lay.wgRows();
        const wg_b = dst.lay.wgRows();
        const split_h = (H_b == 2 * H_s);
        std.debug.assert(if (split_h) (d_hb == d_hs and m_hb == m_hs) else (H_b == H_s));
        for (0..H_s) |h| {
            const d_ha = h * d_hb;
            const d_hb_off = if (split_h) (H_s + h) * d_hb else d_ha + d_hs;
            const m_ha = h * m_hb;
            const m_hb_off = if (split_h) (H_s + h) * m_hb else m_ha + m_hs;
            copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, d_ha, d_hb_off, h * d_hs, d_hs, 1.0);
            copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, db + d_ha, db + d_hb_off, ds + h * d_hs, d_hs, 1.0);
            copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, 2 * db + m_ha, 2 * db + m_hb_off, 2 * ds + h * m_hs, m_hs, 1.0);
            copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, 2 * db + hm_b + m_ha, 2 * db + hm_b + m_hb_off, 2 * ds + hm_s + h * m_hs, m_hs, 1.0);
            copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, 2 * db + 2 * hm_b + wg_b + m_ha, 2 * db + 2 * hm_b + wg_b + m_hb_off, 2 * ds + 2 * hm_s + wg_s + h * m_hs, m_hs, 1.0);
            copyPairSlice(dst.W, d_bg + H_b + m_ha, d_bg + H_b + m_hb_off, src_a.W, a_bg + H_s + h * m_hs, src_b.W, b_bg + H_s + h * m_hs, m_hs);
            if (split_h) {
                copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, 2 * db + 2 * hm_b + h, 2 * db + 2 * hm_b + H_s + h, 2 * ds + 2 * hm_s + h, 1, 1.0);
                dst.W[d_bg + h] = src_a.W[a_bg + h];
                dst.W[d_bg + H_s + h] = src_b.W[b_bg + h];
            } else {
                copySplitRows(dst.W, d_win, db, src_a.W, a_win, src_b.W, b_win, ds, 2 * db + 2 * hm_b + h, 2 * db + 2 * hm_b + h, 2 * ds + 2 * hm_s + h, 1, 0.5);
                dst.W[d_bg + h] = 0.5 * (src_a.W[a_bg + h] + src_b.W[b_bg + h]);
            }
        }
        if (split_h) {
            copyBlockDiag(dst.W, d_wout, db, src_a.W, src_a.lay.offWOut(sl), src_b.W, src_b.lay.offWOut(sl), ds, ds, wout_scale);
        } else {
            for (0..ds) |r| for (0..H_s) |h| for (0..d_hs) |j| {
                dst.W[d_wout + r * db + (h * d_hb + j)] = src_a.W[src_a.lay.offWOut(sl) + r * ds + (h * d_hs + j)] * wout_scale;
                dst.W[d_wout + (ds + r) * db + (h * d_hb + d_hs + j)] = src_b.W[src_b.lay.offWOut(sl) + r * ds + (h * d_hs + j)] * wout_scale;
            };
        }
    }
}

pub fn expandBlockDiag2x(
    src_a: *const cpu.CpuModel,
    src_b: *const cpu.CpuModel,
    dst: *cpu.CpuModel,
    upper_wout_scale: f32,
) void {
    const ds = src_a.lay.D;
    const ls = src_a.lay.L;
    const ms = src_a.lay.M;
    const db = dst.lay.D;
    std.debug.assert(src_b.lay.D == ds and src_b.lay.L == ls and src_b.lay.M == ms);
    std.debug.assert(db == 2 * ds and dst.lay.M == 2 * ms and dst.lay.L >= ls);

    for (0..256) |v| {
        for (0..ds) |c| {
            dst.W[v * db + c] = 0.5 * src_a.W[v * ds + c];
            dst.W[v * db + ds + c] = 0.5 * src_b.W[v * ds + c];
            dst.W[dst.lay.offWHead() + v * db + c] = 0.5 * src_a.W[src_a.lay.offWHead() + v * ds + c];
            dst.W[dst.lay.offWHead() + v * db + ds + c] = 0.5 * src_b.W[src_b.lay.offWHead() + v * ds + c];
        }
        dst.W[dst.lay.offBOut() + v] = 0.5 * (src_a.W[src_a.lay.offBOut() + v] + src_b.W[src_b.lay.offBOut() + v]);
    }
    for (0..dst.lay.L) |l| {
        if (l < ls) {
            writeBlockDiagLayer(src_a, src_b, dst, l, l, 0.5);
        } else if (upper_wout_scale != 1.0) {
            const d_wout = dst.lay.offWOut(l);
            for (dst.W[d_wout .. d_wout + db * db]) |*w| w.* *= upper_wout_scale;
            const d_wdown = dst.lay.offWDown(l);
            for (dst.W[d_wdown .. d_wdown + db * db]) |*w| w.* *= upper_wout_scale;
            if (dst.lay.isSparse2d(l)) {
                const d_so = dst.lay.offWSo(dst.lay.idxSparse2d(l));
                for (dst.W[d_so .. d_so + dst.lay.d_s * db]) |*w| w.* *= upper_wout_scale;
            }
        }
    }
}

pub fn expandBlockDiagVHInto(
    lo_a: *const cpu.CpuModel,
    lo_b: *const cpu.CpuModel,
    hi_a: *const cpu.CpuModel,
    hi_b: *const cpu.CpuModel,
    dst: *cpu.CpuModel,
) void {
    const ds = hi_a.lay.D;
    const ls = hi_a.lay.L;
    const ms = hi_a.lay.M;
    std.debug.assert(dst.lay.L == 2 * ls and dst.lay.D == 2 * ds and dst.lay.M == 2 * ms);
    std.debug.assert(hi_b.lay.D == ds and hi_b.lay.L == ls and hi_b.lay.M == ms);
    std.debug.assert((ls & 3) == 0);

    expandBlockDiag2x(lo_a, lo_b, dst, 1.0);
    for (0..ls) |sl| {
        writeBlockDiagLayer(hi_a, hi_b, dst, sl, ls + sl, 0.25);
    }
}

pub fn expandBlockDiagVH(
    gpa: std.mem.Allocator,
    lo_a: *const cpu.CpuModel,
    lo_b: *const cpu.CpuModel,
    hi_a: *const cpu.CpuModel,
    hi_b: *const cpu.CpuModel,
) !cpu.CpuModel {
    const lay = ckpt.Layout.compute(2 * lo_a.lay.D, 2 * lo_a.lay.L, 2 * lo_a.lay.M);
    const W = try gpa.alloc(f32, lay.n_total);
    errdefer gpa.free(W);
    const h_init = try gpa.alloc(f32, lay.stateFloats());
    @memset(W, 0.0);
    @memset(h_init, 0.0);
    var dst = cpu.CpuModel{ .lay = lay, .opt_step = 0, .W = W, .h_init = h_init };
    expandBlockDiagVHInto(lo_a, lo_b, hi_a, hi_b, &dst);
    return dst;
}
