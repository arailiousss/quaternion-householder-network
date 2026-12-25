//! Residual- and logit-aligned `4:1` block-diagonal dyadic expansion (`T_k -> T_{k+1}`).
//!
//! Maps four tier-`k` checkpoints `(lo_a, lo_b, hi_a, hi_b)` at `(D, L, M)` into
//! one tier-`(k+1)` checkpoint at `(2D, 2L, 2M)` with exact dyadic scale alignment:
//!   - `E = 0.5 * [E_{lo_a} || E_{lo_b}]` (`2 * 0.5 = 1.0` exact logit temperature)
//!   - Lower half `0 .. L-1`:    `lo_a (+) lo_b` with `W_out/W_down/W_so *= 0.5`, averaged `SO(4)` `b_hc`, modulo-doubled `M_s`
//!   - Upper half `L .. 2L-1`:   `hi_a (+) hi_b` with `W_out/W_down/W_so *= 0.25`, identity `SO(4)` `b_hc = 0`, modulo-doubled `M_s`

const std = @import("std");
const ckpt = @import("ckpt.zig");
const cpu = @import("cpu.zig");

fn writeBlockDiagLayer(
    src_a: *const cpu.CpuModel,
    src_b: *const cpu.CpuModel,
    dst: *cpu.CpuModel,
    sl: usize,
    dl: usize,
    wout_scale: f32,
) void {
    const ds = src_a.lay.D;
    const db = dst.lay.D;
    const is_1d = src_a.lay.is1d(sl);
    const a_win = src_a.lay.offWIn(sl);
    const b_win = src_b.lay.offWIn(sl);
    const d_win = dst.lay.offWIn(dl);
    const d_rows = dst.lay.wInRows(dl);
    @memset(dst.W[d_win .. d_win + d_rows * db], 0.0);

    const a_wout = src_a.lay.offWOut(sl);
    const b_wout = src_b.lay.offWOut(sl);
    const d_wout = dst.lay.offWOut(dl);
    @memset(dst.W[d_wout .. d_wout + db * db], 0.0);

    // Block-diagonal full-square `0D Q-GLU` (`W_gate`, `W_up` @ 1.0x; `W_down` @ wout_scale)
    const a_ff = src_a.lay.offWGu(sl);
    const b_ff = src_b.lay.offWGu(sl);
    const d_ff = dst.lay.offWGu(dl);
    @memset(dst.W[d_ff .. d_ff + 3 * db * db], 0.0);
    for (0..3) |p| {
        const sc: f32 = if (p == 2) wout_scale else 1.0;
        const as = a_ff + p * ds * ds;
        const bs = b_ff + p * ds * ds;
        const dd = d_ff + p * db * db;
        for (0..ds) |r| {
            for (0..ds) |c| {
                dst.W[dd + r * db + c] = src_a.W[as + r * ds + c] * sc;
                dst.W[dd + (ds + r) * db + (ds + c)] = src_b.W[bs + r * ds + c] * sc;
            }
        }
    }
    for (0..2) |sub| {
        const sk = 2 * sl + sub; const dk = 2 * dl + sub;
        const sc_hc: f32 = if (wout_scale < 0.4) 0.0 else 0.5;
        for (0..14) |r| dst.W[dst.lay.offBHc(dk) + r] = sc_hc * (src_a.W[src_a.lay.offBHc(sk) + r] + src_b.W[src_b.lay.offBHc(sk) + r]);
    }
    if (src_a.lay.isSparse2d(sl)) {
        const ss = src_a.lay.idxSparse2d(sl); const ds_idx = dst.lay.idxSparse2d(dl);
        const dss = src_a.lay.d_s; const dsb = dst.lay.d_s;
        std.debug.assert(dsb == 2 * dss);
        const d_sq = dst.lay.offWSq(ds_idx); const d_so = dst.lay.offWSo(ds_idx);
        @memset(dst.W[d_sq .. d_sq + 2 * dsb * db], 0.0);
        for (0..dss) |r| for (0..ds) |c| {
            dst.W[d_sq + r * db + c] = src_a.W[src_a.lay.offWSq(ss) + r * ds + c];
            dst.W[d_sq + (dss + r) * db + (ds + c)] = src_b.W[src_b.lay.offWSq(ss) + r * ds + c];
            dst.W[d_so + r * db + c] = src_a.W[src_a.lay.offWSo(ss) + r * ds + c] * wout_scale;
            dst.W[d_so + (dss + r) * db + (ds + c)] = src_b.W[src_b.lay.offWSo(ss) + r * ds + c] * wout_scale;
        };
        const sr_s = src_a.lay.s_rows;
        for (0..sr_s) |row| for (0..2) |dup| {
            const dst_row = dst.lay.offMS(ds_idx) + (dup * sr_s + row) * 2 * dsb;
            const ar = src_a.lay.offMS(ss) + row * 2 * dss; const br = src_b.lay.offMS(ss) + row * 2 * dss;
            @memcpy(dst.W[dst_row..][0..dss], src_a.W[ar..][0..dss]);
            @memcpy(dst.W[dst_row + dss ..][0..dss], src_b.W[br..][0..dss]);
            @memcpy(dst.W[dst_row + dsb ..][0..dss], src_a.W[ar + dss ..][0..dss]);
            @memcpy(dst.W[dst_row + dsb + dss ..][0..dss], src_b.W[br + dss ..][0..dss]);
        };
    }

    if (is_1d) {
        // W_u (0..D), W_z (2D..3D), and W_out block diagonal [ds, ds] (+) [ds, ds]
        for (0..ds) |r| {
            for (0..ds) |c| {
                dst.W[d_win + r * db + c] = src_a.W[a_win + r * ds + c];
                dst.W[d_win + (ds + r) * db + (ds + c)] = src_b.W[b_win + r * ds + c];
                dst.W[d_win + (2 * db + r) * db + c] = src_a.W[a_win + (2 * ds + r) * ds + c];
                dst.W[d_win + (2 * db + ds + r) * db + (ds + c)] = src_b.W[b_win + (2 * ds + r) * ds + c];
                dst.W[d_wout + r * db + c] = src_a.W[a_wout + r * ds + c] * wout_scale;
                dst.W[d_wout + (ds + r) * db + (ds + c)] = src_b.W[b_wout + r * ds + c] * wout_scale;
            }
        }
        const qds = ds >> 2;
        const qdb = db >> 2;
        for (0..4) |part| {
            for (0..qds) |k| {
                const sr = ds + part * qds + k;
                const dr_a = db + part * qdb + k;
                const dr_b = db + part * qdb + qds + k;
                for (0..ds) |c| {
                    dst.W[d_win + dr_a * db + c] = src_a.W[a_win + sr * ds + c];
                    dst.W[d_win + dr_b * db + (ds + c)] = src_b.W[b_win + sr * ds + c];
                }
                dst.W[dst.lay.offBG(dl) + part * qdb + k] = src_a.W[src_a.lay.offBG(sl) + part * qds + k];
                dst.W[dst.lay.offBG(dl) + part * qdb + qds + k] = src_b.W[src_b.lay.offBG(sl) + part * qds + k];
            }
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
        if (H_b == 2 * H_s) {
            // Exact head-disjoint expansion at fixed 128x512 head quantum (T_k -> T_{k+1}):
            // heads 0..H_s-1 <- src_a (cols 0..ds), heads H_s..2*H_s-1 <- src_b (cols ds..2*ds).
            std.debug.assert(d_hb == d_hs and m_hb == m_hs);
            for (0..H_s) |h| {
                const hb = H_s + h;
                for (0..d_hs) |j| {
                    for (0..ds) |c| {
                        dst.W[d_win + (h * d_hb + j) * db + c] = src_a.W[a_win + (h * d_hs + j) * ds + c];
                        dst.W[d_win + (hb * d_hb + j) * db + (ds + c)] = src_b.W[b_win + (h * d_hs + j) * ds + c];
                        dst.W[d_win + (db + h * d_hb + j) * db + c] = src_a.W[a_win + (ds + h * d_hs + j) * ds + c];
                        dst.W[d_win + (db + hb * d_hb + j) * db + (ds + c)] = src_b.W[b_win + (ds + h * d_hs + j) * ds + c];
                    }
                }
                for (0..m_hs) |mi| {
                    const sr_d = 2 * ds + 2 * hm_s + wg_s + h * m_hs + mi;
                    for (0..ds) |c| {
                        dst.W[d_win + (2 * db + h * m_hb + mi) * db + c] = src_a.W[a_win + (2 * ds + h * m_hs + mi) * ds + c];
                        dst.W[d_win + (2 * db + hb * m_hb + mi) * db + (ds + c)] = src_b.W[b_win + (2 * ds + h * m_hs + mi) * ds + c];
                        dst.W[d_win + (2 * db + hm_b + h * m_hb + mi) * db + c] = src_a.W[a_win + (2 * ds + hm_s + h * m_hs + mi) * ds + c];
                        dst.W[d_win + (2 * db + hm_b + hb * m_hb + mi) * db + (ds + c)] = src_b.W[b_win + (2 * ds + hm_s + h * m_hs + mi) * ds + c];
                        dst.W[d_win + (2 * db + 2 * hm_b + wg_b + h * m_hb + mi) * db + c] = src_a.W[a_win + sr_d * ds + c];
                        dst.W[d_win + (2 * db + 2 * hm_b + wg_b + hb * m_hb + mi) * db + (ds + c)] = src_b.W[b_win + sr_d * ds + c];
                    }
                    dst.W[dst.lay.offBG(dl) + H_b + h * m_hb + mi] = src_a.W[src_a.lay.offBG(sl) + H_s + h * m_hs + mi];
                    dst.W[dst.lay.offBG(dl) + H_b + hb * m_hb + mi] = src_b.W[src_b.lay.offBG(sl) + H_s + h * m_hs + mi];
                }
                const sr_g = 2 * ds + 2 * hm_s + h;
                for (0..ds) |c| {
                    dst.W[d_win + (2 * db + 2 * hm_b + h) * db + c] = src_a.W[a_win + sr_g * ds + c];
                    dst.W[d_win + (2 * db + 2 * hm_b + hb) * db + (ds + c)] = src_b.W[b_win + sr_g * ds + c];
                }
                dst.W[dst.lay.offBG(dl) + h] = src_a.W[src_a.lay.offBG(sl) + h];
                dst.W[dst.lay.offBG(dl) + hb] = src_b.W[src_b.lay.offBG(sl) + h];
            }
            for (0..ds) |r| {
                for (0..ds) |c| {
                    dst.W[d_wout + r * db + c] = src_a.W[a_wout + r * ds + c] * wout_scale;
                    dst.W[d_wout + (ds + r) * db + (ds + c)] = src_b.W[b_wout + r * ds + c] * wout_scale;
                }
            }
        } else {
            std.debug.assert(H_b == H_s);
            for (0..H_s) |h| {
                for (0..d_hs) |j| {
                    for (0..ds) |c| {
                        dst.W[d_win + (h * d_hb + j) * db + c] = src_a.W[a_win + (h * d_hs + j) * ds + c];
                        dst.W[d_win + (h * d_hb + d_hs + j) * db + (ds + c)] = src_b.W[b_win + (h * d_hs + j) * ds + c];
                        dst.W[d_win + (db + h * d_hb + j) * db + c] = src_a.W[a_win + (ds + h * d_hs + j) * ds + c];
                        dst.W[d_win + (db + h * d_hb + d_hs + j) * db + (ds + c)] = src_b.W[b_win + (ds + h * d_hs + j) * ds + c];
                    }
                }
                for (0..m_hs) |mi| {
                    for (0..ds) |c| {
                        dst.W[d_win + (2 * db + h * m_hb + mi) * db + c] = src_a.W[a_win + (2 * ds + h * m_hs + mi) * ds + c];
                        dst.W[d_win + (2 * db + h * m_hb + m_hs + mi) * db + (ds + c)] = src_b.W[b_win + (2 * ds + h * m_hs + mi) * ds + c];
                        dst.W[d_win + (2 * db + hm_b + h * m_hb + mi) * db + c] = src_a.W[a_win + (2 * ds + hm_s + h * m_hs + mi) * ds + c];
                        dst.W[d_win + (2 * db + hm_b + h * m_hb + m_hs + mi) * db + (ds + c)] = src_b.W[b_win + (2 * ds + hm_s + h * m_hs + mi) * ds + c];
                    }
                }
                {
                    const sr = 2 * ds + 2 * hm_s + h;
                    const dr = 2 * db + 2 * hm_b + h;
                    for (0..ds) |c| {
                        dst.W[d_win + dr * db + c] = 0.5 * src_a.W[a_win + sr * ds + c];
                        dst.W[d_win + dr * db + (ds + c)] = 0.5 * src_b.W[b_win + sr * ds + c];
                    }
                    dst.W[dst.lay.offBG(dl) + h] = 0.5 * (src_a.W[src_a.lay.offBG(sl) + h] + src_b.W[src_b.lay.offBG(sl) + h]);
                }
                for (0..m_hs) |mi| {
                    const sr_d = 2 * ds + 2 * hm_s + wg_s + h * m_hs + mi;
                    const dr_da = 2 * db + 2 * hm_b + wg_b + h * m_hb + mi;
                    const dr_db = dr_da + m_hs;
                    for (0..ds) |c| {
                        dst.W[d_win + dr_da * db + c] = src_a.W[a_win + sr_d * ds + c];
                        dst.W[d_win + dr_db * db + (ds + c)] = src_b.W[b_win + sr_d * ds + c];
                    }
                    dst.W[dst.lay.offBG(dl) + H_b + h * m_hb + mi] = src_a.W[src_a.lay.offBG(sl) + H_s + h * m_hs + mi];
                    dst.W[dst.lay.offBG(dl) + H_b + h * m_hb + m_hs + mi] = src_b.W[src_b.lay.offBG(sl) + H_s + h * m_hs + mi];
                }
            }
            for (0..ds) |r| {
                for (0..H_s) |h| {
                    for (0..d_hs) |j| {
                        dst.W[d_wout + r * db + (h * d_hb + j)] = src_a.W[a_wout + r * ds + (h * d_hs + j)] * wout_scale;
                        dst.W[d_wout + (ds + r) * db + (h * d_hb + d_hs + j)] = src_b.W[b_wout + r * ds + (h * d_hs + j)] * wout_scale;
                    }
                }
            }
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
        }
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
