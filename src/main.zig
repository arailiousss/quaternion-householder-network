//! Minimal `qhn` CLI — core Quaternion Householder Network operations (`info`, `init`, `expand`, `eval`, `gen`, `train`, `verify`).

const std = @import("std");
const qhn = @import("qhn");

fn printUsage() void {
    std.debug.print(
        \\Usage: qhn <command> [args]
        \\  info   <ckpt.safetensors>
        \\  init   <out.safetensors> [--tier <1..4> | --d <D> --l <L> --m <M>] [--seed <u64>]
        \\  expand <lo_a> <lo_b> <hi_a> <hi_b> <out.safetensors>
        \\  eval   <ckpt.safetensors> <data_file> [--cpu]
        \\  gen    <ckpt.safetensors> [--prompt <str>] [--bytes <n>] [--temp <f32>] [--seed <u64>]
        \\  train  <ckpt.safetensors> <corpus_file> [--out <out.safetensors>] [--steps <n>] [--batch <B>] [--tile <C>] [--accum <K>] [--lr <f32>] [--wd <f32>]
        \\  verify
        \\
    , .{});
}

fn readFileAll(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const fsz: usize = @intCast((try file.stat(io)).size);
    const buf = try gpa.alloc(u8, fsz);
    errdefer gpa.free(buf);
    var r = file.reader(io, &.{});
    try r.interface.readSliceAll(buf);
    return buf;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    const cmd = args_it.next() orelse {
        printUsage();
        return;
    };

    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        printUsage();
        return;
    } else if (std.mem.eql(u8, cmd, "info")) {
        const path = args_it.next() orelse return error.MissingArgument;
        const hdr = try qhn.ckpt.readHeader(gpa, io, path);
        const lay = try qhn.ckpt.Layout.fromHeader(hdr);
        std.debug.print("ckpt={s} format=safetensors arch={s} v={d} D={d} L={d} M={d} H={d} P={d} params={d} opt_step={d} state_bytes={d}\n", .{
            path, qhn.ckpt.ARCH, hdr.version, lay.D, lay.L, lay.M, lay.nHeads(), lay.P, lay.n_total, hdr.opt_step, lay.stateFloats() * 4,
        });
    } else if (std.mem.eql(u8, cmd, "init")) {
        const out_path = args_it.next() orelse return error.MissingArgument;
        const d1 = qhn.ckpt.tierDims(1);
        var D: usize = d1.D;
        var L: usize = d1.L;
        var M: usize = d1.M;
        var seed: u64 = 2026;
        while (args_it.next()) |flag| {
            if (std.mem.eql(u8, flag, "--tier")) {
                const t = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArgument, 10);
                if (t < 1 or t > 4) return error.InvalidTier;
                const dims = qhn.ckpt.tierDims(t);
                D = dims.D;
                L = dims.L;
                M = dims.M;
            } else if (std.mem.eql(u8, flag, "--d")) {
                D = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--l")) {
                L = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--m")) {
                M = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--seed")) {
                seed = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArgument, 10);
            } else return error.UnknownFlag;
        }
        var m = try qhn.cpu.CpuModel.initRandom(gpa, D, L, M, seed);
        defer m.deinit(gpa);
        try m.saveCkpt(gpa, io, out_path, false);
        std.debug.print("init -> {s} ({d}xL{d}xM{d}, {d} params, seed={d})\n", .{ out_path, D, L, M, m.lay.n_total, seed });
    } else if (std.mem.eql(u8, cmd, "expand")) {
        const p_la = args_it.next() orelse return error.MissingArgument;
        const p_lb = args_it.next() orelse return error.MissingArgument;
        const p_ha = args_it.next() orelse return error.MissingArgument;
        const p_hb = args_it.next() orelse return error.MissingArgument;
        const out_path = args_it.next() orelse return error.MissingArgument;
        var la = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_la, true);
        defer la.deinit(gpa);
        var lb = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_lb, true);
        defer lb.deinit(gpa);
        var ha = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_ha, true);
        defer ha.deinit(gpa);
        var hb = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_hb, true);
        defer hb.deinit(gpa);
        var dst = try qhn.expand.expandBlockDiagVH(gpa, &la, &lb, &ha, &hb);
        defer dst.deinit(gpa);
        try dst.saveCkpt(gpa, io, out_path, false);
        std.debug.print("expand 4:1 -> {s} ({d}xL{d}xM{d}, {d} params)\n", .{ out_path, dst.lay.D, dst.lay.L, dst.lay.M, dst.lay.n_total });
    } else if (std.mem.eql(u8, cmd, "eval")) {
        const ckpt_path = args_it.next() orelse return error.MissingArgument;
        const data_path = args_it.next() orelse return error.MissingArgument;
        var force_cpu = !qhn.build_options.enable_cuda;
        while (args_it.next()) |flag| {
            if (std.mem.eql(u8, flag, "--cpu")) {
                force_cpu = true;
            } else return error.UnknownFlag;
        }
        var m = try qhn.cpu.CpuModel.loadCkpt(gpa, io, ckpt_path, true);
        defer m.deinit(gpa);
        const data = try readFileAll(gpa, io, data_path);
        defer gpa.free(data);
        const bpb: f64 = if (force_cpu) blk: {
            var logits: [256]f32 = undefined;
            break :blk try m.evalBytesBpb(gpa, data, &logits);
        } else blk: {
            if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
            var eng = qhn.gpu.GpuEngine.init(
                qhn.gpu.estimatePermBytes(m.lay, 1, 1),
                qhn.gpu.estimateWorkBytes(m.lay, 1, qhn.gpu.C_CHUNK, false),
            );
            defer eng.deinit();
            const gmod = qhn.gpu.GpuModel.initFromCpu(&eng, &m);
            break :blk gmod.evalBytesBpb(&eng, data);
        };
        std.debug.print("eval {s} on {s} ({d} B, {s}): {d:.6} BPB\n", .{
            ckpt_path, data_path, data.len, if (force_cpu) "cpu" else "gpu", bpb,
        });
    } else if (std.mem.eql(u8, cmd, "gen")) {
        const ckpt_path = args_it.next() orelse return error.MissingArgument;
        var prompt: []const u8 = "\n";
        var n_bytes: usize = 64;
        var temp: f32 = 0.0;
        var seed: u64 = 42;
        while (args_it.next()) |flag| {
            if (std.mem.eql(u8, flag, "--prompt")) {
                prompt = args_it.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, flag, "--bytes")) {
                n_bytes = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--temp")) {
                temp = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArgument);
            } else if (std.mem.eql(u8, flag, "--seed")) {
                seed = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArgument, 10);
            } else return error.UnknownFlag;
        }
        var m = try qhn.cpu.CpuModel.loadCkpt(gpa, io, ckpt_path, true);
        defer m.deinit(gpa);
        const out = try gpa.alloc(u8, n_bytes);
        defer gpa.free(out);
        try m.rollout(gpa, prompt, out, temp, seed);
        std.debug.print("{s}{s}\n", .{ prompt, out });
    } else if (std.mem.eql(u8, cmd, "train")) {
        if (!qhn.build_options.enable_cuda) {
            std.debug.print("train requires a CUDA build (omit -Dcuda=false).\n", .{});
            return error.CudaDisabled;
        }
        const ckpt_path = args_it.next() orelse return error.MissingArgument;
        const data_path = args_it.next() orelse return error.MissingArgument;
        var out_path: []const u8 = ckpt_path;
        var steps: usize = 100;
        var B: u32 = 16;
        var C: u32 = 128;
        var K: u32 = 1;
        var lr: f32 = qhn.optim.CANONICAL_LR;
        var wd: f32 = qhn.optim.CANONICAL_WD;
        while (args_it.next()) |flag| {
            if (std.mem.eql(u8, flag, "--out")) {
                out_path = args_it.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, flag, "--steps")) {
                steps = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--batch")) {
                B = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArgument, 10);
                if (B == 0) return error.InvalidBatch;
            } else if (std.mem.eql(u8, flag, "--tile")) {
                C = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArgument, 10);
                if (C < qhn.gpu.C_CHUNK or (C % qhn.gpu.C_CHUNK) != 0) return error.InvalidTile;
            } else if (std.mem.eql(u8, flag, "--accum")) {
                K = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArgument, 10);
                if (K == 0) return error.InvalidAccum;
            } else if (std.mem.eql(u8, flag, "--lr")) {
                lr = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArgument);
            } else if (std.mem.eql(u8, flag, "--wd")) {
                wd = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArgument);
            } else return error.UnknownFlag;
        }
        const KC: usize = @as(usize, K) * @as(usize, C);
        const data = try readFileAll(gpa, io, data_path);
        defer gpa.free(data);
        if (data.len < KC + 1) return error.CorpusTooSmall;
        var m = try qhn.cpu.CpuModel.loadCkpt(gpa, io, ckpt_path, true);
        defer m.deinit(gpa);

        const tile_T: usize = @as(usize, B) * @as(usize, C);
        const T: usize = tile_T * @as(usize, K);
        const extra_perm: usize = if (KC > 4096) (T - @as(usize, B) * 4096) * 12 else 0;
        var eng = qhn.gpu.GpuEngine.init(
            qhn.gpu.estimatePermBytes(m.lay, B, 2) + extra_perm,
            qhn.gpu.estimateWorkBytes(m.lay, B, C, true),
        );
        defer eng.deinit();
        var mod = qhn.gpu.GpuModel.initFromCpu(&eng, &m);
        mod.enableRtrl(&eng, B);
        _ = eng.pinPersistentInL2();
        var opt = try qhn.optim.MuonOptimizer.init(gpa, &eng, m.lay, T);
        defer opt.deinit();

        const d_bst = mod.allocBatchState(&eng, B);
        const seq = try gpa.alloc(i16, T);
        defer gpa.free(seq);
        const tgt = try gpa.alloc(i32, T);
        defer gpa.free(tgt);
        const lane_pos = try gpa.alloc(usize, B);
        defer gpa.free(lane_pos);
        const stride = (data.len - KC - 1) / B;
        for (0..B) |bi| lane_pos[bi] = bi * stride;

        const cfg = qhn.optim.MuonConfig{ .lr = lr, .wd = wd };
        const log_every: usize = @max(@as(usize, 1), steps / 10);
        for (0..steps) |si| {
            for (0..B) |bi| {
                if (lane_pos[bi] + KC + 1 > data.len) {
                    lane_pos[bi] = 0;
                    mod.resetLane(&eng, d_bst, B, @intCast(bi));
                }
                const base = lane_pos[bi];
                for (0..K) |ki| {
                    const off = base + ki * C;
                    const dst = ki * tile_T + bi * C;
                    for (0..C) |ci| {
                        seq[dst + ci] = data[off + ci];
                        tgt[dst + ci] = data[off + ci + 1];
                    }
                }
                lane_pos[bi] += KC;
            }
            const want_log = (si == 0) or ((si + 1) % log_every == 0) or (si + 1 == steps);
            const tel = opt.stepBatchTiles(&eng, &mod, seq, tgt, d_bst, B, C, K, cfg, want_log);
            if (want_log) {
                std.debug.print("step {d}/{d} | bpb={d:.4} ema={d:.4} gnorm={d:.4}\n", .{ si + 1, steps, tel.step_bpb, tel.ema_bpb, tel.grad_norm });
            }
        }
        eng.sync();
        mod.downloadWeights(&eng, m.W);
        m.opt_step = mod.opt_step;
        try m.saveCkpt(gpa, io, out_path, false);
        std.debug.print("saved -> {s} (opt_step={d})\n", .{ out_path, m.opt_step });
    } else if (std.mem.eql(u8, cmd, "verify")) {
        if (!qhn.build_options.enable_cuda) {
            std.debug.print("verify requires a CUDA build (omit -Dcuda=false).\n", .{});
            return error.CudaDisabled;
        }
        try qhn.bench.runValiditySuite(gpa, io);
    } else {
        printUsage();
        return error.UnknownCommand;
    }
}
