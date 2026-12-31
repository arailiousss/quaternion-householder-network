//! Zero-dependency pure-Zig `.safetensors` checkpoint reader/writer & canonical QHN (`k=4` FIR, Fractal `3:1` Period-16 `1D`/`L2D`/`Q2D`, `128x512` heads, `SO(4)` mHC, Static+Episodic Engram, untied Born-Cayley head) layout.

const std = @import("std");
const quat = @import("quat.zig");

pub const ARCH = "qhn";
pub const VERSION: u32 = 1;
pub const EXT = ".safetensors";
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

pub const Header = struct {
    version: u32,
    D: u32,
    L: u32,
    M: u32,
    opt_step: u64,
    n_total: u64,
};

/// Canonical `2D` head count: `H = max(4, D / 512)` (`H = 4` for `D <= 2048`, then `8, 16, 32` locking `128 x 512` heads across `T1..T4`).
pub inline fn headsForD(D: usize) usize {
    return @max(@as(usize, 4), D / 512);
}

/// Official full-square frontier tier ladder (`T1 = 3.091B` [`939.1M` dense + `2.15B` CPU engram, `E1B`], `T2 = 24.70B`, `T3 = 197.52B`, `T4 = 1.580T`; `D/L = 64`, `M = D/4`, `D_ff = D`, `128x512` heads).
pub fn tierDims(tier: usize) struct { D: usize, L: usize, M: usize } {
    std.debug.assert(tier >= 1);
    const s = tier - 1;
    return .{
        .D = @as(usize, 2048) << @intCast(s),
        .L = @as(usize, 32) << @intCast(s),
        .M = @as(usize, 512) << @intCast(s),
    };
}

pub const Layout = struct {
    D: usize,
    L: usize,
    M: usize,
    P: usize,
    P_q2d: usize,
    d_s: usize,
    s_rows: usize,
    base_W_in: usize,
    base_W_out: usize,
    base_W_ffn: usize,
    base_W_s2d: usize,
    n_decay: usize,
    n_dense: usize,
    n_total: usize,

    pub fn compute(D: usize, L: usize, M: usize) Layout {
        const H = headsForD(D);
        const m_h, const wg_r = .{ @max(@as(usize, 1), M / H), ((2 * H + 7) / 8) * 8 };
        const P, const P_q2d = .{ 2 * D + ((3 * H * m_h + wg_r + 15) / 16) * 16, 2 * D + ((2 * H * m_h + wg_r + 15) / 16) * 16 };
        const d_s, const s_rows = .{ D / 8, D * 256 };
        const n_2d, const n_q2d, const n_s2d = .{ (L >> 2) - (L >> 4), L >> 4, (L + 1) >> 2 };
        const base_W_in = 512 * D;
        const base_W_out = base_W_in + ((L - n_2d - n_q2d) * 3 * D + n_2d * P + n_q2d * P_q2d) * D;
        const base_W_ffn = base_W_out + L * D * D;
        const base_W_s2d = base_W_ffn + L * 3 * D * D;
        const n_decay = base_W_s2d + n_s2d * 2 * d_s * D;
        const n_dense = n_decay + L * D + 2 * L * 16 + L * 4 * D + 256;
        const n_total = n_dense + n_s2d * (s_rows + quat.EP_ROWS) * 2 * d_s;
        return .{ .D = D, .L = L, .M = M, .P = P, .P_q2d = P_q2d, .d_s = d_s, .s_rows = s_rows, .base_W_in = base_W_in, .base_W_out = base_W_out, .base_W_ffn = base_W_ffn, .base_W_s2d = base_W_s2d, .n_decay = n_decay, .n_dense = n_dense, .n_total = n_total };
    }

    pub fn fromHeader(hdr: Header) !Layout {
        if (hdr.version != VERSION) return error.UnsupportedCheckpointVersion;
        const lay = compute(hdr.D, hdr.L, hdr.M);
        if (hdr.n_total != lay.n_total) return error.CkptShapeMismatch;
        return lay;
    }

    pub inline fn is1d(_: Layout, l: usize) bool {
        return (l & 3) != 3;
    }
    pub inline fn is2d(_: Layout, l: usize) bool {
        return (l & 3) == 3 and (l & 15) != 15;
    }
    pub inline fn isQ2d(_: Layout, l: usize) bool {
        return (l & 15) == 15;
    }
    pub inline fn isSparse2d(_: Layout, l: usize) bool {
        return (l & 3) == 2;
    }
    pub inline fn nSparse2d(self: Layout) usize {
        return (self.L + 1) >> 2;
    }
    pub inline fn idxSparse2d(_: Layout, l: usize) usize {
        return l >> 2;
    }
    pub inline fn n1d(self: Layout) usize {
        return @max(@as(usize, 1), self.L - (self.L >> 2));
    }
    pub inline fn n2d(self: Layout) usize {
        return (self.L >> 2) - (self.L >> 4);
    }
    pub inline fn nQ2d(self: Layout) usize {
        return self.L >> 4;
    }
    pub inline fn idx1d(_: Layout, l: usize) usize {
        return l - (l >> 2);
    }
    pub inline fn idx2d(_: Layout, l: usize) usize {
        return (l >> 2) - (l >> 4);
    }
    pub inline fn idxQ2d(_: Layout, l: usize) usize {
        return l >> 4;
    }
    pub inline fn nHeads(self: Layout) usize {
        return headsForD(self.D);
    }
    pub inline fn wgRows(self: Layout) usize {
        return ((2 * self.nHeads() + 7) / 8) * 8;
    }
    pub inline fn mHead(self: Layout) usize {
        return @max(@as(usize, 1), self.M / self.nHeads());
    }
    pub inline fn dHead(self: Layout) usize {
        return self.D / self.nHeads();
    }
    pub inline fn q2dHeadFloats(self: Layout) usize {
        const m_h = self.mHead();
        return ((m_h * m_h + m_h * self.dHead() + m_h + 3) / 4) * 4;
    }
    pub inline fn q2dStateFloats(self: Layout) usize {
        return self.nHeads() * self.q2dHeadFloats();
    }
    pub inline fn wInRows(self: Layout, l: usize) usize {
        return if (self.is1d(l)) 3 * self.D else if (self.is2d(l)) self.P else self.P_q2d;
    }
    pub inline fn activeWInRows(self: Layout, l: usize) usize {
        return if (self.is1d(l)) 3 * self.D else if (self.is2d(l)) 2 * self.D + 3 * self.nHeads() * self.mHead() + self.wgRows() else 2 * self.D + 2 * self.nHeads() * self.mHead() + self.wgRows();
    }
    pub inline fn offE(_: Layout) usize {
        return 0;
    }
    pub inline fn offWHead(self: Layout) usize {
        return 256 * self.D;
    }
    pub inline fn offWIn(self: Layout, l: usize) usize {
        return self.base_W_in + (self.idx1d(l) * 3 * self.D + self.idx2d(l) * self.P + self.idxQ2d(l) * self.P_q2d) * self.D;
    }
    pub inline fn offWOut(self: Layout, l: usize) usize {
        return self.base_W_out + l * self.D * self.D;
    }
    pub inline fn offWGu(self: Layout, l: usize) usize {
        return self.base_W_ffn + 3 * l * self.D * self.D;
    }
    pub inline fn offWGate(self: Layout, l: usize) usize {
        return self.offWGu(l);
    }
    pub inline fn offWUp(self: Layout, l: usize) usize {
        return self.offWGu(l) + self.D * self.D;
    }
    pub inline fn offWDown(self: Layout, l: usize) usize {
        return self.offWGu(l) + 2 * self.D * self.D;
    }
    pub inline fn offWSq(self: Layout, s: usize) usize {
        return self.base_W_s2d + s * 2 * self.d_s * self.D;
    }
    pub inline fn offWSo(self: Layout, s: usize) usize {
        return self.offWSq(s) + self.d_s * self.D;
    }
    pub inline fn sTotalRows(self: Layout) usize {
        return self.s_rows + quat.EP_ROWS;
    }
    pub inline fn offMS(self: Layout, s: usize) usize {
        return self.n_dense + s * self.sTotalRows() * 2 * self.d_s;
    }
    pub inline fn offBG(self: Layout, l: usize) usize {
        return self.n_decay + l * self.D;
    }
    pub inline fn offBHc(self: Layout, k: usize) usize {
        return self.n_decay + self.L * self.D + k * 16;
    }
    pub inline fn offWFir(self: Layout, l: usize) usize {
        return self.n_decay + self.L * self.D + 2 * self.L * 16 + l * 4 * self.D;
    }
    pub inline fn offBOut(self: Layout) usize {
        return self.n_dense - 256;
    }
    pub inline fn offState(self: Layout, l: usize) usize {
        return self.idx1d(l) * self.D + self.idx2d(l) * self.nHeads() * self.mHead() * self.dHead() + self.idxQ2d(l) * self.q2dStateFloats();
    }
    pub inline fn offFirState(self: Layout, l: usize) usize {
        return self.offState(self.L) + l * 3 * self.D;
    }
    pub inline fn offS2dWin(self: Layout) usize {
        return self.offState(self.L) + self.L * 3 * self.D;
    }
    pub inline fn stateFloats(self: Layout) usize {
        return self.offS2dWin() + 9;
    }
};

fn jsonField(comptime tag: std.meta.Tag(std.json.Value), obj: std.json.ObjectMap, key: []const u8, missing_err: anyerror) !@FieldType(std.json.Value, @tagName(tag)) {
    const v = obj.get(key) orelse return missing_err;
    return if (v == tag) @field(v, @tagName(tag)) else error.InvalidSafetensorsHeader;
}

fn jsonU64(v: std.json.Value) !u64 {
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else error.InvalidSafetensorsHeader;
}

fn metaInt(comptime T: type, meta: std.json.ObjectMap, key: []const u8) !T {
    return std.fmt.parseInt(T, try jsonField(.string, meta, key, error.InvalidSafetensorsHeader), 10) catch return error.InvalidSafetensorsHeader;
}

fn parseHeaderObject(root_obj: std.json.ObjectMap) !Header {
    const meta = try jsonField(.object, root_obj, "__metadata__", error.InvalidSafetensorsHeader);
    if (!std.mem.eql(u8, try jsonField(.string, meta, "arch", error.InvalidSafetensorsHeader), ARCH)) return error.BadCheckpointMagic;
    const ver = try metaInt(u32, meta, "version");
    if (ver != VERSION) return error.UnsupportedCheckpointVersion;
    const D, const L, const M = .{ try metaInt(u32, meta, "D"), try metaInt(u32, meta, "L"), try metaInt(u32, meta, "M") };
    const opt_step: u64 = if (meta.get("opt_step") != null) try metaInt(u64, meta, "opt_step") else 0;
    return .{ .version = ver, .D = D, .L = L, .M = M, .opt_step = opt_step, .n_total = Layout.compute(D, L, M).n_total };
}

fn readJsonHeader(gpa: std.mem.Allocator, io: std.Io, file: std.Io.File, r: *std.Io.File.Reader) !struct { parsed: std.json.Parsed(std.json.Value), data_base: u64, payload_size: u64 } {
    const fsize = (try file.stat(io)).size;
    if (fsize < 8) return error.InvalidSafetensorsHeader;
    var len_buf: [8]u8 = undefined;
    try r.interface.readSliceAll(&len_buf);
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len < 2 or hdr_len > MAX_HEADER_BYTES or 8 + hdr_len > fsize) return error.InvalidSafetensorsHeader;
    const raw = try gpa.alloc(u8, @intCast(hdr_len));
    defer gpa.free(raw);
    try r.interface.readSliceAll(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return error.InvalidSafetensorsHeader;
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensorsHeader;
    return .{ .parsed = parsed, .data_base = 8 + hdr_len, .payload_size = fsize - (8 + hdr_len) };
}

fn readTensorF32(root_obj: std.json.ObjectMap, r: *std.Io.File.Reader, data_base: u64, payload_size: u64, name: []const u8, expected_shape: []const usize, dst: []f32) !void {
    const entry = try jsonField(.object, root_obj, name, error.MissingTensor);
    if (!std.mem.eql(u8, try jsonField(.string, entry, "dtype", error.InvalidSafetensorsHeader), "F32")) return error.UnsupportedDtype;
    const shape_arr = (try jsonField(.array, entry, "shape", error.InvalidSafetensorsHeader)).items;
    if (shape_arr.len != expected_shape.len) return error.CkptShapeMismatch;
    for (shape_arr, expected_shape) |sv, exp| if ((try jsonU64(sv)) != exp) return error.CkptShapeMismatch;
    const offs = (try jsonField(.array, entry, "data_offsets", error.InvalidSafetensorsHeader)).items;
    if (offs.len != 2) return error.InvalidSafetensorsHeader;
    const start, const end = .{ try jsonU64(offs[0]), try jsonU64(offs[1]) };
    if (end < start or end > payload_size or (end - start) != @as(u64, @intCast(dst.len * 4))) return error.CkptShapeMismatch;
    try r.seekTo(data_base + start);
    try r.interface.readSliceAll(std.mem.sliceAsBytes(dst));
}

pub fn readHeader(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Header {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var r = file.reader(io, &.{});
    const jh = try readJsonHeader(gpa, io, file, &r);
    defer jh.parsed.deinit();
    return try parseHeaderObject(jh.parsed.value.object);
}

pub const LoadedCkpt = struct {
    lay: Layout,
    opt_step: u64,
    W: []f32,
    h_init: []f32,
};

fn visitTensors(lay: Layout, ctx: anytype) !void {
    try ctx.visit("embed", &.{ 256, lay.D }, lay.offE());
    try ctx.visit("head.W_head", &.{ 256, lay.D }, lay.offWHead());
    try ctx.visit("head.b_out", &.{256}, lay.offBOut());
    var nb: [64]u8 = undefined;
    for (0..lay.L) |l| {
        try ctx.visit(fmtName(&nb, "layers.{d}.W_in", l), &.{ lay.wInRows(l), lay.D }, lay.offWIn(l));
        inline for (.{ .{ "layers.{d}.W_out", lay.offWOut(l) }, .{ "layers.{d}.W_gate", lay.offWGate(l) }, .{ "layers.{d}.W_up", lay.offWUp(l) }, .{ "layers.{d}.W_down", lay.offWDown(l) } }) |spec| {
            try ctx.visit(fmtName(&nb, spec[0], l), &.{ lay.D, lay.D }, spec[1]);
        }
        try ctx.visit(fmtName(&nb, "layers.{d}.b_g", l), &.{lay.D}, lay.offBG(l));
        try ctx.visit(fmtName(&nb, "layers.{d}.W_fir", l), &.{ 4, lay.D }, lay.offWFir(l));
    }
    for (0..2 * lay.L) |k| try ctx.visit(fmtName(&nb, "hc.{d}.b_hc", k), &.{16}, lay.offBHc(k));
    for (0..lay.nSparse2d()) |s| {
        try ctx.visit(fmtName(&nb, "s2d.{d}.W_sq", s), &.{ lay.d_s, lay.D }, lay.offWSq(s));
        try ctx.visit(fmtName(&nb, "s2d.{d}.W_so", s), &.{ lay.d_s, lay.D }, lay.offWSo(s));
        try ctx.visit(fmtName(&nb, "s2d.{d}.M_s", s), &.{ lay.sTotalRows(), 2 * lay.d_s }, lay.offMS(s));
    }
}

pub fn loadWeights(gpa: std.mem.Allocator, io: std.Io, path: []const u8, zero_h: bool) !LoadedCkpt {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var r = file.reader(io, &.{});
    const jh = try readJsonHeader(gpa, io, file, &r);
    defer jh.parsed.deinit();

    const root_obj = jh.parsed.value.object;
    const hdr = try parseHeaderObject(root_obj);
    const lay = try Layout.fromHeader(hdr);
    const W = try gpa.alloc(f32, lay.n_total);
    errdefer gpa.free(W);
    const h_init = try gpa.alloc(f32, lay.stateFloats());
    errdefer gpa.free(h_init);
    @memset(h_init, 0.0);

    const Loader = struct {
        root_obj: std.json.ObjectMap,
        r: *std.Io.File.Reader,
        data_base: u64,
        payload_size: u64,
        W: []f32,
        fn visit(self: @This(), name: []const u8, shape: []const usize, off: usize) !void {
            var count: usize = 1;
            for (shape) |d| count *= d;
            try readTensorF32(self.root_obj, self.r, self.data_base, self.payload_size, name, shape, self.W[off..][0..count]);
        }
    };
    try visitTensors(lay, Loader{ .root_obj = root_obj, .r = &r, .data_base = jh.data_base, .payload_size = jh.payload_size, .W = W });
    if (!zero_h and root_obj.get("h_init") != null) {
        try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, "h_init", &.{lay.stateFloats()}, h_init);
    }
    return .{ .lay = lay, .opt_step = hdr.opt_step, .W = W, .h_init = h_init };
}

fn appendTensorHdr(gpa: std.mem.Allocator, hdr: *std.ArrayList(u8), name: []const u8, shape: []const usize, elem_off: usize) !void {
    var count: usize = 1;
    for (shape) |d| count *= d;
    const b0 = elem_off * @sizeOf(f32);
    try hdr.print(gpa, ",\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{name});
    for (shape, 0..) |d, i| try hdr.print(gpa, "{s}{d}", .{ if (i == 0) "" else ",", d });
    try hdr.print(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ b0, b0 + count * @sizeOf(f32) });
}

fn fmtName(buf: *[64]u8, comptime fmt: []const u8, idx: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
}

pub fn saveWeights(gpa: std.mem.Allocator, io: std.Io, path: []const u8, lay: Layout, opt_step: u64, W: []const f32, h_init: ?[]const f32) !void {
    std.debug.assert(W.len == lay.n_total);
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(gpa);
    try hdr.print(gpa, "{{\"__metadata__\":{{\"arch\":\"{s}\",\"version\":\"{d}\",\"D\":\"{d}\",\"L\":\"{d}\",\"M\":\"{d}\",\"opt_step\":\"{d}\"}}", .{ ARCH, VERSION, lay.D, lay.L, lay.M, opt_step });
    const Writer = struct {
        gpa: std.mem.Allocator,
        hdr: *std.ArrayList(u8),
        fn visit(self: @This(), name: []const u8, shape: []const usize, off: usize) !void {
            try appendTensorHdr(self.gpa, self.hdr, name, shape, off);
        }
    };
    try visitTensors(lay, Writer{ .gpa = gpa, .hdr = &hdr });
    if (h_init) |h| {
        std.debug.assert(h.len == lay.stateFloats());
        try appendTensorHdr(gpa, &hdr, "h_init", &.{h.len}, lay.n_total);
    }
    try hdr.append(gpa, '}');
    while ((hdr.items.len & 7) != 0) try hdr.append(gpa, ' ');

    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var w = file.writer(io, &buf);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);
    try w.interface.writeAll(&len_buf);
    try w.interface.writeAll(hdr.items);
    try w.interface.writeAll(std.mem.sliceAsBytes(W));
    if (h_init) |h| try w.interface.writeAll(std.mem.sliceAsBytes(h));
    try w.interface.flush();
}
