//! Zero-dependency pure-Zig `.safetensors` checkpoint reader/writer & `v0.3.0` (`3:1` `1D-2D`, `128x512` heads, `SO(4)` mHC, Static Engram) layout.

const std = @import("std");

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

/// Official full-square frontier tier ladder (`T1 = 1.07B` [`940M` dense + `134M` engram], `T2 = 8.59B`, `T3 = 68.73B`, `T4 = 549.8B`; `D/L = 64`, `M = D/4`, `D_ff = D`, `128x512` heads).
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
        const len_E = 256 * D;
        const H = headsForD(D);
        const m_h: usize = @max(@as(usize, 1), M / H);
        const wg_r: usize = ((H + 7) / 8) * 8;
        const P: usize = 2 * D + ((3 * H * m_h + wg_r + 15) / 16) * 16;
        const d_s: usize = D / 8;
        const s_rows: usize = D * 16;
        const n_2d = L >> 2;
        const n_s2d = (L + 1) >> 2;
        const sum_win = ((L - n_2d) * 3 * D + n_2d * P) * D;
        const base_W_in = len_E;
        const base_W_out = base_W_in + sum_win;
        const base_W_ffn = base_W_out + L * D * D;
        const base_W_s2d = base_W_ffn + L * 3 * D * D;
        const n_decay = base_W_s2d + n_s2d * 2 * d_s * D;
        const n_dense = n_decay + L * D + 2 * L * 16;
        const n_total = n_dense + n_s2d * s_rows * 2 * d_s;
        return .{ .D = D, .L = L, .M = M, .P = P, .d_s = d_s, .s_rows = s_rows, .base_W_in = base_W_in, .base_W_out = base_W_out, .base_W_ffn = base_W_ffn, .base_W_s2d = base_W_s2d, .n_decay = n_decay, .n_dense = n_dense, .n_total = n_total };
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
        return @max(@as(usize, 1), self.L >> 2);
    }
    pub inline fn idx1d(_: Layout, l: usize) usize {
        return l - (l >> 2);
    }
    pub inline fn idx2d(_: Layout, l: usize) usize {
        return l >> 2;
    }
    pub inline fn nHeads(self: Layout) usize {
        return headsForD(self.D);
    }
    pub inline fn wgRows(self: Layout) usize {
        return ((self.nHeads() + 7) / 8) * 8;
    }
    pub inline fn mHead(self: Layout) usize {
        return @max(@as(usize, 1), self.M / self.nHeads());
    }
    pub inline fn dHead(self: Layout) usize {
        return self.D / self.nHeads();
    }
    pub inline fn wInRows(self: Layout, l: usize) usize {
        return if (self.is1d(l)) 3 * self.D else self.P;
    }
    pub inline fn activeWInRows(self: Layout, l: usize) usize {
        return if (self.is1d(l)) 3 * self.D else 2 * self.D + 3 * self.nHeads() * self.mHead() + self.wgRows();
    }
    pub inline fn offE(_: Layout) usize {
        return 0;
    }
    pub inline fn offWIn(self: Layout, l: usize) usize {
        return self.base_W_in + (self.idx1d(l) * 3 * self.D + self.idx2d(l) * self.P) * self.D;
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
    pub inline fn offMS(self: Layout, s: usize) usize {
        return self.n_dense + s * self.s_rows * 2 * self.d_s;
    }
    pub inline fn offBG(self: Layout, l: usize) usize {
        return self.n_decay + l * self.D;
    }
    pub inline fn offBHc(self: Layout, k: usize) usize {
        return self.n_decay + self.L * self.D + k * 16;
    }
    pub inline fn layerStateFloats(self: Layout, l: usize) usize {
        return if (self.is1d(l)) self.D else self.nHeads() * self.mHead() * self.dHead();
    }
    pub inline fn offState(self: Layout, l: usize) usize {
        return self.idx1d(l) * self.D + self.idx2d(l) * self.nHeads() * self.mHead() * self.dHead();
    }
    pub inline fn offS2dWin(self: Layout) usize {
        return self.offState(self.L);
    }
    pub inline fn stateFloats(self: Layout) usize {
        return self.offS2dWin() + 6;
    }
};

fn jsonStr(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    return switch (obj.get(key) orelse return error.InvalidSafetensorsHeader) {
        .string => |s| s,
        else => error.InvalidSafetensorsHeader,
    };
}

fn jsonU64(v: std.json.Value) !u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.InvalidSafetensorsHeader,
        else => error.InvalidSafetensorsHeader,
    };
}

fn metaInt(comptime T: type, meta: std.json.ObjectMap, key: []const u8) !T {
    return std.fmt.parseInt(T, try jsonStr(meta, key), 10) catch return error.InvalidSafetensorsHeader;
}

fn jsonObj(obj: std.json.ObjectMap, key: []const u8) !std.json.ObjectMap {
    return switch (obj.get(key) orelse return error.MissingTensor) {
        .object => |o| o,
        else => error.InvalidSafetensorsHeader,
    };
}

fn jsonArr(obj: std.json.ObjectMap, key: []const u8) ![]const std.json.Value {
    return switch (obj.get(key) orelse return error.InvalidSafetensorsHeader) {
        .array => |a| a.items,
        else => error.InvalidSafetensorsHeader,
    };
}

fn parseHeaderObject(root_obj: std.json.ObjectMap) !Header {
    const meta = jsonObj(root_obj, "__metadata__") catch return error.InvalidSafetensorsHeader;
    if (!std.mem.eql(u8, try jsonStr(meta, "arch"), ARCH)) return error.BadCheckpointMagic;
    const ver = try metaInt(u32, meta, "version");
    if (ver != VERSION) return error.UnsupportedCheckpointVersion;
    const D = try metaInt(u32, meta, "D");
    const L = try metaInt(u32, meta, "L");
    const M = try metaInt(u32, meta, "M");
    const opt_step: u64 = if (meta.get("opt_step") != null) try metaInt(u64, meta, "opt_step") else 0;
    return .{ .version = ver, .D = D, .L = L, .M = M, .opt_step = opt_step, .n_total = Layout.compute(D, L, M).n_total };
}

fn readJsonHeader(gpa: std.mem.Allocator, io: std.Io, file: std.Io.File, r: *std.Io.File.Reader) !struct {
    parsed: std.json.Parsed(std.json.Value),
    data_base: u64,
    payload_size: u64,
} {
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
    const entry = try jsonObj(root_obj, name);
    if (!std.mem.eql(u8, try jsonStr(entry, "dtype"), "F32")) return error.UnsupportedDtype;
    const shape_arr = try jsonArr(entry, "shape");
    if (shape_arr.len != expected_shape.len) return error.CkptShapeMismatch;
    for (shape_arr, expected_shape) |sv, exp| if ((try jsonU64(sv)) != exp) return error.CkptShapeMismatch;
    const offs = try jsonArr(entry, "data_offsets");
    if (offs.len != 2) return error.InvalidSafetensorsHeader;
    const start = try jsonU64(offs[0]);
    const end = try jsonU64(offs[1]);
    if (end < start or end > payload_size or (end - start) != @as(u64, @intCast(dst.len * @sizeOf(f32)))) return error.CkptShapeMismatch;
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

    try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, "embed", &.{ 256, lay.D }, W[lay.offE()..][0 .. 256 * lay.D]);
    var nb: [64]u8 = undefined;
    for (0..lay.L) |l| {
        const rows = lay.wInRows(l);
        const dd = lay.D * lay.D;
        try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, fmtName(&nb, "layers.{d}.W_in", l), &.{ rows, lay.D }, W[lay.offWIn(l)..][0 .. rows * lay.D]);
        inline for (.{ .{ "layers.{d}.W_out", lay.offWOut(l) }, .{ "layers.{d}.W_gate", lay.offWGate(l) }, .{ "layers.{d}.W_up", lay.offWUp(l) }, .{ "layers.{d}.W_down", lay.offWDown(l) } }) |spec| {
            try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, fmtName(&nb, spec[0], l), &.{ lay.D, lay.D }, W[spec[1]..][0..dd]);
        }
        try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, fmtName(&nb, "layers.{d}.b_g", l), &.{lay.D}, W[lay.offBG(l)..][0..lay.D]);
    }
    for (0..2 * lay.L) |k| try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, fmtName(&nb, "hc.{d}.b_hc", k), &.{16}, W[lay.offBHc(k)..][0..16]);
    for (0..lay.nSparse2d()) |s| {
        try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, fmtName(&nb, "s2d.{d}.W_sq", s), &.{ lay.d_s, lay.D }, W[lay.offWSq(s)..][0 .. lay.d_s * lay.D]);
        try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, fmtName(&nb, "s2d.{d}.W_so", s), &.{ lay.d_s, lay.D }, W[lay.offWSo(s)..][0 .. lay.d_s * lay.D]);
        try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, fmtName(&nb, "s2d.{d}.M_s", s), &.{ lay.s_rows, 2 * lay.d_s }, W[lay.offMS(s)..][0 .. lay.s_rows * 2 * lay.d_s]);
    }
    if (!zero_h and root_obj.get("h_init") != null) {
        try readTensorF32(root_obj, &r, jh.data_base, jh.payload_size, "h_init", &.{lay.stateFloats()}, h_init);
    }
    return .{ .lay = lay, .opt_step = hdr.opt_step, .W = W, .h_init = h_init };
}

fn appendTensorHdr(gpa: std.mem.Allocator, hdr: *std.ArrayList(u8), name: []const u8, shape: []const usize, elem_off: usize) !void {
    var count: usize = 1;
    for (shape) |d| count *= d;
    const b0 = elem_off * @sizeOf(f32);
    const b1 = b0 + count * @sizeOf(f32);
    try hdr.print(gpa, ",\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{name});
    for (shape, 0..) |d, i| try hdr.print(gpa, "{s}{d}", .{ if (i == 0) "" else ",", d });
    try hdr.print(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ b0, b1 });
}

fn fmtName(buf: *[64]u8, comptime fmt: []const u8, idx: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
}

pub fn saveWeights(gpa: std.mem.Allocator, io: std.Io, path: []const u8, lay: Layout, opt_step: u64, W: []const f32, h_init: ?[]const f32) !void {
    std.debug.assert(W.len == lay.n_total);
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(gpa);
    var nb: [64]u8 = undefined;

    try hdr.print(gpa, "{{\"__metadata__\":{{\"arch\":\"{s}\",\"version\":\"{d}\",\"D\":\"{d}\",\"L\":\"{d}\",\"M\":\"{d}\",\"opt_step\":\"{d}\"}}", .{
        ARCH, VERSION, lay.D, lay.L, lay.M, opt_step,
    });
    try appendTensorHdr(gpa, &hdr, "embed", &.{ 256, lay.D }, lay.offE());
    for (0..lay.L) |l| {
        try appendTensorHdr(gpa, &hdr, fmtName(&nb, "layers.{d}.W_in", l), &.{ lay.wInRows(l), lay.D }, lay.offWIn(l));
        inline for (.{ .{ "layers.{d}.W_out", lay.offWOut(l) }, .{ "layers.{d}.W_gate", lay.offWGate(l) }, .{ "layers.{d}.W_up", lay.offWUp(l) }, .{ "layers.{d}.W_down", lay.offWDown(l) } }) |spec| {
            try appendTensorHdr(gpa, &hdr, fmtName(&nb, spec[0], l), &.{ lay.D, lay.D }, spec[1]);
        }
        try appendTensorHdr(gpa, &hdr, fmtName(&nb, "layers.{d}.b_g", l), &.{lay.D}, lay.offBG(l));
    }
    for (0..2 * lay.L) |k| try appendTensorHdr(gpa, &hdr, fmtName(&nb, "hc.{d}.b_hc", k), &.{16}, lay.offBHc(k));
    for (0..lay.nSparse2d()) |s| {
        try appendTensorHdr(gpa, &hdr, fmtName(&nb, "s2d.{d}.W_sq", s), &.{ lay.d_s, lay.D }, lay.offWSq(s));
        try appendTensorHdr(gpa, &hdr, fmtName(&nb, "s2d.{d}.W_so", s), &.{ lay.d_s, lay.D }, lay.offWSo(s));
        try appendTensorHdr(gpa, &hdr, fmtName(&nb, "s2d.{d}.M_s", s), &.{ lay.s_rows, 2 * lay.d_s }, lay.offMS(s));
    }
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
