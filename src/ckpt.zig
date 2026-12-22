//! Zero-dependency `RTRANCKP` v4 checkpoint header, `3:1` (`1D-1D-1D-2D`, `H = 4` split-slot `2D`) layout, and `std.Io` reader/writer.
//! Canonical extension is `.rckpt`; transparently falls back to legacy `.v6ckpt` on read.

const std = @import("std");

pub const MAGIC = "RTRANCKP";
pub const VERSION: u32 = 4;
pub const H_2D: usize = 4;
pub const EXT = ".rckpt";
pub const LEGACY_EXT = ".v6ckpt";

pub const Header = extern struct {
    magic: [8]u8,
    version: u32,
    D: u32,
    L: u32,
    M: u32,
    opt_step: u64,
    n_total: u64,
};

pub fn tierDims(tier: usize) struct { D: usize, L: usize, M: usize } {
    std.debug.assert(tier >= 1);
    const s = tier - 1;
    return .{
        .D = @as(usize, 256) << @intCast(s),
        .L = @as(usize, 4) << @intCast(s),
        .M = @as(usize, 32) << @intCast(s),
    };
}

pub const Layout = struct {
    D: usize,
    L: usize,
    M: usize,
    P: usize,
    base_W_in: usize,
    base_W_out: usize,
    n_decay: usize,
    n_total: usize,

    pub fn compute(D: usize, L: usize, M: usize) Layout {
        return computeEx(D, L, M, true);
    }

    pub fn computeEx(D: usize, L: usize, M: usize, tight_2d: bool) Layout {
        const len_E = 256 * D;
        const m_h: usize = @max(@as(usize, 1), M / H_2D);
        const rows_2d_act: usize = 2 * D + H_2D * (2 * m_h + 5);
        const p_pad: usize = @max(3 * D, ((rows_2d_act + 4 + D - 1) / D) * D);
        const p_tight: usize = 2 * D + ((H_2D * (2 * m_h + 5) + 15) / 16) * 16;
        const P = if (tight_2d) p_tight else p_pad;
        var sum_win: usize = 0;
        for (0..L) |l| {
            sum_win += (if ((l & 3) != 3) 3 * D else P) * D;
        }
        const base_W_in = len_E;
        const base_W_out = base_W_in + sum_win;
        const n_decay = base_W_out + L * D * D;
        const n_total = n_decay + L * D;
        return .{
            .D = D,
            .L = L,
            .M = M,
            .P = P,
            .base_W_in = base_W_in,
            .base_W_out = base_W_out,
            .n_decay = n_decay,
            .n_total = n_total,
        };
    }

    pub fn fromHeader(hdr: Header) !Layout {
        if (!std.mem.eql(u8, &hdr.magic, MAGIC)) return error.BadCheckpointMagic;
        if (hdr.version != VERSION) return error.UnsupportedCheckpointVersion;
        const tight = computeEx(hdr.D, hdr.L, hdr.M, true);
        if (hdr.n_total == tight.n_total) return tight;
        const padded = computeEx(hdr.D, hdr.L, hdr.M, false);
        if (hdr.n_total == padded.n_total) return padded;
        return error.CkptShapeMismatch;
    }

    pub inline fn is1d(_: Layout, l: usize) bool {
        return (l & 3) != 3;
    }
    pub inline fn n1d(self: Layout) usize {
        var c: usize = 0;
        for (0..self.L) |i| if (self.is1d(i)) {
            c += 1;
        };
        return @max(@as(usize, 1), c);
    }
    pub inline fn n2d(self: Layout) usize {
        var c: usize = 0;
        for (0..self.L) |i| if (!self.is1d(i)) {
            c += 1;
        };
        return @max(@as(usize, 1), c);
    }
    pub inline fn idx1d(self: Layout, l: usize) usize {
        var c: usize = 0;
        for (0..l) |i| if (self.is1d(i)) {
            c += 1;
        };
        return c;
    }
    pub inline fn idx2d(self: Layout, l: usize) usize {
        var c: usize = 0;
        for (0..l) |i| if (!self.is1d(i)) {
            c += 1;
        };
        return c;
    }
    pub inline fn mHead(self: Layout) usize {
        return @max(@as(usize, 1), self.M / H_2D);
    }
    pub inline fn dHead(self: Layout) usize {
        return self.D / H_2D;
    }
    pub inline fn wInRows(self: Layout, l: usize) usize {
        return if (self.is1d(l)) 3 * self.D else self.P;
    }
    pub inline fn activeWInRows(self: Layout, l: usize) usize {
        return if (self.is1d(l)) 3 * self.D else 2 * self.D + H_2D * (2 * self.mHead() + 5);
    }
    pub inline fn offE(_: Layout) usize {
        return 0;
    }
    pub inline fn offWIn(self: Layout, l: usize) usize {
        var off = self.base_W_in;
        for (0..l) |i| off += self.wInRows(i) * self.D;
        return off;
    }
    pub inline fn offWOut(self: Layout, l: usize) usize {
        return self.base_W_out + l * self.D * self.D;
    }
    pub inline fn offBG(self: Layout, l: usize) usize {
        return self.n_decay + l * self.D;
    }
    pub inline fn layerStateFloats(self: Layout, l: usize) usize {
        return if (self.is1d(l)) self.D else H_2D * self.mHead() * self.dHead();
    }
    pub inline fn offState(self: Layout, l: usize) usize {
        var off: usize = 0;
        for (0..l) |i| off += self.layerStateFloats(i);
        return off;
    }
    pub inline fn stateFloats(self: Layout) usize {
        return self.offState(self.L);
    }
};

pub fn alternateExtPath(path: []const u8, buf: []u8) ?[]const u8 {
    if (std.mem.endsWith(u8, path, EXT)) {
        return std.fmt.bufPrint(buf, "{s}{s}", .{ path[0 .. path.len - EXT.len], LEGACY_EXT }) catch null;
    }
    if (std.mem.endsWith(u8, path, LEGACY_EXT)) {
        return std.fmt.bufPrint(buf, "{s}{s}", .{ path[0 .. path.len - LEGACY_EXT.len], EXT }) catch null;
    }
    return null;
}

pub fn resolveExistingPath(io: std.Io, path: []const u8, buf: []u8) []const u8 {
    if (std.Io.Dir.cwd().openFile(io, path, .{})) |f| {
        f.close(io);
        return path;
    } else |_| {}
    if (alternateExtPath(path, buf)) |alt| {
        if (std.Io.Dir.cwd().openFile(io, alt, .{})) |f| {
            f.close(io);
            return alt;
        } else |_| {}
    }
    return path;
}

pub fn readHeader(io: std.Io, path: []const u8) !Header {
    var alt_buf: [512]u8 = undefined;
    const use_path = resolveExistingPath(io, path, &alt_buf);
    const file = try std.Io.Dir.cwd().openFile(io, use_path, .{});
    defer file.close(io);
    var hdr: Header = undefined;
    var r = file.reader(io, &.{});
    try r.interface.readSliceAll(std.mem.asBytes(&hdr));
    if (!std.mem.eql(u8, &hdr.magic, MAGIC)) return error.BadCheckpointMagic;
    if (hdr.version != VERSION) return error.UnsupportedCheckpointVersion;
    return hdr;
}

pub const LoadedCkpt = struct {
    lay: Layout,
    opt_step: u64,
    W: []f32,
    h_init: []f32,
};

pub fn loadWeights(gpa: std.mem.Allocator, io: std.Io, path: []const u8, zero_h: bool) !LoadedCkpt {
    var alt_buf: [512]u8 = undefined;
    const use_path = resolveExistingPath(io, path, &alt_buf);
    const file = try std.Io.Dir.cwd().openFile(io, use_path, .{});
    defer file.close(io);

    var hdr: Header = undefined;
    var r = file.reader(io, &.{});
    try r.interface.readSliceAll(std.mem.asBytes(&hdr));
    const lay = try Layout.fromHeader(hdr);

    const W = try gpa.alloc(f32, lay.n_total);
    errdefer gpa.free(W);
    try r.interface.readSliceAll(std.mem.sliceAsBytes(W));

    const h_init = try gpa.alloc(f32, lay.stateFloats());
    errdefer gpa.free(h_init);
    @memset(h_init, 0.0);

    if (!zero_h) {
        const fsize = (try file.stat(io)).size;
        const w_bytes: u64 = @intCast(lay.n_total * @sizeOf(f32));
        const st_bytes: u64 = @intCast(h_init.len * @sizeOf(f32));
        if (fsize >= @sizeOf(Header) + w_bytes + st_bytes) {
            try r.seekTo(fsize - st_bytes);
            try r.interface.readSliceAll(std.mem.sliceAsBytes(h_init));
        }
    }
    return .{ .lay = lay, .opt_step = hdr.opt_step, .W = W, .h_init = h_init };
}

pub fn saveWeights(io: std.Io, path: []const u8, lay: Layout, opt_step: u64, W: []const f32, h_init: ?[]const f32) !void {
    std.debug.assert(W.len == lay.n_total);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var w = file.writer(io, &buf);
    const hdr = Header{
        .magic = MAGIC.*,
        .version = VERSION,
        .D = @intCast(lay.D),
        .L = @intCast(lay.L),
        .M = @intCast(lay.M),
        .opt_step = opt_step,
        .n_total = lay.n_total,
    };
    try w.interface.writeAll(std.mem.asBytes(&hdr));
    try w.interface.writeAll(std.mem.sliceAsBytes(W));
    if (h_init) |h| {
        std.debug.assert(h.len == lay.stateFloats());
        try w.interface.writeAll(std.mem.sliceAsBytes(h));
    }
    try w.interface.flush();
}
