const std = @import("std");

fn pathExists(io: std.Io, p: []const u8) bool {
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const io = b.graph.io;

    const cuda_dir_opt = b.option([]const u8, "cuda-dir", "CUDA directory containing ptxas / libcublas") orelse
        b.graph.environ_map.get("CUDA_HOME") orelse
        b.graph.environ_map.get("CUDA_PATH");
    const ptxas_user = b.option([]const u8, "ptxas", "Explicit path to ptxas binary");
    const cublas_dir_user = b.option([]const u8, "cublas-dir", "Explicit directory containing libcublas");
    const cublas_so_user = b.option([]const u8, "cublas-so", "Explicit libcublas filename (e.g. libcublas.so.13)");
    const gpu_arch = b.option([]const u8, "gpu-arch", "NVIDIA SM architecture (default: sm_120a; use sm_86 for RTX 3060)") orelse "sm_120a";

    var found_ptxas: ?[]const u8 = ptxas_user;
    if (found_ptxas == null) {
        const fixed = [_][]const u8{ "/usr/local/cuda/bin/ptxas", "/opt/cuda/bin/ptxas", "/usr/bin/ptxas", b.root.joinString(b.allocator, "vendor/cuda/ptxas") catch @panic("OOM") };
        const extra: [2]?[]const u8 = if (cuda_dir_opt) |cd| .{ b.fmt("{s}/bin/ptxas", .{cd}), b.fmt("{s}/ptxas", .{cd}) } else .{ null, null };
        for (extra) |mc| if (mc) |cand| if (pathExists(io, cand)) {
            found_ptxas = std.Io.Dir.cwd().realPathFileAlloc(io, cand, b.allocator) catch cand;
            break;
        };
        if (found_ptxas == null) for (fixed) |cand| if (pathExists(io, cand)) {
            found_ptxas = std.Io.Dir.cwd().realPathFileAlloc(io, cand, b.allocator) catch cand;
            break;
        };
    }

    var found_cublas_dir: ?[]const u8 = cublas_dir_user;
    var found_cublas_so: ?[]const u8 = cublas_so_user;
    const sonames = [_][]const u8{ "libcublas.so", "libcublas.so.13", "libcublas.so.12", "libcublas.so.11" };
    if (found_cublas_dir == null) {
        const fixed_dirs = [_][]const u8{ "/usr/local/cuda/lib64", "/opt/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", b.root.joinString(b.allocator, "vendor/cuda") catch @panic("OOM") };
        const extra_dirs: [4]?[]const u8 = if (cuda_dir_opt) |cd| .{ b.fmt("{s}/lib64", .{cd}), b.fmt("{s}/lib/x86_64-linux-gnu", .{cd}), b.fmt("{s}/lib", .{cd}), cd } else .{ null, null, null, null };
        const probeDir = struct {
            fn go(bi: *std.Build, ioi: std.Io, dir: []const u8, sns: []const []const u8, out_dir: *?[]const u8, out_so: *?[]const u8) bool {
                for (sns) |so| if (pathExists(ioi, bi.fmt("{s}/{s}", .{ dir, so }))) {
                    out_dir.* = std.Io.Dir.cwd().realPathFileAlloc(ioi, dir, bi.allocator) catch dir;
                    if (out_so.* == null) out_so.* = so;
                    return true;
                };
                return false;
            }
        }.go;
        for (extra_dirs) |md| if (md) |dir| if (probeDir(b, io, dir, &sonames, &found_cublas_dir, &found_cublas_so)) break;
        if (found_cublas_dir == null) for (fixed_dirs) |dir| if (probeDir(b, io, dir, &sonames, &found_cublas_dir, &found_cublas_so)) break;
    } else if (found_cublas_so == null) {
        for (sonames) |so| if (pathExists(io, b.fmt("{s}/{s}", .{ found_cublas_dir.?, so }))) {
            found_cublas_so = so;
            break;
        };
    }

    const enable_cuda = b.option(bool, "cuda", "Enable CUDA GPU engine & PTX/CUBIN build") orelse (found_ptxas != null and found_cublas_dir != null);

    const opts = b.addOptions();
    opts.addOption(bool, "enable_cuda", enable_cuda);

    const mod = b.addModule("qhn", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = enable_cuda,
    });
    mod.addOptions("build_options", opts);

    if (enable_cuda) {
        const ptxas_path = found_ptxas orelse @panic("CUDA enabled but ptxas not found; pass -Dptxas=... or -Dcuda=false");
        const cublas_dir = found_cublas_dir orelse @panic("CUDA enabled but libcublas not found; pass -Dcublas-dir=... or -Dcuda=false");

        const emit_ptx = b.addSystemCommand(&.{ b.graph.zig_exe, "build-obj", "-target", "nvptx64-cuda", "-mcpu", gpu_arch, "-O", "ReleaseFast", "-fno-emit-bin" });
        emit_ptx.addFileArg(b.path("src/kernels.zig"));
        const ptx_file = emit_ptx.addPrefixedOutputFileArg("-femit-asm=", "qhn.ptx");

        const run_ptxas = b.addSystemCommand(&.{ ptxas_path, b.fmt("-arch={s}", .{gpu_arch}), "-O3" });
        run_ptxas.addFileArg(ptx_file);
        run_ptxas.addArg("-o");
        const cubin_file = run_ptxas.addOutputFileArg("qhn.cubin");

        mod.addAnonymousImport("qhn_cubin", .{ .root_source_file = cubin_file });

        for ([_][]const u8{ "/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu" }) |sys_lib| {
            if (pathExists(io, sys_lib)) mod.addLibraryPath(.{ .cwd_relative = sys_lib });
        }
        mod.addLibraryPath(.{ .cwd_relative = cublas_dir });
        mod.addRPath(.{ .cwd_relative = cublas_dir });
        mod.linkSystemLibrary("cuda", .{});
        if (found_cublas_so) |so| {
            if (!std.mem.eql(u8, so, "libcublas.so")) {
                mod.addObjectFile(.{ .cwd_relative = b.fmt("{s}/{s}", .{ cublas_dir, so }) });
            } else {
                mod.linkSystemLibrary("cublas", .{});
            }
        } else {
            mod.linkSystemLibrary("cublas", .{});
        }
    }

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = enable_cuda,
        .imports = &.{.{ .name = "qhn", .module = mod }},
    });
    const exe = b.addExecutable(.{
        .name = "qhn",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const tests = b.addTest(.{
        .root_module = mod,
    });
    const run_tests = b.addRunArtifact(tests);

    const run_verify = b.addRunArtifact(exe);
    run_verify.addArg("verify");

    b.getInstallStep().dependOn(&tests.step);
    b.step("test", "Run canonical Quaternion Householder Network tests").dependOn(&run_tests.step);
    b.step("verify", "Run 4-gate GPU architectural validity suite").dependOn(&run_verify.step);
}
