//! Minimal bare-metal NVIDIA CUDA Driver (`libcuda`) & `cuBLAS` bindings.
//! Zero `cuBLASLt`, zero `FP8`/`NVFP4` bloat, zero Python.

const std = @import("std");

pub const CUresult = c_int;
pub const CUdevice = c_int;
pub const CUcontext = ?*anyopaque;
pub const CUmodule = ?*anyopaque;
pub const CUfunction = ?*anyopaque;
pub const CUstream = ?*anyopaque;
pub const CUevent = ?*anyopaque;
pub const CUgraph = ?*anyopaque;
pub const CUgraphExec = ?*anyopaque;
pub const CUdeviceptr = u64;
pub const cublasHandle_t = ?*anyopaque;
pub const cublasStatus_t = c_int;

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_16BF: c_int = 14;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_COMPUTE_16F: c_int = 64;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_COMPUTE_32F_FAST_16BF: c_int = 75;
pub const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

pub const CUaccessPolicyWindow = extern struct {
    base_ptr: ?*anyopaque = null,
    num_bytes: usize = 0,
    hitRatio: f32 = 1.0,
    hitProp: c_int = CU_ACCESS_PROPERTY_PERSISTING,
    missProp: c_int = CU_ACCESS_PROPERTY_STREAMING,
};

pub const CUstreamAttrValue = extern union {
    accessPolicyWindow: CUaccessPolicyWindow,
    pad: [64]u8,
};

pub extern "c" fn cuInit(flags: c_uint) CUresult;
pub extern "c" fn cuDeviceGet(device: *CUdevice, ordinal: c_int) CUresult;
pub extern "c" fn cuDeviceGetName(name: [*]u8, len: c_int, dev: CUdevice) CUresult;
pub extern "c" fn cuDeviceGetAttribute(pi: *c_int, attrib: c_int, dev: CUdevice) CUresult;
pub extern "c" fn cuDevicePrimaryCtxRetain(pctx: *CUcontext, dev: CUdevice) CUresult;
pub extern "c" fn cuCtxSetCurrent(ctx: CUcontext) CUresult;
pub extern "c" fn cuCtxSetLimit(limit: c_int, value: usize) CUresult;
pub extern "c" fn cuCtxSynchronize() CUresult;

pub extern "c" fn cuMemAlloc_v2(dptr: *CUdeviceptr, bytesize: usize) CUresult;
pub extern "c" fn cuMemFree_v2(dptr: CUdeviceptr) CUresult;
pub extern "c" fn cuMemGetInfo_v2(free: *usize, total: *usize) CUresult;
pub extern "c" fn cuMemAllocHost_v2(pp: *?*anyopaque, bytesize: usize) CUresult;
pub extern "c" fn cuMemFreeHost(p: ?*anyopaque) CUresult;

pub extern "c" fn cuMemcpyHtoD_v2(dstDevice: CUdeviceptr, srcHost: *const anyopaque, ByteCount: usize) CUresult;
pub extern "c" fn cuMemcpyDtoH_v2(dstHost: *anyopaque, srcDevice: CUdeviceptr, ByteCount: usize) CUresult;
pub extern "c" fn cuMemcpyDtoD_v2(dstDevice: CUdeviceptr, srcDevice: CUdeviceptr, ByteCount: usize) CUresult;
pub extern "c" fn cuMemcpyHtoDAsync_v2(dstDevice: CUdeviceptr, srcHost: *const anyopaque, ByteCount: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemcpyDtoHAsync_v2(dstHost: *anyopaque, srcDevice: CUdeviceptr, ByteCount: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemcpyDtoDAsync_v2(dstDevice: CUdeviceptr, srcDevice: CUdeviceptr, ByteCount: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemsetD8Async(dstDevice: CUdeviceptr, uc: u8, N: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemsetD32Async(dstDevice: CUdeviceptr, ui: u32, N: usize, hStream: CUstream) CUresult;

pub extern "c" fn cuModuleLoadData(module: *CUmodule, image: *const anyopaque) CUresult;
pub extern "c" fn cuModuleGetFunction(hfunc: *CUfunction, hmod: CUmodule, name: [*:0]const u8) CUresult;
pub extern "c" fn cuLaunchKernel(
    f: CUfunction,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    hStream: CUstream,
    kernelParams: ?[*]*anyopaque,
    extra: ?[*]*anyopaque,
) CUresult;

pub extern "c" fn cuStreamCreate(phStream: *CUstream, Flags: c_uint) CUresult;
pub extern "c" fn cuStreamDestroy_v2(hStream: CUstream) CUresult;
pub extern "c" fn cuStreamSynchronize(hStream: CUstream) CUresult;
pub extern "c" fn cuStreamSetAttribute(hStream: CUstream, attr: c_int, value: *const CUstreamAttrValue) CUresult;
pub extern "c" fn cuStreamBeginCapture_v2(hStream: CUstream, mode: c_int) CUresult;
pub extern "c" fn cuStreamEndCapture(hStream: CUstream, phGraph: *CUgraph) CUresult;

pub extern "c" fn cuEventCreate(phEvent: *CUevent, Flags: c_uint) CUresult;
pub extern "c" fn cuEventDestroy_v2(hEvent: CUevent) CUresult;
pub extern "c" fn cuEventRecord(hEvent: CUevent, hStream: CUstream) CUresult;
pub extern "c" fn cuEventSynchronize(hEvent: CUevent) CUresult;
pub extern "c" fn cuEventElapsedTime(pMilliseconds: *f32, hStart: CUevent, hEnd: CUevent) CUresult;

pub extern "c" fn cuGraphInstantiateWithFlags(phGraphExec: *CUgraphExec, hGraph: CUgraph, flags: u64) CUresult;
pub extern "c" fn cuGraphLaunch(hGraphExec: CUgraphExec, hStream: CUstream) CUresult;
pub extern "c" fn cuGraphDestroy(hGraph: CUgraph) CUresult;
pub extern "c" fn cuGraphExecDestroy(hGraphExec: CUgraphExec) CUresult;

pub extern "c" fn cublasCreate_v2(handle: *cublasHandle_t) cublasStatus_t;
pub extern "c" fn cublasDestroy_v2(handle: cublasHandle_t) cublasStatus_t;
pub extern "c" fn cublasSetStream_v2(handle: cublasHandle_t, streamId: CUstream) cublasStatus_t;
pub extern "c" fn cublasSetWorkspace_v2(handle: cublasHandle_t, workspace: ?*anyopaque, workspaceSizeInBytes: usize) cublasStatus_t;
pub extern "c" fn cublasGemmEx(
    handle: cublasHandle_t,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const anyopaque,
    A: CUdeviceptr,
    Atype: c_int,
    lda: c_int,
    B: CUdeviceptr,
    Btype: c_int,
    ldb: c_int,
    beta: *const anyopaque,
    C: CUdeviceptr,
    Ctype: c_int,
    ldc: c_int,
    computeType: c_int,
    algo: c_int,
) cublasStatus_t;
pub extern "c" fn cublasGemmStridedBatchedEx(
    handle: cublasHandle_t,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const anyopaque,
    A: CUdeviceptr,
    Atype: c_int,
    lda: c_int,
    strideA: c_longlong,
    B: CUdeviceptr,
    Btype: c_int,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const anyopaque,
    C: CUdeviceptr,
    Ctype: c_int,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
    computeType: c_int,
    algo: c_int,
) cublasStatus_t;

pub inline fn checkCu(rc: c_int, comptime label: []const u8) void {
    if (rc != 0) std.debug.panic("CUDA/cuBLAS error in {s}: rc={d}", .{ label, rc });
}

pub inline fn launch(
    func: CUfunction,
    grid: [3]u32,
    block: u32,
    stream: CUstream,
    args_tuple: anytype,
    comptime label: []const u8,
) void {
    const types = @typeInfo(@TypeOf(args_tuple)).@"struct".field_types;
    var slots: [types.len]u64 = undefined;
    var ptrs: [types.len]*anyopaque = undefined;
    inline for (types, 0..) |T, i| {
        if (T != u32 and T != i32 and T != f32 and T != u64) @compileError("cu.launch requires explicit u32/i32/f32/u64 args");
        const dst: *T = @ptrCast(&slots[i]);
        dst.* = args_tuple[i];
        ptrs[i] = @ptrCast(dst);
    }
    checkCu(cuLaunchKernel(func, grid[0], grid[1], grid[2], block, 1, 1, 0, stream, &ptrs, null), label);
}

pub fn queryDeviceCaps(dev: CUdevice) struct { sm: i32, free_bytes: usize, total_bytes: usize } {
    var maj: c_int = 8;
    var min: c_int = 0;
    _ = cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    _ = cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    var fb: usize = 0;
    var tb: usize = 0;
    _ = cuMemGetInfo_v2(&fb, &tb);
    return .{ .sm = maj * 10 + min, .free_bytes = fb, .total_bytes = tb };
}

/// Row-major `C [M, N] = alpha * opA(A) * opB(B) + beta * C` via column-major identity `C^T = opB(B)^T * opA(A)^T`.
pub inline fn gemmRowMajor(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    typeA: c_int,
    d_B: CUdeviceptr,
    typeB: c_int,
    beta: f32,
    d_C: CUdeviceptr,
    typeC: c_int,
) void {
    var al = alpha;
    var be = beta;
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        &al,
        d_B,
        typeB,
        ldb,
        d_A,
        typeA,
        lda,
        &be,
        d_C,
        typeC,
        ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    if (rc != 0) std.debug.panic("cublasGemmEx failed: rc={d} (M={d}, N={d}, K={d})", .{ rc, m, n, k });
}

inline fn gemmStridedBatchedRowMajorCompute(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    strideA: usize,
    d_B: CUdeviceptr,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    strideC: usize,
    batch_count: u32,
    compute_type: c_int,
    comptime label: []const u8,
) void {
    var al = alpha;
    var be = beta;
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmStridedBatchedEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        @ptrCast(&al),
        d_B,
        CUDA_R_32F,
        ldb,
        @intCast(strideB),
        d_A,
        CUDA_R_32F,
        lda,
        @intCast(strideA),
        @ptrCast(&be),
        d_C,
        CUDA_R_32F,
        ldc,
        @intCast(strideC),
        @intCast(batch_count),
        compute_type,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    checkCu(rc, label);
}

pub inline fn gemmStridedBatchedRowMajor(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    typeA: c_int,
    strideA: usize,
    d_B: CUdeviceptr,
    typeB: c_int,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    typeC: c_int,
    strideC: usize,
    batch_count: u32,
) void {
    var al = alpha;
    var be = beta;
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmStridedBatchedEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        @ptrCast(&al),
        d_B,
        typeB,
        ldb,
        @intCast(strideB),
        d_A,
        typeA,
        lda,
        @intCast(strideA),
        @ptrCast(&be),
        d_C,
        typeC,
        ldc,
        @intCast(strideC),
        @intCast(batch_count),
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    checkCu(rc, "cublasGemmStridedBatchedEx");
}

pub inline fn gemmStridedBatchedRowMajorFP16(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    strideA: usize,
    d_B: CUdeviceptr,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    strideC: usize,
    batch_count: u32,
) void {
    var al: f16 = @floatCast(alpha);
    var be: f16 = @floatCast(beta);
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmStridedBatchedEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        @ptrCast(&al),
        d_B,
        CUDA_R_16F,
        ldb,
        @intCast(strideB),
        d_A,
        CUDA_R_16F,
        lda,
        @intCast(strideA),
        @ptrCast(&be),
        d_C,
        CUDA_R_16F,
        ldc,
        @intCast(strideC),
        @intCast(batch_count),
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    checkCu(rc, "cublasGemmStridedBatchedEx(FP16)");
}

pub inline fn gemmStridedBatchedRowMajorTF32(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    strideA: usize,
    d_B: CUdeviceptr,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    strideC: usize,
    batch_count: u32,
) void {
    gemmStridedBatchedRowMajorCompute(blas, opA_row, opB_row, m, n, k, alpha, d_A, strideA, d_B, strideB, beta, d_C, strideC, batch_count, CUBLAS_COMPUTE_32F_FAST_TF32, "cublasGemmStridedBatchedEx(TF32)");
}

pub inline fn gemmStridedBatchedRowMajorBF16Fast(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    strideA: usize,
    d_B: CUdeviceptr,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    strideC: usize,
    batch_count: u32,
) void {
    gemmStridedBatchedRowMajorCompute(blas, opA_row, opB_row, m, n, k, alpha, d_A, strideA, d_B, strideB, beta, d_C, strideC, batch_count, CUBLAS_COMPUTE_32F_FAST_16BF, "cublasGemmStridedBatchedEx(FAST_16BF)");
}

pub fn pinRegionInL2Sram(dev: CUdevice, stream: CUstream, d_base: CUdeviceptr, num_bytes: usize) usize {
    var max_persist_i32: c_int = 0;
    if (cuDeviceGetAttribute(&max_persist_i32, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev) != 0 or max_persist_i32 <= 0) {
        return 0;
    }
    const pin_bytes = @min(num_bytes, @as(usize, @intCast(max_persist_i32)));
    if (pin_bytes == 0) return 0;
    _ = cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, pin_bytes);
    var attr = CUstreamAttrValue{
        .accessPolicyWindow = .{
            .base_ptr = @ptrFromInt(d_base),
            .num_bytes = pin_bytes,
            .hitRatio = 1.0,
            .hitProp = CU_ACCESS_PROPERTY_PERSISTING,
            .missProp = CU_ACCESS_PROPERTY_STREAMING,
        },
    };
    if (cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr) != 0) return 0;
    return pin_bytes;
}

pub const VramArena = struct {
    base: CUdeviceptr = 0,
    capacity: usize = 0,
    offset: usize = 0,

    pub fn init(cap_bytes: usize) VramArena {
        const aligned_cap = (cap_bytes + 255) & ~@as(usize, 255);
        var ptr: CUdeviceptr = 0;
        checkCu(cuMemAlloc_v2(&ptr, aligned_cap), "VramArena.init");
        return .{ .base = ptr, .capacity = aligned_cap, .offset = 0 };
    }

    pub fn deinit(self: *VramArena) void {
        if (self.base != 0) {
            _ = cuMemFree_v2(self.base);
            self.base = 0;
        }
    }

    pub inline fn mark(self: *const VramArena) usize {
        return self.offset;
    }

    pub inline fn resetTo(self: *VramArena, m: usize) void {
        self.offset = m;
    }

    pub inline fn alloc(self: *VramArena, bytes: usize) CUdeviceptr {
        const aligned = (bytes + 255) & ~@as(usize, 255);
        if (self.offset + aligned > self.capacity) {
            std.debug.panic("VramArena OOM: requested {d} B, used {d}/{d} B", .{ aligned, self.offset, self.capacity });
        }
        const out = self.base + self.offset;
        self.offset += aligned;
        return out;
    }
};
