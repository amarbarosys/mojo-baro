"""NVIDIA sm_86 bring-up smoke (PASS 1-4 prep).

Build (CPU-only, no GPU needed):
  ./.venv/bin/mojo build tests/test_cuda_smoke.mojo -I . -I kernels -I serve \\
    --target-accelerator sm_86 -o .work/sm86-probe/test_cuda_smoke-sm86

Run on real RTX A4000 (sm_86):
  BARO_CUDART_LIB=/usr/lib/x86_64-linux-gnu/libcudart.so \\
  BARO_CUBLAS_LIB=/usr/lib/x86_64-linux-gnu/libcublas.so \\
  ./.work/sm86-probe/test_cuda_smoke-sm86

Falsifiers (must fail non-zero):
  BARO_CUDART_LIB=/nonexistent/libcudart.so ./.work/sm86-probe/test_cuda_smoke-sm86
  BARO_CUDA_SMOKE_MUTANT=1 ... ./.work/sm86-probe/test_cuda_smoke-sm86
"""
from std.math import ceildiv
from std.os import getenv
from std.sys import has_accelerator
from std.sys.info import is_nvidia_gpu
from std.ffi import OwnedDLHandle

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext, DeviceAttribute

from arch import sdot4, sudot4
from gpu_rt import RT_CUDA, rt_lib, rt_name, rt_flags

comptime i32 = DType.int32
comptime f32 = DType.float32
comptime IP = MutPointer[Scalar[i32], MutAnyOrigin]
comptime FP = MutPointer[Scalar[f32], MutAnyOrigin]
comptime N = 4096
comptime T = 256


def dot_kernel(a: IP, b: IP, c: IP, o: IP):
    var i = Int(block_idx.x) * T + Int(thread_idx.x)
    if i < N:
        var x = a[unsafe_offset=i]
        var y = b[unsafe_offset=i]
        var z = c[unsafe_offset=i]
        o[unsafe_offset=5 * i] = sdot4(x, y, z, False)
        o[unsafe_offset=5 * i + 1] = sudot4(True, x, True, y, z, False)
        o[unsafe_offset=5 * i + 2] = sudot4(True, x, False, y, z, False)
        o[unsafe_offset=5 * i + 3] = sudot4(False, x, True, y, z, False)
        o[unsafe_offset=5 * i + 4] = sudot4(False, x, False, y, z, False)


def want_of(a: Int32, sa: Bool, b: Int32, sb: Bool, c: Int32) -> Int32:
    var r = c
    for k in range(4):
        var x = (a >> Int32(8 * k)) & Int32(0xFF)
        var y = (b >> Int32(8 * k)) & Int32(0xFF)
        if sa and x >= 128:
            x -= 256
        if sb and y >= 128:
            y -= 256
        r += x * y
    return r


def check_i32(name: String, got: Int32, want: Int32) raises:
    if got != want:
        raise Error("FAIL " + name + ": got " + String(got) + " want " + String(want))


def check_f32(name: String, got: Float32, want: Float64, tol: Float64) raises:
    var d = Float64(got) - want
    if d < 0:
        d = -d
    if d > tol:
        raise Error("FAIL " + name + ": got " + String(got) + " want " + String(want) + " tol " + String(tol))


def main() raises:
    comptime assert RT_CUDA, "test_cuda_smoke: build with --target-accelerator sm_86"
    comptime assert has_accelerator(), "test_cuda_smoke: requires a GPU"

    var mutant = getenv("BARO_CUDA_SMOKE_MUTANT", "0") == "1"

    # PASS 1: device receipt
    var ctx = DeviceContext()
    var api = ctx.api()
    var name = ctx.name()
    var cc = ctx.compute_capability()
    var sms = ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
    var l2 = ctx.get_attribute(DeviceAttribute.L2_CACHE_SIZE)
    var mem = ctx.get_memory_info()
    print("PASS1 api:", api)
    print("PASS1 name:", name)
    print("PASS1 cc:", String(cc[0]) + "." + String(cc[1]))
    print("PASS1 sms:", sms)
    print("PASS1 l2_bytes:", l2)
    print("PASS1 vram_free:", mem[0], "vram_total:", mem[1])
    if api != "cuda":
        raise Error("FAIL PASS1: expected cuda api, got " + api)
    if cc[0] < 8:
        raise Error("FAIL PASS1: expected compute capability >= 8.x, got " + String(cc[0]) + "." + String(cc[1]))

    # PASS 2: cudart runtime smoke via BARO_CUDART_LIB
    var cudart = rt_lib()
    print("PASS2 cudart loaded via BARO_CUDART_LIB:", getenv("BARO_CUDART_LIB", "libcudart.so"))
    var ver: Int32 = 0
    var rc = cudart.get_function[Int32]("cudaRuntimeGetVersion")(UnsafePointer(to=ver))
    if rc != 0:
        raise Error("FAIL PASS2: cudaRuntimeGetVersion rc=" + String(rc))
    print("PASS2 cudaRuntimeGetVersion:", ver)

    # cudaMalloc / cudaFree + cudaMemcpy roundtrip
    var dev: UInt64 = 0
    rc = cudart.get_function[Int32](rt_name("hipMalloc"))(UnsafePointer(to=dev), Int(4096))
    if rc != 0 or dev == 0:
        raise Error("FAIL PASS2: cudaMalloc rc=" + String(rc))
    var hsrc = List[UInt8](capacity=16)
    var hdst = List[UInt8](capacity=16)
    for i in range(16):
        hsrc.append(UInt8(i + 1))
        hdst.append(UInt8(0))
    rc = cudart.get_function[Int32]("cudaMemcpy")(dev, hsrc.unsafe_ptr(), Int(16), Int32(1))  # H2D
    if rc != 0:
        _ = cudart.get_function[Int32](rt_name("hipFree"))(dev)
        raise Error("FAIL PASS2: cudaMemcpy H2D rc=" + String(rc))
    rc = cudart.get_function[Int32]("cudaMemcpy")(hdst.unsafe_ptr(), dev, Int(16), Int32(2))  # D2H
    if rc != 0:
        _ = cudart.get_function[Int32](rt_name("hipFree"))(dev)
        raise Error("FAIL PASS2: cudaMemcpy D2H rc=" + String(rc))
    for i in range(16):
        if hdst[i] != hsrc[i]:
            _ = cudart.get_function[Int32](rt_name("hipFree"))(dev)
            raise Error("FAIL PASS2: memcpy roundtrip mismatch at " + String(i))
    rc = cudart.get_function[Int32](rt_name("hipFree"))(dev)
    if rc != 0:
        raise Error("FAIL PASS2: cudaFree rc=" + String(rc))
    print("PASS2 malloc/copy/free OK")

    # PASS 4: Mojo dot vs CPU reference (int8 dp4a + f32 sum path via want_of)
    var a_h = ctx.enqueue_create_host_buffer[i32](N)
    var b_h = ctx.enqueue_create_host_buffer[i32](N)
    var c_h = ctx.enqueue_create_host_buffer[i32](N)
    var o_h = ctx.enqueue_create_host_buffer[i32](5 * N)
    var a_d = ctx.enqueue_create_buffer[i32](N)
    var b_d = ctx.enqueue_create_buffer[i32](N)
    var c_d = ctx.enqueue_create_buffer[i32](N)
    var o_d = ctx.enqueue_create_buffer[i32](5 * N)
    ctx.synchronize()
    var s = UInt32(20261116)
    for i in range(N):
        s = s * 1664525 + 1013904223
        a_h[i] = Int32(Int(s))
        s = s * 1664525 + 1013904223
        b_h[i] = Int32(Int(s))
        s = s * 1664525 + 1013904223
        c_h[i] = Int32(Int(s >> 12)) - Int32(1 << 19)
    a_h[0] = Int32(-1)
    b_h[0] = Int32(-1)
    a_h[1] = Int32(0x7F7F7F7F)
    b_h[1] = Int32(Int(UInt32(0x80808080)))
    if mutant:
        a_h[0] = Int32(0)  # planted mutant: breaks signed-signed dot
    ctx.enqueue_copy(dst_buf=a_d, src_buf=a_h)
    ctx.enqueue_copy(dst_buf=b_d, src_buf=b_h)
    ctx.enqueue_copy(dst_buf=c_d, src_buf=c_h)
    ctx.enqueue_function[dot_kernel](
        a_d.unsafe_ptr(), b_d.unsafe_ptr(), c_d.unsafe_ptr(), o_d.unsafe_ptr(),
        grid_dim=ceildiv(N, T), block_dim=T,
    )
    ctx.enqueue_copy(dst_buf=o_h, src_buf=o_d)
    ctx.synchronize()
    var bad = 0
    for i in range(N):
        comptime for v in range(5):
            var want = want_of(a_h[i], v < 3, b_h[i], v != 2 and v != 4, c_h[i])
            var got = o_h[5 * i + v]
            if got != want:
                if bad < 5:
                    print("MISMATCH i", i, "variant", v, "got", got, "want", want)
                bad += 1
    if bad:
        raise Error("FAIL PASS4: arch dot mismatch: " + String(bad) + " of " + String(5 * N))
    print("PASS4 ARCH DOT OK", 5 * N, "dot4 results match CPU reference")

    # PASS 3 (optional cuBLAS): handle open/close smoke only.
    # Full GemmEx dot reference is UNVERIFIED here (ABI varies by host/toolkit path).
    var cublas_name = getenv("BARO_CUBLAS_LIB", "libcublas.so")
    try:
        var cublas = OwnedDLHandle(cublas_name)
        var handle: UInt64 = 0
        rc = cublas.get_function[Int32]("cublasCreate_v2")(UnsafePointer(to=handle))
        if rc != 0 or handle == 0:
            raise Error("cublasCreate_v2 rc=" + String(rc))
        print("PASS3 cublasCreate_v2 OK handle loaded from:", cublas_name)
        _ = cublas.get_function[Int32]("cublasDestroy_v2")(handle)
        print("PASS3 PARTIAL: cublas handle open/close OK; GemmEx dot ref still UNVERIFIED")
    except e:
        print("PASS3 UNVERIFIED: cublas not exercised:", String(e))

    print("CUDA_SMOKE OK (PASS1,2,4 verified; PASS3 partial)")
