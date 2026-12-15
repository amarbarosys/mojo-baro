"""Host GPU runtime by vendor: HIP (libamdhip64) on AMD builds, the CUDA runtime on NVIDIA builds.

Callers keep HIP names and HIP flag values; `rt_name` translates the names for CUDA.
Host flags live in two different domains and are translated by two different helpers:
`rt_host_alloc_flags` for hipHostMalloc/cudaHostAlloc and `rt_host_register_flags` for
hipHostRegister/cudaHostRegister. Never feed one domain's flags through the other's helper.
The target is fixed at build time by `--target-accelerator` (gfx* -> HIP, sm_* -> CUDA).
Covered: hipMalloc, hipFree, hipHostMalloc, hipHostFree, hipHostRegister, hipHostUnregister,
hipHostGetDevicePointer, hipIpcGetMemHandle, hipIpcCloseMemHandle (same signatures in CUDA)."""
from std.ffi import OwnedDLHandle
from std.os import getenv
from std.sys.info import _accelerator_arch

comptime RT_CUDA = _accelerator_arch().startswith("sm_") or _accelerator_arch().startswith("nvidia")
comptime HIP_COHERENT: UInt32 = 0x40000000


def rt_lib() raises -> OwnedDLHandle:
    comptime if RT_CUDA:
        return OwnedDLHandle(getenv("BARO_CUDART_LIB", "libcudart.so"))
    else:
        return OwnedDLHandle("/opt/rocm/lib/libamdhip64.so")


def rt_name(hip: String) -> String:
    comptime if RT_CUDA:
        if hip == "hipHostMalloc":
            return "cudaHostAlloc"
        if hip == "hipHostFree":
            return "cudaFreeHost"
        return "cuda" + String(hip[byte=3:])
    else:
        return hip


def rt_host_alloc_flags(hip_flags: UInt32) -> UInt32:
    """hipHostMalloc/cudaHostAlloc flags (allocation domain only).

    The low bits are equal in both (Portable=1, Mapped=2, WriteCombined=4).
    HIP additionally has Coherent=0x40000000, which CUDA has no equivalent
    for, so on CUDA builds drop exactly that bit and pass the rest through.
    HIP builds return the flags unchanged."""
    comptime if RT_CUDA:
        return hip_flags & ~HIP_COHERENT
    else:
        return hip_flags


def rt_host_register_flags(hip_flags: UInt32) -> UInt32:
    """hipHostRegister/cudaHostRegister flags (registration domain only).

    The two APIs agree bit for bit here (Portable=1, Mapped=2, IoMemory=4,
    ReadOnly=8 on both HIP and CUDA; note CUDA cudaHostRegisterReadOnly is
    0x08, and 0x04 is IoMemory), so the flags pass through unchanged on
    both vendors. Kept as a separate helper so registration flags can never
    be silently reinterpreted as allocation flags (or vice versa)."""
    return hip_flags
