"""Gpu_rt maps HIP names to CUDA on sm_* builds and leaves them unchanged on gfx* builds,
and translates host flags in their own domains: allocation flags drop only HIP Coherent
on CUDA, registration flags are identical on both (ReadOnly=0x08, Mapped=0x02).
Build twice: --target-accelerator gfx1100 and --target-accelerator sm_86 (no GPU needed to run)."""
from gpu_rt import RT_CUDA, rt_host_alloc_flags, rt_host_register_flags, rt_name


def check(got: String, want: String) raises:
    if got != want:
        raise Error("FAIL gpu_rt: got " + got + " want " + want)


def main() raises:
    var hip: List[String] = ["hipMalloc", "hipFree", "hipHostMalloc", "hipHostFree", "hipHostRegister",
        "hipHostUnregister", "hipHostGetDevicePointer", "hipIpcGetMemHandle", "hipIpcCloseMemHandle"]
    var cuda: List[String] = ["cudaMalloc", "cudaFree", "cudaHostAlloc", "cudaFreeHost", "cudaHostRegister",
        "cudaHostUnregister", "cudaHostGetDevicePointer", "cudaIpcGetMemHandle", "cudaIpcCloseMemHandle"]
    for i in range(9):
        check(rt_name(hip[i]), cuda[i] if RT_CUDA else hip[i])
    # Host allocation flags (hipHostMalloc/cudaHostAlloc): CUDA drops only HIP
    # Coherent (0x40000000); Mapped/WriteCombined low bits pass through on both.
    check(String(rt_host_alloc_flags(UInt32(0x40000002))), "2" if RT_CUDA else String(UInt32(0x40000002)))  # Coherent|Mapped
    check(String(rt_host_alloc_flags(UInt32(0x40000006))), "6" if RT_CUDA else String(UInt32(0x40000006)))  # Coherent|Mapped|WriteCombined
    check(String(rt_host_alloc_flags(UInt32(0x02))), "2")  # Mapped alone, both vendors
    check(String(rt_host_alloc_flags(UInt32(0x04))), "4")  # WriteCombined alone, both vendors
    # Host registration flags (hipHostRegister/cudaHostRegister): identical on
    # both vendors, ReadOnly=0x08 (not 0x04, which is IoMemory) and Mapped=0x02.
    check(String(rt_host_register_flags(UInt32(0x0A))), "10")  # ReadOnly|Mapped -> 0x0A on CUDA and HIP
    check(String(rt_host_register_flags(UInt32(0x02))), "2")  # Mapped alone, both vendors
    check(String(rt_host_register_flags(UInt32(0x08))), "8")  # ReadOnly alone, both vendors
    check(String(rt_host_register_flags(UInt32(0x04))), "4")  # IoMemory, both vendors (not ReadOnly)
    print("GPU_RT OK", "cuda" if RT_CUDA else "hip")
