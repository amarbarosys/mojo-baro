"""A minimal io_uring read queue (lane moe-paging P3): many O_DIRECT expert reads in flight from one thread.

glibc has no io_uring wrappers, so this calls syscall(2) with the kernel ABI offsets (linux/io_uring.h, stable
since 5.1; single-mmap rings need 5.4). No SQPOLL: `enter` hands the queued reads to the kernel and returns at
once (min 0) or after `min` completions. The caller owns the buffers and keeps them alive and unmoved until the
completion is reaped.

    ring.read(fd, addr, nbytes, file_off, tag)   queue one read
    ring.enter(0)                                submit, do not wait
    ring.enter(1); n = ring.reap(tags, res)      wait for one or more, collect (tag, bytes read or -errno)
"""
from std.ffi import external_call

comptime NR_SETUP = 425
comptime NR_ENTER = 426
comptime OP_READ = 22
comptime R32 = MutPointer[Scalar[DType.uint32], MutAnyOrigin]
comptime R64 = MutPointer[Scalar[DType.uint64], MutAnyOrigin]


def _ld32(a: Int) -> Int:
    return Int(R32(unsafe_from_address=a).unsafe_load[volatile=True]())


def _st32(a: Int, v: Int):
    R32(unsafe_from_address=a)[0] = UInt32(v)


def _st64(a: Int, v: Int):
    R64(unsafe_from_address=a)[0] = UInt64(v)


def _ld64(a: Int) -> Int:
    return Int(R64(unsafe_from_address=a)[0])


def xr_pages(nbytes: Int) raises -> Int:
    """Anonymous page-aligned memory (O_DIRECT buffers)."""
    var a = external_call["mmap", Int](Int(0), nbytes, Int32(3), Int32(0x22), Int32(-1), Int64(0))
    if a == -1:
        raise Error("xring: mmap of " + String(nbytes) + " bytes failed")
    return a


struct XRing(Movable):
    var fd: Int
    var entries: Int
    var sqes: Int
    var mask: Int
    var cmask: Int
    var a_sqtail: Int
    var a_sqarr: Int
    var a_cqhead: Int
    var a_cqtail: Int
    var a_cqes: Int
    var tail: Int
    var queued: Int
    var inflight: Int

    def __init__(out self, entries: Int) raises:
        var pb = List[UInt64](length=16, fill=0)
        var pa = Int(pb.unsafe_ptr())
        self.fd = external_call["syscall", Int](Int(NR_SETUP), entries, pa, 0, 0, 0, 0)  # one call shape for both syscalls
        if self.fd < 0:
            raise Error("xring: io_uring_setup failed (kernel without io_uring, or it is disabled by sysctl)")
        var sqn = _ld32(pa)
        var cqn = _ld32(pa + 4)
        if _ld32(pa + 20) & 1 == 0:
            raise Error("xring: kernel lacks IORING_FEAT_SINGLE_MMAP")
        var size = max(_ld32(pa + 64) + sqn * 4, _ld32(pa + 100) + cqn * 16)
        var ring = external_call["mmap", Int](Int(0), size, Int32(3), Int32(0x8001), Int32(self.fd), Int64(0))
        self.sqes = external_call["mmap", Int](Int(0), sqn * 64, Int32(3), Int32(0x8001), Int32(self.fd), Int64(0x10000000))
        if ring == -1 or self.sqes == -1:
            raise Error("xring: mmap of the rings failed")
        self.entries = sqn
        self.mask = _ld32(ring + _ld32(pa + 48))
        self.cmask = _ld32(ring + _ld32(pa + 88))
        self.a_sqtail = ring + _ld32(pa + 44)
        self.a_sqarr = ring + _ld32(pa + 64)
        self.a_cqhead = ring + _ld32(pa + 80)
        self.a_cqtail = ring + _ld32(pa + 84)
        self.a_cqes = ring + _ld32(pa + 100)
        self.tail = _ld32(self.a_sqtail)
        self.queued = 0
        self.inflight = 0
        _ = pb[0]

    def room(self) -> Int:
        return self.entries - self.queued - self.inflight

    def read(mut self, fd: Int, addr: Int, nbytes: Int, off: Int, tag: Int) raises:
        if self.room() < 1:
            raise Error("xring: more than " + String(self.entries) + " reads in flight")
        var i = self.tail & self.mask
        var s = self.sqes + 64 * i
        _ = external_call["memset", Int](s, Int32(0), 64)
        _st32(s, OP_READ)
        _st32(s + 4, fd)
        _st64(s + 8, off)
        _st64(s + 16, addr)
        _st32(s + 24, nbytes)
        _st64(s + 32, tag)
        _st32(self.a_sqarr + 4 * i, i)
        self.tail += 1
        _st32(self.a_sqtail, self.tail)
        self.queued += 1

    def enter(mut self, min: Int) raises:
        """Submits the queued reads; waits for `min` completions when min > 0."""
        for _ in range(64):
            var r = external_call["syscall", Int](Int(NR_ENTER), self.fd, self.queued, min, 1 if min > 0 else 0, 0, 0)
            if r >= 0:
                self.queued -= r
                self.inflight += r
                if self.queued == 0:
                    return
        raise Error("xring: io_uring_enter keeps failing")

    def reap(mut self, mut tags: List[Int], mut res: List[Int]) -> Int:
        """Appends (tag, result) of every finished read; returns how many."""
        var head = _ld32(self.a_cqhead)
        var tail = _ld32(self.a_cqtail)
        var n = 0
        while head != tail:
            var c = self.a_cqes + 16 * (head & self.cmask)
            tags.append(_ld64(c))
            var r = _ld32(c + 8)
            res.append(r - (1 << 32) if r >= (1 << 31) else r)
            head = (head + 1) & 0xFFFFFFFF
            n += 1
        _st32(self.a_cqhead, head)
        self.inflight -= n
        return n

    def drain(mut self, mut tags: List[Int], mut res: List[Int]) raises:
        """Waits until nothing is queued or in flight."""
        while self.queued + self.inflight > 0:
            self.enter(1)
            _ = self.reap(tags, res)
