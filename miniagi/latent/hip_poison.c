// hip_poison.c: LD_PRELOAD debug shim for a HIP program (the Metis trainer). Every hipMalloc / hipMallocAsync
// result is filled with one byte value (default 0xFF: float32 and bf16 NaN, int32 -1) and gets a rear red zone of
// HIP_POISON_PAD bytes (default 2 MiB) filled the same. A kernel that reads a never-written element, or reads
// just past the end of a buffer, then turns the result into NaN in every run instead of a value that depends on
// what the memory held before. A clean, bit-equal result under the shim is the receipt that no such read exists.
//   build: cc -O2 -shared -fPIC -o libhippoison.so hip_poison.c -ldl
//   run:   LD_PRELOAD=libhippoison.so [HIP_POISON_BYTE=255] [HIP_POISON_PAD=2097152] [HIP_POISON_ONLY=K] CMD
//          HIP_POISON_ONLY=K fills only allocation number K (0-based): bisects which buffer a NaN comes from.
// On exit it prints "POISON allocs=N filled=M bytes=B byte=V pad=P" on stderr: N = 0 means the hook is not live.
// The Mojo runtime resolves HIP through dlsym after dlopen, so dlsym is hooked; a directly linked program is
// covered by the exported hipMalloc / hipMallocAsync.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*malloc_fn)(void **, size_t);
typedef int (*malloc_async_fn)(void **, size_t, void *);
typedef int (*memset_fn)(void *, int, size_t);

static void *(*r_dlsym)(void *, const char *);
static void *hip = RTLD_NEXT;  // the HIP library handle the program resolved through, once seen
static atomic_ulong n_alloc, n_fill, n_bytes;
static size_t pad = 2u << 20;
static int byte = 0xFF;
static long only = -1;

static void find_dlsym(void) {
  static const char *ver[] = {"GLIBC_2.34", "GLIBC_2.2.5"};
  for (size_t i = 0; !r_dlsym && i < sizeof ver / sizeof *ver; i++) r_dlsym = dlvsym(RTLD_NEXT, "dlsym", ver[i]);
}

__attribute__((constructor)) static void init(void) {
  const char *s;
  if ((s = getenv("HIP_POISON_PAD"))) pad = strtoull(s, 0, 0);
  if ((s = getenv("HIP_POISON_BYTE"))) byte = (int)strtol(s, 0, 0);
  if ((s = getenv("HIP_POISON_ONLY"))) only = strtol(s, 0, 0);
}

__attribute__((destructor)) static void report(void) {
  fprintf(stderr, "POISON allocs=%lu filled=%lu bytes=%lu byte=%d pad=%zu\n", (unsigned long)n_alloc,
          (unsigned long)n_fill, (unsigned long)n_bytes, byte, pad);
}

static int fill(int e, void **p, size_t n) {
  unsigned long k = atomic_fetch_add(&n_alloc, 1);
  if (e || !*p || (only >= 0 && (unsigned long)only != k)) return e;
  memset_fn ms = (memset_fn)r_dlsym(hip, "hipMemset");
  if (!ms) { fprintf(stderr, "FAIL poison: hipMemset not found\n"); abort(); }
  if ((e = ms(*p, byte, n + pad))) { fprintf(stderr, "FAIL poison: hipMemset error %d\n", e); abort(); }
  atomic_fetch_add(&n_fill, 1);
  atomic_fetch_add(&n_bytes, n);
  return 0;
}

int hipMalloc(void **p, size_t n) {
  if (!r_dlsym) find_dlsym();
  malloc_fn r = (malloc_fn)r_dlsym(hip, "hipMalloc");
  return fill(r(p, n + pad), p, n);
}

int hipMallocAsync(void **p, size_t n, void *stream) {
  if (!r_dlsym) find_dlsym();
  malloc_async_fn r = (malloc_async_fn)r_dlsym(hip, "hipMallocAsync");
  return fill(r(p, n + pad, stream), p, n);
}

void *dlsym(void *h, const char *name) {
  if (!r_dlsym) find_dlsym();
  if (!r_dlsym) return 0;
  if (h != RTLD_DEFAULT && h != RTLD_NEXT) {
    int a = !strcmp(name, "hipMalloc"), b = !strcmp(name, "hipMallocAsync");
    if ((a || b) && r_dlsym(h, name)) {
      hip = h;
      return a ? (void *)hipMalloc : (void *)hipMallocAsync;
    }
  }
  __attribute__((musttail)) return r_dlsym(h, name);  // keeps the caller's return address (glibc reads it for RTLD_NEXT)
}
