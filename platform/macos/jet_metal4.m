// SPDX-License-Identifier: Apache-2.0
// Jet native Metal 4.0 Hardware Abstraction Layer (Apple Silicon / macOS 26.4+)
// Uses native MTL4CommandQueue, MTL4CommandAllocator ring, MTL4CommandBuffer,
// MTL4ArgumentTable, MTL4ComputeCommandEncoder, MTLResidencySet, zero-copy mmap,
// parallel PLE row gather with open-addressed hot cache, and CoreGraphics/ImageIO.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <objc/runtime.h>

#include "jet_metal4.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define JET_MAX_BUFFERS   4096
#define JET_MAX_PSOS      512
#define JET_ALLOC_RING    8 // command buffers in flight; a pass takes one more each time it is split
#define JET_UNIFORM_BYTES (8ULL * 1024ULL * 1024ULL) // 8 MiB uniform staging ring per frame
#define JET_MAX_ARG_SLOTS 31 // the most Metal 4 allows
#define JET_IMAGE_MAX_PIXELS (16LL * 1024 * 1024) // of a compressed image, before it is resized
#define JET_TOKEN_RING    64 // tokens whose submission count is remembered
#define JET_FEEDBACK_NS   5000000ULL // the longest wait for the feedback of finished work; it takes microseconds
#define JET_PROFILE_MARKS 1024
#define JET_PROFILE_PHASES 16

typedef struct {
    id<MTLBuffer> buf;
    void         *mmap_base;
    size_t        mmap_len;
    int           mmap_fd;
    uint64_t      gpu_addr;
    uint64_t      length;
    int           in_use;
} JetBufferSlot;

typedef struct {
    char                        name[128];
    id<MTLComputePipelineState> pso;
    int                         in_use;
} JetPsoSlot;

// The methods called for every dispatch, looked up once per class. Messages to a struct's strong field also retain and
// release it each time; these take the object unretained.
typedef void (*JetSetPipelineFn)(id, SEL, id);
typedef void (*JetDispatchFn)(id, SEL, MTLSize, MTLSize);
typedef void (*JetDispatchIndirectFn)(id, SEL, MTLGPUAddress, MTLSize);
typedef void (*JetBarrierFn)(id, SEL, MTLStages, MTLStages, MTL4VisibilityOptions);
typedef void (*JetSetAddressFn)(id, SEL, MTLGPUAddress, NSUInteger);

typedef struct {
    Class                 encoder_class;
    Class                 table_class;
    JetSetPipelineFn      set_pipeline;
    JetDispatchFn         dispatch_groups;
    JetDispatchFn         dispatch_threads;
    JetDispatchIndirectFn dispatch_indirect;
    JetBarrierFn          barrier;
    JetSetAddressFn       set_address;
} JetMethods;

typedef struct {
    id<MTLDevice>                device;
    id<MTLLibrary>               library;
    id<MTL4CommandQueue>         queue;
    id<MTL4CommandAllocator>     allocators[JET_ALLOC_RING];
    id<MTL4CommandBuffer>        cmd_buffers[JET_ALLOC_RING];
    id<MTL4ArgumentTable>        arg_tables[JET_ALLOC_RING];
    id<MTLBuffer>                uniform_bufs[JET_ALLOC_RING];
    uint8_t                     *uniform_ptrs[JET_ALLOC_RING];
    uint64_t                     uniform_addrs[JET_ALLOC_RING];
    id<MTLResidencySet>          residency_set;
    id<MTLSharedEvent>           shared_event;
    uint64_t                     event_value;
    uint64_t                     slot_event[JET_ALLOC_RING]; // the event value that ends a slot's last use, 0 if none
    uint64_t                     bound[JET_ALLOC_RING][JET_MAX_ARG_SLOTS]; // what the argument tables hold
    JetMethods                   call;

    // Active recording frame state
    uint32_t                     ring_idx;
    id<MTL4ComputeCommandEncoder> encoder;
    uint64_t                     uniform_offset;
    uint64_t                     cmd_start_ns;
    int                          recording;
    int64_t                      bound_pso;       // of the encoder, 0 if none
    int                          unordered;       // compute dispatches since the last barrier
    int                          unordered_blit;  // blits since the last barrier
    MTLStages                    needs_blit_barrier; // compute barrier deferred for a following blit
    int                          dispatched;      // dispatches in this command buffer
    int                          residency_dirty;
    int                          gpu_failed;
    int32_t                      pending_handlers; // feedback handlers still to run; each of them uses this context
    uint64_t                     submits;          // command buffers submitted
    uint64_t                     token_submits[JET_TOKEN_RING]; // `submits` when a token was given out

    // Profiling: timestamp i ends a phase, timestamp 0 starts the pass
    id<MTL4CounterHeap>          profile_heap;
    uint32_t                     profile_marks;
    uint8_t                      profile_phase[JET_PROFILE_MARKS];
    int64_t                      profile_ns[JET_PROFILE_PHASES];
    int64_t                      profile_encode_ns;
    int64_t                      profile_wait_ns;

    JetBufferSlot                buffers[JET_MAX_BUFFERS];
    JetPsoSlot                   psos[JET_MAX_PSOS];
    int                          pso_count;
    pthread_mutex_t              lock;
} JetM4Context;

// Global context registry (index 1..16)
static JetM4Context *g_contexts[16] = {0};
static pthread_mutex_t g_reg_lock = PTHREAD_MUTEX_INITIALIZER;

uint64_t jet_now_ns(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (mach_absolute_time() * (uint64_t)tb.numer) / (uint64_t)tb.denom;
}

static void ple_drain(void);

static JetM4Context *get_ctx(int64_t handle) {
    if (handle <= 0 || handle >= 16) return NULL;
    return g_contexts[handle];
}

int64_t jet_m4_init(const char *metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "jet_m4_init: no Metal device found\n");
            return 0;
        }
        if (![dev supportsFamily:MTLGPUFamilyMetal4]) {
            fprintf(stderr, "jet_m4_init: device %s does not support Metal 4\n", dev.name.UTF8String);
            return 0;
        }
        // The matrix kernels rely on how this family spreads cooperative tensors over a simdgroup.
        if (![dev supportsFamily:MTLGPUFamilyApple10]) {
            fprintf(stderr, "jet_m4_init: device %s has no neural accelerators (M5 or later)\n", dev.name.UTF8String);
            return 0;
        }

        NSError *err = nil;
        id<MTLLibrary> lib = nil;
        if (metallib_path && metallib_path[0] != '\0') {
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
            lib = [dev newLibraryWithURL:url error:&err];
            if (!lib) {
                fprintf(stderr, "jet_m4_init: failed to load metallib %s: %s\n",
                        metallib_path, err ? err.localizedDescription.UTF8String : "unknown");
                return 0;
            }
        } else {
            lib = [dev newDefaultLibrary];
        }

        JetM4Context *c = (JetM4Context *)calloc(1, sizeof(JetM4Context));
        if (!c) return 0;
        pthread_mutex_init(&c->lock, NULL);

        c->device = dev;
        c->library = lib;
        c->queue = [dev newMTL4CommandQueue];
        if (!c->queue) {
            fprintf(stderr, "jet_m4_init: failed to create MTL4CommandQueue\n");
            free(c);
            return 0;
        }

        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 512;
        c->residency_set = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!c->residency_set) {
            fprintf(stderr, "jet_m4_init: failed to create MTLResidencySet: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            free(c);
            return 0;
        }

        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = JET_MAX_ARG_SLOTS;

        for (int i = 0; i < JET_ALLOC_RING; i++) {
            c->allocators[i] = [dev newCommandAllocator];
            c->cmd_buffers[i] = [dev newCommandBuffer];
            c->arg_tables[i] = [dev newArgumentTableWithDescriptor:atd error:&err];
            c->uniform_bufs[i] = [dev newBufferWithLength:JET_UNIFORM_BYTES
                                                  options:MTLResourceStorageModeShared];
            if (!c->allocators[i] || !c->cmd_buffers[i] || !c->arg_tables[i] || !c->uniform_bufs[i]) {
                fprintf(stderr, "jet_m4_init: failed allocating Metal 4 ring slot %d\n", i);
                free(c);
                return 0;
            }
            c->uniform_ptrs[i] = (uint8_t *)c->uniform_bufs[i].contents;
            c->uniform_addrs[i] = c->uniform_bufs[i].gpuAddress;
            [c->residency_set addAllocation:c->uniform_bufs[i]];
        }
        [c->residency_set commit];
        [c->queue addResidencySet:c->residency_set];

        c->shared_event = [dev newSharedEvent];
        c->event_value = 0;
        c->ring_idx = 0;
        c->recording = 0;
        c->residency_dirty = 0;

        pthread_mutex_lock(&g_reg_lock);
        int64_t slot = 0;
        for (int i = 1; i < 16; i++) {
            if (!g_contexts[i]) {
                g_contexts[i] = c;
                slot = i;
                break;
            }
        }
        pthread_mutex_unlock(&g_reg_lock);
        return slot;
    }
}

void jet_m4_shutdown(int64_t ctx) {
    @autoreleasepool {
        ple_drain(); // an async gather may still be writing into a buffer
        pthread_mutex_lock(&g_reg_lock);
        JetM4Context *c = get_ctx(ctx);
        if (c) g_contexts[ctx] = NULL;
        pthread_mutex_unlock(&g_reg_lock);
        if (!c) return;

        uint64_t until = jet_now_ns() + 2000000000ULL;
        while (__atomic_load_n(&c->pending_handlers, __ATOMIC_ACQUIRE) != 0 && jet_now_ns() < until) usleep(1000);
        if (__atomic_load_n(&c->pending_handlers, __ATOMIC_ACQUIRE) != 0) {
            // The GPU may still use the buffers, and a late feedback handler the context.
            fprintf(stderr, "jet: the GPU is still busy after 2 s; its memory stays allocated until Jet exits\n");
            return;
        }

        for (int i = 1; i < JET_MAX_BUFFERS; i++) {
            if (c->buffers[i].in_use) {
                c->buffers[i].buf = nil;
                if (c->buffers[i].mmap_base && c->buffers[i].mmap_base != MAP_FAILED) {
                    munmap(c->buffers[i].mmap_base, c->buffers[i].mmap_len);
                }
                if (c->buffers[i].mmap_fd >= 0) {
                    close(c->buffers[i].mmap_fd);
                }
            }
        }
        for (int i = 0; i < c->pso_count; i++) {
            c->psos[i].pso = nil;
        }
        for (int i = 0; i < JET_ALLOC_RING; i++) {
            c->allocators[i] = nil;
            c->cmd_buffers[i] = nil;
            c->arg_tables[i] = nil;
            c->uniform_bufs[i] = nil;
        }
        c->encoder = nil;
        c->profile_heap = nil;
        c->residency_set = nil;
        c->shared_event = nil;
        c->queue = nil;
        c->library = nil;
        c->device = nil;
        pthread_mutex_destroy(&c->lock);
        free(c);
    }
}

int64_t jet_m4_device_working_set_bytes(int64_t ctx) {
    JetM4Context *c = get_ctx(ctx);
    if (!c) return 0;
    return (int64_t)c->device.recommendedMaxWorkingSetSize;
}

int64_t jet_m4_supports_apple10(int64_t ctx) {
    JetM4Context *c = get_ctx(ctx);
    if (!c) return 0;
    return [c->device supportsFamily:MTLGPUFamilyApple10] ? 1 : 0;
}

int64_t jet_m4_supports_metal4(int64_t ctx) {
    JetM4Context *c = get_ctx(ctx);
    if (!c) return 0;
    return [c->device supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
}

// Whether [offset, offset + len) lies within length; the sum itself could overflow.
static inline int in_range(uint64_t offset, uint64_t len, uint64_t length) {
    return !(offset > length || len > length - offset);
}

static int64_t find_free_buf_slot(JetM4Context *c) {
    for (int i = 1; i < JET_MAX_BUFFERS; i++) {
        if (!c->buffers[i].in_use) return i;
    }
    return 0;
}

int64_t jet_m4_mmap_file(int64_t ctx, const char *path, int64_t *out_size) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || !path) return 0;

        int fd = open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "jet_m4_mmap_file: open(%s) failed: %s\n", path, strerror(errno));
            return 0;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            return 0;
        }
        size_t file_size = (size_t)st.st_size;
        size_t page_size = (size_t)getpagesize();
        size_t aligned_len = (file_size + page_size - 1) & ~(page_size - 1);

        void *addr = mmap(NULL, aligned_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            fprintf(stderr, "jet_m4_mmap_file: mmap(%s, %zu) failed: %s\n", path, aligned_len, strerror(errno));
            close(fd);
            return 0;
        }
        // Hint kernel to read sequentially/populate page tables
        madvise(addr, aligned_len, MADV_WILLNEED);

        id<MTLBuffer> buf = [c->device newBufferWithBytesNoCopy:addr
                                                         length:aligned_len
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!buf) {
            fprintf(stderr, "jet_m4_mmap_file: newBufferWithBytesNoCopy failed for %s (%zu bytes)\n", path, aligned_len);
            munmap(addr, aligned_len);
            close(fd);
            return 0;
        }

        pthread_mutex_lock(&c->lock);
        int64_t slot = find_free_buf_slot(c);
        if (slot <= 0) {
            pthread_mutex_unlock(&c->lock);
            munmap(addr, aligned_len);
            close(fd);
            return 0;
        }
        c->buffers[slot].buf = buf;
        c->buffers[slot].mmap_base = addr;
        c->buffers[slot].mmap_len = aligned_len;
        c->buffers[slot].mmap_fd = fd;
        c->buffers[slot].gpu_addr = buf.gpuAddress;
        c->buffers[slot].length = (uint64_t)file_size;
        c->buffers[slot].in_use = 1;
        [c->residency_set addAllocation:buf];
        c->residency_dirty = 1;
        pthread_mutex_unlock(&c->lock);

        if (out_size) *out_size = (int64_t)file_size;
        return slot;
    }
}

int64_t jet_m4_alloc_buffer(int64_t ctx, uint64_t bytes, int32_t storage_mode) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || bytes == 0) return 0;

        // Align up to 256 bytes for clean GPU vector/tile access
        uint64_t alloc_len = (bytes + 255ULL) & ~255ULL;
        MTLResourceOptions opts = (storage_mode == 1)
            ? MTLResourceStorageModePrivate
            : MTLResourceStorageModeShared;

        id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)alloc_len options:opts];
        if (!buf) {
            fprintf(stderr, "jet_m4_alloc_buffer: failed to alloc %llu bytes (mode=%d)\n",
                    (unsigned long long)alloc_len, storage_mode);
            return 0;
        }
        // macOS newBufferWithLength provides demand-zeroed anonymous VM pages;
        // avoid touching gigabytes of shared staging/scratch memory synchronously on startup.

        pthread_mutex_lock(&c->lock);
        int64_t slot = find_free_buf_slot(c);
        if (slot <= 0) {
            pthread_mutex_unlock(&c->lock);
            return 0;
        }
        c->buffers[slot].buf = buf;
        c->buffers[slot].mmap_base = NULL;
        c->buffers[slot].mmap_len = 0;
        c->buffers[slot].mmap_fd = -1;
        c->buffers[slot].gpu_addr = buf.gpuAddress;
        c->buffers[slot].length = alloc_len;
        c->buffers[slot].in_use = 1;
        [c->residency_set addAllocation:buf];
        c->residency_dirty = 1;
        pthread_mutex_unlock(&c->lock);
        return slot;
    }
}

// Takes a mapped file out of the residency set and unwires it (caller holds c->lock). Metal ignores a
// residency request that follows another within a few seconds, leaving the pages wired until the next
// jet_m4_commit_residency.
static void unwire_mapped(JetM4Context *c, id<MTLBuffer> buf) {
    [c->residency_set removeAllocation:buf];
    [c->residency_set commit];
    [c->residency_set requestResidency]; // without this the removed pages stay wired
}

void jet_m4_free_buffer(int64_t ctx, int64_t buf_id) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || buf_id <= 0 || buf_id >= JET_MAX_BUFFERS) return;
        ple_drain();
        pthread_mutex_lock(&c->lock);
        if (c->buffers[buf_id].in_use) {
            if (c->buffers[buf_id].buf && c->buffers[buf_id].mmap_base) {
                unwire_mapped(c, c->buffers[buf_id].buf);
            } else if (c->buffers[buf_id].buf) {
                [c->residency_set removeAllocation:c->buffers[buf_id].buf];
                c->residency_dirty = 1;
            }
            c->buffers[buf_id].buf = nil;
            if (c->buffers[buf_id].mmap_base && c->buffers[buf_id].mmap_base != MAP_FAILED) {
                munmap(c->buffers[buf_id].mmap_base, c->buffers[buf_id].mmap_len);
            }
            if (c->buffers[buf_id].mmap_fd >= 0) {
                close(c->buffers[buf_id].mmap_fd);
            }
            c->buffers[buf_id].mmap_base = NULL; c->buffers[buf_id].mmap_len = 0; c->buffers[buf_id].gpu_addr = 0; c->buffers[buf_id].length = 0; c->buffers[buf_id].in_use = 0;
            c->buffers[buf_id].mmap_fd = -1;
        }
        pthread_mutex_unlock(&c->lock);
    }
}

// Destroys a mapped file's GPU buffer and evicts its pages (the residency set keeps them wired, and
// madvise alone frees nothing). The GPU must be done with it and must not bind it again; CPU reads
// through jet_m4_buffer_ptr still work (pages fault back from disk). Free the slot as usual.
int64_t jet_m4_mmap_release_pages(int64_t ctx, int64_t buf_id) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || buf_id <= 0 || buf_id >= JET_MAX_BUFFERS) return -1;
        pthread_mutex_lock(&c->lock);
        JetBufferSlot *b = &c->buffers[buf_id];
        if (!b->in_use || !b->mmap_base) {
            pthread_mutex_unlock(&c->lock);
            fprintf(stderr, "jet_m4_mmap_release_pages: buffer %lld is not a mapped file\n", (long long)buf_id);
            return -1;
        }
        if (b->buf) {
            unwire_mapped(c, b->buf);
            b->buf = nil;
            b->gpu_addr = 0;
        }
        // msync cannot evict pages this mapping has touched, so map the file afresh at the same address first.
        int rc = mmap(b->mmap_base, b->mmap_len, PROT_READ, MAP_SHARED | MAP_FIXED, b->mmap_fd, 0) == MAP_FAILED ? -1 : 0;
        if (rc == 0) rc = msync(b->mmap_base, b->mmap_len, MS_INVALIDATE);
        if (rc != 0) fprintf(stderr, "jet_m4_mmap_release_pages: %s\n", strerror(errno));
        pthread_mutex_unlock(&c->lock);
        return rc == 0 ? 0 : -1;
    }
}

void *jet_m4_buffer_ptr(int64_t ctx, int64_t buf_id) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || buf_id <= 0 || buf_id >= JET_MAX_BUFFERS || !c->buffers[buf_id].in_use) return NULL;
    return c->buffers[buf_id].buf ? c->buffers[buf_id].buf.contents : c->buffers[buf_id].mmap_base;
}

uint64_t jet_m4_buffer_gpu_addr(int64_t ctx, int64_t buf_id) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || buf_id <= 0 || buf_id >= JET_MAX_BUFFERS || !c->buffers[buf_id].in_use) return 0;
    return c->buffers[buf_id].gpu_addr;
}

int64_t jet_m4_write_buffer(int64_t ctx, int64_t buf_id, uint64_t offset, const void *src, uint64_t len) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || buf_id <= 0 || buf_id >= JET_MAX_BUFFERS || !c->buffers[buf_id].in_use) return -1;
    void *dst = c->buffers[buf_id].buf.contents;
    if (!dst || !in_range(offset, len, c->buffers[buf_id].length)) return -1;
    memcpy((uint8_t *)dst + offset, src, (size_t)len);
    return 0;
}

int64_t jet_m4_read_buffer(int64_t ctx, int64_t buf_id, uint64_t offset, void *dst, uint64_t len) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || buf_id <= 0 || buf_id >= JET_MAX_BUFFERS || !c->buffers[buf_id].in_use) return -1;
    void *src = c->buffers[buf_id].buf.contents;
    if (!src || !in_range(offset, len, c->buffers[buf_id].length)) return -1;
    memcpy(dst, (const uint8_t *)src + offset, (size_t)len);
    return 0;
}

void jet_m4_commit_residency(int64_t ctx) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c) return;
        pthread_mutex_lock(&c->lock);
        if (c->residency_dirty) {
            [c->residency_set commit];
            c->residency_dirty = 0;
        }
        // Bring the weights into memory now: a pass that waits for the disk can hit the GPU's time limit.
        [c->residency_set requestResidency];
        pthread_mutex_unlock(&c->lock);
    }
}

int64_t jet_m4_get_pipeline(int64_t ctx, const char *kernel_name) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || !kernel_name || !c->library) return 0;

        pthread_mutex_lock(&c->lock);
        for (int i = 0; i < c->pso_count; i++) {
            if (strcmp(c->psos[i].name, kernel_name) == 0) {
                pthread_mutex_unlock(&c->lock);
                return (int64_t)(i + 1);
            }
        }
        if (c->pso_count >= JET_MAX_PSOS) {
            pthread_mutex_unlock(&c->lock);
            return 0;
        }

        NSString *ns = [NSString stringWithUTF8String:kernel_name];
        id<MTLFunction> fn = [c->library newFunctionWithName:ns];
        if (!fn) {
            pthread_mutex_unlock(&c->lock);
            fprintf(stderr, "jet_m4_get_pipeline: kernel '%s' not found in metallib\n", kernel_name);
            return 0;
        }
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [c->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            pthread_mutex_unlock(&c->lock);
            fprintf(stderr, "jet_m4_get_pipeline: PSO compile failed for '%s': %s\n",
                    kernel_name, err ? err.localizedDescription.UTF8String : "unknown");
            return 0;
        }

        int idx = c->pso_count++;
        strncpy(c->psos[idx].name, kernel_name, sizeof(c->psos[idx].name) - 1);
        c->psos[idx].name[sizeof(c->psos[idx].name) - 1] = '\0';
        c->psos[idx].pso = pso;
        c->psos[idx].in_use = 1;
        pthread_mutex_unlock(&c->lock);
        return (int64_t)(idx + 1);
    }
}

// Waits until the GPU is done with a slot's last command buffer.
static int ring_acquire(JetM4Context *c, uint32_t r) {
    uint64_t value = c->slot_event[r];
    if (value == 0) return 0;
    if (value > c->event_value) { // a split pass whose end is not submitted yet
        c->event_value = value;
        [c->queue signalEvent:c->shared_event value:value];
    }
    if (![c->shared_event waitUntilSignaledValue:value timeoutMS:30000]) {
        fprintf(stderr, "jet: the GPU did not finish a command buffer within 30 s\n");
        return -1;
    }
    c->slot_event[r] = 0;
    return 0;
}

static void find_methods(JetM4Context *c, id encoder, id table) {
    JetMethods *m = &c->call;
    if (object_getClass(encoder) != m->encoder_class) {
        m->encoder_class = object_getClass(encoder);
        m->set_pipeline = (JetSetPipelineFn)[encoder methodForSelector:@selector(setComputePipelineState:)];
        m->dispatch_groups = (JetDispatchFn)[encoder methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
        m->dispatch_threads = (JetDispatchFn)[encoder methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
        m->dispatch_indirect = (JetDispatchIndirectFn)[encoder
            methodForSelector:@selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:)];
        m->barrier = (JetBarrierFn)[encoder
            methodForSelector:@selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)];
    }
    if (object_getClass(table) != m->table_class) {
        m->table_class = object_getClass(table);
        m->set_address = (JetSetAddressFn)[table methodForSelector:@selector(setAddress:atIndex:)];
    }
}

// Starts recording into the ring's current slot.
static int open_slot(JetM4Context *c) {
    uint32_t r = c->ring_idx;
    if (ring_acquire(c, r) != 0) return -1;
    if (c->residency_dirty) {
        [c->residency_set commit];
        c->residency_dirty = 0;
    }
    [c->allocators[r] reset];
    [c->cmd_buffers[r] beginCommandBufferWithAllocator:c->allocators[r]];
    c->encoder = [c->cmd_buffers[r] computeCommandEncoder];
    if (!c->encoder) {
        [c->cmd_buffers[r] endCommandBuffer];
        return -1;
    }
    find_methods(c, c->encoder, c->arg_tables[r]);
    [c->encoder setArgumentTable:c->arg_tables[r]];
    c->uniform_offset = 0;
    c->bound_pso = 0;
    c->unordered = 0;
    c->unordered_blit = 0;
    c->needs_blit_barrier = 0;
    c->dispatched = 0;
    return 0;
}

static void close_slot(JetM4Context *c) {
    [c->encoder endEncoding];
    c->encoder = nil;
    [c->cmd_buffers[c->ring_idx] endCommandBuffer];
}

// Submits the current slot. The next value of the shared event covers it.
static void submit_slot(JetM4Context *c) {
    uint32_t r = c->ring_idx;
    close_slot(c);
    id<MTL4CommandBuffer> cbs[1] = { c->cmd_buffers[r] };
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        if (feedback.error) {
            fprintf(stderr, "jet: GPU error: %s\n", feedback.error.localizedDescription.UTF8String);
            __atomic_store_n(&c->gpu_failed, 1, __ATOMIC_RELEASE);
        }
        __atomic_sub_fetch(&c->pending_handlers, 1, __ATOMIC_ACQ_REL); // last: the context may be freed after this
    }];
    __atomic_add_fetch(&c->pending_handlers, 1, __ATOMIC_ACQ_REL);
    c->submits++;
    [c->queue commit:cbs count:1 options:options];
    c->slot_event[r] = c->event_value + 1;
    c->ring_idx = (r + 1) % JET_ALLOC_RING;
}

int64_t jet_m4_cmd_begin(int64_t ctx) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || c->recording || __atomic_load_n(&c->gpu_failed, __ATOMIC_ACQUIRE)) return -1;
        if (open_slot(c) != 0) return -1;
        c->cmd_start_ns = jet_now_ns();
        c->recording = 1;
        if (c->profile_heap) {
            c->profile_marks = 0;
            [c->profile_heap invalidateCounterRange:NSMakeRange(0, JET_PROFILE_MARKS)];
            [c->encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                             intoHeap:c->profile_heap
                                              atIndex:0];
        }
        return 0;
    }
}

int64_t jet_m4_cmd_flush_continue(int64_t ctx) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || !c->recording) return -1;
        if (!c->dispatched) return 0;
        submit_slot(c);
        if (open_slot(c) != 0) {
            c->recording = 0;
            return -1;
        }
        // Command buffers of a queue may overlap: what follows waits for all that was submitted.
        [c->encoder barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                               beforeStages:(MTLStageDispatch | MTLStageBlit)
                          visibilityOptions:MTL4VisibilityOptionDevice];
        return 0;
    }
}

int64_t jet_m4_cmd_flush_after_ple(int64_t ctx) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || !c->recording) return -1;
        // Commit layer 0 immediately so it runs on the GPU while we wait for PLE n-gram rows.
        int64_t flushed = jet_m4_cmd_flush_continue(ctx);
        if (flushed != 0) {
            (void)jet_ple_wait();
            return flushed;
        }
        if (jet_ple_wait() == 0) return 0;
        // The rows are not there: drop what is recorded, and let what was submitted end.
        close_slot(c);
        c->recording = 0;
        ring_acquire(c, (c->ring_idx + JET_ALLOC_RING - 1) % JET_ALLOC_RING);
        return -1;
    }
}

int64_t jet_m4_profile_start(int64_t ctx) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || c->recording) return -1;
        MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new];
        d.type = MTL4CounterHeapTypeTimestamp;
        d.count = JET_PROFILE_MARKS;
        NSError *err = nil;
        c->profile_heap = [c->device newCounterHeapWithDescriptor:d error:&err];
        if (!c->profile_heap) {
            fprintf(stderr, "jet_m4_profile_start: %s\n", err ? err.localizedDescription.UTF8String : "no counter heap");
            return -1;
        }
        return 0;
    }
}

void jet_m4_profile_mark(int64_t ctx, uint32_t phase) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder || !c->profile_heap || phase >= JET_PROFILE_PHASES) return;
    if (c->profile_marks + 1 >= JET_PROFILE_MARKS) {
        fprintf(stderr, "jet_m4_profile_mark: more than %d marks in a pass\n", JET_PROFILE_MARKS);
        return;
    }
    jet_m4_cmd_barrier(ctx);
    c->profile_marks++;
    c->profile_phase[c->profile_marks] = (uint8_t)phase;
    [c->encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                     intoHeap:c->profile_heap
                                      atIndex:c->profile_marks];
}

static void profile_resolve(JetM4Context *c) {
    @autoreleasepool {
        memset(c->profile_ns, 0, sizeof(c->profile_ns));
        NSData *data = [c->profile_heap resolveCounterRange:NSMakeRange(0, c->profile_marks + 1)];
        const MTL4TimestampHeapEntry *t = (const MTL4TimestampHeapEntry *)data.bytes;
        if (data.length < (c->profile_marks + 1) * sizeof(*t)) return;
        double tick = 1e9 / (double)[c->device queryTimestampFrequency];
        for (uint32_t i = 1; i <= c->profile_marks; i++) {
            if (t[i].timestamp > t[i - 1].timestamp)
                c->profile_ns[c->profile_phase[i]] += (int64_t)((double)(t[i].timestamp - t[i - 1].timestamp) * tick);
        }
    }
}

int64_t jet_m4_profile_phase_ns(int64_t ctx, int64_t phase) {
    JetM4Context *c = get_ctx(ctx);
    return c && phase >= 0 && phase < JET_PROFILE_PHASES ? c->profile_ns[phase] : 0;
}

int64_t jet_m4_profile_encode_ns(int64_t ctx) {
    JetM4Context *c = get_ctx(ctx);
    return c ? c->profile_encode_ns : 0;
}

int64_t jet_m4_profile_wait_ns(int64_t ctx) {
    JetM4Context *c = get_ctx(ctx);
    return c ? c->profile_wait_ns : 0;
}

void jet_m4_cmd_barrier(int64_t ctx) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder) return;
    if (!c->unordered && !c->unordered_blit) return;
    MTLStages after = (c->unordered ? MTLStageDispatch : 0) | (c->unordered_blit ? MTLStageBlit : 0);
    c->needs_blit_barrier |= after;
    c->unordered = 0;
    c->unordered_blit = 0;
    __unsafe_unretained id encoder = c->encoder;
    c->call.barrier(encoder, @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
                    after, MTLStageDispatch, MTL4VisibilityOptionDevice);
}

void jet_m4_cmd_set_pipeline(int64_t ctx, int64_t pso_id) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder || pso_id <= 0 || pso_id > c->pso_count) return;
    if (c->bound_pso == pso_id) return;
    c->bound_pso = pso_id;
    __unsafe_unretained id encoder = c->encoder, pso = c->psos[pso_id - 1].pso;
    c->call.set_pipeline(encoder, @selector(setComputePipelineState:), pso);
}

// Argument tables keep their addresses from pass to pass, so only a change needs a call.
static inline void bind_address(JetM4Context *c, uint32_t index, uint64_t addr) {
    uint32_t r = c->ring_idx;
    if (c->bound[r][index] == addr) return;
    c->bound[r][index] = addr;
    __unsafe_unretained id table = c->arg_tables[r];
    c->call.set_address(table, @selector(setAddress:atIndex:), addr, index);
}

void jet_m4_cmd_set_buffer(int64_t ctx, uint32_t index, int64_t buf_id, uint64_t offset) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || index >= JET_MAX_ARG_SLOTS) return;
    if (buf_id <= 0 || buf_id >= JET_MAX_BUFFERS || !c->buffers[buf_id].in_use) return;
    bind_address(c, index, c->buffers[buf_id].gpu_addr + offset);
}

void jet_m4_cmd_set_bytes(int64_t ctx, uint32_t index, const void *data, uint64_t len) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !data || len == 0 || index >= JET_MAX_ARG_SLOTS) return;
    uint64_t aligned = (len + 63ULL) & ~63ULL;
    if (c->uniform_offset + aligned > JET_UNIFORM_BYTES) {
        fprintf(stderr, "jet_m4_cmd_set_bytes: uniform ring overflow (%llu + %llu)\n",
                (unsigned long long)c->uniform_offset, (unsigned long long)aligned);
        return;
    }
    uint32_t r = c->ring_idx;
    uint64_t off = c->uniform_offset;
    memcpy(c->uniform_ptrs[r] + off, data, (size_t)len);
    c->uniform_offset += aligned;
    bind_address(c, index, c->uniform_addrs[r] + off);
}

void jet_m4_cmd_dispatch(int64_t ctx,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder) return;
    c->unordered = c->dispatched = 1;
    __unsafe_unretained id encoder = c->encoder;
    c->call.dispatch_groups(encoder, @selector(dispatchThreadgroups:threadsPerThreadgroup:),
                            MTLSizeMake(grid_x, grid_y, grid_z), MTLSizeMake(tg_x, tg_y, tg_z));
}

void jet_m4_cmd_dispatch_indirect(int64_t ctx, int64_t indirect_buf_id, uint64_t offset,
                                  uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder) return;
    if (indirect_buf_id <= 0 || indirect_buf_id >= JET_MAX_BUFFERS || !c->buffers[indirect_buf_id].in_use) return;
    uint64_t addr = c->buffers[indirect_buf_id].gpu_addr + offset;
    c->unordered = c->dispatched = 1;
    __unsafe_unretained id encoder = c->encoder;
    c->call.dispatch_indirect(encoder, @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:), addr,
                              MTLSizeMake(tg_x, tg_y, tg_z));
}

int64_t jet_m4_cmd_commit_async(int64_t ctx) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || !c->recording) return -1;
        submit_slot(c);
        c->recording = 0;
        uint64_t sig = ++c->event_value;
        c->token_submits[sig % JET_TOKEN_RING] = c->submits;
        [c->queue signalEvent:c->shared_event value:sig];
        return (int64_t)sig;
    }
}

int64_t jet_m4_cmd_wait_token(int64_t ctx, int64_t token) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || token <= 0) return -1;
    if ([c->shared_event waitUntilSignaledValue:(uint64_t)token timeoutMS:30000]) {
        // The event also ends failed work. Errors come through the feedback handlers, which can run just after it.
        uint64_t later = c->submits - c->token_submits[(uint64_t)token % JET_TOKEN_RING], until = 0;
        while ((uint64_t)__atomic_load_n(&c->pending_handlers, __ATOMIC_ACQUIRE) > later) {
            uint64_t now = jet_now_ns();
            if (until == 0) until = now + JET_FEEDBACK_NS;
            if (now >= until) break;
            sched_yield();
        }
        return __atomic_load_n(&c->gpu_failed, __ATOMIC_ACQUIRE) ? -1 : 0;
    }
    fprintf(stderr, "jet: the GPU did not finish pass %lld within 30 s (it reached %llu)\n",
            (long long)token, (unsigned long long)c->shared_event.signaledValue);
    return -1;
}

int64_t jet_m4_cmd_commit_and_wait(int64_t ctx) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording) return -1;
    uint64_t t0 = c->cmd_start_ns, t1 = jet_now_ns();
    int64_t tok = jet_m4_cmd_commit_async(ctx);
    if (tok <= 0) return -1;
    if (jet_m4_cmd_wait_token(ctx, tok) != 0) return -1;
    uint64_t t2 = jet_now_ns(), dt_ns = t2 - t0;
    if (c->profile_heap) {
        c->profile_encode_ns = (int64_t)(t1 - t0);
        c->profile_wait_ns = (int64_t)(t2 - t1);
        profile_resolve(c);
    }
    return (int64_t)(dt_ns / 1000ULL);
}

// =========================================================================
// Fast Parallel PLE SSD Reader + Direct-Mapped Hot Row Cache (Zero GPU Spin)
// =========================================================================

#define JET_PLE_MIN_SLOTS 1024U
#define JET_PLE_MAX_SLOTS (1U << 30)
#define JET_PLE_SHARDS    64U  // slot & 63 picks the lock
#define JET_PLE_IO_DEPTH  32U  // readers for a small batch (GCD runs at most one per CPU)
#define JET_PLE_ADVISE    32U  // above this many misses, queue them with F_RDADVISE and use 8 readers

typedef struct {
    os_unfair_lock lock;
    char pad[128 - sizeof(os_unfair_lock)]; // one cache line each
} JetPleShard;

typedef struct {
    int       fd;
    uint64_t  data_offset;
    uint64_t  total_rows;
    uint32_t  row_bytes;
    uint64_t *keys;   // UINT64_MAX = empty
    uint8_t  *values; // slots * row_bytes
    uint32_t  slots;  // power of two; 4M with the default 512 MiB budget (~320 MiB for 72-byte rows)
    JetPleShard shards[JET_PLE_SHARDS];
} JetPleStore;

static JetPleStore *g_ple_stores[8] = {0};
static int32_t g_ple_async_failed = 0;

static dispatch_group_t ple_group(void) {
    static dispatch_group_t g;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ g = dispatch_group_create(); });
    return g;
}

static dispatch_queue_t ple_queue(void) {
    static dispatch_queue_t q;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        q = dispatch_queue_create("jet.ple", dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INTERACTIVE, 0));
    });
    return q;
}

static void ple_drain(void) {
    dispatch_group_wait(ple_group(), DISPATCH_TIME_FOREVER);
}

int64_t jet_ple_open(const char *split2_path, uint64_t data_offset, uint64_t total_rows, uint32_t row_bytes,
                     uint64_t cache_bytes) {
    if (!split2_path || row_bytes == 0 || row_bytes > 512) return 0;
    int fd = open(split2_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "jet_ple_open: open(%s) failed: %s\n", split2_path, strerror(errno));
        return 0;
    }
    // Allow OS buffer cache for hot PLE blocks (much faster than F_NOCACHE for repeated English n-grams!)
    fcntl(fd, F_RDAHEAD, 0); // Disable sequential readahead since PLE lookups are random-access

    JetPleStore *s = (JetPleStore *)calloc(1, sizeof(JetPleStore));
    if (!s) { close(fd); return 0; }
    s->fd = fd;
    s->data_offset = data_offset;
    s->total_rows = total_rows;
    s->row_bytes = row_bytes;
    s->slots = JET_PLE_MIN_SLOTS;
    while (s->slots < JET_PLE_MAX_SLOTS && 2ULL * s->slots * (row_bytes + sizeof(uint64_t)) <= cache_bytes) s->slots *= 2;
    s->keys = (uint64_t *)malloc((size_t)s->slots * sizeof(uint64_t));
    s->values = (uint8_t *)malloc((size_t)s->slots * (size_t)row_bytes);
    if (s->keys && s->values) {
        memset(s->keys, 0xFF, (size_t)s->slots * sizeof(uint64_t));
        for (uint32_t i = 0; i < JET_PLE_SHARDS; i++) s->shards[i].lock = OS_UNFAIR_LOCK_INIT;
        for (int i = 1; i < 8; i++) {
            if (!g_ple_stores[i]) {
                g_ple_stores[i] = s;
                return i;
            }
        }
    }
    free(s->keys); free(s->values); free(s); close(fd);
    return 0;
}

void jet_ple_close(int64_t ple_id) {
    if (ple_id <= 0 || ple_id >= 8 || !g_ple_stores[ple_id]) return;
    ple_drain();
    JetPleStore *s = g_ple_stores[ple_id];
    g_ple_stores[ple_id] = NULL;
    close(s->fd);
    free(s->keys);
    free(s->values);
    free(s);
}

static uint32_t ple_row_bytes(int64_t ple_id) {
    return ple_id > 0 && ple_id < 8 && g_ple_stores[ple_id] ? g_ple_stores[ple_id]->row_bytes : 0;
}

static inline uint32_t ple_hash_set(const JetPleStore *s, uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return (uint32_t)(key & (s->slots - 4U));
}

// 1 and the row copied to dst on a hit (4-way set-associative).
static inline int ple_lookup(JetPleStore *s, uint64_t idx, uint8_t *dst) {
    if (idx >= s->total_rows) return 0;
    uint32_t base = ple_hash_set(s, idx);
    os_unfair_lock *l = &s->shards[(base >> 2) & (JET_PLE_SHARDS - 1U)].lock;
    os_unfair_lock_lock(l);
    int hit = 0;
    for (uint32_t w = 0; w < 4; w++) {
        if (s->keys[base + w] == idx) {
            memcpy(dst, s->values + (size_t)(base + w) * s->row_bytes, s->row_bytes);
            hit = 1;
            break;
        }
    }
    os_unfair_lock_unlock(l);
    return hit;
}

// Reads one row from disk into dst and caches it (4-way set-associative).
static int ple_fetch(JetPleStore *s, uint64_t idx, uint8_t *dst) {
    uint32_t rb = s->row_bytes;
    if (idx >= s->total_rows) {
        fprintf(stderr, "jet_ple: row %llu is past the table (%llu rows)\n",
                (unsigned long long)idx, (unsigned long long)s->total_rows);
        return -1;
    }
    ssize_t n = pread(s->fd, dst, rb, (off_t)(s->data_offset + idx * (uint64_t)rb));
    if (n != (ssize_t)rb) {
        fprintf(stderr, "jet_ple: reading row %llu failed: %s\n",
                (unsigned long long)idx, n < 0 ? strerror(errno) : "short read");
        return -1;
    }
    uint32_t base = ple_hash_set(s, idx);
    os_unfair_lock *l = &s->shards[(base >> 2) & (JET_PLE_SHARDS - 1U)].lock;
    os_unfair_lock_lock(l);
    uint32_t victim = (uint32_t)(idx & 3U);
    for (uint32_t w = 0; w < 4; w++) {
        uint64_t k = s->keys[base + w];
        if (k == idx || k == UINT64_MAX) { victim = w; break; }
    }
    memcpy(s->values + (size_t)(base + victim) * rb, dst, rb);
    s->keys[base + victim] = idx;
    os_unfair_lock_unlock(l);
    return 0;
}

// Hits are copied on the calling thread (no thread wake-up); only the misses go wide, each reader
// taking the next as one returns. A large batch (prefill) also tells the kernel about every row first
// (F_RDADVISE queues more reads on the SSD than there are threads); for a small one that costs more
// than it saves.
static int64_t ple_gather(JetPleStore *s, const uint64_t *row_indices, uint32_t count, uint8_t *dst) {
    uint32_t rb = s->row_bytes;
    uint32_t stack_miss[256];
    uint32_t *miss = count <= 256 ? stack_miss : (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    if (!miss) return -1;
    uint32_t misses = 0;
    for (uint32_t i = 0; i < count; i++)
        if (!ple_lookup(s, row_indices[i], dst + (size_t)i * rb)) miss[misses++] = i;

    for (uint32_t m = 0; misses > JET_PLE_ADVISE && m < misses; m++) {
        uint64_t idx = row_indices[miss[m]];
        if (idx >= s->total_rows) continue;
        struct radvisory ra = { (off_t)(s->data_offset + idx * (uint64_t)rb), (int)rb };
        (void)fcntl(s->fd, F_RDADVISE, &ra);
    }

    __block int32_t failed = 0;
    __block uint32_t next = 0;
    void (^work)(size_t) = ^(size_t w) {
        (void)w;
        for (uint32_t m; (m = __atomic_fetch_add(&next, 1, __ATOMIC_RELAXED)) < misses;) {
            uint32_t i = miss[m];
            if (ple_fetch(s, row_indices[i], dst + (size_t)i * rb) != 0)
                __atomic_store_n(&failed, 1, __ATOMIC_RELAXED);
        }
    };
    if (count >= 16 && misses > 1) dispatch_apply(misses > JET_PLE_ADVISE ? 8 : JET_PLE_IO_DEPTH, DISPATCH_APPLY_AUTO, work);
    else if (misses) work(0);
    if (miss != stack_miss) free(miss);
    return failed ? -1 : 0;
}

int64_t jet_ple_gather_rows(int64_t ple_id, const uint64_t *row_indices, uint32_t count, void *dst_buf) {
    if (!ple_row_bytes(ple_id) || !row_indices || !dst_buf) return -1;
    return ple_gather(g_ple_stores[ple_id], row_indices, count, (uint8_t *)dst_buf);
}

int64_t jet_ple_gather_rows_async(int64_t ple_id, const uint64_t *row_indices, uint32_t count, void *dst_buf) {
    if (!ple_row_bytes(ple_id) || !row_indices || !dst_buf) return -1;
    JetPleStore *s = g_ple_stores[ple_id];
    uint64_t *ids = (uint64_t *)malloc((size_t)count * sizeof(uint64_t) + 1);
    if (!ids) return -1;
    memcpy(ids, row_indices, (size_t)count * sizeof(uint64_t));
    dispatch_group_async(ple_group(), ple_queue(), ^{
        if (ple_gather(s, ids, count, (uint8_t *)dst_buf) != 0)
            __atomic_store_n(&g_ple_async_failed, 1, __ATOMIC_RELEASE);
        free(ids);
    });
    return 0;
}

int64_t jet_ple_wait(void) {
    ple_drain();
    return __atomic_exchange_n(&g_ple_async_failed, 0, __ATOMIC_ACQ_REL) ? -1 : 0;
}

// =========================================================================
// Raw File Helpers for Streaming GGUF Header Parsing in Clack
// =========================================================================

int64_t jet_file_open_ro(const char *path, uint64_t *out_size) {
    if (!path) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    (void)fcntl(fd, F_RDAHEAD, 1);
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -1;
    }
    if (out_size) *out_size = (uint64_t)st.st_size;
    return (int64_t)fd;
}

int64_t jet_file_pread(int64_t fd, uint64_t offset, void *dst, uint64_t len) {
    if (fd < 0 || !dst) return -1;
    uint8_t *p = (uint8_t *)dst;
    uint64_t done = 0;
    while (done < len) {
        ssize_t n = pread((int)fd, p + done, (size_t)(len - done), (off_t)(offset + done));
        if (n <= 0) return -1;
        done += (uint64_t)n;
    }
    return (int64_t)done;
}

void jet_file_close(int64_t fd) {
    if (fd >= 0) close((int)fd);
}

// =========================================================================
// ImageIO / CoreGraphics Decoder for Qwen4 Vision (mmproj)
// =========================================================================

// The size to encode an image at: sides are multiples of `factor`, near the original's shape, with an area between
// min_pixels and max_pixels where that is possible.
static void vision_fit(double w, double h, uint32_t factor, uint32_t min_pixels, uint32_t max_pixels,
                       uint32_t *out_w, uint32_t *out_h) {
    double f = (double)factor;
    double fw = fmax(f, rint(w / f) * f), fh = fmax(f, rint(h / f) * f);
    if (fw * fh > (double)max_pixels) {
        double shrink = sqrt(w * h / (double)max_pixels);
        fw = fmax(f, floor(w / shrink / f) * f);
        fh = fmax(f, floor(h / shrink / f) * f);
    } else if (fw * fh < (double)min_pixels) {
        double grow = sqrt((double)min_pixels / (w * h));
        fw = ceil(w * grow / f) * f;
        fh = ceil(h * grow / f) * f;
    }
    *out_w = (uint32_t)fw;
    *out_h = (uint32_t)fh;
}

int64_t jet_vision_decode_image(const uint8_t *img_bytes, uint64_t img_len, uint32_t factor,
                                uint32_t min_pixels, uint32_t max_pixels,
                                uint8_t *out_rgb, uint64_t out_bytes, uint32_t *out_w, uint32_t *out_h) {
    @autoreleasepool {
        if (!img_bytes || img_len == 0 || factor == 0 || !out_rgb || !out_w || !out_h) return -1;
        CFDataRef data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, img_bytes, (CFIndex)img_len, kCFAllocatorNull);
        if (!data) return -1;
        CGImageSourceRef src = CGImageSourceCreateWithData(data, NULL);
        CFRelease(data);
        if (!src) return -1;
        NSDictionary *info = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, NULL));
        int64_t pw = [info[(__bridge NSString *)kCGImagePropertyPixelWidth] longLongValue];
        int64_t ph = [info[(__bridge NSString *)kCGImagePropertyPixelHeight] longLongValue];
        if (pw <= 0 || ph <= 0) { CFRelease(src); return -1; }
        if (pw > JET_IMAGE_MAX_PIXELS / ph || pw > 200 * ph || ph > 200 * pw) { CFRelease(src); return -2; }
        CGImageRef img = NULL;
        if ([info[(__bridge NSString *)kCGImagePropertyOrientation] intValue] > 1) { // a photo stored on its side
            NSDictionary *upright = @{
                (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
                (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform : @YES,
                (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize : @(pw > ph ? pw : ph),
            };
            img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)upright);
        } else {
            img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        }
        CFRelease(src);
        if (!img) return -1;

        uint32_t w = 0, h = 0;
        vision_fit((double)CGImageGetWidth(img), (double)CGImageGetHeight(img), factor, min_pixels, max_pixels, &w, &h);
        size_t pixels = (size_t)w * (size_t)h;
        if ((uint64_t)pixels * 3 > out_bytes) { CGImageRelease(img); return -2; }

        uint8_t *rgbx = (uint8_t *)malloc(pixels * 4);
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef cg = rgbx ? CGBitmapContextCreate(rgbx, w, h, 8, (size_t)w * 4, srgb,
                                                       (CGBitmapInfo)kCGImageAlphaNoneSkipLast) : NULL;
        CGColorSpaceRelease(srgb);
        if (!cg) { free(rgbx); CGImageRelease(img); return -1; }
        CGRect all = CGRectMake(0, 0, w, h);
        CGContextSetRGBFillColor(cg, 1.0, 1.0, 1.0, 1.0); // behind transparent pixels
        CGContextFillRect(cg, all);
        CGContextSetInterpolationQuality(cg, kCGInterpolationHigh);
        CGContextDrawImage(cg, all, img);
        CGContextRelease(cg);
        CGImageRelease(img);
        for (size_t i = 0; i < pixels; i++) memcpy(out_rgb + i * 3, rgbx + i * 4, 3);
        free(rgbx);
        *out_w = w;
        *out_h = h;
        return (int64_t)(pixels * 3);
    }
}

// =========================================================================
// Clack FFI Convenience Wrappers (ClackString / ClackVec <-> Metal 4.0 HAL)
// =========================================================================
#if __has_include("clack_rt.h")
#include "clack_rt.h"

int64_t jet_cl_init(ClackString metallib_path) {
    char tmp[1024];
    size_t n = metallib_path.len < sizeof(tmp) - 1 ? metallib_path.len : sizeof(tmp) - 1;
    memcpy(tmp, metallib_path.data, n);
    tmp[n] = '\0';
    return jet_m4_init(tmp);
}

int64_t jet_cl_mmap_file(int64_t ctx, ClackString path) {
    char tmp[1024];
    size_t n = path.len < sizeof(tmp) - 1 ? path.len : sizeof(tmp) - 1;
    memcpy(tmp, path.data, n);
    tmp[n] = '\0';
    int64_t sz = 0;
    return jet_m4_mmap_file(ctx, tmp, &sz);
}

int64_t jet_cl_get_pipeline(int64_t ctx, ClackString name) {
    char tmp[256];
    size_t n = name.len < sizeof(tmp) - 1 ? name.len : sizeof(tmp) - 1;
    memcpy(tmp, name.data, n);
    tmp[n] = '\0';
    return jet_m4_get_pipeline(ctx, tmp);
}

int64_t jet_cl_write_bytes(int64_t ctx, int64_t buf_id, int64_t offset, const ClackVec *data) {
    if (!data || data->len == 0) return 0;
    return jet_m4_write_buffer(ctx, buf_id, (uint64_t)offset, data->data, (uint64_t)data->len);
}

int64_t jet_cl_read_bytes(int64_t ctx, int64_t buf_id, int64_t offset, ClackVec *out, int64_t len) {
    if (!out || len <= 0) return -1;
    clack_vec_clear(out);
    clack_vec_reserve(out, (size_t)len);
    int64_t rc = jet_m4_read_buffer(ctx, buf_id, (uint64_t)offset, out->data, (uint64_t)len);
    if (rc == 0) out->len = (size_t)len;
    return rc;
}

void jet_cl_cmd_set_bytes(int64_t ctx, int64_t index, const ClackVec *data) {
    if (!data || data->len == 0) return;
    jet_m4_cmd_set_bytes(ctx, (uint32_t)index, data->data, (uint64_t)data->len);
}

void jet_cl_cmd_set_u32x8(int64_t ctx, int64_t index,
                          int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                          int64_t a4, int64_t a5, int64_t a6, int64_t a7) {
    uint32_t words[8] = {
        (uint32_t)a0, (uint32_t)a1, (uint32_t)a2, (uint32_t)a3,
        (uint32_t)a4, (uint32_t)a5, (uint32_t)a6, (uint32_t)a7
    };
    jet_m4_cmd_set_bytes(ctx, (uint32_t)index, words, sizeof(words));
}

void jet_cl_cmd_set_u32x16(int64_t ctx, int64_t index,
                           int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                           int64_t a4, int64_t a5, int64_t a6, int64_t a7,
                           int64_t b0, int64_t b1, int64_t b2, int64_t b3,
                           int64_t b4, int64_t b5, int64_t b6, int64_t b7) {
    uint32_t words[16] = {
        (uint32_t)a0, (uint32_t)a1, (uint32_t)a2, (uint32_t)a3,
        (uint32_t)a4, (uint32_t)a5, (uint32_t)a6, (uint32_t)a7,
        (uint32_t)b0, (uint32_t)b1, (uint32_t)b2, (uint32_t)b3,
        (uint32_t)b4, (uint32_t)b5, (uint32_t)b6, (uint32_t)b7
    };
    jet_m4_cmd_set_bytes(ctx, (uint32_t)index, words, sizeof(words));
}

int64_t jet_cl_f32_bits(double v) {
    float f = (float)v;
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return (int64_t)u;
}

int64_t jet_cl_write_u32(int64_t ctx, int64_t buf_id, int64_t offset, int64_t val) {
    uint32_t u = (uint32_t)val;
    return jet_m4_write_buffer(ctx, buf_id, (uint64_t)offset, &u, 4);
}

int64_t jet_cl_read_u32(int64_t ctx, int64_t buf_id, int64_t offset) {
    uint32_t u = 0;
    if (jet_m4_read_buffer(ctx, buf_id, (uint64_t)offset, &u, 4) != 0) return -1;
    return (int64_t)u;
}

double jet_cl_read_f32(int64_t ctx, int64_t buf_id, int64_t offset) {
    float f = 0.0f;
    if (jet_m4_read_buffer(ctx, buf_id, (uint64_t)offset, &f, 4) != 0) return 0.0;
    return (double)f;
}

int64_t jet_cl_ple_open(ClackString path, int64_t data_offset, int64_t total_rows, int64_t row_bytes,
                        int64_t cache_bytes) {
    char tmp[1024];
    size_t n = path.len < sizeof(tmp) - 1 ? path.len : sizeof(tmp) - 1;
    memcpy(tmp, path.data, n);
    tmp[n] = '\0';
    return jet_ple_open(tmp, (uint64_t)data_offset, (uint64_t)total_rows, (uint32_t)row_bytes, (uint64_t)cache_bytes);
}

static uint8_t *buffer_span(int64_t ctx, int64_t buf_id, int64_t offset, uint64_t len) {
    uint8_t *base = (uint8_t *)jet_m4_buffer_ptr(ctx, buf_id);
    if (!base || offset < 0 || !in_range((uint64_t)offset, len, get_ctx(ctx)->buffers[buf_id].length)) return NULL;
    return base + offset;
}

void jet_cl_profile_mark(int64_t ctx, int64_t phase) {
    jet_m4_profile_mark(ctx, (uint32_t)phase);
}

uint64_t jet_cl_gpu_address(int64_t ctx, int64_t buf_id, int64_t offset) {
    return jet_m4_buffer_gpu_addr(ctx, buf_id) + (uint64_t)offset;
}

int64_t jet_cl_zero(int64_t ctx, int64_t buf_id, int64_t offset, int64_t len) {
    uint8_t *p = buffer_span(ctx, buf_id, offset, (uint64_t)len);
    if (!p) return -1;
    memset(p, 0, (size_t)len);
    return 0;
}

int64_t jet_cl_copy(int64_t ctx, int64_t src_id, int64_t src_offset, int64_t dst_id, int64_t dst_offset, int64_t len) {
    uint8_t *src = buffer_span(ctx, src_id, src_offset, (uint64_t)len);
    uint8_t *dst = buffer_span(ctx, dst_id, dst_offset, (uint64_t)len);
    if (!src || !dst) return -1;
    memmove(dst, src, (size_t)len);
    return 0;
}

int64_t jet_cl_read_f32s(int64_t ctx, int64_t buf_id, int64_t offset, ClackVec *out, int64_t count) {
    uint8_t *p = buffer_span(ctx, buf_id, offset, (uint64_t)count * 4);
    if (!p || !out || out->elem_size != 4) return -1;
    clack_vec_clear(out);
    clack_vec_reserve(out, (size_t)count);
    memcpy(out->data, p, (size_t)count * 4);
    out->len = (size_t)count;
    return 0;
}

// Converts `count` elements of ggml type F32 (0), F16 (1), Q8_0 (8) or BF16 (30) to F32 or BF16.
int64_t jet_cl_convert(int64_t ctx, int64_t src_id, int64_t src_offset, int64_t src_type, int64_t count,
                       int64_t dst_id, int64_t dst_offset, int64_t dst_type) {
    uint64_t bytes = src_type == 8 ? (uint64_t)count / 32 * 34 : (uint64_t)count * (src_type == 0 ? 4 : 2);
    const uint8_t *src = buffer_span(ctx, src_id, src_offset, bytes);
    uint8_t *dst = buffer_span(ctx, dst_id, dst_offset, (uint64_t)count * (dst_type == 0 ? 4 : 2));
    if (!src || !dst || (src_type == 8 && count % 32) || (dst_type != 0 && dst_type != 30)) return -1;
    for (int64_t i = 0; i < count; i++) {
        float v = 0.0f;
        if (src_type == 0) {
            memcpy(&v, src + i * 4, 4);
        } else if (src_type == 1) {
            __fp16 h;
            memcpy(&h, src + i * 2, 2);
            v = (float)h;
        } else if (src_type == 8) {
            const uint8_t *block = src + i / 32 * 34;
            __fp16 scale;
            memcpy(&scale, block, 2);
            v = (float)scale * (float)(int8_t)block[2 + i % 32];
        } else if (src_type == 30) {
            uint16_t h;
            memcpy(&h, src + i * 2, 2);
            uint32_t bits = (uint32_t)h << 16;
            memcpy(&v, &bits, 4);
        } else {
            return -1;
        }
        if (dst_type == 0) {
            memcpy(dst + i * 4, &v, 4);
        } else {
            uint32_t bits;
            memcpy(&bits, &v, 4);
            uint16_t h = (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16); // nearest, ties to even
            memcpy(dst + i * 2, &h, 2);
        }
    }
    return 0;
}


int64_t jet_cl_file_open_ro(ClackString path) {
    char tmp[1024];
    size_t n = path.len < sizeof(tmp) - 1 ? path.len : sizeof(tmp) - 1;
    memcpy(tmp, path.data, n);
    tmp[n] = '\0';
    uint64_t sz = 0;
    return jet_file_open_ro(tmp, &sz);
}

int64_t jet_cl_file_pread(int64_t fd, int64_t offset, ClackVec *out, int64_t len) {
    if (!out || len <= 0) return -1;
    clack_vec_clear(out);
    clack_vec_reserve(out, (size_t)len);
    int64_t r = jet_file_pread(fd, (uint64_t)offset, out->data, (uint64_t)len);
    if (r > 0) out->len = (size_t)r;
    return r;
}

void jet_cl_file_close(int64_t fd) {
    jet_file_close(fd);
}

int64_t jet_cl_now_ns(void) {
    return (int64_t)jet_now_ns();
}

// Decodes to RGB8 rows at the start of dst. Returns width << 32 | height, -1 if it is no image, -2 if it is too large.
int64_t jet_cl_vision_decode_to_buf(int64_t ctx, const ClackVec *img_bytes, int64_t factor,
                                    int64_t min_pixels, int64_t max_pixels, int64_t dst_buf_id) {
    uint8_t *dst = buffer_span(ctx, dst_buf_id, 0, 0);
    if (!img_bytes || !dst) return -1;
    uint32_t w = 0, h = 0;
    int64_t n = jet_vision_decode_image((const uint8_t *)img_bytes->data, (uint64_t)img_bytes->len, (uint32_t)factor,
                                        (uint32_t)min_pixels, (uint32_t)max_pixels, dst,
                                        get_ctx(ctx)->buffers[dst_buf_id].length, &w, &h);
    return n < 0 ? n : (int64_t)w << 32 | (int64_t)h;
}

// `count` u32 values as little-endian bytes, in one call.
int64_t jet_cl_read_u32_vec(int64_t ctx, int64_t buf_id, int64_t offset, ClackVec *out_bytes, int64_t count) {
    if (!out_bytes || out_bytes->elem_size != 1 || count < 0) return -1;
    const uint8_t *src = buffer_span(ctx, buf_id, offset, (uint64_t)count * 4);
    if (!src) return -1;
    clack_vec_clear(out_bytes);
    clack_vec_reserve(out_bytes, (size_t)count * 4);
    memcpy(out_bytes->data, src, (size_t)count * 4);
    out_bytes->len = (size_t)count * 4;
    return 0;
}

int64_t jet_cl_write_u32_vec(int64_t ctx, int64_t buf_id, int64_t offset, const ClackVec *bytes, int64_t count) {
    if (!bytes || bytes->elem_size != 1 || count < 0 || (uint64_t)bytes->len < (uint64_t)count * 4) return -1;
    uint8_t *dst = buffer_span(ctx, buf_id, offset, (uint64_t)count * 4);
    if (!dst) return -1;
    memcpy(dst, bytes->data, (size_t)count * 4);
    return 0;
}
#endif

#if __has_include("clack_rt.h")
// Compute Qwen4 PLE SplitMix64 n-gram row IDs on CPU and gather raw IQ4_NL rows directly
// into a unified-memory Metal buffer (ZERO command buffer split, ZERO GPU host_step_wait spin!).
// tokens: packed u32 array [n_tokens]; prior2: [tok_{t-2}, tok_{t-1}] (eos if unavailable)
// multipliers: u64[3], head_offsets: u64[16], head_vocabs: u64[16]
// parents: NULL when each token follows the one before it, else packed u32 [n_tokens]: the earlier token that each one
// follows (the first follows the prior, and its entry is ignored)
static int64_t ple_hash_run(int64_t async, int64_t ctx, int64_t ple_id,
                                   const ClackVec *tokens_u32_bytes, const ClackVec *parents_u32_bytes,
                                   int64_t prior_m2, int64_t prior_m1,
                                   int64_t eos_token,
                                   const ClackVec *mults_u64_bytes,
                                   const ClackVec *offsets_u64_bytes,
                                   const ClackVec *vocabs_u64_bytes,
                                   int64_t dst_buf_id, int64_t dst_offset) {
    if (!tokens_u32_bytes || tokens_u32_bytes->len < 4) return 0;
    if (!mults_u64_bytes || mults_u64_bytes->len < 24) return -1;
    if (!offsets_u64_bytes || offsets_u64_bytes->len < 128) return -1;
    if (!vocabs_u64_bytes || vocabs_u64_bytes->len < 128) return -1;

    uint32_t n_tok = (uint32_t)(tokens_u32_bytes->len / 4);
    const uint32_t *toks = (const uint32_t *)tokens_u32_bytes->data;
    const uint32_t *parents = NULL;
    if (parents_u32_bytes) {
        if (parents_u32_bytes->len / 4 < n_tok) return -1;
        parents = (const uint32_t *)parents_u32_bytes->data;
        for (uint32_t t = 1; t < n_tok; t++) if (parents[t] >= t) return -1;
    }
    const uint64_t *mult = (const uint64_t *)mults_u64_bytes->data;
    const uint64_t *offs = (const uint64_t *)offsets_u64_bytes->data;
    const uint64_t *vocs = (const uint64_t *)vocabs_u64_bytes->data;
    uint32_t eos = (uint32_t)eos_token;

    uint32_t total_rows = n_tok * 16u;
    JetM4Context *c = get_ctx(ctx);
    uint8_t *dst_ptr = c && ple_row_bytes(ple_id) ?
        buffer_span(ctx, dst_buf_id, dst_offset, (uint64_t)total_rows * ple_row_bytes(ple_id)) : NULL;
    if (!dst_ptr) return -1;

    uint64_t stack_ids[256];
    uint64_t *ids = (total_rows <= 256) ? stack_ids : (uint64_t *)malloc((size_t)total_rows * sizeof(uint64_t));
    if (!ids) return -1;

    for (uint32_t t = 0; t < n_tok; t++) {
        uint64_t c0 = (uint64_t)toks[t];
        // The two tokens before it; nothing reaches back past an end of sequence.
        int64_t m1 = prior_m1, m2 = prior_m2;
        if (t > 0) {
            uint32_t p = parents ? parents[t] : t - 1;
            m1 = toks[p];
            m2 = p == 0 ? prior_m1 : (int64_t)toks[parents ? parents[p] : p - 1];
        }
        uint64_t c1 = m1 < 0 ? (uint64_t)eos : (uint64_t)m1;
        uint64_t c2 = c1 == (uint64_t)eos || m2 < 0 ? (uint64_t)eos : (uint64_t)m2;
        uint64_t mix2 = (c0 * mult[0]) ^ (c1 * mult[1]);
        uint64_t mix3 = mix2 ^ (c2 * mult[2]);
        for (uint32_t h = 0; h < 8; h++) {
            uint64_t v2 = vocs[h] ? vocs[h] : 1ULL;
            ids[t * 16u + h] = (mix2 % v2) + offs[h];
        }
        for (uint32_t h = 0; h < 8; h++) {
            uint64_t v3 = vocs[8u + h] ? vocs[8u + h] : 1ULL;
            ids[t * 16u + 8u + h] = (mix3 % v3) + offs[8u + h];
        }
    }

    int64_t rc = async ? jet_ple_gather_rows_async(ple_id, ids, total_rows, dst_ptr)
                       : jet_ple_gather_rows(ple_id, ids, total_rows, dst_ptr);
    if (ids != stack_ids) free(ids);
    return rc;
}

#define JET_PLE_HASH_WRAPPER(name, async) \
    int64_t name(int64_t ctx, int64_t ple_id, const ClackVec *tokens, int64_t prior_m2, int64_t prior_m1, \
                 int64_t eos_token, const ClackVec *mults, const ClackVec *offsets, const ClackVec *vocabs, \
                 int64_t dst_buf_id, int64_t dst_offset) { \
        return ple_hash_run(async, ctx, ple_id, tokens, NULL, prior_m2, prior_m1, eos_token, mults, offsets, vocabs, \
                            dst_buf_id, dst_offset); \
    }
JET_PLE_HASH_WRAPPER(jet_cl_ple_hash_and_gather, 0)
JET_PLE_HASH_WRAPPER(jet_cl_ple_hash_and_gather_async, 1)

int64_t jet_cl_ple_hash_tree_and_gather_async(int64_t ctx, int64_t ple_id, const ClackVec *tokens_u32_bytes,
                                              const ClackVec *parents_u32_bytes, int64_t prior_m2, int64_t prior_m1,
                                              int64_t eos_token, const ClackVec *mults_u64_bytes,
                                              const ClackVec *offsets_u64_bytes, const ClackVec *vocabs_u64_bytes,
                                              int64_t dst_buf_id, int64_t dst_offset) {
    if (!parents_u32_bytes) return -1;
    return ple_hash_run(1, ctx, ple_id, tokens_u32_bytes, parents_u32_bytes, prior_m2, prior_m1, eos_token,
                        mults_u64_bytes, offsets_u64_bytes, vocabs_u64_bytes, dst_buf_id, dst_offset);
}

int64_t jet_cl_ple_wait(void) {
    return jet_ple_wait();
}
#endif

void jet_m4_cmd_dispatch_threads(int64_t ctx,
                                 uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                 uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder) return;
    c->unordered = c->dispatched = 1;
    __unsafe_unretained id encoder = c->encoder;
    c->call.dispatch_threads(encoder, @selector(dispatchThreads:threadsPerThreadgroup:),
                             MTLSizeMake(grid_x, grid_y, grid_z), MTLSizeMake(tg_x, tg_y, tg_z));
}

// ---- GPU-side Blit Copy/Fill, Zero-Copy File Pread, and Parallel PSO Precompile ----

int64_t jet_m4_cmd_copy(int64_t ctx, int64_t src_id, int64_t src_off,
                        int64_t dst_id, int64_t dst_off, int64_t len) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder || len <= 0 || src_off < 0 || dst_off < 0) return -1;
    if (src_id <= 0 || src_id >= JET_MAX_BUFFERS || !c->buffers[src_id].in_use || !c->buffers[src_id].buf) return -1;
    if (dst_id <= 0 || dst_id >= JET_MAX_BUFFERS || !c->buffers[dst_id].in_use || !c->buffers[dst_id].buf) return -1;
    if (!in_range((uint64_t)src_off, (uint64_t)len, c->buffers[src_id].length)) return -1;
    if (!in_range((uint64_t)dst_off, (uint64_t)len, c->buffers[dst_id].length)) return -1;
    if (c->needs_blit_barrier) {
        MTLStages after = c->needs_blit_barrier;
        c->needs_blit_barrier = 0;
        __unsafe_unretained id encoder = c->encoder;
        c->call.barrier(encoder, @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
                        after, MTLStageBlit, MTL4VisibilityOptionDevice);
    }
    [c->encoder copyFromBuffer:c->buffers[src_id].buf
                  sourceOffset:(NSUInteger)src_off
                      toBuffer:c->buffers[dst_id].buf
             destinationOffset:(NSUInteger)dst_off
                          size:(NSUInteger)len];
    c->unordered_blit = c->dispatched = 1;
    return 0;
}

int64_t jet_m4_cmd_fill(int64_t ctx, int64_t dst_id, int64_t dst_off, int64_t len, int32_t val) {
    JetM4Context *c = get_ctx(ctx);
    if (!c || !c->recording || !c->encoder || len <= 0 || dst_off < 0) return -1;
    if (dst_id <= 0 || dst_id >= JET_MAX_BUFFERS || !c->buffers[dst_id].in_use || !c->buffers[dst_id].buf) return -1;
    if (!in_range((uint64_t)dst_off, (uint64_t)len, c->buffers[dst_id].length)) return -1;
    if (c->needs_blit_barrier) {
        MTLStages after = c->needs_blit_barrier;
        c->needs_blit_barrier = 0;
        __unsafe_unretained id encoder = c->encoder;
        c->call.barrier(encoder, @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
                        after, MTLStageBlit, MTL4VisibilityOptionDevice);
    }
    [c->encoder fillBuffer:c->buffers[dst_id].buf
                     range:NSMakeRange((NSUInteger)dst_off, (NSUInteger)len)
                     value:(uint8_t)val];
    c->unordered_blit = c->dispatched = 1;
    return 0;
}

int64_t jet_cl_file_pread_buf(int64_t ctx, int64_t fd, int64_t file_off,
                              int64_t buf_id, int64_t buf_off, int64_t len) {
    if (fd < 0 || file_off < 0 || len < 0) return -1;
    if (len == 0) return 0;
    uint8_t *dst = buffer_span(ctx, buf_id, buf_off, (uint64_t)len);
    if (!dst) return -1;
    int64_t got = jet_file_pread(fd, (uint64_t)file_off, dst, (uint64_t)len);
    return got == len ? 0 : -1;
}

int64_t jet_cl_precompile_pipelines(int64_t ctx, ClackString names_csv) {
    @autoreleasepool {
        JetM4Context *c = get_ctx(ctx);
        if (!c || !c->library || !names_csv.data || names_csv.len == 0) return 0;
        char *copy = (char *)malloc(names_csv.len + 1);
        if (!copy) return -1;
        memcpy(copy, names_csv.data, names_csv.len);
        copy[names_csv.len] = 0;

        const char **list = (const char **)malloc((size_t)JET_MAX_PSOS * sizeof(const char *));
        if (!list) { free(copy); return -1; }
        int count = 0;
        char *p = copy;
        while (*p && count < JET_MAX_PSOS) {
            while (*p == 44) p++;
            if (!*p) break;
            char *start = p;
            while (*p && *p != 44) p++;
            if (*p == 44) *p++ = 0;
            int dup = 0;
            pthread_mutex_lock(&c->lock);
            for (int i = 0; i < c->pso_count; i++) {
                if (strcmp(c->psos[i].name, start) == 0) { dup = 1; break; }
            }
            pthread_mutex_unlock(&c->lock);
            if (!dup) {
                for (int i = 0; i < count; i++) {
                    if (strcmp(list[i], start) == 0) { dup = 1; break; }
                }
            }
            if (!dup) list[count++] = start;
        }
        if (count == 0) { free(list); free(copy); return 0; }

        id<MTLComputePipelineState> __strong *compiled =
            (id<MTLComputePipelineState> __strong *)calloc((size_t)count, sizeof(id<MTLComputePipelineState>));
        if (!compiled) { free(list); free(copy); return -1; }

        id<MTLDevice> dev = c->device;
        id<MTLLibrary> lib = c->library;
        dispatch_apply((size_t)count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                NSString *ns = [NSString stringWithUTF8String:list[i]];
                id<MTLFunction> fn = [lib newFunctionWithName:ns];
                if (!fn) return;
                NSError *err = nil;
                id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (pso) compiled[i] = pso;
            }
        });

        pthread_mutex_lock(&c->lock);
        for (int i = 0; i < count; i++) {
            if (!compiled[i]) continue;
            int exists = 0;
            for (int j = 0; j < c->pso_count; j++) {
                if (strcmp(c->psos[j].name, list[i]) == 0) { exists = 1; break; }
            }
            if (exists || c->pso_count >= JET_MAX_PSOS) continue;
            int idx = c->pso_count++;
            strncpy(c->psos[idx].name, list[i], sizeof(c->psos[idx].name) - 1);
            c->psos[idx].name[sizeof(c->psos[idx].name) - 1] = 0;
            c->psos[idx].pso = compiled[i];
            c->psos[idx].in_use = 1;
        }
        pthread_mutex_unlock(&c->lock);

        for (int i = 0; i < count; i++) compiled[i] = nil;
        free(compiled);
        free(list);
        free(copy);
        return 0;
    }
}

// Parallel zero-copy pread of N pieces {file_off, buf_id, buf_off, len} (4 x u64 each) via GCD dispatch_apply.
int64_t jet_cl_file_pread_batch(int64_t ctx, int64_t fd, const ClackVec *pieces_u64_bytes) {
    if (fd < 0 || !pieces_u64_bytes || (pieces_u64_bytes->len % 32) != 0) return -1;
    size_t count = pieces_u64_bytes->len / 32;
    if (count == 0) return 0;
    if (!pieces_u64_bytes->data) return -1;
    const uint64_t *recs = (const uint64_t *)pieces_u64_bytes->data;
    __block int failed = 0;
    if (count == 1) {
        return jet_cl_file_pread_buf(ctx, fd, (int64_t)recs[0], (int64_t)recs[1], (int64_t)recs[2], (int64_t)recs[3]);
    }
    size_t workers = count < 8 ? count : 8;
    dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
        for (size_t i = w; i < count; i += workers) {
            if (__atomic_load_n(&failed, __ATOMIC_RELAXED)) return;
            const uint64_t *r = recs + i * 4;
            if (jet_cl_file_pread_buf(ctx, fd, (int64_t)r[0], (int64_t)r[1], (int64_t)r[2], (int64_t)r[3]) != 0) {
                __atomic_store_n(&failed, 1, __ATOMIC_RELEASE);
                return;
            }
        }
    });
    return __atomic_load_n(&failed, __ATOMIC_ACQUIRE) ? -1 : 0;
}
