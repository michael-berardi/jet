#ifndef JET_METAL4_H
#define JET_METAL4_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque integer handles (safe to pass across Clack FFI as i64)
// 0 = invalid/error; >0 = valid handle.

// Lifecycle & Device info
int64_t jet_m4_init(const char *metallib_path);
void    jet_m4_shutdown(int64_t ctx);
int64_t jet_m4_device_working_set_bytes(int64_t ctx);
int64_t jet_m4_supports_metal4(int64_t ctx);
int64_t jet_m4_supports_apple10(int64_t ctx);

// Memory / Buffers (zero-copy mmap + private/shared unified GPU buffers)
int64_t jet_m4_mmap_file(int64_t ctx, const char *path, int64_t *out_size);
int64_t jet_m4_alloc_buffer(int64_t ctx, uint64_t bytes, int32_t storage_mode); // 0=shared, 1=private
void    jet_m4_free_buffer(int64_t ctx, int64_t buf_id);
void   *jet_m4_buffer_ptr(int64_t ctx, int64_t buf_id);
uint64_t jet_m4_buffer_gpu_addr(int64_t ctx, int64_t buf_id);
int64_t jet_m4_write_buffer(int64_t ctx, int64_t buf_id, uint64_t offset, const void *src, uint64_t len);
int64_t jet_m4_read_buffer(int64_t ctx, int64_t buf_id, uint64_t offset, void *dst, uint64_t len);
void    jet_m4_commit_residency(int64_t ctx);
// Destroys a mapped file's GPU buffer and evicts its pages once the GPU is done with it (0 ok, -1 error).
// If residency was requested in the last few seconds, call jet_m4_commit_residency again later to unwire.
int64_t jet_m4_mmap_release_pages(int64_t ctx, int64_t buf_id);

// Pipeline State Objects (cached by name)
int64_t jet_m4_get_pipeline(int64_t ctx, const char *kernel_name);

// Native Metal 4.0 Command Graph Recording & Execution
// Uses MTL4CommandQueue + MTL4CommandAllocator ring + MTL4CommandBuffer + MTL4ArgumentTable + MTL4ComputeCommandEncoder
int64_t jet_m4_cmd_begin(int64_t ctx);
void    jet_m4_cmd_barrier(int64_t ctx); // intra-pass memory barrier (only where data dependency exists!)
void    jet_m4_cmd_set_pipeline(int64_t ctx, int64_t pso_id);
void    jet_m4_cmd_set_buffer(int64_t ctx, uint32_t index, int64_t buf_id, uint64_t offset);
void    jet_m4_cmd_set_bytes(int64_t ctx, uint32_t index, const void *data, uint64_t len);
void    jet_m4_cmd_dispatch(int64_t ctx,
                            uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                            uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);
void    jet_m4_cmd_dispatch_indirect(int64_t ctx, int64_t indirect_buf_id, uint64_t offset,
                                     uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);
// Submits what is recorded so far, so that the GPU starts on it, and goes on recording the same pass. What follows waits
// for all of it. Pipeline and bindings do not carry over. 0 on success; -1 ends the pass.
int64_t jet_m4_cmd_flush_continue(int64_t ctx);
// The same after jet_ple_wait. If a row could not be read, nothing recorded since the last split runs, and the pass ends.
int64_t jet_m4_cmd_flush_after_ple(int64_t ctx);
int64_t jet_m4_cmd_commit_and_wait(int64_t ctx); // returns GPU elapsed microseconds (or <0 on error)
int64_t jet_m4_cmd_commit_async(int64_t ctx);    // returns event token >0
int64_t jet_m4_cmd_wait_token(int64_t ctx, int64_t token); // 0, or -1 on a timeout or once any GPU work has failed

// GPU time per phase of a pass. A mark waits for the work before it and ends a phase (0..15).
int64_t jet_m4_profile_start(int64_t ctx); // 0 on success, before the first pass
void    jet_m4_profile_mark(int64_t ctx, uint32_t phase);
int64_t jet_m4_profile_phase_ns(int64_t ctx, int64_t phase); // of the last pass that was waited for
int64_t jet_m4_profile_encode_ns(int64_t ctx);
int64_t jet_m4_profile_wait_ns(int64_t ctx);

// Fast parallel PLE SSD reader + in-memory LRU hot cache (zero GPU spin!)
int64_t jet_ple_open(const char *split2_path, uint64_t data_offset, uint64_t total_rows, uint32_t row_bytes,
                     uint64_t cache_bytes);
void    jet_ple_close(int64_t ple_id);
int64_t jet_ple_gather_rows(int64_t ple_id, const uint64_t *row_indices, uint32_t count, void *dst_buf);
// Starts a gather on a background queue (row_indices are copied; dst_buf must live until jet_ple_wait).
// Call jet_ple_wait before committing any GPU work that reads dst_buf.
int64_t jet_ple_gather_rows_async(int64_t ple_id, const uint64_t *row_indices, uint32_t count, void *dst_buf);
int64_t jet_ple_wait(void); // 0, or -1 if any async gather since the last wait failed

// High-resolution monotonic clock (nanoseconds)
uint64_t jet_now_ns(void);

// Memory-mapped raw file helper for Clack GGUF header parsing
int64_t jet_file_open_ro(const char *path, uint64_t *out_size);
int64_t jet_file_pread(int64_t fd, uint64_t offset, void *dst, uint64_t len);
void    jet_file_close(int64_t fd);

// Decodes an image file (PNG, JPEG, WebP, ...) to RGB8 rows [h][w][3], upright, on white, resized so that both sides are
// multiples of `factor` and the area is between min_pixels and max_pixels.
// Returns the bytes written, -1 if it is not a readable image, -2 if it is too large, too narrow or does not fit.
int64_t jet_vision_decode_image(const uint8_t *img_bytes, uint64_t img_len, uint32_t factor,
                                uint32_t min_pixels, uint32_t max_pixels,
                                uint8_t *out_rgb, uint64_t out_bytes, uint32_t *out_w, uint32_t *out_h);

#if __has_include("clack_rt.h")
#include "clack_rt.h"
int64_t jet_cl_ple_hash_and_gather_async(int64_t ctx, int64_t ple_id, const ClackVec *tokens_u32_bytes,
                                         int64_t prior_m2, int64_t prior_m1, int64_t eos_token,
                                         const ClackVec *mults_u64_bytes, const ClackVec *offsets_u64_bytes,
                                         const ClackVec *vocabs_u64_bytes, int64_t dst_buf_id, int64_t dst_offset);
// The same for a draft tree: parents_u32_bytes[t] < t is the token that token t follows (entry 0 is ignored).
int64_t jet_cl_ple_hash_tree_and_gather_async(int64_t ctx, int64_t ple_id, const ClackVec *tokens_u32_bytes,
                                              const ClackVec *parents_u32_bytes, int64_t prior_m2, int64_t prior_m1,
                                              int64_t eos_token, const ClackVec *mults_u64_bytes,
                                              const ClackVec *offsets_u64_bytes, const ClackVec *vocabs_u64_bytes,
                                              int64_t dst_buf_id, int64_t dst_offset);
int64_t jet_cl_ple_wait(void);
int64_t jet_cl_read_u32_vec(int64_t ctx, int64_t buf_id, int64_t offset, ClackVec *out_bytes, int64_t count);
int64_t jet_cl_write_u32_vec(int64_t ctx, int64_t buf_id, int64_t offset, const ClackVec *bytes, int64_t count);
#endif

#ifdef __cplusplus
}
#endif

#endif // JET_METAL4_H
// Note: also exposed for non-uniform thread grids
void jet_m4_cmd_dispatch_threads(int64_t ctx,
                                 uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                 uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);
