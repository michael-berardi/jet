// SPDX-License-Identifier: Apache-2.0
// Safe Clack bindings to Jet's native macOS Metal 4.0 Hardware Abstraction Layer.

extern "C" {
    #[axiom]
    fn jet_cl_init(metallib_path: String) -> i64;
    #[axiom]
    fn jet_m4_shutdown(ctx: i64);
    #[axiom]
    fn jet_m4_device_working_set_bytes(ctx: i64) -> i64;
    #[axiom]
    fn jet_m4_supports_metal4(ctx: i64) -> i64;
    #[axiom]
    fn jet_cl_mmap_file(ctx: i64, path: String) -> i64;
    #[axiom]
    fn jet_m4_alloc_buffer(ctx: i64, bytes: u64, storage_mode: i32) -> i64;
    #[axiom]
    fn jet_m4_free_buffer(ctx: i64, buf_id: i64);
    #[axiom]
    fn jet_cl_write_bytes(ctx: i64, buf_id: i64, offset: i64, data: &Vec<u8>) -> i64;
    #[axiom]
    fn jet_cl_read_bytes(ctx: i64, buf_id: i64, offset: i64, out: &mut Vec<u8>, len: i64) -> i64;
    #[axiom]
    fn jet_cl_write_u32(ctx: i64, buf_id: i64, offset: i64, val: i64) -> i64;
    #[axiom]
    fn jet_cl_read_u32(ctx: i64, buf_id: i64, offset: i64) -> i64;
    #[axiom]
    fn jet_cl_read_f32(ctx: i64, buf_id: i64, offset: i64) -> f64;
    #[axiom]
    fn jet_m4_commit_residency(ctx: i64);
    #[axiom]
    fn jet_cl_get_pipeline(ctx: i64, name: String) -> i64;
    #[axiom]
    fn jet_m4_cmd_begin(ctx: i64) -> i64;
    #[axiom]
    fn jet_m4_cmd_barrier(ctx: i64);
    #[axiom]
    fn jet_m4_cmd_set_pipeline(ctx: i64, pso_id: i64);
    #[axiom]
    fn jet_m4_cmd_set_buffer(ctx: i64, index: u32, buf_id: i64, offset: u64);
    #[axiom]
    fn jet_cl_cmd_set_bytes(ctx: i64, index: i64, data: &Vec<u8>);
    #[axiom]
    fn jet_cl_cmd_set_u32x8(
        ctx: i64, index: i64,
        a0: i64, a1: i64, a2: i64, a3: i64,
        a4: i64, a5: i64, a6: i64, a7: i64
    );
    #[axiom]
    fn jet_cl_cmd_set_u32x16(
        ctx: i64, index: i64,
        a0: i64, a1: i64, a2: i64, a3: i64,
        a4: i64, a5: i64, a6: i64, a7: i64,
        b0: i64, b1: i64, b2: i64, b3: i64,
        b4: i64, b5: i64, b6: i64, b7: i64
    );
    #[axiom]
    fn jet_cl_f32_bits(v: f64) -> i64;
    #[axiom]
    fn jet_m4_cmd_dispatch(
        ctx: i64,
        gx: u32, gy: u32, gz: u32,
        tx: u32, ty: u32, tz: u32
    );
    #[axiom]
    fn jet_m4_cmd_dispatch_indirect(
        ctx: i64, indirect_buf_id: i64, offset: u64,
        tx: u32, ty: u32, tz: u32
    );
    #[axiom]
    fn jet_m4_cmd_commit_and_wait(ctx: i64) -> i64;
    #[axiom]
    fn jet_m4_cmd_commit_async(ctx: i64) -> i64;
    #[axiom]
    fn jet_m4_cmd_wait_token(ctx: i64, token: i64) -> i64;
    #[axiom]
    fn jet_cl_ple_open(path: String, data_offset: i64, total_rows: i64, row_bytes: i64, cache_bytes: i64) -> i64;
    #[axiom]
    fn jet_ple_close(ple_id: i64);
    #[axiom]
    fn jet_cl_ple_hash_and_gather(
        ctx: i64, ple_id: i64,
        tokens_u32_bytes: &Vec<u8>,
        prior_m2: i64, prior_m1: i64, eos_token: i64,
        mults_u64_bytes: &Vec<u8>,
        offsets_u64_bytes: &Vec<u8>,
        vocabs_u64_bytes: &Vec<u8>,
        dst_buf_id: i64, dst_offset: i64
    ) -> i64;
    #[axiom]
    fn jet_cl_ple_hash_and_gather_async(
        ctx: i64, ple_id: i64,
        tokens_u32_bytes: &Vec<u8>,
        prior_m2: i64, prior_m1: i64, eos_token: i64,
        mults_u64_bytes: &Vec<u8>,
        offsets_u64_bytes: &Vec<u8>,
        vocabs_u64_bytes: &Vec<u8>,
        dst_buf_id: i64, dst_offset: i64
    ) -> i64;
    #[axiom]
    fn jet_cl_ple_wait() -> i64;
    #[axiom]
    fn jet_m4_mmap_release_pages(ctx: i64, buf_id: i64) -> i64;
    #[axiom]
    fn jet_m4_supports_apple10(ctx: i64) -> i64;
    #[axiom]
    fn jet_m4_buffer_gpu_addr(ctx: i64, buf_id: i64) -> u64;
    #[axiom]
    fn jet_cl_file_open_ro(path: String) -> i64;
    #[axiom]
    fn jet_cl_file_pread(fd: i64, offset: i64, out: &mut Vec<u8>, len: i64) -> i64;
    #[axiom]
    fn jet_cl_file_close(fd: i64);
    #[axiom]
    fn jet_cl_now_ns() -> i64;
    #[axiom]
    fn jet_cl_vision_decode_to_buf(
        ctx: i64, img_bytes: &Vec<u8>, factor: i64, min_pixels: i64, max_pixels: i64, dst_buf_id: i64
    ) -> i64;
    #[axiom]
    fn jet_m4_cmd_flush_continue(ctx: i64) -> i64;
    #[axiom]
    fn jet_m4_cmd_flush_after_ple(ctx: i64) -> i64;
    #[axiom]
    fn jet_cl_read_u32_vec(ctx: i64, buf_id: i64, offset: i64, out_bytes: &mut Vec<u8>, count: i64) -> i64;
    #[axiom]
    fn jet_cl_write_u32_vec(ctx: i64, buf_id: i64, offset: i64, bytes: &Vec<u8>, count: i64) -> i64;
    #[axiom]
    fn jet_cl_ple_hash_tree_and_gather_async(
        ctx: i64, ple_id: i64,
        tokens_u32_bytes: &Vec<u8>, parents_u32_bytes: &Vec<u8>,
        prior_m2: i64, prior_m1: i64, eos_token: i64,
        mults_u64_bytes: &Vec<u8>,
        offsets_u64_bytes: &Vec<u8>,
        vocabs_u64_bytes: &Vec<u8>,
        dst_buf_id: i64, dst_offset: i64
    ) -> i64;
}

pub fn m4_init(metallib_path: &str) -> i64 {
    unsafe { jet_cl_init(metallib_path.to_string()) }
}

pub fn m4_shutdown(ctx: i64) {
    unsafe { jet_m4_shutdown(ctx); }
}

pub fn m4_working_set_bytes(ctx: i64) -> i64 {
    unsafe { jet_m4_device_working_set_bytes(ctx) }
}

pub fn m4_supports_metal4(ctx: i64) -> bool {
    unsafe { jet_m4_supports_metal4(ctx) != 0 }
}

pub fn m4_mmap_file(ctx: i64, path: &str) -> i64 {
    unsafe { jet_cl_mmap_file(ctx, path.to_string()) }
}

pub fn m4_alloc_shared(ctx: i64, bytes: u64) -> i64 {
    unsafe { jet_m4_alloc_buffer(ctx, bytes, 0) }
}

pub fn m4_alloc_private(ctx: i64, bytes: u64) -> i64 {
    unsafe { jet_m4_alloc_buffer(ctx, bytes, 1) }
}

pub fn m4_free_buffer(ctx: i64, buf_id: i64) {
    unsafe { jet_m4_free_buffer(ctx, buf_id); }
}

pub fn m4_write_bytes(ctx: i64, buf_id: i64, offset: i64, data: &Vec<u8>) -> i64 {
    unsafe { jet_cl_write_bytes(ctx, buf_id, offset, data) }
}

pub fn m4_read_bytes(ctx: i64, buf_id: i64, offset: i64, out: &mut Vec<u8>, len: i64) -> i64 {
    unsafe { jet_cl_read_bytes(ctx, buf_id, offset, out, len) }
}

pub fn m4_write_u32(ctx: i64, buf_id: i64, offset: i64, val: u32) -> i64 {
    unsafe { jet_cl_write_u32(ctx, buf_id, offset, val as i64) }
}

pub fn m4_read_u32(ctx: i64, buf_id: i64, offset: i64) -> i64 {
    unsafe { jet_cl_read_u32(ctx, buf_id, offset) }
}

pub fn m4_read_f32(ctx: i64, buf_id: i64, offset: i64) -> f64 {
    unsafe { jet_cl_read_f32(ctx, buf_id, offset) }
}

/// Reads `count` u32 values as little-endian bytes; 0 on success.
pub fn m4_read_u32_vec(ctx: i64, buf_id: i64, offset: i64, out_bytes: &mut Vec<u8>, count: i64) -> i64 {
    unsafe { jet_cl_read_u32_vec(ctx, buf_id, offset, out_bytes, count) }
}

/// Writes the first `count` u32 values of `bytes` (see `pack_u32_slice`); 0 on success.
pub fn m4_write_u32_vec(ctx: i64, buf_id: i64, offset: i64, bytes: &Vec<u8>, count: i64) -> i64 {
    unsafe { jet_cl_write_u32_vec(ctx, buf_id, offset, bytes, count) }
}

/// Decodes an image file to RGB8 rows at the start of a shared buffer, resized so that both sides are multiples of
/// `factor`. Returns width << 32 | height, -1 if it is not a readable image, -2 if it is too large or too narrow.
pub fn vision_decode(ctx: i64, img: &Vec<u8>, factor: i64, min_pixels: i64, max_pixels: i64, buf_id: i64) -> i64 {
    unsafe { jet_cl_vision_decode_to_buf(ctx, img, factor, min_pixels, max_pixels, buf_id) }
}

pub fn m4_commit_residency(ctx: i64) {
    unsafe { jet_m4_commit_residency(ctx); }
}

pub fn m4_get_pipeline(ctx: i64, name: &str) -> i64 {
    unsafe { jet_cl_get_pipeline(ctx, name.to_string()) }
}

pub fn m4_cmd_begin(ctx: i64) -> i64 {
    unsafe { jet_m4_cmd_begin(ctx) }
}

pub fn m4_cmd_barrier(ctx: i64) {
    unsafe { jet_m4_cmd_barrier(ctx); }
}

pub fn m4_cmd_set_pipeline(ctx: i64, pso_id: i64) {
    unsafe { jet_m4_cmd_set_pipeline(ctx, pso_id); }
}

pub fn m4_cmd_set_buffer(ctx: i64, index: u32, buf_id: i64, offset: u64) {
    unsafe { jet_m4_cmd_set_buffer(ctx, index, buf_id, offset); }
}

pub fn m4_cmd_set_bytes(ctx: i64, index: i64, data: &Vec<u8>) {
    unsafe { jet_cl_cmd_set_bytes(ctx, index, data); }
}

pub fn m4_cmd_set_u32x8(
    ctx: i64, index: i64,
    a0: i64, a1: i64, a2: i64, a3: i64,
    a4: i64, a5: i64, a6: i64, a7: i64
) {
    unsafe { jet_cl_cmd_set_u32x8(ctx, index, a0, a1, a2, a3, a4, a5, a6, a7); }
}

pub fn m4_cmd_set_u32x16(
    ctx: i64, index: i64,
    a0: i64, a1: i64, a2: i64, a3: i64,
    a4: i64, a5: i64, a6: i64, a7: i64,
    b0: i64, b1: i64, b2: i64, b3: i64,
    b4: i64, b5: i64, b6: i64, b7: i64
) {
    unsafe {
        jet_cl_cmd_set_u32x16(
            ctx, index,
            a0, a1, a2, a3, a4, a5, a6, a7,
            b0, b1, b2, b3, b4, b5, b6, b7
        );
    }
}

pub fn f32_bits(v: f64) -> i64 {
    unsafe { jet_cl_f32_bits(v) }
}

pub fn m4_cmd_dispatch(ctx: i64, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) {
    unsafe { jet_m4_cmd_dispatch(ctx, gx, gy, gz, tx, ty, tz); }
}

pub fn m4_cmd_dispatch_indirect(ctx: i64, indirect_buf_id: i64, offset: u64, tx: u32, ty: u32, tz: u32) {
    unsafe { jet_m4_cmd_dispatch_indirect(ctx, indirect_buf_id, offset, tx, ty, tz); }
}

/// Submits what is recorded so far, so that the GPU starts on it, and goes on recording the same pass. What follows
/// waits for all of it. Set the pipeline and every binding again after it. 0 on success; -1 ends the pass.
pub fn m4_cmd_flush_continue(ctx: i64) -> i64 {
    unsafe { jet_m4_cmd_flush_continue(ctx) }
}

/// `ple_wait`, then `m4_cmd_flush_continue`. If a row could not be read, nothing recorded since the last split runs,
/// the pass ends and the result is -1.
pub fn m4_cmd_flush_after_ple(ctx: i64) -> i64 {
    unsafe { jet_m4_cmd_flush_after_ple(ctx) }
}

pub fn m4_cmd_commit_and_wait(ctx: i64) -> i64 {
    unsafe { jet_m4_cmd_commit_and_wait(ctx) }
}

pub fn m4_cmd_commit_async(ctx: i64) -> i64 {
    unsafe { jet_m4_cmd_commit_async(ctx) }
}

pub fn m4_cmd_wait_token(ctx: i64, token: i64) -> i64 {
    unsafe { jet_m4_cmd_wait_token(ctx, token) }
}

pub fn ple_open(path: &str, data_offset: i64, total_rows: i64, row_bytes: i64, cache_bytes: i64) -> i64 {
    unsafe { jet_cl_ple_open(path.to_string(), data_offset, total_rows, row_bytes, cache_bytes) }
}

pub fn ple_close(ple_id: i64) {
    unsafe { jet_ple_close(ple_id); }
}

pub fn ple_hash_and_gather(
    ctx: i64, ple_id: i64,
    tokens_u32_bytes: &Vec<u8>,
    prior_m2: i64, prior_m1: i64, eos_token: i64,
    mults_u64_bytes: &Vec<u8>,
    offsets_u64_bytes: &Vec<u8>,
    vocabs_u64_bytes: &Vec<u8>,
    dst_buf_id: i64, dst_offset: i64
) -> i64 {
    unsafe {
        jet_cl_ple_hash_and_gather(
            ctx, ple_id, tokens_u32_bytes, prior_m2, prior_m1, eos_token,
            mults_u64_bytes, offsets_u64_bytes, vocabs_u64_bytes,
            dst_buf_id, dst_offset
        )
    }
}

/// Like `ple_hash_and_gather`, but returns while the rows are still being read.
/// Call `ple_wait` before committing GPU work that reads them.
pub fn ple_hash_and_gather_async(
    ctx: i64, ple_id: i64,
    tokens_u32_bytes: &Vec<u8>,
    prior_m2: i64, prior_m1: i64, eos_token: i64,
    mults_u64_bytes: &Vec<u8>,
    offsets_u64_bytes: &Vec<u8>,
    vocabs_u64_bytes: &Vec<u8>,
    dst_buf_id: i64, dst_offset: i64
) -> i64 {
    unsafe {
        jet_cl_ple_hash_and_gather_async(
            ctx, ple_id, tokens_u32_bytes, prior_m2, prior_m1, eos_token,
            mults_u64_bytes, offsets_u64_bytes, vocabs_u64_bytes,
            dst_buf_id, dst_offset
        )
    }
}

/// The same for a draft tree: `parents_u32_bytes` holds, for each token, the earlier one it follows. The first token
/// follows the prior ones, and its entry is ignored.
pub fn ple_hash_tree_and_gather_async(
    ctx: i64, ple_id: i64,
    tokens_u32_bytes: &Vec<u8>, parents_u32_bytes: &Vec<u8>,
    prior_m2: i64, prior_m1: i64, eos_token: i64,
    mults_u64_bytes: &Vec<u8>,
    offsets_u64_bytes: &Vec<u8>,
    vocabs_u64_bytes: &Vec<u8>,
    dst_buf_id: i64, dst_offset: i64
) -> i64 {
    unsafe {
        jet_cl_ple_hash_tree_and_gather_async(
            ctx, ple_id, tokens_u32_bytes, parents_u32_bytes, prior_m2, prior_m1, eos_token,
            mults_u64_bytes, offsets_u64_bytes, vocabs_u64_bytes,
            dst_buf_id, dst_offset
        )
    }
}

/// Waits for every async gather; 0 on success, -1 if any failed.
pub fn ple_wait() -> i64 {
    unsafe { jet_cl_ple_wait() }
}

/// Evicts a mapped file's pages once the GPU never reads it again; 0 on success.
/// If residency was requested in the last few seconds, call `m4_commit_residency` again later to unwire.
pub fn m4_mmap_release_pages(ctx: i64, buf_id: i64) -> i64 {
    unsafe { jet_m4_mmap_release_pages(ctx, buf_id) }
}

pub fn m4_supports_apple10(ctx: i64) -> bool {
    unsafe { jet_m4_supports_apple10(ctx) != 0 }
}

/// The GPU address of a buffer's start, for per-lane pointer tables.
pub fn m4_buffer_gpu_addr(ctx: i64, buf_id: i64) -> u64 {
    unsafe { jet_m4_buffer_gpu_addr(ctx, buf_id) }
}

pub fn file_open_ro(path: &str) -> i64 {
    unsafe { jet_cl_file_open_ro(path.to_string()) }
}

pub fn file_pread(fd: i64, offset: i64, out: &mut Vec<u8>, len: i64) -> i64 {
    unsafe { jet_cl_file_pread(fd, offset, out, len) }
}

pub fn file_close(fd: i64) {
    unsafe { jet_cl_file_close(fd); }
}

pub fn now_ns() -> i64 {
    unsafe { jet_cl_now_ns() }
}

pub fn pack_u32_slice(vals: &Vec<u32>) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    for v in vals {
        out.push((*v & 0xFF) as u8);
        out.push(((*v >> 8) & 0xFF) as u8);
        out.push(((*v >> 16) & 0xFF) as u8);
        out.push(((*v >> 24) & 0xFF) as u8);
    }
    out
}

pub fn pack_u64_slice(vals: &Vec<u64>) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    for v in vals {
        let mut i: u32 = 0;
        while i < 8 {
            out.push(((*v >> (i * 8)) & 0xFF) as u8);
            i = i + 1;
        }
    }
    out
}

extern "C" {
    #[axiom]
    fn jet_m4_cmd_dispatch_threads(
        ctx: i64,
        gx: u32, gy: u32, gz: u32,
        tx: u32, ty: u32, tz: u32
    );
}

pub fn m4_cmd_dispatch_threads(ctx: i64, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) {
    unsafe { jet_m4_cmd_dispatch_threads(ctx, gx, gy, gz, tx, ty, tz); }
}

extern "C" {
    #[axiom]
    fn jet_cl_zero(ctx: i64, buf_id: i64, offset: i64, len: i64) -> i64;
    #[axiom]
    fn jet_cl_copy(ctx: i64, src_id: i64, src_offset: i64, dst_id: i64, dst_offset: i64, len: i64) -> i64;
    #[axiom]
    fn jet_cl_read_f32s(ctx: i64, buf_id: i64, offset: i64, out: &mut Vec<f32>, count: i64) -> i64;
    #[axiom]
    fn jet_m4_cmd_copy(ctx: i64, src_id: i64, src_off: i64, dst_id: i64, dst_off: i64, len: i64) -> i64;
    #[axiom]
    fn jet_m4_cmd_fill(ctx: i64, dst_id: i64, dst_off: i64, len: i64, val: i32) -> i64;
    #[axiom]
    fn jet_cl_file_pread_buf(ctx: i64, fd: i64, file_off: i64, buf_id: i64, buf_off: i64, len: i64) -> i64;
    #[axiom]
    fn jet_cl_file_pread_batch(ctx: i64, fd: i64, pieces_u64_bytes: &Vec<u8>) -> i64;
    #[axiom]
    fn jet_cl_precompile_pipelines(ctx: i64, names_csv: String) -> i64;
    #[axiom]
    fn jet_cl_convert(
        ctx: i64, src_id: i64, src_offset: i64, src_type: i64, count: i64,
        dst_id: i64, dst_offset: i64, dst_type: i64
    ) -> i64;
}

extern "C" {
    #[axiom]
    fn jet_cl_gpu_address(ctx: i64, buf_id: i64, offset: i64) -> u64;
    #[axiom]
    fn jet_m4_profile_start(ctx: i64) -> i64;
    #[axiom]
    fn jet_cl_profile_mark(ctx: i64, phase: i64);
    #[axiom]
    fn jet_m4_profile_phase_ns(ctx: i64, phase: i64) -> i64;
    #[axiom]
    fn jet_m4_profile_encode_ns(ctx: i64) -> i64;
    #[axiom]
    fn jet_m4_profile_wait_ns(ctx: i64) -> i64;
}

/// The GPU address of a place in a buffer, for kernels that take pointers in a table.
pub fn m4_gpu_address(ctx: i64, buf_id: i64, offset: i64) -> u64 {
    unsafe { jet_cl_gpu_address(ctx, buf_id, offset) }
}

/// Turns on GPU timestamps; 0 on success.
pub fn m4_profile_start(ctx: i64) -> i64 {
    unsafe { jet_m4_profile_start(ctx) }
}

/// Ends a phase (0 to 15) of the pass being recorded.
pub fn m4_profile_mark(ctx: i64, phase: i64) {
    unsafe { jet_cl_profile_mark(ctx, phase); }
}

/// GPU time of a phase in the last finished pass.
pub fn m4_profile_phase_ns(ctx: i64, phase: i64) -> i64 {
    unsafe { jet_m4_profile_phase_ns(ctx, phase) }
}

/// CPU time the last pass took to record.
pub fn m4_profile_encode_ns(ctx: i64) -> i64 {
    unsafe { jet_m4_profile_encode_ns(ctx) }
}

/// Time from the last pass's submission to its end.
pub fn m4_profile_wait_ns(ctx: i64) -> i64 {
    unsafe { jet_m4_profile_wait_ns(ctx) }
}

pub fn m4_zero(ctx: i64, buf_id: i64, offset: i64, len: i64) -> i64 {
    unsafe { jet_cl_zero(ctx, buf_id, offset, len) }
}

pub fn m4_copy(ctx: i64, src_id: i64, src_offset: i64, dst_id: i64, dst_offset: i64, len: i64) -> i64 {
    unsafe { jet_cl_copy(ctx, src_id, src_offset, dst_id, dst_offset, len) }
}

pub fn m4_read_f32s(ctx: i64, buf_id: i64, offset: i64, out: &mut Vec<f32>, count: i64) -> i64 {
    unsafe { jet_cl_read_f32s(ctx, buf_id, offset, out, count) }
}

/// Converts `count` elements between ggml types: F32, F16, BF16 or Q8_0 to F32 or BF16.
pub fn m4_convert(ctx: i64, src_id: i64, src_offset: i64, src_type: i64, count: i64, dst_id: i64, dst_offset: i64, dst_type: i64) -> i64 {
    unsafe { jet_cl_convert(ctx, src_id, src_offset, src_type, count, dst_id, dst_offset, dst_type) }
}

pub fn m4_cmd_copy(ctx: i64, src_id: i64, src_off: i64, dst_id: i64, dst_off: i64, len: i64) -> i64 {
    unsafe { jet_m4_cmd_copy(ctx, src_id, src_off, dst_id, dst_off, len) }
}

pub fn m4_cmd_fill(ctx: i64, dst_id: i64, dst_off: i64, len: i64, val: i32) -> i64 {
    unsafe { jet_m4_cmd_fill(ctx, dst_id, dst_off, len, val) }
}

pub fn m4_file_pread_buf(ctx: i64, fd: i64, file_off: i64, buf_id: i64, buf_off: i64, len: i64) -> i64 {
    unsafe { jet_cl_file_pread_buf(ctx, fd, file_off, buf_id, buf_off, len) }
}

pub fn m4_file_pread_batch(ctx: i64, fd: i64, pieces_u64_bytes: &Vec<u8>) -> i64 {
    unsafe { jet_cl_file_pread_batch(ctx, fd, pieces_u64_bytes) }
}

pub fn m4_precompile_pipelines(ctx: i64, names_csv: &str) -> i64 {
    unsafe { jet_cl_precompile_pipelines(ctx, names_csv.to_string()) }
}
