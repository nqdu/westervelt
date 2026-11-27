#ifndef _WSEM_FIELDIO_MANAGER_H
#define _WSEM_FIELDIO_MANAGER_H

#include "numerical.hpp"
#include "tensor.hpp"
#include "MemoryPool.hpp"
#include "share/gpu/gpu.hpp"

#include <string>
#include <cstdint>
#include <vector>
#include <thread>

namespace WaveSem3D
{

/**
 * @brief Asynchronous rank-local file I/O for cached wavefields.
 *
 * Each rank owns a single, private file (no shared handle, no collective open,
 * no inter-rank offset bookkeeping): "<filename>.rank.<mpi_rank>". I/O is done
 * with plain POSIX pwrite()/pread() at explicit offsets, so concurrent async
 * ops never race over a shared file position; each one runs on a background
 * std::thread and is joined when the corresponding buffer slot is needed again.
 *
 * One class, two on-disk layouts (chosen at open() via `layout`):
 *
 *  - COLLATED   (layout == 0): every time step is saved. Steps are batched
 *    `nt_dump` at a time into one (nt_dump, row_size) block to amortise I/O; the
 *    last block is short when nt % nt_dump != 0, so the file is exactly
 *    nstep * row_size reals -- blocking is an I/O device that overlaps transfers
 *    with compute, it is not part of the on-disk format and never pads it.
 *    A file written elsewhere therefore just holds nstep records back to back,
 *    whatever nt_dump the run happens to use. Call write()/read() once
 *    **per step**. read() walks forward ('F') or backward ('B') in time,
 *    picked at open().
 *
 *  - DECIMATED  (layout == 1): only one snapshot is kept per nt_dump steps,
 *    giving floor(nt / nt_dump) snapshots on disk (the trailing
 *    nt % nt_dump steps are simply not sampled). Call write()/read() once
 *    **per block**. read() returns snapshots back-to-front (last..first) and is
 *    backward only (its sole use is adjoint reconstruction).
 *
 * The same write()/read() pair serves both: the layout/order fixed at open()
 * decide the behaviour, and the step/snapshot index is tracked internally, so
 * the caller just keeps a contiguous, monotone cadence. Data is exchanged
 * through the device row returned by buffer() (one step/snapshot): fill it before
 * write(), consume it after read().
 *
 * Buffers: buffer() is a device row the caller fills/consumes; `buf_cpu` is the
 * pinned host buffer holding one full block, and is also the async I/O buffer.
 * The background-thread write/read of a block overlaps with the caller's
 * compute until buf_cpu is next needed; the access methods enforce a strict,
 * contiguous, monotone order so that point always lines up (consume-before-
 * prefetch on read).
 *
 * The host <-> device copies run on gpu::stream_copy, so the caller does not wait
 * for them, and they overlap kernels on the compute stream. On GPU a collated write() swaps the
 * row with a second one, so call buffer() again after each write(). The decimated
 * layout writes and prefetches straight after copying, so it still blocks there.
 */
class WavefieldIO {
public:
    // per-block element count for this rank (== the read/write chunk).
    int64_t size;

    // public pinned host buffer holding one block, length == size, also the
    // async I/O buffer. The class stages buffer() into / out of this buffer; it is
    // exposed mainly for callers that prefer to assemble a block on the host.
    View<Real,1> buf_cpu;

    WavefieldIO();
    ~WavefieldIO();

    /**
     * @brief Open a per-rank file for async I/O.
     *
     * `row_size == 0` is legal: a rank that owns no part of the field opens no file
     * and allocates no buffer, and every later write()/read() only advances the
     * step counter. Ranks can therefore keep calling this class in lockstep even
     * when the field is empty on some of them.
     *
     * @param row_size    per-step element count for this rank (n), 0 if none
     * @param filename    base path (one file per rank: "<filename>.rank.<id>")
     * @param nstep       total number of time steps
     * @param nstep_dump  steps batched per block / decimation interval
     * @param mode        'r' read, 'w' write
     * @param layout      0 collated (stage/load), 1 decimated (put/get)
     * @param order       read order: 'F' forward, 'B' backward (read mode only;
     *                    decimated supports 'B' only)
     * @param row_offset  rows of the file before this window: the nstep rows used are
     *                    rows row_offset .. row_offset + nstep - 1 of the file
     */
    void open(int64_t row_size, const std::string& filename,
              int nstep, int nstep_dump, char mode,
              int layout = 0, char order = 'B', int64_t row_offset = 0);

    // Unified access (behaviour set by the layout/order given to open()):
    //   collated  -> call once per step; write advances forward, read follows order
    //   decimated -> call once per block; write appends, read returns last..first
    // Data is exchanged through buffer(): fill it before write(), consume it after
    // read(). The step/snapshot index is tracked internally; keep a
    // contiguous cadence.
    void write();
    void read();

    // collated forward read only: the next read() returns step `it` of the window
    // (0 <= it < nstep), so a caller can restart from an earlier step, e.g. a
    // checkpoint replay jumping back to the start of the previous segment. Waits for
    // the I/O in flight, then prefetches the block holding `it`.
    void seek(int it);

    // block until any in-flight async read/write completes.
    void wait();

    void close();

    // introspection
    // The device row for the current step, length == row_size: fill it before write(),
    // consume it after read(). The on-disk record for a step may be assembled from
    // several caller arrays, so the caller stages them into it instead of passing a
    // single view. Call this again after every write()/read(), and do not keep the
    // view or its pointer across those calls: write() moves the row on GPU.
    View<Real,1> buffer() const { return swap_id_ == 0 ? buf0_ : buf1_; }

    int num_blocks() const { return nblocks_; }   // blocks (collated) / snapshots (decimated)
    int last_rows()  const { return last_rows_; } // valid rows in the last collated block

private:
    int myrank_;
    int64_t row_size_;             // per-step element count (this rank)
    int64_t row_offset_ = 0;       // rows of the file before the first one used
    int nt_, ndump_, nblocks_, last_rows_;
    int nrows_;                    // rows per block (== size / row_size_): ndump_ collated, 1 decimated
    int layout_;                   // 0 collated, 1 decimated
    char order_;                   // 'F' / 'B' (read direction)
    char mode_;                    // 'r' / 'w'
    bool is_open_;
    int64_t prev_idx_;             // last accessed step/snapshot, for order checks
    
    View<Real,1> buf0_;              // row 0
    View<Real,1> buf1_;              // row 1, collated write on GPU only
    uint8_t swap_id_ = 0;            // the row buffer() returns; the other may be copying to buf_cpu
    gpu::Event ev_compute_;          // compute stream, fences a copy after kernels
    gpu::Event ev_copy_;             // end of the last copy_async_

    void copy_async_(View<Real,1> dst, View<Real,1> src);
    void sync_copy_();
    void fence_compute_on_copy_();

    int fd_;                         // POSIX file descriptor for this rank's file, -1 if closed
    std::vector<std::thread> reqs_;  // one in-flight async worker thread per row of buf_cpu

    // DataManager<Real> data_manager_; // DataManager for managing the device and host buffers
    MemoryPool pool_; // memory pool for managing device/host/pinned buffers

    void wait_io_();         // drain every in-flight row request
    void wait_row_(int r);   // drain only row r's request
    int  rows_in_block_(int b) const; // valid rows of block b (the last one is short)
    // Issue one async read/write per row of buf_cpu for block b (0-based).
    void start_block_io_(int b, bool is_write);
    int64_t calc_offset_(int b) const;  // byte offset of block b (0-based) in this rank's file
    [[noreturn]] void fail_(const char* msg) const;

    // blocking helpers run on a background thread by start_block_io_(); loop to
    // absorb short reads/writes and EINTR.
    void pwrite_all_(const Real* ptr, int64_t nbytes, int64_t offset) const;
    void pread_all_(Real* ptr, int64_t nbytes, int64_t offset) const;

    View<Real,1> buf_cpu_row(int ibuf) {
        return View(buf_cpu.data_handle() + ibuf * row_size_, row_size_);
    }
};

} // namespace WaveSem3D

#endif