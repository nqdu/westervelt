#include "solver/WavefieldIO.hpp"
#include "share/mpi/mpi.hpp"

#include "gpu/gpu.hpp"
#ifdef USE_GPU
#include "gpu/utils.cuh"
#endif

#include <fmt/core.h>
#include <type_traits>
#include <cstdlib>
#include <cstring>
#include <cerrno>

#include <fcntl.h>
#include <unistd.h>

namespace WaveSem3D
{

namespace {

// Thin wrappers around the POSIX file API, named so call sites read as
// posix::open_file(...)/posix::close_file(...) instead of colliding with
// (and having to be disambiguated from) WavefieldIO's own open()/close().
namespace posix {

/// @brief create/truncate-and-open (write mode) a file, POSIX open() wrapper.
int open_file(const char* path, int flags, mode_t mode) {
    return open(path, flags, mode);
}

/// @brief open an existing file (read mode), POSIX open() wrapper.
int open_file(const char* path, int flags) {
    return open(path, flags);
}

/// @brief POSIX close() wrapper.
int close_file(int fd) {
    return close(fd);
}

/// @brief POSIX pwrite() wrapper: write at an explicit offset, no shared file position.
ssize_t write_at(int fd, const void* buf, size_t count, off_t offset) {
    return pwrite(fd, buf, count, offset);
}

/// @brief POSIX pread() wrapper: read at an explicit offset, no shared file position.
ssize_t read_at(int fd, void* buf, size_t count, off_t offset) {
    return pread(fd, buf, count, offset);
}

} // namespace posix

} // namespace

/**
 * @brief Default-construct an unopened WavefieldIO.
 *
 * Initializes all state to "not open" and resolves this rank's global MPI id
 * (via mpi::rank()), which open() later uses to name this rank's private file.
 * Call open() before write()/read()/wait().
 */
WavefieldIO::WavefieldIO()
    : size(0)
    , myrank_(0)
    , item_(0)
    , nt_(0)
    , ndump_(0)
    , nblocks_(0)
    , last_rows_(0)
    , nrows_(0)
    , layout_(0)
    , order_('B')
    , mode_('r')
    , is_open_(false)
    , prev_idx_(-1)
    , fd_(-1)
{
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                  "WavefieldIO only supports float or double Real");

    myrank_ = mpi::rank();
}

/**
 * @brief Destructor.
 *
 * Equivalent to calling close(): drains any in-flight I/O threads and closes
 * this rank's file if it is still open.
 */
WavefieldIO::~WavefieldIO() {
    close();

#ifdef USE_GPU
    if(gpu::GPU_MODE) {
        gpu::deallocate(buf_store,buf_cpu_store);

        return;
    }
#endif
    delete[] buf_store;
    delete[] buf_cpu_store;
}

/**
 * @brief Validate arguments, size the on-disk layout, allocate buffers, and
 *        open this rank's private file.
 *
 * The on-disk file is "<filename>.rank.<mpi_rank>" (one per rank, no
 * coordination with other ranks needed). In read mode, this also kicks off
 * the async prefetch of the first block that will be consumed.
 *
 * @param item        per-step element count for this rank (n)
 * @param filename    base path; the actual file opened is "<filename>.rank.<id>"
 * @param nstep       total number of time steps
 * @param nstep_dump  steps batched per block (collated) / decimation interval (decimated)
 * @param mode        'r' read, 'w' write
 * @param layout      0 collated (every step saved), 1 decimated (one snapshot per nt_dump steps)
 * @param order       read order: 'F' forward, 'B' backward (read mode only;
 *                    decimated supports 'B' only)
 * @note aborts the whole MPI job (via fail_()) on invalid arguments or if the
 *       file cannot be opened.
 */
void WavefieldIO::open(int64_t item, const std::string& filename,
                       int nstep, int nstep_dump, char mode,
                       int layout, char order)
{
    if (mode != 'r' && mode != 'w')
        fail_("open(): mode must be 'r' or 'w'");
    if (layout != 0 && layout != 1)
        fail_("open(): layout must be 0 (collated) or 1 (decimated)");
    if (order != 'F' && order != 'B')
        fail_("open(): order must be 'F' or 'B'");
    if (layout == 1 && order != 'B')
        fail_("open(): decimated layout supports backward ('B') read only");
    if (item <= 0)
        fail_("open(): item must be > 0");
    if (nstep <= 0 || nstep_dump <= 0)
        fail_("open(): nstep and nstep_dump must be > 0");

    item_   = item;
    nt_     = nstep;
    ndump_  = nstep_dump;
    layout_ = layout;
    order_  = order;
    mode_   = mode;
    prev_idx_ = -1;

    if (layout_ == 0) {                 // collated: every step, last block short
        nblocks_   = (nt_ + ndump_ - 1) / ndump_;
        last_rows_ = nt_ - (nblocks_ - 1) * ndump_;
        size       = static_cast<int64_t>(ndump_) * item_;
    } else {                            // decimated: floor, trailing steps dropped
        nblocks_   = nt_ / ndump_;
        last_rows_ = 1;
        size       = item_;
    }

    // one async worker thread per row of the pinned block buffer.
    nrows_ = static_cast<int>(size / item_);
    reqs_.resize(nrows_);

    // device exchange buffer (one step/snapshot) + pinned host buffer holding
    // one full block (also the async I/O buffer).
    buf_store = new Real[item_];
    buf_cpu_store = new Real[size];
#ifdef USE_GPU
    if(gpu::GPU_MODE) {
        delete[] buf_store;
        delete[] buf_cpu_store;
        gpuErrchk(gpu::allocate(buf_store, item_));
        gpuErrchk(gpu::allocateHost(buf_cpu_store, size));
    }
#endif
    buf = View<Real,1>(buf_store, item_);
    buf_cpu = View<Real,1>(buf_cpu_store, size);

    // one self-contained file per rank; no coordination with other ranks needed.
    std::string rank_filename = filename + ".rank." + mpi::rankstr();

    if (mode == 'w') {
        fd_ = posix::open_file(rank_filename.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    } else {
        fd_ = posix::open_file(rank_filename.c_str(), O_RDONLY);
    }
    if (fd_ < 0) {
        fail_(("open(): failed to open file '" + rank_filename + "': " + std::strerror(errno)).c_str());
    }

    if (mode == 'r' && nblocks_ >= 1) {
        // prefetch the first block we will consume (last block for backward)
        int first = (order_ == 'B') ? nblocks_ - 1 : 0;
        start_block_io_(first, /*is_write=*/false);
    }

    is_open_ = true;
}

/**
 * @brief Byte offset of block b within this rank's own file.
 * @param b   0-based block/snapshot index.
 * @return    offset in bytes of block b's first row.
 */
int64_t WavefieldIO::calc_offset_(int b) const {
    return static_cast<int64_t>(b) * size * static_cast<int64_t>(sizeof(Real));
}

/**
 * @brief Blocking write of nbytes at offset, looping over short writes/EINTR.
 *
 * Runs on a background thread started by start_block_io_(); the thread owns
 * `ptr` (a row of buf_cpu) until it is joined via wait_row_()/wait_io_().
 *
 * @param ptr     source buffer (a row of buf_cpu), must stay valid until joined.
 * @param nbytes  number of bytes to write.
 * @param offset  file offset (bytes) to write at.
 * @note aborts the whole MPI job (via fail_()) on error.
 */
void WavefieldIO::pwrite_all_(const Real* ptr, int64_t nbytes, int64_t offset) const {
    const char* p = reinterpret_cast<const char*>(ptr);
    int64_t done = 0;
    while (done < nbytes) {
        ssize_t n = posix::write_at(fd_, p + done, static_cast<size_t>(nbytes - done),
                                    static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            fail_(("pwrite() failed: " + std::string(std::strerror(errno))).c_str());
        }
        if (n == 0) fail_("pwrite(): unexpected short write");
        done += n;
    }
}

/**
 * @brief Blocking read of nbytes at offset, looping over short reads/EINTR.
 *
 * Runs on a background thread started by start_block_io_(); the thread owns
 * `ptr` (a row of buf_cpu) until it is joined via wait_row_()/wait_io_().
 *
 * @param ptr     destination buffer (a row of buf_cpu), must stay valid until joined.
 * @param nbytes  number of bytes to read.
 * @param offset  file offset (bytes) to read from.
 * @note aborts the whole MPI job (via fail_()) on error or premature EOF.
 */
void WavefieldIO::pread_all_(Real* ptr, int64_t nbytes, int64_t offset) const {
    char* p = reinterpret_cast<char*>(ptr);
    int64_t done = 0;
    while (done < nbytes) {
        ssize_t n = posix::read_at(fd_, p + done, static_cast<size_t>(nbytes - done),
                                   static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            fail_(("pread() failed: " + std::string(std::strerror(errno))).c_str());
        }
        if (n == 0) fail_("pread(): unexpected short read (file truncated?)");
        done += n;
    }
}

/**
 * @brief Issue one async read/write per row of buf_cpu for block b.
 *
 * The block's `nrows_` rows are contiguous in buf_cpu and on disk (row r at
 * base + r*item_), so each row becomes its own background thread; any prior
 * thread still occupying a row's slot is joined first.
 *
 * @param b         0-based block/snapshot index.
 * @param is_write  true to write buf_cpu to disk, false to read disk into buf_cpu.
 */
void WavefieldIO::start_block_io_(int b, bool is_write) {
    const int64_t base = calc_offset_(b);
    for (int r = 0; r < nrows_; ++r) {
        // A prior op may still own this slot (e.g. tail rows of a short last
        // block that were prefetched but never consumed); drain before reuse.
        wait_row_(r);
        Real* ptr = buf_cpu.data_handle() + static_cast<int64_t>(r) * item_;
        int64_t off = base + static_cast<int64_t>(r) * item_ * static_cast<int64_t>(sizeof(Real));
        int64_t nbytes = static_cast<int64_t>(item_) * static_cast<int64_t>(sizeof(Real));
        if (is_write) {
            reqs_[r] = std::thread(&WavefieldIO::pwrite_all_, this, ptr, nbytes, off);
        } else {
            reqs_[r] = std::thread(&WavefieldIO::pread_all_, this, ptr, nbytes, off);
        }
    }
}

/**
 * @brief Join row r's worker thread, if one is in flight.
 */
void WavefieldIO::wait_row_(int r) {
    if (reqs_[r].joinable()) {
        reqs_[r].join();
    }
}

/**
 * @brief Join every row's worker thread (drain the whole block).
 */
void WavefieldIO::wait_io_() {
    for (int r = 0; r < nrows_; ++r) wait_row_(r);
}

/**
 * @brief Block until any in-flight async read/write completes.
 *
 * Not required for correctness (write()/read() already join whichever rows
 * they are about to touch), but useful before e.g. inspecting buf_cpu directly
 * or tearing down the object outside of close().
 */
void WavefieldIO::wait() {
    wait_io_();
}

/**
 * @brief Drain in-flight I/O and close this rank's file.
 *
 * Safe to call more than once (a no-op once already closed) and safe to skip
 * (the destructor calls it too).
 */
void WavefieldIO::close()
{
    if (!is_open_) return;

    wait_io_();

    if (fd_ >= 0) {
        posix::close_file(fd_);
        fd_ = -1;
    }

    is_open_ = false;
}

/**
 * @brief Report a fatal error and abort the whole MPI job.
 * @param msg   message printed to stderr (prefixed with "[WavefieldIO] fatal: ")
 *              before MPI_Abort() is called.
 */
void WavefieldIO::fail_(const char* msg) const {
    fmt::print(stderr, "[WavefieldIO] fatal: {}\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();   // unreachable; satisfies [[noreturn]]
}

void WavefieldIO::sync_buffer_(bool dev2host) 
{
    bool is_done = false;
#ifdef USE_GPU
    if(gpu::GPU_MODE) {
        gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
        if(dev2host) {
            gpuErrchk(gpu::copyAsync(buf_cpu_store, buf_store, dev2host, (size_t)item_, stream));
        } else {
            gpuErrchk(gpu::copyAsync(buf_store, buf_cpu_store, dev2host, (size_t)item_, stream));
        }

        // synchronize the stream to ensure the copy is complete before proceeding
        gpuErrchk(gpu::synchronize(stream));
        is_done = true;
    }
#endif
    if(!is_done) {
        if(dev2host) {
            std::memcpy(buf_cpu_store, buf_store, item_ * sizeof(Real));
        } else {
            std::memcpy(buf_store, buf_cpu_store, item_ * sizeof(Real));
        }
    }
}

/**
 * @brief Write one step (collated) or snapshot (decimated) from `buf`.
 *
 * Collated (layout 0): stages the step into the resident pinned block, then
 * flushes a block's worth of async writes at each block boundary (and once
 * more for the possibly-short last block). Call once per step, 0..nt-1, in order.
 *
 * Decimated (layout 1): one snapshot per call, flushed immediately and
 * appended in call order, 0..num_blocks()-1.
 *
 * @pre  open() was called with mode == 'w'.
 * @pre  `buf` holds the step/snapshot to write.
 * @note aborts the whole MPI job (via fail_()) if called more times than
 *       there are steps/snapshots to write.
 */
void WavefieldIO::write() {
    if (mode_ != 'w') fail_("write() requires write mode");

    if (layout_ == 0) {
        int it = (int)(prev_idx_ + 1);
        if (it >= nt_) fail_("write(): more steps written than nt");
        prev_idx_ = it;

        int ibuf = it % ndump_;
        // before overwriting this row, the previous block's async write of the
        // same row (which reads buf_cpu) must have completed.
        wait_row_(ibuf);
        sync_buffer_(/*dev2host=*/true);

        // flush a full block at each boundary, plus the (possibly short) last block.
        if (ibuf == ndump_ - 1 || it == nt_ - 1) {
            start_block_io_(it / ndump_, /*is_write=*/true);
        }
    } else {
        int isnap = (int)(prev_idx_ + 1);
        if (isnap >= nblocks_) fail_("write(): more snapshots written than blocks");
        prev_idx_ = isnap;

        wait_io_();                             // previous flush done before we touch buf_cpu
        sync_buffer_(/*dev2host=*/true);
        start_block_io_(isnap, /*is_write=*/true);
    }
}

/**
 * @brief Read one step (collated) or snapshot (decimated) into `buf`.
 *
 * Collated (layout 0): consumes the step from the resident block, following
 * the order fixed at open() ('F' walks 0..nt-1, 'B' walks nt-1..0), and
 * prefetches the next block once the current one's last row is consumed.
 *
 * Decimated (layout 1): one snapshot per call, back to front
 * (num_blocks()-1..0), prefetching the previous snapshot right after
 * consuming the current one.
 *
 * @pre  open() was called with mode == 'r'.
 * @post `buf` holds the step/snapshot that was read; consume it before the
 *       next read() call.
 * @note aborts the whole MPI job (via fail_()) if called more times than
 *       there are steps/snapshots to read.
 */
void WavefieldIO::read() {
    if (mode_ != 'r') fail_("read() requires read mode");

    if (layout_ == 0) {
        int it = (order_ == 'F')
                   ? (int)(prev_idx_ + 1)
                   : (prev_idx_ < 0 ? nt_ - 1 : (int)(prev_idx_ - 1));
        if (it < 0 || it >= nt_) fail_("read(): stepped past the wavefield");
        prev_idx_ = it;

        int ibuf = it % ndump_;
        int b    = it / ndump_;
        // top (last valid) row of the block; the last block is short.
        int top  = (b == nblocks_ - 1) ? last_rows_ - 1 : ndump_ - 1;

        // the row we are about to consume must have landed.
        wait_row_(ibuf);
        sync_buffer_(/*dev2host=*/false);

        // once the last row of the block has been consumed, buf_cpu is free:
        // prefetch the next block to consume.
        bool leaving = (order_ == 'B') ? (ibuf == 0) : (ibuf == top);
        if (leaving) {
            int nxt = (order_ == 'B') ? b - 1 : b + 1;
            if (nxt >= 0 && nxt < nblocks_) {
                start_block_io_(nxt, /*is_write=*/false);
            }
        }
    } else {
        int isnap = (prev_idx_ < 0) ? (nblocks_ - 1) : (int)(prev_idx_ - 1);
        if (isnap < 0) fail_("read(): more reads than snapshots");
        prev_idx_ = isnap;

        wait_io_();                             // current snapshot has landed
        sync_buffer_(/*dev2host=*/false);
        if (isnap - 1 >= 0) {
            start_block_io_(isnap - 1, /*is_write=*/false);
        }
    }
}

} // namespace WaveSem3D