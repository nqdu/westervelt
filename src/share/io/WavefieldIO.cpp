#include "share/io/WavefieldIO.hpp"
#include "share/mpi/mpi.hpp"

#include "share/gpu/gpu.hpp"
#ifdef WSEM_USE_GPU
#include "share/gpu/utils.cuh"
#endif

#include <fmt/base.h>
#include <type_traits>
#include <cstdlib>
#include <cstring>
#include <cerrno>

#include <fcntl.h>
#include <unistd.h>

namespace WaveSem3D
{

namespace {

namespace posix {

int open_file(const char* path, int flags, mode_t mode) {
    return open(path, flags, mode);
}

int open_file(const char* path, int flags) {
    return open(path, flags);
}

int close_file(int fd) {
    return close(fd);
}

ssize_t write_at(int fd, const void* buf, size_t count, off_t offset) {
    return pwrite(fd, buf, count, offset);
}

ssize_t read_at(int fd, void* buf, size_t count, off_t offset) {
    return pread(fd, buf, count, offset);
}

} // namespace posix

} // namespace

WavefieldIO::WavefieldIO()
    : size(0)
    , myrank_(0)
    , row_size_(0)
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
    , ev_compute_(nullptr)
    , ev_copy_(nullptr)
    , fd_(-1)
{
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                  "WavefieldIO only supports float or double Real");

    myrank_ = mpi::rank();
}

WavefieldIO::~WavefieldIO() {
    close();
}

void WavefieldIO::open(int64_t row_size, const std::string& filename,
                       int nstep, int nstep_dump, char mode,
                       int layout, char order, int64_t row_offset)
{
    if (mode != 'r' && mode != 'w')
        fail_("open(): mode must be 'r' or 'w'");
    if (layout != 0 && layout != 1)
        fail_("open(): layout must be 0 (collated) or 1 (decimated)");
    if (order != 'F' && order != 'B')
        fail_("open(): order must be 'F' or 'B'");
    if (layout == 1 && order != 'B')
        fail_("open(): decimated layout supports backward ('B') read only");
    if (row_size < 0)
        fail_("open(): row_size must be >= 0");
    if (nstep <= 0 || nstep_dump <= 0)
        fail_("open(): nstep and nstep_dump must be > 0");
    if (row_offset < 0)
        fail_("open(): row_offset must be >= 0");

    row_size_ = row_size;
    row_offset_ = row_offset;
    nt_     = nstep;
    ndump_  = nstep_dump;
    layout_ = layout;
    order_  = order;
    mode_   = mode;
    prev_idx_ = -1;
    swap_id_ = 0;

    if (layout_ == 0) {
        nblocks_   = (nt_ + ndump_ - 1) / ndump_;
        last_rows_ = nt_ - (nblocks_ - 1) * ndump_;
        size       = static_cast<int64_t>(ndump_) * row_size_;
        nrows_     = ndump_;
    } else {
        nblocks_   = nt_ / ndump_;
        last_rows_ = 1;
        size       = row_size_;
        nrows_     = 1;
    }
    // nrows_ is size / row_size_ , written out per layout so that row_size_ == 0 (a rank
    // holding no part of this field) does not divide by zero.
    reqs_.resize(nrows_);

    // an empty rank owns no file and no buffers: read()/write() keep counting
    // steps (so the caller stays in step with the other ranks) but move nothing.
    if (row_size_ == 0) {
        is_open_ = true;
        return;
    }

    // device exchange buffer (one step/snapshot) + pinned host buffer holding
    // one full block (also the async I/O buffer).
    buf0_   = pool_.addDevice<Real>("buf0", row_size_);   // device (or host when CPU-only)
    buf_cpu = pool_.addPinned<Real>("buf_cpu", size); // pinned (or host when CPU-only)

    // collated write only: a second device row, so the caller can fill the next
    // step while the previous one is still copying to buf_cpu.
    if (gpu::GPU_MODE && mode == 'w' && layout_ == 0) {
        buf1_ = pool_.addDevice<Real>("buf1", row_size_);
    }
#ifdef WSEM_USE_GPU
    if (gpu::GPU_MODE) {
        cudaEvent_t ev_compute, ev_copy;
        gpuErrchk(cudaEventCreate(&ev_compute));
        gpuErrchk(cudaEventCreate(&ev_copy));
        ev_compute_ = ev_compute;
        ev_copy_ = ev_copy;
    }
#endif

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
        int first = (order_ == 'B') ? nblocks_ - 1 : 0;
        start_block_io_(first, /*is_write=*/false);
    }

    is_open_ = true;
}

int64_t WavefieldIO::calc_offset_(int b) const {
    return (row_offset_ * row_size_ + static_cast<int64_t>(b) * size) *
           static_cast<int64_t>(sizeof(Real));
}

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

// Valid rows of block b. Blocking is an I/O device, not part of the format: the
// last collated block holds only the steps that are left, so it is short and the
// file stays exactly nt steps long instead of being padded to a whole block.
int WavefieldIO::rows_in_block_(int b) const {
    if (layout_ != 0) return 1;                       // decimated: one snapshot
    return (b == nblocks_ - 1) ? last_rows_ : ndump_;
}

void WavefieldIO::start_block_io_(int b, bool is_write) {
    if (row_size_ == 0) return; // empty rank: no file, no buffers, nothing to move

    const int64_t base = calc_offset_(b);
    const int nrows_b = rows_in_block_(b);
    for (int r = 0; r < nrows_b; ++r) {
        wait_row_(r);
        Real* ptr = buf_cpu.data_handle() + static_cast<int64_t>(r) * row_size_;
        int64_t off = base + static_cast<int64_t>(r) * row_size_ * static_cast<int64_t>(sizeof(Real));
        int64_t nbytes = static_cast<int64_t>(row_size_) * static_cast<int64_t>(sizeof(Real));
        if (is_write) {
            reqs_[r] = std::thread(&WavefieldIO::pwrite_all_, this, ptr, nbytes, off);
        } else {
            reqs_[r] = std::thread(&WavefieldIO::pread_all_, this, ptr, nbytes, off);
        }
    }
}

void WavefieldIO::wait_row_(int r) {
    if (reqs_[r].joinable()) {
        reqs_[r].join();
    }
}

void WavefieldIO::wait_io_() {
    for (int r = 0; r < nrows_; ++r) wait_row_(r);
}

void WavefieldIO::wait() {
    sync_copy_();
    wait_io_();
}

// Queue dst <- src on gpu::stream_copy without blocking the host. The copy starts
// after the kernels already queued on the compute stream, which may still be
// filling or reading these buffers.
void WavefieldIO::copy_async_(View<Real,1> dst, View<Real,1> src) {
#ifdef WSEM_USE_GPU
    if (gpu::GPU_MODE) {
        auto compute = reinterpret_cast<cudaStream_t>(gpu::stream_compute);
        auto copy    = reinterpret_cast<cudaStream_t>(gpu::stream_copy);
        auto ev_compute = static_cast<cudaEvent_t>(ev_compute_);
        gpuErrchk(cudaEventRecord(ev_compute, compute));
        gpuErrchk(cudaStreamWaitEvent(copy, ev_compute, 0));
        detail::deep_copy(dst, src, gpu::stream_copy);
        gpuErrchk(cudaEventRecord(static_cast<cudaEvent_t>(ev_copy_), copy));
        return;
    }
#endif
    detail::deep_copy(dst, src);
}

// block the host until the last copy_async_ has finished
void WavefieldIO::sync_copy_() {
#ifdef WSEM_USE_GPU
    if (ev_copy_ != nullptr) {
        gpuErrchk(cudaEventSynchronize(static_cast<cudaEvent_t>(ev_copy_)));
    }
#endif
}

// make kernels queued on the compute stream from now on wait for the last copy_async_
void WavefieldIO::fence_compute_on_copy_() {
#ifdef WSEM_USE_GPU
    if (ev_copy_ != nullptr) {
        auto compute = reinterpret_cast<cudaStream_t>(gpu::stream_compute);
        gpuErrchk(cudaStreamWaitEvent(compute, static_cast<cudaEvent_t>(ev_copy_), 0));
    }
#endif
}

void WavefieldIO::close()
{
    if (!is_open_) return;

    wait();
#ifdef WSEM_USE_GPU
    if (ev_copy_ != nullptr) {
        cudaEventDestroy(static_cast<cudaEvent_t>(ev_compute_));
        cudaEventDestroy(static_cast<cudaEvent_t>(ev_copy_));
        ev_compute_ = ev_copy_ = nullptr;
    }
#endif

    if (fd_ >= 0) {
        posix::close_file(fd_);
        fd_ = -1;
    }

    is_open_ = false;
}

void WavefieldIO::fail_(const char* msg) const {
    fmt::print(stderr, "[WavefieldIO] fatal: {}\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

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
        // the spare row must be free before the caller is handed it below
        sync_copy_();
        if (row_size_ > 0) {
            copy_async_(buf_cpu_row(ibuf), buffer());
            // on GPU the caller fills the other row next: buffer() moves on every write()
            if (gpu::GPU_MODE) swap_id_ ^= 1;
        }

        // flush a full block at each boundary, plus the (possibly short) last block.
        if (ibuf == ndump_ - 1 || it == nt_ - 1) {
            sync_copy_();                       // every row has landed in buf_cpu
            start_block_io_(it / ndump_, /*is_write=*/true);
        }
    } else {
        int isnap = (int)(prev_idx_ + 1);
        if (isnap >= nblocks_) fail_("write(): more snapshots written than blocks");
        prev_idx_ = isnap;

        wait_io_();                             // previous flush done before we touch buf_cpu
        detail::deep_copy(buf_cpu, buf0_);
        start_block_io_(isnap, /*is_write=*/true);
    }
}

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
        if (row_size_ > 0) {
            copy_async_(buf0_, buf_cpu_row(ibuf));
            fence_compute_on_copy_();           // the caller's kernels consume buf next
        }

        // once the last row of the block has been consumed, buf_cpu is free:
        // prefetch the next block to consume.
        bool leaving = (order_ == 'B') ? (ibuf == 0) : (ibuf == top);
        if (leaving) {
            int nxt = (order_ == 'B') ? b - 1 : b + 1;
            if (nxt >= 0 && nxt < nblocks_) {
                sync_copy_();                   // the prefetch overwrites buf_cpu
                start_block_io_(nxt, /*is_write=*/false);
            }
        }
    } else {
        int isnap = (prev_idx_ < 0) ? (nblocks_ - 1) : (int)(prev_idx_ - 1);
        if (isnap < 0) fail_("read(): more reads than snapshots");
        prev_idx_ = isnap;

        wait_io_();                             // current snapshot has landed
        detail::deep_copy(buf0_, buf_cpu);        // consume BEFORE issuing the next prefetch
        if (isnap - 1 >= 0) {
            start_block_io_(isnap - 1, /*is_write=*/false);
        }
    }
}

} // namespace WaveSem3D
