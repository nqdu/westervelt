// unit_mpi: the typed mpi:: wrappers, every function and instantiated type, under
// mpirun -np 3. Each count runs at the default limit and with the per-call limit
// lowered to 7 and 1 (mpi::detail::set_max_count), so the MPI-3 path for counts
// above INT_MAX (one derived datatype, or chunked reductions) runs on small arrays.
#include "share/mpi/mpi.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <numeric>
#include <memory>
#include <typeinfo>
#include <vector>

using namespace WaveSem3D;

static int nfail = 0, ncheck = 0;
#define CHECK(cond) do { ncheck++; if(!(cond)) { nfail++; \
    std::printf("rank %d FAIL %s:%d: %s [%s, limit %lld, n %lld]\n", mpi::rank(), __FILE__, \
                __LINE__, #cond, g_type, (long long)g_limit, (long long)g_n); } } while(0)

static int64_t g_limit = 0, g_n = 0;
static const char *g_type = "";

// a plain array, since std::vector<bool> has no data()
template<typename T> struct Arr {
    std::unique_ptr<T[]> p_; int64_t n_;
    explicit Arr(int64_t n) : p_(new T[n > 0 ? n : 1]()), n_(n) {}
    T *data() { return p_.get(); }
    T &operator[](int64_t i) { return p_[i]; }
    T *begin() { return p_.get(); }
    T *end() { return p_.get() + n_; }
};

template<typename T> T val(int64_t i, int r) { return T((i * 7 + r * 3) % 101); }
template<> bool val<bool>(int64_t i, int r) { return (i + r) % 3 == 0; }

template<typename T>
void test_p2p(int64_t n)
{
    const int me = mpi::rank(), np = mpi::size();
    const int right = (me + 1) % np, left = (me + np - 1) % np;
    Arr<T> sd(n), rv(n);
    for(int64_t i = 0; i < n; i++) sd[i] = val<T>(i, me);

    // blocking: ring, even ranks send first
    std::fill(rv.begin(), rv.end(), T(0));
    if(me % 2 == 0) { mpi::send(sd.data(), n, right, 1); mpi::recv(rv.data(), n, left, 1); }
    else            { mpi::recv(rv.data(), n, left, 1);  mpi::send(sd.data(), n, right, 1); }
    bool ok = true;
    for(int64_t i = 0; i < n; i++) ok &= rv[i] == val<T>(i, left);
    CHECK(ok);

    // nonblocking
    std::fill(rv.begin(), rv.end(), T(0));
    MPI_Request req[2];
    mpi::irecv(rv.data(), n, left, 2, &req[0]);
    mpi::isend(sd.data(), n, right, 2, &req[1]);
    MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
    ok = true;
    for(int64_t i = 0; i < n; i++) ok &= rv[i] == val<T>(i, left);
    CHECK(ok);

    // persistent, started twice; the datatype was freed right after init
    MPI_Request preq[2];
    mpi::recv_init(rv.data(), n, left, 3, &preq[0]);
    mpi::send_init(sd.data(), n, right, 3, &preq[1]);
    for(int rep = 0; rep < 2; rep++) {
        std::fill(rv.begin(), rv.end(), T(0));
        for(int64_t i = 0; i < n; i++) sd[i] = val<T>(i + rep, me);
        MPI_Startall(2, preq);
        MPI_Waitall(2, preq, MPI_STATUSES_IGNORE);
        ok = true;
        for(int64_t i = 0; i < n; i++) ok &= rv[i] == val<T>(i + rep, left);
        CHECK(ok);
    }
    MPI_Request_free(&preq[0]); MPI_Request_free(&preq[1]);
}

template<typename T>
void test_bcast_gather(int64_t n)
{
    const int me = mpi::rank(), np = mpi::size();
    const int root = np - 1;

    Arr<T> a(n);
    for(int64_t i = 0; i < n; i++) a[i] = me == root ? val<T>(i, root) : T(0);
    mpi::bcast(a.data(), n, root);
    bool ok = true;
    for(int64_t i = 0; i < n; i++) ok &= a[i] == val<T>(i, root);
    CHECK(ok);

    // gather: rank r's block at r*n
    Arr<T> sd(n), all(me == 0 ? n * np : 0);
    for(int64_t i = 0; i < n; i++) sd[i] = val<T>(i, me);
    mpi::gather(sd.data(), all.data(), n, 0);
    if(me == 0) {
        ok = true;
        for(int r = 0; r < np; r++)
            for(int64_t i = 0; i < n; i++) ok &= all[r * n + i] == val<T>(i, r);
        CHECK(ok);
    }
}

template<typename T>
void test_vector_bcast(int64_t n)
{
    const int me = mpi::rank();
    std::vector<T> v;
    if(me == 0) { v.resize(n); for(int64_t i = 0; i < n; i++) v[i] = val<T>(i, 0); }
    mpi::bcast(v, 0);
    bool ok = (int64_t)v.size() == n;
    for(int64_t i = 0; ok && i < n; i++) ok &= v[i] == val<T>(i, 0);
    CHECK(ok);
}

template<typename T>
void test_reduce(int64_t n)
{
    const int me = mpi::rank(), np = mpi::size();
    std::vector<T> x(n), out(n);
    // bounded so a sum over the ranks fits in a signed char: signed overflow of
    // MPI_SUM on MPI_CHAR is not defined (MPI only defines it for MPI_SIGNED_CHAR)
    auto rv = [&](int64_t i, int r) { return T(int64_t(val<T>(i, r)) % (100 / np + 1)); };
    for(int64_t i = 0; i < n; i++) x[i] = rv(i, me);

    auto ref = [&](int64_t i, int op) {   // 0 sum, 1 max, 2 min
        T s = rv(i, 0);
        for(int r = 1; r < np; r++) {
            T v = rv(i, r);
            s = op == 0 ? T(s + v) : op == 1 ? std::max(s, v) : std::min(s, v);
        }
        return s;
    };
    auto same = [&](int op) {
        bool ok = true;
        for(int64_t i = 0; i < n; i++) ok &= out[i] == ref(i, op);
        return ok;
    };

    mpi::sum_all(x.data(), out.data(), n);  CHECK(same(0));
    mpi::max_all(x.data(), out.data(), n);  CHECK(same(1));
    mpi::min_all(x.data(), out.data(), n);  CHECK(same(2));
    mpi::allreduce(x.data(), out.data(), n, MPI_MAX); CHECK(same(1));

    std::fill(out.begin(), out.end(), T(0));
    mpi::sum(x.data(), out.data(), n, 0);  if(me == 0) CHECK(same(0));
    mpi::max(x.data(), out.data(), n, 0);  if(me == 0) CHECK(same(1));
    mpi::min(x.data(), out.data(), n, 0);  if(me == 0) CHECK(same(2));
    mpi::reduce(x.data(), out.data(), n, 0, MPI_SUM); if(me == 0) CHECK(same(0));
    // a reduce whose non-root ranks pass no receive buffer
    mpi::sum(x.data(), me == 0 ? out.data() : (T*)nullptr, n, 0);
    if(me == 0) CHECK(same(0));

    // in place: out holds the input and gets the result
    auto load = [&] { for(int64_t i = 0; i < n; i++) out[i] = x[i]; };
    load(); mpi::sum_all(out.data(), out.data(), n);  CHECK(same(0));
    load(); mpi::max_all(out.data(), out.data(), n);  CHECK(same(1));
    load(); mpi::allreduce(out.data(), out.data(), n, MPI_MIN); CHECK(same(2));
    load(); mpi::sum(out.data(), out.data(), n, 0);   if(me == 0) CHECK(same(0));
    load(); mpi::reduce(out.data(), out.data(), n, np - 1, MPI_MAX);
    if(me == np - 1) CHECK(same(1));
    // a non-root's buffer is its input only, so it is left as it was
    if(me != np - 1) { bool ok = true; for(int64_t i = 0; i < n; i++) ok &= out[i] == x[i]; CHECK(ok); }
}

template<typename T>
void test_loc(int64_t n)
{
    const int me = mpi::rank(), np = mpi::size();
    std::vector<T> x(n), out(n);
    std::vector<int> who(n);
    // distinct per rank, so the location is unique
    auto v = [&](int64_t i, int r) { return T(((i + 1) * (r + 1) * 13 + r) % 97 * np + r); };
    for(int64_t i = 0; i < n; i++) x[i] = v(i, me);

    mpi::minloc_all(x.data(), out.data(), who.data(), n);
    bool ok = true;
    for(int64_t i = 0; i < n; i++) {
        int best = 0;
        for(int r = 1; r < np; r++) if(v(i, r) < v(i, best)) best = r;
        ok &= out[i] == v(i, best) && who[i] == best;
    }
    CHECK(ok);

    mpi::maxloc_all(x.data(), out.data(), who.data(), n);
    ok = true;
    for(int64_t i = 0; i < n; i++) {
        int best = 0;
        for(int r = 1; r < np; r++) if(v(i, r) > v(i, best)) best = r;
        ok &= out[i] == v(i, best) && who[i] == best;
    }
    CHECK(ok);
}

void test_misc()
{
    const int me = mpi::rank();
    // string, including one longer than the limit
    for(std::string s0 : {std::string(""), std::string("x"), std::string("hello, wavesem 0123456789")}) {
        std::string s = me == 0 ? s0 : std::string("garbage");
        mpi::bcast(s, 0);
        CHECK(s == s0);
    }
    // bcast_from_root over mixed types
    int a = me == 0 ? 42 : 0; double b = me == 0 ? 2.5 : 0; char c = me == 0 ? 'q' : 0;
    bool d = me == 0; size_t e = me == 0 ? (size_t(1) << 40) : 0; int64_t f = me == 0 ? -7 : 0;
    mpi::bcast_from_root(mpi::GLOB_COMM, a, b, c, d, e, f);
    CHECK(a == 42 && b == 2.5 && c == 'q' && d && e == (size_t(1) << 40) && f == -7);

}

template<typename T>
void test_type(int64_t n)
{
    g_type = typeid(T).name();
    test_p2p<T>(n);
    test_bcast_gather<T>(n);
    test_reduce<T>(n);
}

void run_small()
{
    for(int64_t limit : {int64_t(0), int64_t(7), int64_t(1)}) {
        mpi::detail::set_max_count(limit);   // 0 -> back to INT_MAX
        g_limit = limit;
        for(int64_t n : {0, 1, 6, 7, 8, 14, 23, 50}) {
            g_n = n;
            test_type<char>(n);
            test_type<uint8_t>(n);
            test_type<int>(n);
            test_type<uint32_t>(n);
            test_type<int64_t>(n);
            test_type<size_t>(n);
            test_type<float>(n);
            test_type<double>(n);
            test_p2p<bool>(n);
            test_bcast_gather<bool>(n);
            test_vector_bcast<char>(n);
            test_vector_bcast<int>(n);
            test_vector_bcast<double>(n);
            test_loc<int>(n);
            test_loc<float>(n);
            test_loc<double>(n);
        }
        g_n = 0;
        test_misc();
    }
    mpi::detail::set_max_count(0);
}

TEST(MpiWrappers, EveryFunctionEveryTypeAndLimit)
{
    run_small();
    int fails = 0;
    mpi::sum_all(&nfail, &fails, 1);
    EXPECT_EQ(fails, 0) << "failed checks over all ranks, see the FAIL lines";
    EXPECT_GT(ncheck, 0);
}

// own main: MPI is initialized once for the whole run
int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
