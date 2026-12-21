#include "solver/gravity/NodeGroups.hpp"
#include "constants.hpp"
#include "kernels/spmat_blas.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace WaveSem3D
{

namespace {

/// root of i, with path halving
int find_root(std::vector<int> &parent, int i)
{
    while(parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

/// node = min over the ranks that hold it, the int/min analogue of Mesh::synchronize
void synchronize_min(const Mesh &mesh, std::vector<int> &node)
{
    if(mpi::size() == 1) return;
    const int tag = 215;
    const size_t n = mesh.nbr_indices.size();
    std::vector<int> sd(n), rv(n);
    for(size_t i = 0; i < n; ++i) sd[i] = node[mesh.nbr_indices[i]];

    std::vector<MPI_Request> req;
    for(int k = 0; k < mesh.num_nbrs; ++k) {
        const int i0 = mesh.nbr_ptr[k], cnt = mesh.nbr_ptr[k+1] - i0;
        if(cnt == 0) continue;
        req.resize(req.size() + 2);
        mpi::irecv(&rv[i0], cnt, mesh.nbr_ranks[k], tag, &req[req.size() - 2]);
        mpi::isend(&sd[i0], cnt, mesh.nbr_ranks[k], tag, &req[req.size() - 1]);
    }
    MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
    for(size_t i = 0; i < n; ++i) {
        int &v = node[mesh.nbr_indices[i]];
        v = std::min(v, rv[i]);
    }
}

} // namespace

int label_components(const Mesh &mesh, const std::vector<uint8_t> &use, std::vector<int> &label)
{
    using constants::NGLLEM;
    const int ndof = mesh.ndof;
    const int none = std::numeric_limits<int>::max();

    // 1. this rank's components: every node of an element joins its first node
    std::vector<int> parent(ndof);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<uint8_t> in(ndof, 0);
    for(int e = 0; e < mesh.nelmnts; ++e) {
        if(!use[mesh.elem_mat_type[e]]) continue;
        const int r0 = find_root(parent, mesh.conn(e, 0));
        for(int q = 0; q < NGLLEM; ++q) {
            const int n = mesh.conn(e, q);
            in[n] = 1;
            parent[find_root(parent, n)] = r0;
        }
    }

    // 2. number them across ranks: comp[root] = a global index, unique per rank
    int nloc = 0;
    for(int n = 0; n < ndof; ++n) nloc += in[n] && find_root(parent, n) == n;
    std::vector<int> all(mpi::size(), 0);
    all[mpi::rank()] = nloc;
    mpi::sum_all(all.data(), all.data(), (int64_t)all.size());
    int next = std::accumulate(all.begin(), all.begin() + mpi::rank(), 0);
    const int ntot = std::accumulate(all.begin(), all.end(), 0);
    std::vector<int> comp(ndof, none);
    for(int n = 0; n < ndof; ++n) {
        if(in[n] && find_root(parent, n) == n) comp[n] = next++;
    }

    // 3. the smallest index of each global component, propagated through the shared
    //    nodes. Each sweep crosses at least one rank boundary, so it ends after at
    //    most as many sweeps as a component spans ranks.
    label.assign(ndof, none);
    for(int changed = 1; changed; ) {
        for(int n = 0; n < ndof; ++n) label[n] = in[n] ? comp[find_root(parent, n)] : none;
        synchronize_min(mesh, label);
        changed = 0;
        for(int n = 0; n < ndof; ++n) {
            if(!in[n]) continue;
            int &c = comp[find_root(parent, n)];
            if(label[n] < c) { c = label[n]; changed = 1; }
        }
        mpi::max_all(&changed, &changed, 1);
    }

    // 4. renumber the surviving indices 0..n-1
    std::vector<int> id(ntot, 0);
    for(int n = 0; n < ndof; ++n) if(label[n] != none) id[label[n]] = 1;
    mpi::max_all(id.data(), id.data(), (int64_t)ntot);
    int ncomp = 0;
    for(int &v : id) v = v ? ncomp++ : -1;
    for(int n = 0; n < ndof; ++n) label[n] = label[n] == none ? -1 : id[label[n]];
    return ncomp;
}

void NodeGroups::
build(const Mesh &mesh, const std::vector<int> &label, int ngroup)
{
    ngroup_ = ngroup;

    std::vector<Real> mult(mesh.ndof, 1);
    mesh.synchronize(mult.data(), 1);

    ptr_.assign(ngroup + 1, 0);
    for(int n = 0; n < mesh.ndof; ++n) if(label[n] >= 0) ptr_[label[n] + 1] ++;
    std::partial_sum(ptr_.begin(), ptr_.end(), ptr_.begin());
    const int ntot = ptr_[ngroup];

    std::vector<int> nodes(ntot), pos(ptr_.begin(), ptr_.end() - 1);
    std::vector<Real> w(ntot);
    count_.assign(ngroup, 0.0);
    for(int n = 0; n < mesh.ndof; ++n) {
        const int k = label[n];
        if(k < 0) continue;
        const int i = pos[k]++;
        nodes[i] = n;
        w[i] = Real(1) / mult[n];
        count_[k] += 1.0 / std::round((double)mult[n]);
    }
    if(ngroup > 0) mpi::sum_all(count_.data(), count_.data(), ngroup);
    active_ = std::any_of(count_.begin(), count_.end(), [](double c) { return c > 0.0; });

    // a rank may hold no node of any group: keep the allocations non-empty
    nodes_  = View<int,1>(pool_.addDevice<int>("NodeGroups/nodes", std::max(ntot, 1)).data_handle(), ntot);
    weight_ = View<Real,1>(pool_.addDevice<Real>("NodeGroups/weight", std::max(ntot, 1)).data_handle(), ntot);
    buf_    = View<Real,1>(pool_.addDevice<Real>("NodeGroups/buf", std::max(ntot, 1)).data_handle(), ntot);
    if(ntot > 0) {
        detail::deep_copy(nodes_, View<const int,1>(nodes.data(), ntot));
        detail::deep_copy(weight_, View<const Real,1>(w.data(), ntot));
    }
}

void NodeGroups::
means(View<const Real,1> x, std::vector<double> &m) const
{
    m.assign(ngroup_, 0.0);
    if(!active_) return;
    const bool gpu = gpu::GPU_MODE;
    kernels::spmat_gather(x, nodes_, buf_, gpu);
    for(int k = 0; k < ngroup_; ++k) {
        const int i0 = ptr_[k], n = ptr_[k+1] - i0;
        if(n == 0) continue;
        m[k] = kernels::spmat_wdot(View<const Real,1>(buf_.data_handle() + i0, n),
                                   View<const Real,1>(weight_.data_handle() + i0, n),
                                   View<const Real,1>(), gpu);
    }
    mpi::sum_all(m.data(), m.data(), ngroup_);
    for(int k = 0; k < ngroup_; ++k) if(count_[k] > 0.0) m[k] /= count_[k];
}

void NodeGroups::
shift_(View<Real,1> x, double a, const std::vector<double> &val) const
{
    for(int k = 0; k < ngroup_; ++k) {
        const int i0 = ptr_[k], n = ptr_[k+1] - i0;
        if(n == 0) continue;
        kernels::spmat_shift_nodes(View<const int,1>(nodes_.data_handle() + i0, n), a, val[k],
                                   x, gpu::GPU_MODE);
    }
}

void NodeGroups::
add(View<Real,1> x, const std::vector<double> &val, double fac) const
{
    std::vector<double> v(val);
    for(double &t : v) t *= fac;
    shift_(x, 1.0, v);
}

void NodeGroups::
average(View<Real,1> x) const
{
    if(!active_) return;
    std::vector<double> m;
    means(x, m);
    shift_(x, 0.0, m);
}

void NodeGroups::
remove_mean(View<Real,1> x) const
{
    if(!active_) return;
    std::vector<double> m;
    means(x, m);
    add(x, m, -1.0);
}

} // namespace WaveSem3D
