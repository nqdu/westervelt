#ifndef _WSEM_GRAVITY_NODE_GROUPS_H
#define _WSEM_GRAVITY_NODE_GROUPS_H

#include "MemoryPool.hpp"
#include "mesh/Mesh.hpp"
#include "numerical.hpp"
#include "tensor.hpp"

#include <cstdint>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief Connected components of the elements of the chosen materials, two elements
 *        being connected when they share a mesh node, on this or another rank.
 *
 * Union-find over the local elements, then the smallest component number is
 * propagated through the nodes shared between ranks until nothing changes. The
 * numbering 0..n-1 is the same on every rank.
 *
 * @param mesh      mesh; collective over its ranks
 * @param use       use[m] != 0 selects MaterialType m, shape(MaterialType::SIZE)
 * @param label     output, component of every local node, -1 off the chosen
 *                  materials. A node on their boundary is labelled on every rank that
 *                  holds it, also where the elements live on another rank only
 * @return the global number of components
 */
int label_components(const Mesh &mesh, const std::vector<uint8_t> &use,
                     std::vector<int> &label);

/**
 * @brief Disjoint groups of mesh nodes, over all ranks, and the mean of a nodal field
 *        over each of them.
 *
 * The reference pressure needs two linear maps that act on whole sets of nodes: the
 * mean over the contact nodes of a fluid system (one unknown pressure offset per
 * system, Elasto_Gravity.pdf Eq. 86) and the removal of the mean over a system with
 * no pressure-free boundary (the constant null space of its Neumann problem). Both
 * are symmetric projections in the inner product of SpMatOpBase::parallel_dot: a node
 * held by several ranks counts once, so they do not depend on the partition.
 *
 * Applied once per CG iteration of the reference stage, at the cost of one gather, one
 * dot product per group and one allreduce of ngroup() values.
 */
class NodeGroups
{
public:
    /**
     * @param mesh    mesh; collective
     * @param label   group of every local node, -1 for none, shape(ndof); ranks that
     *                share a node must agree on it
     * @param ngroup  global number of groups
     */
    void build(const Mesh &mesh, const std::vector<int> &label, int ngroup);

    int ngroup() const { return ngroup_; }
    /// number of distinct nodes of group k over all ranks
    double count(int k) const { return count_[k]; }
    /// false when no group has a node anywhere: every operation is then a no-op
    bool active() const { return active_; }

    /// means(k) = mean of x over group k (0 for an empty group); collective
    void means(View<const Real,1> x, std::vector<double> &m) const;

    /// x = val[k] on the nodes of group k
    void assign(View<Real,1> x, const std::vector<double> &val) const { shift_(x, 0.0, val); }
    /// x += fac * val[k] on the nodes of group k
    void add(View<Real,1> x, const std::vector<double> &val, double fac = 1.0) const;

    /// x = its group mean on every node of a group; collective
    void average(View<Real,1> x) const;
    /// x -= its group mean; collective
    void remove_mean(View<Real,1> x) const;

private:
    void shift_(View<Real,1> x, double a, const std::vector<double> &val) const;

    int ngroup_ = 0;
    bool active_ = false;
    std::vector<int> ptr_;        // nodes of group k: ptr_[k] .. ptr_[k+1]
    std::vector<double> count_;   // distinct nodes of group k over all ranks

    // device memory under GPU_MODE
    View<int,1> nodes_;           // node list sorted by group
    View<Real,1> weight_;         // 1 / (number of ranks holding the node)
    View<Real,1> buf_;            // packed values
    MemoryPool pool_;
};

} // namespace WaveSem3D

#endif
