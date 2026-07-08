#include "share/misc/KDTree.hpp"
#include <numeric>
#include <exception>
#include <functional>
#include <cmath>

namespace WaveSem3D {

namespace kdt {


/** @brief Re-builds k-d tree.
 */
void KDTree:: 
build(const std::vector<PointT>& points)
{
    clear();

    points_ = points;

    std::vector<int> indices(points.size());
    std::iota(std::begin(indices), std::end(indices), 0);

    root_ = buildRecursive(indices.data(), (int)points.size(), 0);
}

/** @brief Clears k-d tree.
*/
void KDTree:: clear()
{ 
    clearRecursive(root_);
    root_ = nullptr;
    points_.clear();
}

/** @brief Validates k-d tree.
*/
bool KDTree:: validate() const
{
    try
    {
        validateRecursive(root_, 0);
    }
    catch (const Exception&)
    {
        return false;
    }

    return true;
}

/** @brief Searches the nearest neighbor.
*/
int KDTree:: 
nnSearch(const PointT& query, double* minDist) const
{
    int guess;
    double _minDist = std::numeric_limits<double>::max();

    this-> nnSearchRecursive(query, root_, &guess, &_minDist);

    if (minDist)
        *minDist = _minDist;

    return guess;
}

/** @brief Searches k-nearest neighbors.
*/
std::vector<int> KDTree::
knnSearch(const PointT& query, int k) const
{
    KnnQueue queue(k);
    knnSearchRecursive(query, root_, queue, k);
    
    std::vector<int> indices(queue.size());
    for (size_t i = 0; i < queue.size(); i++)
        indices[i] = queue[i].second;

    return indices;
}

/** @brief Searches neighbors within radius.
*/
std::vector<int> KDTree:: 
radiusSearch(const PointT& query, double radius) const
{
    std::vector<int> indices;
    radiusSearchRecursive(query, root_, indices, radius);
    return indices;
}

/** @brief Builds k-d tree recursively.
*/
KDTree:: Node* KDTree::
buildRecursive(int* indices, int npoints, int depth)
{
    if (npoints <= 0)
        return nullptr;

    const int axis = depth % DIM;
    const int mid = (npoints - 1) / 2;

    std::nth_element(indices, indices + mid, indices + npoints, [&](int lhs, int rhs)
    {
        return points_[lhs][axis] < points_[rhs][axis];
    });

    Node* node = new Node();
    node->idx = indices[mid];
    node->axis = axis;

    node->next[0] = buildRecursive(indices, mid, depth + 1);
    node->next[1] = buildRecursive(indices + mid + 1, npoints - mid - 1, depth + 1);

    return node;
}

/** @brief Clears k-d tree recursively.
*/
void KDTree:: clearRecursive(Node* node)
{
    if (node == nullptr)
        return;

    if (node->next[0])
        clearRecursive(node->next[0]);

    if (node->next[1])
        clearRecursive(node->next[1]);

    delete node;
}

/** @brief Validates k-d tree recursively.
*/
void KDTree:: 
validateRecursive(const Node* node, int depth) const
{
    if (node == nullptr)
        return;

    const int axis = node->axis;
    const Node* node0 = node->next[0];
    const Node* node1 = node->next[1];

    if (node0 && node1)
    {
        if (points_[node->idx][axis] < points_[node0->idx][axis])
            throw Exception();

        if (points_[node->idx][axis] > points_[node1->idx][axis])
            throw Exception();
    }

    if (node0)
        validateRecursive(node0, depth + 1);

    if (node1)
        validateRecursive(node1, depth + 1);
}

double KDTree :: 
distance(const PointT& p, const PointT& q) const
{
    double dist = 0;
    for (size_t i = 0; i < DIM; i++)
        dist += (p[i] - q[i]) * (p[i] - q[i]);
    return std::sqrt(dist);
}


/** @brief Searches the nearest neighbor recursively.
*/
void KDTree :: 
nnSearchRecursive(const PointT& query, const Node* node, int *guess, double *minDist) const
{
    if (node == nullptr)
        return;

    const PointT& train = points_[node->idx];

    const double dist = distance(query, train);
    if (dist < *minDist)
    {
        *minDist = dist;
        *guess = node->idx;
    }

    const int axis = node->axis;
    const int dir = query[axis] < train[axis] ? 0 : 1;
    nnSearchRecursive(query, node->next[dir], guess, minDist);

    const double diff = fabs(query[axis] - train[axis]);
    if (diff < *minDist)
        nnSearchRecursive(query, node->next[!dir], guess, minDist);
}

/** @brief Searches k-nearest neighbors recursively.
*/
void KDTree :: 
knnSearchRecursive(const PointT& query, const Node* node, KnnQueue& queue, int k) const
{
    if (node == nullptr)
        return;

    const PointT& train = points_[node->idx];

    const double dist = distance(query, train);
    queue.push(std::make_pair(dist, node->idx));

    const int axis = node->axis;
    const int dir = query[axis] < train[axis] ? 0 : 1;
    knnSearchRecursive(query, node->next[dir], queue, k);

    const double diff = fabs(query[axis] - train[axis]);
    if ((int)queue.size() < k || diff < queue.back().first)
        knnSearchRecursive(query, node->next[!dir], queue, k);
}

/** @brief Searches neighbors within radius.
*/
void KDTree ::
radiusSearchRecursive(const PointT& query, const Node* node, std::vector<int>& indices, double radius) const
{
    if (node == nullptr)
        return;

    const PointT& train = points_[node->idx];

    const double dist = distance(query, train);
    if (dist < radius)
        indices.push_back(node->idx);

    const int axis = node->axis;
    const int dir = query[axis] < train[axis] ? 0 : 1;
    radiusSearchRecursive(query, node->next[dir], indices, radius);

    const double diff = fabs(query[axis] - train[axis]);
    if (diff < radius)
        radiusSearchRecursive(query, node->next[!dir], indices, radius);
}

}

}