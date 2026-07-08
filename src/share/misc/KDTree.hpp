#ifndef __WAVESEM_KDTREE_H
#define __WAVESEM_KDTREE_H

#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <limits>
namespace WaveSem3D {

namespace kdt {

typedef std::array<double,3> PointT ;
/** @brief k-d tree class.
*/
class KDTree
{
public:
    /** @brief The constructors.
    */
    KDTree() : root_(nullptr) {};
    KDTree(const std::vector<PointT>& points) : root_(nullptr) { build(points); }

    /** @brief The destructor.
    */
    ~KDTree() { clear(); }

    /** @brief Re-builds k-d tree.
    */
    void build(const std::vector<PointT>& points);

    /** @brief Clears k-d tree.
    */
    void clear();

    /** @brief Validates k-d tree.
    */
    bool validate() const;

    /** @brief Searches the nearest neighbor.
    */
    int nnSearch(const PointT& query, double* minDist = nullptr) const;

    /** @brief Searches k-nearest neighbors.
    */
    std::vector<int> knnSearch(const PointT& query, int k) const;

    /** @brief Searches neighbors within radius.
    */
    std::vector<int> radiusSearch(const PointT& query, double radius) const;

private:

    static const int DIM = 3;

    /** @brief k-d tree node.
    */
    struct Node
    {
        int idx;       //!< index to the original point
        Node* next[2]; //!< pointers to the child nodes
        int axis;      //!< dimension's axis

        Node() : idx(-1), axis(-1) { next[0] = next[1] = nullptr; }
    };

    /** @brief k-d tree exception.
    */
    class Exception : public std::exception { using std::exception::exception; };

    /** @brief Bounded priority queue.
    */
    template <class T, class Compare = std::less<T>>
    class BoundedPriorityQueue
    {
    public:

        BoundedPriorityQueue() = delete;
        BoundedPriorityQueue(size_t bound) : bound_(bound) { elements_.reserve(bound + 1); };

        void push(const T& val)
        {
            auto it = std::find_if(std::begin(elements_), std::end(elements_),
                [&](const T& element){ return Compare()(val, element); });
            elements_.insert(it, val);

            if (elements_.size() > bound_)
                elements_.resize(bound_);
        }

        const T& back() const { return elements_.back(); };
        const T& operator[](size_t index) const { return elements_[index]; }
        size_t size() const { return elements_.size(); }

    private:
        size_t bound_;
        std::vector<T> elements_;
    };

    /** @brief Priority queue of <distance, index> pair.
    */
    using KnnQueue = BoundedPriorityQueue<std::pair<double, int>>;

    /** @brief Builds k-d tree recursively.
    */
    Node* buildRecursive(int* indices, int npoints, int depth);

    /** @brief Clears k-d tree recursively.
    */
    void clearRecursive(Node* node);

    /** @brief Validates k-d tree recursively.
    */
    void validateRecursive(const Node* node, int depth) const;

    double distance(const PointT& p, const PointT& q) const;

    /** @brief Searches the nearest neighbor recursively.
    */
    void nnSearchRecursive(const PointT& query, const Node* node, int *guess, double *minDist) const;

    /** @brief Searches k-nearest neighbors recursively.
    */
    void knnSearchRecursive(const PointT& query, const Node* node, KnnQueue& queue, int k) const;

    /** @brief Searches neighbors within radius.
    */
    void radiusSearchRecursive(const PointT& query, const Node* node, 
                                std::vector<int>& indices, double radius) const;

    Node* root_;                 //!< root node
    std::vector<PointT> points_; //!< points
};
} // kdt

}

#endif // !__KDTREE_H__
