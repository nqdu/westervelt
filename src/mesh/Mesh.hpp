#ifndef _WSEM_MESH_H
#define _WSEM_MESH_H

#include "numerical.hpp"
#include "tensor.hpp"
#include "share/mpi/mpi.hpp"
#include "share/misc/KDTree.hpp"

#include "MemoryPool.hpp"
#include <unordered_map>

#include <vector>

namespace WaveSem3D {

/**
 * @brief Boundary faces class
 */
struct BoundaryFaces {

    int nfaces = 0; // no. of faces in each side of this boundary
    
    // element/ igll3 pair
    View<int,2> gll_nodes; // gll index for inner media on each face, shape(nfaces,NGLLSF)
    View<int,1> face_ielem; // element index, shape(nfaces) for inner medium

    // jacobian2D and normal vector
    View<Real,2> jacoSFw; // surface jaco * wxgll * wzgll, shape(nfaces,NGLLSF)
    View<Real,3> norm; // normal vector, shape(nfaces,NGLLSF,NDIM), point to outer medium

    // face id for each physics type, shape(nphysics + 1), csr vector
    std::vector<int> face_ptr; // face id range: for physics i, [face_ptr[i],face_ptr[i+1])

    // device mirrors
    View<int,2> d_gll_nodes; // gll index for inner media on each face, shape(nfaces,NGLLSF)
    View<int,1> d_face_ielem; // element index, shape(nfaces) for inner medium
    View<Real,2> d_jacoSFw; // surface jaco * wxgll * wzgll, shape(nfaces,NGLLSF)
    View<Real,3> d_norm; // normal vector, shape(nfaces,NGLLSF,NDIM), point to outer medium

    BoundaryFaces() : nfaces(0) {};
    void initialize(int nfaces_in);
    void to_device();
    void sort(const int *elem_counts, const int *elem_offset, int nphysics);

private:
    std::unique_ptr<detail::DataManager> dm_ptr;
    std::unique_ptr<detail::DataManager> dm_dev_ptr; // DataManager for device data
};

struct BoundaryNodes {
    int npts = 0; // no. of nodes in this boundary
    View<int,2> nodes_id; // node id for each physics type, shape(nnodes), ielem,igll3 = node_id(ipt,:) is the local gll index in the element

    std::vector<int> node_ptr; // node id range: for physics i, [node_ptr[i],node_ptr[i+1])

    // device mirrors
    View<int,2> d_nodes_id; // node id for each physics type, shape(elemid,igll3), igll3 is the local gll index in the element

    BoundaryNodes() : npts(0) {};
    void initialize(int npts_in);
    void to_device();

    void sort(const int *elem_counts, const int *elem_offset, int nphysics);

private:
    std::unique_ptr<detail::DataManager> dm_ptr;
    std::unique_ptr<detail::DataManager> dm_dev_ptr; // DataManager for device data
};

/**
 * @brief Coupling interface class
 */
struct CouplingFaces {
    int nfaces; // no. of faces in each side of this coupling boundary
    
    // element/ igll3 pair for material a
    View<int,2> gll_nodes1; // gll index for material 1, shape(nfaces,NGLLSF)
    View<int,1> face_ielem1; // element index, shape(nfaces) for material a

    // media b
    View<int,2> gll_nodes2; // gll index for material b, shape(nfaces,NGLLSF)
    View<int,1> face_ielem2; // element index, shape(nfaces), for material b

    // jacobian2D and normal vector
    View<Real,2> jacoSFw; // surface jaco * wxgll * wzgll, shape(nfaces,NGLLSF)
    View<Real,3> norm; // normal vector, shape(nfaces,NGLLSF,NDIM), point from a to b

    // device mirrors
    View<int,2> d_gll_nodes1; // gll index for material 1, shape(nfaces,NGLLSF)
    View<int,1> d_face_ielem1; // element index, shape(nfaces) for material a
    View<int,2> d_gll_nodes2; // gll index for material b, shape(nfaces,NGLLSF)
    View<int,1> d_face_ielem2; // element index, shape(nfaces), for material b
    View<Real,2> d_jacoSFw; // surface jaco * wxgll * wzgll, shape(nfaces,NGLLSF)
    View<Real,3> d_norm; // normal vector, shape(nfaces,NGLLSF,NDIM), point from a to b


    CouplingFaces() : nfaces(0) {};
    void initialize(int nfaces_in);
    void to_device();

private:
    std::unique_ptr<detail::DataManager> dm_ptr; // DataManager for coupling face data
    std::unique_ptr<detail::DataManager> dm_dev_ptr; // DataManager for device data
};

struct MaterialBatch {
    int start_index = 0; // Index in x_loc
    
    // The 4 Split Counts
    int cnt_reg_mpi   = 0; // regular mpi elements
    int cnt_pml_mpi   = 0; // pml mpi elements
    int cnt_reg_inner = 0; // regular inner elements
    int cnt_pml_inner = 0; // pml inner elements
};


/**
 * @brief Mesh class for Spectral-Element Method
 */
class Mesh {

public:
    int nelmnts,ndof; // no. of elements and dof in this slice
    bool is_spherical{false}; // is spherical coordinates

    // scaling parameters
    Real SCALE_LENGTH;
    Real EARTH_RADIUS;

    // element offset for each physics type
    std::vector<MaterialBatch> material_batches; 
    std::vector<int> elem_offset; // shape(MaterialType::SIZE), element offset for each material type
    std::vector<uint8_t> has_material; // shape(MaterialType::SIZE), has_material[mat_type] = 1 if this material type is used in this mesh
    std::vector<int> elem_counts;     // element counts for each material type, shape(MaterialType::SIZE)

    // Material flag
    std::vector<int> elem_mat_type; // shape(nelmnts), material type for each element
    std::vector<int> elem_mat_id; // shape(nelmnts), material tag for each element
    std::vector<int> mat_id_list; // list of material ids used in this mesh

    // Absorbing layer flag
    int nelmnts_abs;
    std::vector<uint8_t> is_abs; // shape(nelmnts)
    std::vector<int> abs_map; // shape(nelmnts_abs)
    std::vector<int> g2abs_map; // shape(nelmnts) -1 if not in absorbing layer

    // Infinite gravity element flag: the outermost radial layer, discretised
    // with Gauss-Radau-Legendre radial basis functions (libgrl). Derived by the
    // mesher from the outer Dirichlet far-field surface ("fixed_gravity").
    std::vector<uint8_t> is_inf_elem; // shape(nelmnts)

    // Radius R_in at which the finite vacuum buffer ends and the infinite layer
    // begins, i.e. the inner face of the is_inf_elem cells. It sits above the
    // free surface, and the infinite radial map r(zeta) = 2 R_in / (1 - zeta)
    // is anchored on it. 0 when the mesh has no infinite elements.
    double inf_inner_radius = 0.0;

    // coloring
    int maxcolors; // maximum colors
    std::vector<int> colors; // shape(nelmnts)

    // connectivity matrix, shape (nelmnts,NGLLEM)
    View<int,2> conn;
    
    // jacobians
    // rmat3 jacomat; // shape(nelmnts,NDIM*NDIM,NGLLEM)
    View<Real,4> jacomat; // shape(nelmnts,NDIM,NDIM,NGLLEM)
    View<Real,2> jacodet; // shape(nelmnts,NGLLEM)

    // PML
    bool ENABLE_PML;
    View<Real,2> abs_damping_x,abs_damping_y,abs_damping_z; // damping profile (d/dmax) shape(nelmnts_abs,NGLLEM)
    Real abs_thickness_x,abs_thickness_y,abs_thickness_z; // PML thickness in each direction
    // thickness of the layer each absorbing element sits in, per direction: component d
    // is the thickness of the min or max side the element belongs to, 0 if neither.
    // Normalizes the PML d0 per side. shape(nelmnts_abs,NDIM)
    View<Real,2> abs_thick;

    // sponge variables
    bool ENABLE_SPONGE;

    // skeleton coordiantes
    View<double,3> skelcoord; // control points, shape(nelemts,NCTRLEM,NDIM)
    // std::vector<double> skelcoord;// control points, shape(nelemts,NCTRLEM,NDIM)

    // physical coordinates, shape (nptstot,NDIM)
    View<Real,2> globcoord; // shape (nptstot,NDIM)

    // Boundary surfaces
    std::unordered_map<std::string,BoundaryFaces> boundary_surfaces; // boundary surfaces, key is surface name, value is boundary face info for this surface

    // Boundary nodes. Also holds the PML "abs_inner"/"abs_outer" node sets (ielem,igll3 pairs).
    std::unordered_map<std::string,BoundaryNodes> boundary_nodes; // boundary nodes, key is boundary name, value is boundary node info for this boundary

    // coupling surfaces
    std::unordered_map<std::string,CouplingFaces> coupling_surfaces; // coupling surfaces, key is surface name, value is coupling face info for this surface

    // processor communication boundaries, csr matrix 
    int num_nbrs; // number of neighbor processors
    std::vector<int> nbr_ptr; // shape(num_nbrs+1), neighbor_ptr[i] is the starting index of neighbor i in neighbor_indices
    std::vector<int> nbr_ranks; // shape(num_nbrs), neighbor_ranks[i] is the rank of neighbor i
    std::vector<int> nbr_indices; // shape(nbr_ptr[num_nbrs])

    // device mirrors
    View<int,2> d_conn; // shape(nelmnts,NGLL3PAD)
    View<Real,4> d_jacomat; // shape(nelmnts,NDIM,NDIM,NGLL3PAD)
    View<Real,2> d_jacodet; // shape(nelmnts,NGLL3PAD)
    View<uint8_t,1> d_is_inf_elem; // shape(nelmnts)

    // external code allocates through here
    template<typename T, typename... Extents>
    auto add(const std::string& name, Extents... exts) {
        return pool_.addHost<T>(name, exts...);
    }

    // functions
    void initialize(int nelmnts_in, const std::vector<MaterialBatch> &layout);
    void initialize_abs(int nelmnts_abs_in,bool enable_pml,bool enable_taper);

    // functions to detect elemnts
    static int 
    detect_elements(int nspec,std::vector<int> &material_elements,
                    std::vector<int> &ielem2material,
                    const uint8_t *is_material);

    void
    get_local_coordinates(
        int ielem,double xin,double yin, double zin,
        double &xi,double &eta,double &gamma,double &dist) const;
    
    std::vector<double>
    locate_points(const double *xin, const double *yin,
                    const double *zin,int npts) const;

    int get_nelmts_by_material(int mat_type) const;


    // jacobians functions
    void
    compute_jacobian(int ielem,const double *gll_loc,
                    double *loc, double *deriv,
                    double &jaco) const;
    void compute_jacobian();
    void
    compute_jacobianSF(int nfaces,View<const int,1> bdry_ielem, 
                    View<const int,2> bdry_igll3,
                    View<Real,2> jacoSFw, 
                    View<Real,3> normal) const;

    // PML inner nodes
    void find_abs_inner_nodes();

    void split_bdry_surface(const std::string &name, BoundaryFaces &bdry);

    // PML physical exterior boundary surface
    void prepare_pml_physical_bdry();
    
    void compute_attenuation_reference_model();
    void compute_attenuation_model();
    void set_reference_sls_model(const Real *tau_ref,const Real *om_ref);

    // mesh info. include_inf_elem=false skips the infinite gravity elements,
    // whose deliberately stretched radial cells would otherwise dominate the
    // reported sizes; the default matches the PML/stability sizing uses.
    void get_media_info(std::array<Real,10> &info,bool print_out) const;
    void check_quality(bool include_inf_elem = false) const;
    void check_distance(Real &dmin_glob,Real &dmax_glob,bool include_inf_elem = false) const;
    void check_elemsize(Real &dmin_glob,Real &dmax_glob,bool include_inf_elem = false) const;
    
    int build_material_dof_table(
        int mat_type,
        int *global_id_lookup
    ) const;

    void build_material_connectivity(
        int mat_type,
        const int *global_id_lookup,
        std::vector<int> &conn_mat
    ) const;

    int build_global_connectivity(
        View<int,2> conn_glob
    ) const;

    void create_global_neighbor_info(
        std::vector<int> &g_nbr_ptr,
        std::vector<int> &g_nbr_indices
    ) const;

    //IO function
    void write() const;
    void read();

    // vtk writer
    void write_surfaces_vtk(const std::string &vtkfile) const;

    void synchronize(Real* __restrict matrixin,int cols) const;

    // Verify that the halo lists agree with the neighbour's. The pack/unpack
    // exchange is a straight element-wise +=, so entry i of nbr_indices must
    // name the SAME physical point on both ranks; nothing else checks this, and
    // a mismatch shows up only as a wrong answer on a thin set of nodes. Sends
    // the coordinates of each shared node and compares them entry by entry.
    // Returns the number of mismatched entries, summed over all ranks.
    int check_halo_consistency(bool verbose = true) const;
    void to_device();

private:
    kdt::KDTree kdtree_; // to search the nearest k elements
    void create_KDTree_();

    // DataManager for mesh data, to manage the memory on host and device
    MemoryPool pool_;
};

} // end namespace WaveSem3D


#endif