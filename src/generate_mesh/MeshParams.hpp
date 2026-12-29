#ifndef _WSEM_MESHPARAMS_H
#define _WSEM_MESHPARAMS_H

#include "tensor.hpp"
#include "mesh/Mesh.hpp"
#include "generate_mesh/partition_weights.hpp"

#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <memory>


namespace WaveSem3D {

class Interface{
public:
    double xmin,xmax,ymin,ymax;
    int nx,ny;
    std::vector<double> xctrol,yctrol;
    std::vector<double> zctrol; // shape(ny,nx)

    // functions
    Interface(){};
    Interface(const std::string &interfile);
    void set_boundary(double XMIN,double XMAX,double YMIN, double YMAX,int NX,int NY);
    void set_constant_z(double z);
    void interpolate(const double *x,const double *y,
                     double* __restrict z,int n) const;
};

struct MeshParams
{

public:
    bool use_doubling_layer;
    double XMIN,XMAX,YMIN,YMAX,ZMIN,ZMAX;
    int nelemx,nelemy;
    int nelmnts; // # of elements

    // scale parameters
    double SCALE_LENGTH;
    
    // layers
    std::vector<Interface> interfaces;
    std::vector<int> nelemz_per_layer;

    // ABC 
    int ABS_TYPE; // == 0 no abs layer, == 1 sponge, == 2 enable PML
    std::array<int,6> NESIDE; // number of elements in absorbing layer on each side, order: xmin,xmax,ymin,ymax,zmin,zmax
    std::vector<uint8_t> is_abs_xmin, is_abs_xmax;
    std::vector<uint8_t> is_abs_ymin, is_abs_ymax;
    std::vector<uint8_t> is_abs_zmin, is_abs_zmax;
    std::vector<uint8_t> is_abs; // shape(nelmnts), true if this element is in absorbing layer

    // material type
    std::vector<int> elem_mat_type; // MaterialType for each elements shape(nelems) (FLUID,SOLID,PORO ...)
    std::vector<int> elem_mat_id; // material id for each element shape(nelems), =0,1,2,3, nmat_ids-1
    std::vector<int> material_types; // list of material types in the mesh, shape(nmat_ids) 

    // infinite gravity element flag, shape(nelmnts). Derived from the outer
    // Dirichlet far-field surface ("fixed_gravity"): the elements owning its
    // faces are the outermost radial layer, discretised with Gauss-Radau-Legendre
    // radial basis functions.
    std::vector<uint8_t> is_inf_elem;

    // radius R_in of the buffer-zone top, i.e. the inner face of the infinite
    // layer, in scaled mesh units. Measured from the flagged elements once the
    // skeleton has been scaled; 0 when there are no infinite elements.
    double inf_inner_radius = 0.0;

    // free surface
    std::unordered_map<std::string,std::vector<std::tuple<int,int>>> surface_map; // important surface map, key is surface name, value is list of (ielem,iside) for this surface

    // discontinuities
    View<int,2> discon_elems; // elements on discontinuities, shape(n_discon,2) = (ielem,iside)

    // mesh info
    View<double,2> xmesh,ymesh,zmesh; // coordinates, shape(nelmnts,NCTRL^3)
    View<int,2> ibool_skel; // ibool for mesh, shape(nelmnts,NCTRL^3)

    // mesh csr matrix 
    std::vector<int> xadj_ptr; // shape(nelmnts+1), neighbor_ptr[i] is the starting index of neighbor i in neighbor_indices
    std::vector<int> adj_indices; // shape(num_nbrs), neighbor_indices[i] is the neighbor rank of this processor

    // partition info
    bool is_external = false; // imported mesh, `external` of mesh.yaml
    PartitionWeights partition_weights; // section `partition` of mesh.yaml
    std::vector<int> eparts; // shape(nelmnts) partition vector
    std::vector<int> ielem_index_global; // global index of element in each proc

    std::vector<int> contact_points_2d; // contact points for each proc, shape(:,8) = (irank,neighbor_rank,ielem,ielem_neighbor,c0,c1,c2,c3).
                                       // ielem/ielem_neighbor are global element ids; c0-c3 hold the local control-point indices of the shared
                                       // corner anchor nodes (-1 padded). #valid corner slots gives the contact type: ==1 corner, ==2 edge, ==4 surface.
    std::vector<uint8_t> is_inner_elemnts; // shape(nelmnts)

    // functions
public:
    void read_mesh_file();
    void initialize(int nspec_in);
    void partition();
    void get_coupling_surfaces(Mesh &mesh) const;
    void get_boundary_surfaces(Mesh &mesh) const;
    void generate_database(Mesh &mesh,const std::string &outfile);

    // external interface
    void read_external_mesh();

    void get_mesh_structrue(Mesh &mesh);
    void interp_parameters(Mesh &mesh);

    void set_abs_parameters(Mesh &mesh);
    std::array<Real,6>
    compute_pml_profiles(const Mesh &mesh, View<Real,2> prof_x1, View<Real,2> prof_x2,
                        View<Real,2> prof_y1, View<Real,2> prof_y2, 
                        View<Real,2> prof_z1, View<Real,2> prof_z2,
                        View<Real,2> abs_thick,
                    std::vector<std::tuple<int,int>> &abs_outer_nodes);
    void get_MPI_boundaries(Mesh &mesh);

    MeshParams() = default;

private:
    
    // PML 
    
    // read interfaces and get z coordinates for each element and control point
    void read_interfaces_and_init_();

    // coordinates
    void create_coordinates_();

    // create material tables
    void create_material_tables_();

    // find discontinuity elements
    void find_internal_discon_();

    // load the boundary surfaces listed in external_boundary_groups.dat
    void read_boundary_surfaces_();
    
    // find important surfaces, used only for internal mesh generation, not used for external mesh
    void find_abs_elements_();
    void find_free_surface_();
    void find_fixed_surface_();
    void find_discontinuity_surface_();

    // store vectors to mesh
    std::vector<double> xmesh_store_,ymesh_store_,zmesh_store_; // shape(nelmnts*NCTRL^3)
    std::vector<int> ibool_skel_store_; // shape(nelmnts*NCTRL^3)
    std::vector<int> discon_elems_store_; // shape(n_discon*2
};

} // namespace WaveSem3D



#endif
