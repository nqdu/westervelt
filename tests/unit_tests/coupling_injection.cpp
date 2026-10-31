#include "gtest/gtest.h"
#include "kernels/coupling_impl.hpp"
#include "constants.hpp"
#include "MemoryPool.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <cmath>
#include <numeric>
#include <vector>

using namespace WaveSem3D;
namespace {
constexpr int N = 1 + 3*(constants::NGLLSF-1);
constexpr int offset = 7, stride = gpu::NGLL3PAD;
struct Result { std::vector<Real> fluid, solid; };

// Three physical faces meet at global node zero. Only the first and third
// owning elements carry an injection jump there. All remaining nodes in those
// elements are ordinary nodes, and the physics batch has a nonzero offset.
struct Fixture {
    std::vector<int> face{8,9,10}, gll, ibool, local, lookup{-1,0,-1,1}, conn;
    std::vector<Real> normal, weights, u, a, du, da;
    Fixture() : gll(3*constants::NGLLSF),ibool(11*stride,-1),local(N),
        conn(2*stride,-1),normal(3*constants::NGLLSF*3),
        weights(3*constants::NGLLSF),u(N*3),a(N),
        du(2*constants::NGLLSF*3,0),da(2*constants::NGLLSF,0) {
        std::iota(local.begin(),local.end(),0);
        for(int i=0;i<N;++i) {
            a[i]=Real(.3*(i%11)-.7);
            for(int d=0;d<3;++d) u[3*i+d]=Real(.1*(i%7)+.2*d);
        }
        for(int f=0;f<3;++f) for(int p=0;p<constants::NGLLSF;++p) {
            int q=(5*f+7*p)%constants::NGLLEM;
            gll[f*constants::NGLLSF+p]=q;
            ibool[face[f]*stride+q]=p==0?0:1+f*(constants::NGLLSF-1)+p-1;
            weights[f*constants::NGLLSF+p]=Real(.5*(f+1));
            normal[(f*constants::NGLLSF+p)*3]=f==2?Real(-2./3):Real(2./3);
            normal[(f*constants::NGLLSF+p)*3+1]=Real(-1./3);
            normal[(f*constants::NGLLSF+p)*3+2]=Real(2./3);
        }
        const int slot=constants::NGLLSF+7;
        conn[gll[0]]=slot; conn[stride+gll[2*constants::NGLLSF]]=slot;
        du[3*slot]=.7;du[3*slot+1]=-.2;du[3*slot+2]=.4;da[slot]=1.3;
    }

    Result run(bool device,char type,bool lifted) {
        const auto old_u=u, old_a=a;
        Result result{std::vector<Real>(N,0),std::vector<Real>(N*3,0)};
        View<const int,1> faces(face.data(),3), dofs(local.data(),N), look(lookup.data(),4);
        View<const int,2> nodes(gll.data(),3,constants::NGLLSF), elements(ibool.data(),11,stride), mapping(conn.data(),2,stride);
        View<const Real,3> normals(normal.data(),3,constants::NGLLSF,3), jump_u(du.data(),2,constants::NGLLSF,3), jump_a(da.data(),2,constants::NGLLSF,1);
        View<const Real,2> jac(weights.data(),3,constants::NGLLSF), displacement(u.data(),N,3);
        View<const Real,1> acceleration(a.data(),N);
        View<Real,1> fluid(result.fluid.data(),N);
        View<Real,2> solid(result.solid.data(),N,3);
        MemoryPool pool;
        if(device) {
#define UPLOAD(variable,T,...) \
            { auto d=pool.addDevice<T>(#variable,__VA_ARGS__); \
              detail::deep_copy(d,variable); variable=d; }
            UPLOAD(faces,int,3); UPLOAD(dofs,int,N); UPLOAD(look,int,4);
            UPLOAD(nodes,int,3,constants::NGLLSF); UPLOAD(elements,int,11,stride);
            UPLOAD(mapping,int,2,stride); UPLOAD(normals,Real,3,constants::NGLLSF,3);
            UPLOAD(jump_u,Real,2,constants::NGLLSF,3); UPLOAD(jump_a,Real,2,constants::NGLLSF,1);
            UPLOAD(jac,Real,3,constants::NGLLSF); UPLOAD(displacement,Real,N,3);
            UPLOAD(acceleration,Real,N); UPLOAD(fluid,Real,N); UPLOAD(solid,Real,N,3);
#undef UPLOAD
            gpu::sync_copy_stream();
        }
        const View<const int,1> injection_lookup = lifted ? look : View<const int,1>{};
        const View<const int,2> injection_conn = lifted ? mapping : View<const int,2>{};
        kernels::add_coupling_forces_el2ac(type,faces,nodes,normals,jac,elements,dofs,dofs,
            injection_lookup,injection_conn,lifted ? jump_u : View<const Real,3>{},
            lifted ? offset : 0,
            false,{},{},{},displacement,{},{},{},{},{},fluid,false,device);
        kernels::add_coupling_forces_ac2el(type,faces,nodes,normals,jac,elements,dofs,dofs,
            injection_lookup,injection_conn,lifted ? jump_a : View<const Real,3>{},
            lifted ? offset : 0,
            false,{},{},{},acceleration,{},{},{},{},{},solid,false,device);
        if(device) {
            gpu::sync_compute_stream();
            detail::deep_copy(View<Real,1>(result.fluid.data(),N),fluid);
            detail::deep_copy(View<Real,2>(result.solid.data(),N,3),solid);
            // Verify reconstruction did not change the stored global traces.
            std::vector<Real> read_u(N*3),read_a(N);
            detail::deep_copy(View<Real,2>(read_u.data(),N,3),displacement);
            detail::deep_copy(View<Real,1>(read_a.data(),N),acceleration);
            gpu::sync_copy_stream();
            EXPECT_EQ(read_u,old_u); EXPECT_EQ(read_a,old_a);
        } else {
            EXPECT_EQ(u,old_u); EXPECT_EQ(a,old_a);
        }
        return result;
    }
};

void check_delta(Fixture& f,bool device) {
    for(char type:{'F','A'}) {
        auto base=f.run(device,type,false), corrected=f.run(device,type,true);
        const Real direction=type=='A'?-1:1;
        const Real weighted_normal[3]={Real(-2./3),Real(-2./3),Real(4./3)};
        Real flux=0;
        const int slot=constants::NGLLSF+7;
        for(int d=0;d<3;++d)flux+=weighted_normal[d]*f.du[3*slot+d];
        for(int i=0;i<N;++i) {
            EXPECT_NEAR(corrected.fluid[i]-base.fluid[i],i==0?direction*flux:0,2e-4);
            for(int d=0;d<3;++d)
                EXPECT_NEAR(corrected.solid[3*i+d]-base.solid[3*i+d],
                    i==0?-direction*weighted_normal[d]*f.da[slot]:0,2e-4);
        }
    }
}
TEST(CouplingInjection, HostPreservesFaceSidesAndSharedNodeWeights) {
    Fixture f;check_delta(f,false);
}
#ifdef WSEM_USE_GPU
TEST(CouplingInjection, DeviceMatchesHostForForwardAndAdjointSigns) {
    if(gpu::device_count()==0) GTEST_SKIP()<<"No CUDA device";
    gpu::initialize(true);
    Fixture f; check_delta(f,true);
    for(char type:{'F','A'}) for(bool lifted:{false,true}) {
        auto host=f.run(false,type,lifted), device=f.run(true,type,lifted);
        for(int i=0;i<N;++i) EXPECT_NEAR(device.fluid[i],host.fluid[i],2e-4);
        for(int i=0;i<3*N;++i) EXPECT_NEAR(device.solid[i],host.solid[i],2e-4);
    }
}
#endif
} // namespace
int main(int argc,char** argv) {
    mpi::initialize(&argc,&argv);
    ::testing::InitGoogleTest(&argc,argv);
    const int result=RUN_ALL_TESTS();mpi::finalize();return result;
}
