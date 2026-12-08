// Realistic kernel body: three q-loops writing components 0,1,2 of the element
// block (exactly the shape of the sh_u loops in compute_internal_force_from_strain_el).
#include "tensor.hpp"
#include "constants.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace WaveSem3D;
constexpr int N = constants::NGLLEM, D = constants::NDIM;
constexpr int NE = 8;

__attribute__((noinline))
void aK(View<Real,3> out, View<const Real,3> a, View<const Real,3> b, int ie) {
    for (int q=0;q<N;++q) out(ie,0,q) = a(ie,0,q)*b(ie,0,q) + a(ie,1,q)*b(ie,1,q) + a(ie,2,q)*b(ie,2,q);
    for (int q=0;q<N;++q) out(ie,1,q) = a(ie,1,q)*b(ie,0,q) + a(ie,2,q)*b(ie,1,q) + a(ie,0,q)*b(ie,2,q);
    for (int q=0;q<N;++q) out(ie,2,q) = a(ie,2,q)*b(ie,0,q) + a(ie,0,q)*b(ie,1,q) + a(ie,1,q)*b(ie,2,q);
}
__attribute__((noinline))
void gK(View<Real,3> out, View<const Real,3> a, View<const Real,3> b, int ie) {
    ViewFixed<Real, D, N>       o(&out(ie,0,0));
    ViewFixed<const Real, D, N> x(&a(ie,0,0));
    ViewFixed<const Real, D, N> y(&b(ie,0,0));
    for (int q=0;q<N;++q) o(0,q) = x(0,q)*y(0,q) + x(1,q)*y(1,q) + x(2,q)*y(2,q);
    for (int q=0;q<N;++q) o(1,q) = x(1,q)*y(0,q) + x(2,q)*y(1,q) + x(0,q)*y(2,q);
    for (int q=0;q<N;++q) o(2,q) = x(2,q)*y(0,q) + x(0,q)*y(1,q) + x(1,q)*y(2,q);
}
__attribute__((noinline))
void cK(Real* __restrict o, const Real* __restrict x, const Real* __restrict y) {
    for (int q=0;q<N;++q) o[q]     = x[q]*y[q] + x[N+q]*y[N+q] + x[2*N+q]*y[2*N+q];
    for (int q=0;q<N;++q) o[N+q]   = x[N+q]*y[q] + x[2*N+q]*y[N+q] + x[q]*y[2*N+q];
    for (int q=0;q<N;++q) o[2*N+q] = x[2*N+q]*y[q] + x[q]*y[N+q] + x[N+q]*y[2*N+q];
}
int main(){
    const int REP = 1000000000/(NE*N*3);
    std::vector<Real> A((size_t)NE*D*N), B((size_t)NE*D*N), O((size_t)NE*D*N);
    for(size_t i=0;i<A.size();++i){A[i]=Real(i%17)*0.5f;B[i]=Real(i%13)*0.25f;}
    View<Real,3> vo(O.data(),NE,D,N); View<const Real,3> va(A.data(),NE,D,N), vb(B.data(),NE,D,N);
    auto run=[&](const char*n,int w){
        auto t0=std::chrono::high_resolution_clock::now();
        for(int r=0;r<REP;++r) for(int e=0;e<NE;++e){
            if(w==0) aK(vo,va,vb,e); else if(w==1) gK(vo,va,vb,e);
            else cK(&O[(size_t)e*D*N],&A[(size_t)e*D*N],&B[(size_t)e*D*N]);
        }
        auto t1=std::chrono::high_resolution_clock::now();
        double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
        printf("  %-44s %8.1f ms\n",n,ms); return ms;
    };
    printf("\n3 q-loops per element (real kernel body shape):\n");
    run("(warmup)",2);
    double a=run("A-style: dynamic View throughout",0);
    double g=run("G-style: map once -> static ViewFixed",1);
    double c=run("C-style: raw pointer + __restrict",2);
    printf("  ----\n  A vs C : %.2fx\n  G vs C : %.2fx\n", a/c, g/c);
    return 0;
}
