# benchmarks

Standalone microbenchmarks. They depend only on the headers — no MPI, HDF5 or
CUDA — so they build with a single `g++` line and do not go through CMake.

## mdspan_overhead

Measures what `View<T,rank>` (mdspan) indexing costs in the element-local `q`
loop that every hot SEM kernel is built from, against raw pointers.

### Build

```sh
g++ -DREALTYPEWIDTH=32 -DWSEM_DIM=3 \
    -Iexternal/mdspan/include -Isrc -Iinclude \
    -O3 -march=native -std=gnu++17 \
    benchmarks/mdspan_overhead.cpp -o build/mdspan_overhead
```

With Eigen (header-only; point `-I` at the Eigen source root and define `WITH_EIGEN`):

```sh
g++ -DREALTYPEWIDTH=32 -DWSEM_DIM=3 -DWITH_EIGEN \
    -Iexternal/mdspan/include -Isrc -Iinclude \
    -I/home/nqdu/software/eigen-5.0.0 \
    -O3 -march=native -std=gnu++17 \
    benchmarks/mdspan_overhead.cpp -o build/mdspan_overhead
```

The defines/includes are the minimum the headers need:

| flag | why |
| --- | --- |
| `-DREALTYPEWIDTH=32` | picks `Real = float` (must match the solver build) |
| `-DWSEM_DIM=3` | selects the 3-D branch of `constants.hpp` (`NGLLEM = NGLL^3`) |
| `-Iexternal/mdspan/include` | the mdspan implementation (fallback when the toolchain has no C++23 `<mdspan>`) |
| `-Isrc -Iinclude` | `tensor.hpp`, `constants.hpp` |
| `-DWITH_EIGEN -I<eigen-root>` | optional; adds variants E and F. Eigen is header-only and is **not** a dependency of the solver |
| `-O3 -march=native` | same optimisation level as `CMAKE_BUILD_TYPE=RELEASE`; **without these the comparison is meaningless** |

Deliberately **not** passed: `-pg`. The solver build adds it unconditionally
(`CMakeLists.txt`), which inserts an `mcount` call per function and suppresses
inlining — it would dominate a microbenchmark like this.

### Run

```sh
./build/mdspan_overhead          # both working-set sizes
./build/mdspan_overhead 8        # NE=8    L1/L2-resident (compute-bound)
./build/mdspan_overhead 4000     # NE=4000 streaming (bandwidth-bound)
```

### Inspecting the generated code

```sh
# which loops vectorised, and at what width
g++ <flags above> -fopt-info-vec-optimized -c benchmarks/mdspan_overhead.cpp -o /dev/null

# why a loop did NOT vectorise ("no vectype", "complicated access pattern", ...)
g++ <flags above> -fopt-info-vec-all      -c benchmarks/mdspan_overhead.cpp -o /dev/null

# instruction count per variant
g++ <flags above> -c benchmarks/mdspan_overhead.cpp -o /tmp/o.o && objdump -d /tmp/o.o
```

The same two `-fopt-info-vec-*` flags are what to use on the real kernels when
checking whether a rewritten loop vectorised, e.g.

```sh
g++ <the compile line from `make VERBOSE=1`> -fopt-info-vec-optimized \
    -c src/kernels/elastic.cpp -o /dev/null
```

### Results (this machine, gcc + `-O3 -march=native`, AVX2, Eigen 3.5.0)

Ratios are against raw pointer + `__restrict`. Stable to about +/-0.05x run to run.

| variant | cache-resident | streaming |
| --- | --- | --- |
| A `View<T,rank>`, all-dynamic extents | **1.43-1.50x** | 1.19x |
| D mdspan, static `NDIM`+`NGLLEM` | **1.20x** | 1.04x |
| G dynamic `View` -> static `ViewFixed` per element | **1.39x** (1 loop) / **1.16-1.22x** (3 loops) | — |
| B raw pointer, no `__restrict` | 1.00x | 0.97x |
| C raw pointer + `__restrict` | 1.00x | 1.00x |
| E `Eigen::Map<Array<N,1>>`, static size | **1.65x** | 1.21x |
| F `Eigen::Map<ArrayX>`, dynamic size | **1.20x** | 1.06x |

### The single most important number here

The vectorised **inner loop is identical in A, D, G and C** — all four emit the
same 105 `ymm` (256-bit) instructions. mdspan never costs you vectorisation.
Every difference in the table is per-call **prologue**: recomputing base
addresses from runtime extents (`imul` chains) plus stack traffic from passing
32-byte mdspans by value.

That has a direct consequence: **the overhead amortises over however many
q-loops you run per element.** Measured with a realistic kernel body (three
q-loops writing components 0,1,2, the shape of the `sh_u` loops in
`compute_internal_force_from_strain_el`):

| | 1 q-loop / call | 3 q-loops / call |
| --- | --- | --- |
| A dynamic `View` throughout | 1.48x | 1.28-1.33x |
| G map once -> static `ViewFixed` | 1.39x | **1.16-1.22x** |
| C raw pointer + `__restrict` | 1.00x | 1.00x |

### Variant G — the practical middle ground

Keep `View<T,rank>` in storage and signatures, and re-map the per-element block
onto a fully static mdspan at the point of compute:

```cpp
ViewFixed<Real, NDIM, NDIM, NGLLEM> Je(&jacomat(ispec,0,0,0));
// ... then Je(ic,b,q) inside the q-loops
```

Every extent of a *per-element block* is a compile-time constant, so all strides
fold to literals and the q-loop strength-reduces to `base+q`. This needs **no
changes to storage, signatures or other call sites** — unlike D, which changes
the View type everywhere — and it keeps readable multidimensional indexing
instead of hand-computed offsets like `J[(ic*NDIM+b)*NGLLEM+q]`.

Guidance:

- Kernels already rewritten with hoisted raw pointers (`compute_strain_el`,
  `compute_internal_force_from_strain_el`, `compute_pml_internal_force_from_strain_el`, `compute_pml_strain`) are
  at 1.00x — do **not** convert them to G, it would give time back.
- For kernels still indexing dynamic Views inside their loops, G is the
  low-effort option: most of the benefit, far more readable than raw offsets,
  and no ripple through the rest of the code base.
- Map **once per element**, outside the q-loops, so the prologue amortises.

### The Eigen fixed-size trap

The fixed-size Eigen variant (E) is the **slowest** thing in the table, which is
backwards from the usual "compile-time size is faster" expectation. It is not a
benchmark artefact:

| variant | `ymm` (256-bit) | `xmm` (128-bit) |
| --- | --- | --- |
| E Eigen fixed-size | **0** | 31 |
| F Eigen dynamic | 29 | 4 |
| C raw pointer | 105 | 14 |

Eigen only takes its AVX path for a fixed-size object when the compile-time size
is a multiple of the packet width. `NGLLEM = 125` is not a multiple of 8, so E
silently falls back to 128-bit SSE and never issues a single 256-bit
instruction. Confirmed by varying only the size:

| fixed size | `ymm` | `xmm` |
| --- | --- | --- |
| `M=125` (`NGLLEM`) | 0 | 31 |
| `M=128` (multiple of 8) | 7 | 0 |

Note that E has *fewer* instructions than C (100 vs 123) yet runs slower — a
reminder that instruction count is not a proxy for speed. The dynamic-size Eigen
(F) has no such constraint and does vectorise, landing level with static-extent
mdspan (both 1.20x).

**Consequence for this code base:** if Eigen were ever used for these kernels,
the "obviously better" fixed-size choice is the wrong one at `NGLLEM=125`. Neither
Eigen form beats plain pointers here, so Eigen is not an attractive swap for the
element-local loops — it is included for comparison, not as a recommendation.

### What this does and does not show

- **mdspan does not block vectorisation.** All four variants vectorise to
  32-byte (AVX) vectors. Slow kernels here were slow because of *loop
  structure* — per-point helpers returning through many `Real&` out-params,
  a non-`q` loop sitting innermost, loop-invariant branches in the body,
  redundant recomputation — not because of mdspan.
- **`__restrict` is not where the time goes** (1.00x). GCC reports "loop
  versioned for vectorization because of possible aliasing", but that runtime
  check runs once per call and amortises over the 125 points.
- **The cost is index arithmetic with runtime extents.** `v(ie,i,j,q)`
  recomputes `((ie*E1+i)*E2+j)*E3+q`; with `dextents` the strides are runtime
  values the compiler cannot fold. Instruction counts for the loop above:
  243 (A) vs 150 (B) vs 122 (C).
- **Static trailing extents recover most of it** (1.52x -> 1.15x) with no
  call-site changes, because `NDIM` and `NGLLEM` are already compile-time
  constants — only `nspec` is dynamic. `ViewFixed<T, Extents...>` in
  `include/tensor.hpp` already wraps `extents<size_t, Extents...>`, and
  `dynamic_extent` is legal inside that pack:

  ```cpp
  ViewFixed<Real, dynamic_extent, NDIM, NDIM, NGLLEM>   // jacomat, pml_grad, pml_M_rhs
  ViewFixed<Real, dynamic_extent, NDIM, NGLLEM>         // Rsum, Rtrans
  ```

- **Caveat:** this loop is deliberately indexing-heavy (3 loads + 3 FMAs per
  point), so 1.5x is close to a worst case. In the real kernels much of the hot
  data (`sigma_a`, `grad`, `sh_u`) is plain stack arrays that never went through
  mdspan, so the project-wide share is smaller. Measure before migrating.
