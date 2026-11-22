#  CMakeLists.txt

cmake_minimum_required(VERSION 3.25.0)


################## compiler options ##################
# compiler
set(CMAKE_CXX_COMPILER          ${CXX})

# compiler flags
set(CMAKE_CXX_FLAGS             ${CXXFLAGS}) 
set(WSEM_DIM                 ${WSEM_DIM})
set(CUDA_ARCHITECTURES              ${WSEM_CUDA_ARCH})

# set default values
macro(setDefault var val)
if(NOT DEFINED ${var})
set(${var} ${val})
endif()
endmacro()
setDefault(WSEM_DIM  3)
setDefault(CUDA_ARCHITECTURES "native")


# preferred installation prefix of dependencies
option(WSEM_USE_DOUBLE    "Use double precision" OFF)
option(WSEM_USE_BLAS "Use BLAS library for acceleration" OFF)
option(WSEM_USE_UNROLL "Use loop unrolls for some old CPU" ON)
option(WSEM_USE_CURVSYS "Use curvilinear system" OFF)
option(WSEM_ENABLE_GPU "Use GPU acceleration" OFF)
option(WSEM_ENABLE_GPU_AWARE "Enable CUDA-Aware MPI" OFF)
# read only when WSEM_ENABLE_GPU=ON
set(WSEM_GPU_BACKEND "CUDA" CACHE STRING "GPU backend: CUDA, HIP or METAL")
set_property(CACHE WSEM_GPU_BACKEND PROPERTY STRINGS CUDA HIP METAL)
set(WSEM_HIP_ARCH "" CACHE STRING "AMD GPU architectures of the HIP backend, e.g. gfx90a;gfx942 (empty or native: those of this machine)")
set(WSEM_HIP_WAVEFRONT "AUTO" CACHE STRING "HIP wavefront (warp) size: AUTO (from WSEM_HIP_ARCH), or 32/64 to require that size")
set_property(CACHE WSEM_HIP_WAVEFRONT PROPERTY STRINGS AUTO 32 64)
option(WSEM_BUILD_TESTING "Enable unit tests" ON)
option(WSEM_USE_LINEAR_ELEMENT "Use linear elements instead of higher-order elements" ON)

# accept -DWSEM_USE_GPU=ON as an alias for -DWSEM_ENABLE_GPU=ON
if(DEFINED WSEM_USE_GPU)
  set(WSEM_ENABLE_GPU ${WSEM_USE_GPU})
endif()

################# project setup #################
# build type 
set(CMAKE_BUILD_TYPE RELEASE)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)


# WSEM_USE_GPU is the backend-neutral define; WSEM_GPU_CUDA / WSEM_GPU_HIP name
# the backend. WSEM_GPU_LANG is the CMake language of the device sources (the .cu
# files and MemoryPool.cpp; CUDA/HIP only), GPU_LIBS what the host side links against.
if (WSEM_ENABLE_GPU)
  if(WSEM_GPU_BACKEND STREQUAL "CUDA")
    project(WaveSem3D LANGUAGES C CXX CUDA)
    # WSEM_WARP_SIZE is gpu::warp_size (share/gpu/utils.cuh): NVIDIA is always 32
    add_definitions(-DWSEM_USE_GPU -DWSEM_GPU_CUDA -DWSEM_WARP_SIZE=32)
    # one CUDA runtime in the link: the shared one CUDA::cudart names, also for
    # the runtime CMake adds to targets with CUDA sources (default: static)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    find_package(CUDAToolkit REQUIRED)
    set(GPU_LIBS CUDA::cudart)
  elseif(WSEM_GPU_BACKEND STREQUAL "HIP")
    # The warp size (WSEM_WARP_SIZE = gpu::warp_size in share/gpu/utils.cuh)
    # follows the target archs. A -D define is the same for every arch of one
    # build, so one build has one warp size, and one arch family.
    #
    # Arch list: WSEM_HIP_ARCH, or the GPUs of this machine when it is empty or
    # "native" (amdgpu-arch next to the HIP compiler, else rocm_agent_enumerator).
    set(_hip_archs ${WSEM_HIP_ARCH})
    if(NOT _hip_archs OR _hip_archs STREQUAL "native")
      set(_hip_archs)
      set(_hints)
      if(CMAKE_HIP_COMPILER)
        get_filename_component(_dir "${CMAKE_HIP_COMPILER}" DIRECTORY)
        list(APPEND _hints "${_dir}")
      endif()
      if(DEFINED ENV{ROCM_PATH})
        list(APPEND _hints "$ENV{ROCM_PATH}/llvm/bin" "$ENV{ROCM_PATH}/bin")
      endif()
      list(APPEND _hints /opt/rocm/llvm/bin /opt/rocm/bin)
      foreach(_tool amdgpu-arch rocm_agent_enumerator)
        find_program(_exe_${_tool} ${_tool} HINTS ${_hints} NO_CACHE)
        if(_exe_${_tool} AND NOT _hip_archs)
          execute_process(COMMAND ${_exe_${_tool}} OUTPUT_VARIABLE _out ERROR_QUIET)
          string(REGEX MATCHALL "gfx[0-9a-z:+-]+" _found "${_out}")
          list(FILTER _found EXCLUDE REGEX "^gfx000")   # the CPU agent
          list(APPEND _hip_archs ${_found})
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _hip_archs)
      if(NOT _hip_archs)
        message(FATAL_ERROR "WSEM_HIP_ARCH is empty or native, but no AMD GPU is visible on this "
                            "machine (amdgpu-arch / rocm_agent_enumerator found none). Configure "
                            "with the target archs, e.g. -DWSEM_HIP_ARCH=\"gfx90a;gfx942\"")
      endif()
    endif()
    # Map, on the arch with its target-id features stripped (gfx90a:xnack+ ->
    # gfx90a): gfx8/gfx9 (GCN, Vega, CDNA) run wave64 only. gfx10/11/12 (RDNA)
    # are wave32 only here: the compiler takes -mwavefrontsize64 for them, but
    # hip_runtime.h (HIP 6.4) #errors on wave64 for anything but gfx7/8/9. So a
    # list mixing the two families cannot be one build.
    set(_hip_wave64)
    set(_hip_wave32)
    set(_hip_archs_stripped)
    foreach(_arch IN LISTS _hip_archs)
      string(REGEX REPLACE ":.*" "" _a "${_arch}")
      list(APPEND _hip_archs_stripped ${_a})
      if(_a MATCHES "^gfx[89][0-9][0-9a-f]$")
        list(APPEND _hip_wave64 ${_a})
      elseif(_a MATCHES "^gfx1[0-2][0-9][0-9a-f]$")
        list(APPEND _hip_wave32 ${_a})
      else()
        message(FATAL_ERROR "WSEM_HIP_ARCH: unknown AMD GPU arch '${_arch}' "
                            "(known: gfx8xx/gfx9xx wave64, gfx10xx/gfx11xx/gfx12xx wave32)")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _hip_archs_stripped)
    if(_hip_wave64 AND _hip_wave32)
      message(FATAL_ERROR "WSEM_HIP_ARCH mixes wave64-only archs (${_hip_wave64}) with RDNA "
                          "archs (${_hip_wave32}), which HIP runs in wave32 only; one build has "
                          "one warp size, so configure one build per family")
    endif()
    if(_hip_wave64)
      set(_hip_warp 64)
    else()
      set(_hip_warp 32)
    endif()
    # WSEM_HIP_WAVEFRONT=32/64 pins the expected size; AUTO takes the archs'
    if(NOT WSEM_HIP_WAVEFRONT MATCHES "^(AUTO|32|64)$")
      message(FATAL_ERROR "WSEM_HIP_WAVEFRONT must be AUTO, 32 or 64, got '${WSEM_HIP_WAVEFRONT}'")
    elseif(NOT WSEM_HIP_WAVEFRONT STREQUAL "AUTO" AND NOT WSEM_HIP_WAVEFRONT EQUAL _hip_warp)
      message(FATAL_ERROR "WSEM_HIP_WAVEFRONT=${WSEM_HIP_WAVEFRONT}, but ${_hip_archs} run "
                          "wave${_hip_warp} only: change WSEM_HIP_ARCH or use WSEM_HIP_WAVEFRONT=AUTO")
    endif()
    set(CMAKE_HIP_ARCHITECTURES ${_hip_archs})
    set(CMAKE_HIP_STANDARD 17)
    project(WaveSem3D LANGUAGES C CXX HIP)
    # link the executables with the C++ compiler, as in the CUDA build: the HIP
    # objects inside the static libraries must not make amdclang (PIE by default)
    # the linker of objects the C++ compiler built without -fPIC
    set(CMAKE_HIP_LINKER_PREFERENCE_PROPAGATES OFF)
    # ...and the HIP objects are position independent, whatever either compiler
    # defaults to: Ubuntu's gcc links PIE by default, while ROCm's apt amdclang
    # builds non-PIC objects (R_X86_64_32S relocations, CI 2026-11-21)
    add_compile_options($<$<COMPILE_LANGUAGE:HIP>:-fPIC>)
    add_definitions(-DWSEM_USE_GPU -DWSEM_GPU_HIP -DWSEM_WARP_SIZE=${_hip_warp})
    # the built archs, features stripped, for the device check at start-up
    # (share/gpu/resource.cpp)
    list(JOIN _hip_archs_stripped "," _hip_arch_list)
    add_compile_definitions("WSEM_HIP_ARCH_LIST=\"${_hip_arch_list}\"")
    message(STATUS "HIP archs ${_hip_archs} -> warp size ${_hip_warp}")
    # hip-config otherwise probes the build machine's GPUs for its targets
    set(GPU_TARGETS ${_hip_archs})
    find_package(hip REQUIRED)
    find_package(rocthrust REQUIRED)   # thrust::fill in MemoryPool.cpp
    set(GPU_LIBS hip::host)
  elseif(WSEM_GPU_BACKEND STREQUAL "METAL")
    # Apple silicon, macOS 26+, fp32 forward only (gpu-portability plan, section 4).
    # No .cu is compiled: src/kernels/metal/<family>.metal holds the MSL kernels
    # (-> wsem.metallib) and the Metal launchers (compiled as C++), see
    # src/kernels/CMakeLists.txt; the host side is metal-cpp
    # (src/share/gpu/resource_metal.cpp), found or fetched below.
    if(NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin")
      message(FATAL_ERROR "WSEM_GPU_BACKEND=METAL builds on macOS (Apple silicon) only")
    endif()
    if(WSEM_USE_DOUBLE)
      message(FATAL_ERROR "WSEM_GPU_BACKEND=METAL is fp32 only (MSL has no double): set WSEM_USE_DOUBLE=OFF")
    endif()
    project(WaveSem3D LANGUAGES C CXX)
    find_program(WSEM_XCRUN xcrun REQUIRED)
    # WSEM_WARP_SIZE: the Apple SIMD-group width, checked at start-up
    add_definitions(-DWSEM_USE_GPU -DWSEM_GPU_METAL -DWSEM_WARP_SIZE=32)
    set(GPU_LIBS "-framework Foundation" "-framework Metal" "-framework QuartzCore")
  else()
    message(FATAL_ERROR "WSEM_GPU_BACKEND must be CUDA, HIP or METAL, got '${WSEM_GPU_BACKEND}'")
  endif()
  # METAL compiles no .cu (its launchers are C++, its kernels MSL)
  if(NOT WSEM_GPU_BACKEND STREQUAL "METAL")
    set(WSEM_GPU_LANG ${WSEM_GPU_BACKEND})
  endif()
  message(STATUS "Enable GPU acceleration, backend ${WSEM_GPU_BACKEND}")
  if(WSEM_ENABLE_GPU_AWARE)
    message(STATUS "Enable GPU-Aware MPI")
    add_definitions(-DWSEM_USE_GPU_AWARE_MPI)
  endif()
else()
  project(WaveSem3D LANGUAGES C CXX)
endif()

################# cmake setup #################

# compiler 
set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS} -Wall -g")
# Shared by default so the usual `bin/xfwd_*` paths keep working. Overridable
# with -DEXECUTABLE_OUTPUT_PATH=... because a second build tree with different
# settings (WSEM_USE_DOUBLE, WSEM_ENABLE_GPU) otherwise overwrites the first's binaries in
# place, and an incremental `make` in the first tree then sees them as newer and
# skips relinking -- silently mixing the two configurations.
setDefault(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -march=native") 
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Intel")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -xHost")
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -march=native")  
endif()
set(CMAKE_VERBOSE_MAKEFILE OFF)

# double
if(WSEM_USE_DOUBLE)
    add_definitions(-DWSEM_USE_DOUBLE)
endif()

# dimension
add_definitions(-DWSEM_DIM=${WSEM_DIM})

# use unroll on some old CPU
if (WSEM_USE_UNROLL) 
  add_definitions(-DWSEM_USE_UNROLL)
  message(STATUS "USE loop unrolls -DWSEM_USE_UNROLL")
endif ()

# use curvilinear system
if (WSEM_USE_CURVSYS) 
  add_definitions(-DWSEM_USE_CURVSYS)
  set(WSEM_USE_LINEAR_ELEMENT OFF)
  message(STATUS "USE curvilinear system -DWSEM_USE_CURVSYS")
endif ()

if ( NOT WSEM_USE_LINEAR_ELEMENT)
  add_definitions(-DWSEM_USE_QUADRATIC_ELEMENT)
  message(STATUS "USE QUADRATIC ELEMENTS -DWSEM_USE_QUADRATIC_ELEMENT")
endif()

################# find packages #################
# path of *.cmake files
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/include/cmake)

# BLAS
if(WSEM_USE_BLAS)
  find_package(BLAS REQUIRED)
  include_directories(${BLAS_INCLUDE_DIRS})
endif()

# mpi
find_package(MPI REQUIRED COMPONENTS C)
include_directories(${MPI_C_INCLUDE_DIRS})
# OpenMPI 4.x no longer ships the deprecated C++ bindings, but mpi.h still
# declares them unless these are defined. Without them the MPI::* vtables are
# emitted into C++ TUs and fail to link. Portable: MPICH ignores the second.
add_definitions(-DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX)

# hdf5
set(HDF5_PREFER_PARALLEL TRUE)
find_package(HDF5 REQUIRED COMPONENTS C)
include_directories(${HDF5_C_INCLUDE_DIRS})

###### External dependencies (built once, survive `make clean`) ######
#
# The heavy third-party libraries (yaml-cpp, fmt, GKlib, metis) are built and
# installed a SINGLE time into external/install, here at CONFIGURE time. They are
# then consumed only as IMPORTED targets, so they are NOT part of the build graph
# — `make clean` (and every fresh build directory) leaves them untouched. The
# one-time build is skipped as soon as the installed library is present.

set(DEPS_SRC    ${CMAKE_SOURCE_DIR}/external)
set(DEPS_PREFIX ${CMAKE_SOURCE_DIR}/external/install)
file(MAKE_DIRECTORY ${DEPS_PREFIX}/include ${DEPS_PREFIX}/lib)

if(WSEM_BUILD_TESTING)
  enable_testing()
endif()

# Clone a third-party source into external/<dest> at CONFIGURE time, but only if
# it is not already present. This lets the tree be shipped either with the source
# vendored under external/ or empty (in which case it is fetched on first
# configure). Fetching is skipped entirely once the source directory exists.
#   fetch_dep_source(<name> <url> <tag> <dest> [hint...])   hint: appended to the failure message
find_package(Git REQUIRED)
function(fetch_dep_source name url tag dest)
    if(EXISTS ${DEPS_SRC}/${dest})
        return()  # already present
    endif()
    message(STATUS "Fetching third-party source '${name}' (${tag})...")
    execute_process(
        COMMAND ${GIT_EXECUTABLE} clone --depth 1 --branch ${tag} ${url}
                ${DEPS_SRC}/${dest}
        RESULT_VARIABLE _clone)
    if(_clone)
        message(FATAL_ERROR "Failed to clone dependency '${name}' from ${url} (exit ${_clone}). ${ARGN}")
    endif()
endfunction()

fetch_dep_source(mdspan   https://github.com/kokkos/mdspan.git   stable  mdspan)
fetch_dep_source(GKlib    https://github.com/KarypisLab/GKlib.git master  GKlib)
fetch_dep_source(yaml-cpp https://github.com/jbeder/yaml-cpp.git  0.8.0   yaml-cpp)
fetch_dep_source(fmt      https://github.com/fmtlib/fmt.git       12.1.0  fmt)
fetch_dep_source(metis    https://github.com/KarypisLab/METIS.git v5.2.1  metis)
fetch_dep_source(googletest https://github.com/google/googletest.git v1.14.0 googletest)

# mdspan is header-only
include_directories(${DEPS_SRC}/mdspan/include)

# metal-cpp (METAL only, headers only): WSEM_METALCPP_DIR if it holds
# Metal/Metal.hpp, else a shallow clone of WSEM_METALCPP_TAG into
# external/metal-cpp (kept once present; delete it to change the tag)
if(WSEM_ENABLE_GPU AND WSEM_GPU_BACKEND STREQUAL "METAL")
    set(WSEM_METALCPP_DIR "" CACHE PATH "metal-cpp headers (the folder holding Foundation/ and Metal/); empty: fetched into external/metal-cpp")
    set(WSEM_METALCPP_TAG "release/metal-cpp_macOS26_iOS26" CACHE STRING "metal-cpp branch or tag fetched when WSEM_METALCPP_DIR is not set")
    if(NOT EXISTS "${WSEM_METALCPP_DIR}/Metal/Metal.hpp")
        fetch_dep_source(metal-cpp https://github.com/apple/metal-cpp.git ${WSEM_METALCPP_TAG} metal-cpp
            "Download metal-cpp (https://developer.apple.com/metal/cpp/) and pass -DWSEM_METALCPP_DIR=<path>")
        if(NOT EXISTS "${DEPS_SRC}/metal-cpp/Metal/Metal.hpp")
            message(FATAL_ERROR "${DEPS_SRC}/metal-cpp has no Metal/Metal.hpp: remove it to fetch again, "
                                "or pass -DWSEM_METALCPP_DIR=<path to metal-cpp>")
        endif()
        set(WSEM_METALCPP_DIR "${DEPS_SRC}/metal-cpp")   # this configure only; the cache keeps the override
    endif()
    message(STATUS "metal-cpp: ${WSEM_METALCPP_DIR}")
endif()

# --- auto-generated wrapper CMakeLists for metis and gtest (no external/deps/ needed) ---

file(MAKE_DIRECTORY ${DEPS_SRC}/.deps-build/metis-src)
file(WRITE ${DEPS_SRC}/.deps-build/metis-src/CMakeLists.txt
"cmake_minimum_required(VERSION 3.10)
project(metis_wrapper C)
set(METIS_SRC ${DEPS_SRC}/metis)
if(NOT EXISTS \${METIS_SRC}/libmetis)
    message(FATAL_ERROR \"METIS source not found at \${METIS_SRC}\")
endif()
file(GLOB METIS_SOURCE CONFIGURE_DEPENDS \"\${METIS_SRC}/libmetis/*.c\")
add_library(metis STATIC \${METIS_SOURCE})
target_include_directories(metis PRIVATE \${METIS_SRC}/include \${METIS_SRC}/libmetis \${CMAKE_INSTALL_PREFIX}/include)
target_compile_definitions(metis PUBLIC IDXTYPEWIDTH=64 REALTYPEWIDTH=32)
set_target_properties(metis PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)
install(TARGETS metis ARCHIVE DESTINATION lib)
install(FILES \${METIS_SRC}/include/metis.h DESTINATION include)
")

file(MAKE_DIRECTORY ${DEPS_SRC}/.deps-build/gtest-src)
file(WRITE ${DEPS_SRC}/.deps-build/gtest-src/CMakeLists.txt
"cmake_minimum_required(VERSION 3.10)
project(gtest_wrapper CXX)
set(GTEST_SRC ${DEPS_SRC}/googletest)
if(NOT EXISTS \${GTEST_SRC}/googletest/src/gtest-all.cc)
    message(FATAL_ERROR \"googletest source not found at \${GTEST_SRC}\")
endif()
add_library(gtest STATIC \${GTEST_SRC}/googletest/src/gtest-all.cc)
target_include_directories(gtest PRIVATE \${GTEST_SRC}/googletest \${GTEST_SRC}/googletest/include)
target_include_directories(gtest INTERFACE \${GTEST_SRC}/googletest/include)
add_library(gtest_main STATIC \${GTEST_SRC}/googletest/src/gtest_main.cc)
target_include_directories(gtest_main PRIVATE \${GTEST_SRC}/googletest/include)
target_include_directories(gtest_main INTERFACE \${GTEST_SRC}/googletest/include)
target_link_libraries(gtest_main gtest)
set_target_properties(gtest gtest_main PROPERTIES CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES POSITION_INDEPENDENT_CODE ON)
install(TARGETS gtest gtest_main ARCHIVE DESTINATION lib)
install(DIRECTORY \${GTEST_SRC}/googletest/include/gtest DESTINATION include)
")

# Configure + build + install a vendored CMake dependency once, into DEPS_PREFIX.
#   build_dep_once(<name> <source-subdir> <installed-lib-file> [extra -D args...])
# Its configure/build output (third-party warnings included) is kept out of the
# log and printed only when that step fails.
function(build_dep_once name srcdir libfile)
    if(EXISTS ${DEPS_PREFIX}/lib/${libfile})
        return()  # already built
    endif()
    message(STATUS "Building third-party dependency '${name}' (one-time)...")
    set(_bld ${DEPS_SRC}/.deps-build/${name})
    execute_process(
        COMMAND ${CMAKE_COMMAND} -S ${DEPS_SRC}/${srcdir} -B ${_bld}
                -DCMAKE_INSTALL_PREFIX=${DEPS_PREFIX}
                -DCMAKE_INSTALL_LIBDIR=lib
                -DCMAKE_BUILD_TYPE=Release
                -DCMAKE_POSITION_INDEPENDENT_CODE=ON
                -DCMAKE_POLICY_VERSION_MINIMUM=3.10
                -DBUILD_SHARED_LIBS=OFF
                ${ARGN}
        RESULT_VARIABLE _cfg OUTPUT_VARIABLE _log ERROR_VARIABLE _log)
    if(_cfg)
        message(FATAL_ERROR "${_log}\nFailed to configure dependency '${name}' (exit ${_cfg})")
    endif()
    execute_process(
        COMMAND ${CMAKE_COMMAND} --build ${_bld} --target install --parallel
        RESULT_VARIABLE _bldres OUTPUT_VARIABLE _log ERROR_VARIABLE _log)
    if(_bldres)
        message(FATAL_ERROR "${_log}\nFailed to build dependency '${name}' (exit ${_bldres})")
    endif()
endfunction()

# GKlib first: metis compiles against its installed headers.
build_dep_once(GKlib    GKlib      libGKlib.a    -DGKLIB_BUILD_APPS=OFF)
build_dep_once(yaml-cpp yaml-cpp   libyaml-cpp.a -DYAML_CPP_BUILD_TOOLS=OFF -DYAML_CPP_BUILD_TESTS=OFF)
build_dep_once(fmt      fmt        libfmt.a      -DFMT_TEST=OFF -DFMT_DOC=OFF)
build_dep_once(metis    .deps-build/metis-src libmetis.a)   # auto-generated wrapper
build_dep_once(gtest    .deps-build/gtest-src libgtest.a)   # auto-generated wrapper

# imported targets for the installed static libraries
macro(add_imported_dep target libfile)
    add_library(${target} STATIC IMPORTED GLOBAL)
    set_target_properties(${target} PROPERTIES
        IMPORTED_LOCATION             ${DEPS_PREFIX}/lib/${libfile}
        INTERFACE_INCLUDE_DIRECTORIES ${DEPS_PREFIX}/include)
endmacro()

add_imported_dep(yaml-cpp libyaml-cpp.a)
add_imported_dep(fmt      libfmt.a)
add_imported_dep(GKlib    libGKlib.a)
add_imported_dep(metis    libmetis.a)
add_imported_dep(gtest    libgtest.a)
add_imported_dep(gtest_main libgtest_main.a)
set_target_properties(gtest_main PROPERTIES IMPORTED_LINK_INTERFACE_LIBRARIES gtest)
# Convenience aliases matching find_package(GTest) targets
add_library(GTest::gtest      ALIAS gtest)
add_library(GTest::gtest_main ALIAS gtest_main)
# metis needs GKlib and libm at link time, and consumers of metis.h must see the
# same integer/real widths metis was compiled with.
set_target_properties(metis PROPERTIES
    INTERFACE_LINK_LIBRARIES      "GKlib;m"
    INTERFACE_COMPILE_DEFINITIONS "IDXTYPEWIDTH=64;REALTYPEWIDTH=32")
set(METIS_LIBRARIES metis)

# WRAP all external libraries in a single interface target
add_library(ExternalLibraries INTERFACE)
target_link_libraries(ExternalLibraries INTERFACE
    ${MPI_C_LIBRARIES}
    ${HDF5_C_LIBRARIES}
    metis
    ${GPU_LIBS}
    yaml-cpp
    fmt
    GKlib
)
set(EXTERNAL_LIBS ExternalLibraries)

##### end of external dependencies #####

################# include paths #################
include_directories(${PROJECT_SOURCE_DIR}/src  ${PROJECT_SOURCE_DIR}/include )

message(STATUS "CXX COMPILE FLAGS = ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}")

# directories
# gpu sources (resource.cpp, utils.cuh) now live under src/share/gpu and are
# compiled into the `shared` library directly, so no separate gpu target.
add_subdirectory(${PROJECT_SOURCE_DIR}/src/share)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/mesh)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/generate_mesh)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/database)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/kernels)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/solver)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/adjoint)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/cube2sph)
# add_subdirectory(${PROJECT_SOURCE_DIR}/src/tomography)
add_subdirectory(${PROJECT_SOURCE_DIR}/app)
if(WSEM_BUILD_TESTING)
  add_subdirectory(${PROJECT_SOURCE_DIR}/tests)
endif()
