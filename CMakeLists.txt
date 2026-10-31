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
option(WSEM_BUILD_TESTING "Enable unit tests" ON)
option(WSEM_USE_LINEAR_ELEMENT "Use linear elements instead of higher-order elements" ON)

# accept -DWSEM_USE_GPU=ON as an alias for -DWSEM_ENABLE_GPU=ON
if(DEFINED WSEM_USE_GPU)
  set(WSEM_ENABLE_GPU ${WSEM_USE_GPU})
endif()

# The options used to have no prefix. An old name would now be ignored without a
# word -- an old build directory reconfigured, or an old command line, would
# silently fall back to the defaults (e.g. a GPU tree rebuilt for the CPU) -- so
# refuse it instead. In an existing build directory, drop the old cache entries
# with  cmake -U <OLD_NAME> ... -D<NEW_NAME>=<value> .
set(_wsem_renamed
    USE_DOUBLE WSEM_USE_DOUBLE        USE_BLAS WSEM_USE_BLAS
    USE_UNROLL WSEM_USE_UNROLL        USE_CURVSYS WSEM_USE_CURVSYS
    ENABLE_GPU WSEM_ENABLE_GPU        ENABLE_GPU_AWARE WSEM_ENABLE_GPU_AWARE
    USE_GPU WSEM_USE_GPU              USE_LINEAR_ELEMENT WSEM_USE_LINEAR_ELEMENT
    WAVESEM_DIM WSEM_DIM              CUDA_ARCH WSEM_CUDA_ARCH)
list(LENGTH _wsem_renamed _n)
math(EXPR _last "${_n} - 1")
foreach(_i RANGE 0 ${_last} 2)
  math(EXPR _j "${_i} + 1")
  list(GET _wsem_renamed ${_i} _old)
  list(GET _wsem_renamed ${_j} _new)
  if(DEFINED ${_old})
    message(FATAL_ERROR "CMake option ${_old} was renamed to ${_new}: "
                        "configure with -D${_new}=... (and -U ${_old} in an existing build directory)")
  endif()
endforeach()

################# project setup #################
# build type 
set(CMAKE_BUILD_TYPE RELEASE)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)


if (WSEM_ENABLE_GPU)
  project(WaveSem3D LANGUAGES C CXX CUDA)
  message(STATUS "Enable GPU acceleration")
  add_definitions(-DWSEM_USE_GPU)
  if(WSEM_ENABLE_GPU_AWARE)
    message(STATUS "Enable CUDA-Aware MPI")
    add_definitions(-DWSEM_USE_GPU_AWARE_MPI)
  endif()
  Find_Package(CUDA REQUIRED)
  include_directories(${CUDA_INCLUDE_DIRS})
  # set CUDA LIBS
  set(CUDA_LIBS ${CUDA_LIBRARIES})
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
        message(FATAL_ERROR "Failed to clone dependency '${name}' from ${url} (exit ${_clone})")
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
        RESULT_VARIABLE _cfg OUTPUT_QUIET)
    if(_cfg)
        message(FATAL_ERROR "Failed to configure dependency '${name}' (exit ${_cfg})")
    endif()
    execute_process(
        COMMAND ${CMAKE_COMMAND} --build ${_bld} --target install --parallel
        RESULT_VARIABLE _bldres OUTPUT_QUIET)
    if(_bldres)
        message(FATAL_ERROR "Failed to build dependency '${name}' (exit ${_bldres})")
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
    ${CUDA_LIBS}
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
add_subdirectory(${PROJECT_SOURCE_DIR}/src/cube2sph)
# add_subdirectory(${PROJECT_SOURCE_DIR}/src/tomography)
add_subdirectory(${PROJECT_SOURCE_DIR}/app)
# # add_subdirectory(${PROJECT_SOURCE_DIR}/src/adjoint)
if(WSEM_BUILD_TESTING)
  add_subdirectory(${PROJECT_SOURCE_DIR}/tests)
endif()
