#  CMakeLists.txt

cmake_minimum_required(VERSION 3.25.0)

# ADD THIS LINE:
set(CMAKE_POLICY_VERSION_MINIMUM 3.10)

################## compiler options ##################
# compiler
set(CMAKE_CXX_COMPILER          ${CXX})

# compiler flags
set(CMAKE_CXX_FLAGS             ${CXXFLAGS}) 

set(KOKKOS_ROOT                 ${KOKKOS_ROOT})
set(WAVESEM_DIM                 ${WAVESEM_DIM})
# set(HDF5_ROOT                   ${HDF5_ROOT})
# set default values
macro(setDefault var val)
if(NOT DEFINED ${var})
set(${var} ${val})
endif()
endmacro()
setDefault(WAVESEM_DIM  3)


# preferred installation prefix of dependencies
option(USE_DOUBLE    "Use double precision" OFF)
option(USE_BLAS "Use BLAS library for acceleration" OFF)
option(USE_UNROLL "Use loop unrolls for some old CPU" ON)
option(USE_CURVSYS "Use curvilinear system" OFF)
option(ENABLE_CUDA_AWARE "Enable CUDA-Aware MPI" OFF)
option(BUILD_TESTING "Enable unit tests" ON)
option(USE_LINEAR_ELEMENT "Use linear elements instead of higher-order elements" ON)

################# project setup #################
# build type 
set(CMAKE_BUILD_TYPE RELEASE)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# project
project(WaveSem3D LANGUAGES C CXX)

if(ENABLE_CUDA_AWARE)
  message(STATUS "Enable CUDA-Aware MPI")
  add_definitions(-DUSE_CUDA_AWARE_MPI)
endif()

################# cmake setup #################

# compiler 
set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS} -Wall -g -DUSE_MPI")
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -march=native") 
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Intel")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -xHost")
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -march=native")  
endif()
set(CMAKE_VERBOSE_MAKEFILE OFF)

# double
if(USE_DOUBLE)
    add_definitions(-DUSE_DOUBLE)
endif()

# dimension
add_definitions(-DWAVESEM_DIM=${WAVESEM_DIM})

# use unroll on some old CPU
if (USE_UNROLL) 
  add_definitions(-DUSE_UNROLL)
  message(STATUS "USE loop unrolls -DUSE_UNROLL")
endif ()

# use curvilinear system
if (USE_CURVSYS) 
  add_definitions(-DUSE_CURVSYS)
  message(STATUS "USE curvilinear system -DUSE_CURVSYS")
endif ()

if ( NOT USE_LINEAR_ELEMENT)
  add_definitions(-DWSEM_USE_QUADRATIC_ELEMENT)
  message(STATUS "USE QUADRATIC ELEMENTS -DWAVESEM_USE_QUADRATIC_ELEMENT")
endif()

################# find packages #################
# path of *.cmake files
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/include/cmake)

# BLAS
if(USE_BLAS)
  find_package(BLAS REQUIRED)
  include_directories(${BLAS_INCLUDE_DIRS})
endif()

# mpi
find_package(MPI REQUIRED COMPONENTS C)
include_directories(${MPI_C_INCLUDE_DIRS})

# hdf5
set(HDF5_PREFER_PARALLEL TRUE)
find_package(HDF5 REQUIRED COMPONENTS C)
include_directories(${HDF5_C_INCLUDE_DIRS})

###### FetchContent dependencies ######

#yaml-cpp
# Include FetchContent module
include(FetchContent)
# Disable building the command line tools (binaries)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "Disable yaml-cpp tools" FORCE)
FetchContent_Declare(
    yaml-cpp
    GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
    GIT_TAG        0.8.0  # <--- Change this to 0.8.0 or newer
    
    # This line forces the download to your specific folder
    SOURCE_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/external/yaml-cpp
    CMAKE_ARGS    -DCMAKE_POLICY_VERSION_MINIMUM=3.10
)
FetchContent_MakeAvailable(yaml-cpp)

# fmt
FetchContent_Declare(
    fmt
    GIT_REPOSITORY https://github.com/fmtlib/fmt.git
    GIT_TAG        12.1.0
    SOURCE_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/external/fmt
)
FetchContent_MakeAvailable(fmt)

if(TARGET fmt)
  set_target_properties(fmt PROPERTIES SYSTEM ON)
  target_compile_options(fmt
    INTERFACE
      $<$<COMPILE_LANG_AND_ID:CXX,Intel,IntelLLVM>:-diag-disable=128,2417>
  )
endif()

if(BUILD_TESTING)
  # GoogleTest
  enable_testing()
  #Define the source details for GoogleTest
  FetchContent_Declare(
      googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG        main # Specify a stable version tag
      # Prevents unnecessary tests from being built with the library
      CMAKE_ARGS     -DBUILD_GMOCK=OFF -DBUILD_GTEST=ON

      # This line forces the download to your specific folder
      SOURCE_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/external/googletest
  )
  FetchContent_MakeAvailable(googletest)
endif()

# fetch mdspan
FetchContent_Declare(
    mdspan
    GIT_REPOSITORY https://github.com/kokkos/mdspan.git
    GIT_TAG        stable
    SOURCE_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/external/mdspan
)
FetchContent_MakeAvailable(mdspan)
include_directories(${mdspan_SOURCE_DIR}/include)

# GKlib
set(GKLIB_BUILD_APPS OFF CACHE BOOL "Disable GKlib apps" FORCE)
FetchContent_Declare(
    GKlib
    GIT_REPOSITORY https://github.com/KarypisLab/GKlib.git
  GIT_TAG        master
    SOURCE_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/external/GKlib
)
FetchContent_MakeAvailable(GKlib)

# metis
FetchContent_Declare(
    metis
    GIT_REPOSITORY https://github.com/KarypisLab/METIS.git
    GIT_TAG        v5.2.1
    SOURCE_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/external/metis
)
FetchContent_GetProperties(metis)
if(NOT metis_POPULATED)
  FetchContent_Populate(metis)
endif()
file(GLOB METIS_SOURCE CONFIGURE_DEPENDS "${metis_SOURCE_DIR}/libmetis/*.c")
add_library(metis STATIC ${METIS_SOURCE})
target_include_directories(metis
  PUBLIC ${metis_SOURCE_DIR}/include
  PRIVATE ${metis_SOURCE_DIR}/libmetis)
target_compile_definitions(metis PUBLIC IDXTYPEWIDTH=64 REALTYPEWIDTH=32)
set_target_properties(metis PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)
target_link_libraries(metis PUBLIC GKlib::GKlib $<$<NOT:$<C_COMPILER_ID:MSVC>>:m>)
set(METIS_LIBRARIES metis)


# WRAP all fetch content libraries in a single target
add_library(ExternalLibraries INTERFACE)
target_link_libraries(ExternalLibraries INTERFACE
    ${MPI_C_LIBRARIES}
    ${HDF5_C_LIBRARIES}
    ${METIS_LIBRARIES}
    yaml-cpp
    fmt
    metis
    GKlib::GKlib
)
set(EXTERNAL_LIBS ExternalLibraries)

##### end of FetchContent dependencies #####

################# include paths #################
include_directories(${PROJECT_SOURCE_DIR}/src  ${PROJECT_SOURCE_DIR}/include )

message(STATUS "CXX COMPILE FLAGS = ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}")

# directories
add_subdirectory(${PROJECT_SOURCE_DIR}/src/share)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/mesh)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/generate_mesh)
# add_subdirectory(${PROJECT_SOURCE_DIR}/src/material)
# add_subdirectory(${PROJECT_SOURCE_DIR}/src/kernels)
# add_subdirectory(${PROJECT_SOURCE_DIR}/src/solver)
# add_subdirectory(${PROJECT_SOURCE_DIR}/src/cube2sph)
# add_subdirectory(${PROJECT_SOURCE_DIR}/src/tomography)
add_subdirectory(${PROJECT_SOURCE_DIR}/app)
# # add_subdirectory(${PROJECT_SOURCE_DIR}/src/adjoint)
if(BUILD_TESTING)
  #add_subdirectory(${PROJECT_SOURCE_DIR}/tests)
endif()
