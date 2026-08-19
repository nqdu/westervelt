cmake_minimum_required(VERSION 3.16)
project(fk_coupling_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# the FK core itself is MPI-free; MPI is only used by the
# compute_fk_injection_field program and the MPI abort path in fk_utils
option(FK_USE_MPI "Build the MPI-dependent parts" ON)

set(FK_CORE_SOURCES
  src/fk_injection.cpp
  src/fk_utils.cpp
  src/fk_fft.cpp
  src/fk_propagator.cpp
  src/fk_spline.cpp
  src/fk_model.cpp
  src/fk_core.cpp
)

# core library (used by the command-line programs)
add_library(fk_injection STATIC ${FK_CORE_SOURCES})
set_target_properties(fk_injection PROPERTIES OUTPUT_NAME "fk")
target_include_directories(fk_injection PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(FK_USE_MPI)
  find_package(MPI REQUIRED)
  target_link_libraries(fk_injection PUBLIC MPI::MPI_CXX)
  target_compile_definitions(fk_injection PUBLIC FK_USE_MPI)
endif()

install(TARGETS fk_injection ARCHIVE DESTINATION "${CMAKE_SOURCE_DIR}/python/fk_coupling")

add_executable(compute_fk_receiver programs/compute_fk_receiver.cpp)
target_link_libraries(compute_fk_receiver PRIVATE fk_injection)

if(FK_USE_MPI)
  add_executable(compute_fk_injection_field programs/compute_fk_injection_field.cpp)
  target_link_libraries(compute_fk_injection_field PRIVATE fk_injection)
endif()

# ---------------------------------------------------------------------------
# Python bindings (pybind11)
# ---------------------------------------------------------------------------
# prefer the active conda environment when building the bindings
if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/include")
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()
find_package(Python3 COMPONENTS Interpreter Development QUIET)
if(NOT DEFINED pybind11_DIR AND Python3_Interpreter_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
                  RESULT_VARIABLE pybind11_cmake_result
                  OUTPUT_VARIABLE pybind11_cmake_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_QUIET)
  if(pybind11_cmake_result EQUAL 0 AND EXISTS "${pybind11_cmake_dir}/pybind11Config.cmake")
    set(pybind11_DIR "${pybind11_cmake_dir}")
  endif()
endif()
find_package(pybind11 CONFIG QUIET)

if(pybind11_FOUND)
  # same core sources, compiled without MPI so that the module imports cleanly
  pybind11_add_module(fk_coupling
    python/fk_module.cpp
    ${FK_CORE_SOURCES})
  target_include_directories(fk_coupling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

  # the Python ABI tag (e.g. cpython-312-darwin) is added by pybind11 itself
  # the module is imported as wsem.fk, whose loader looks in wsem/lib first, so
  # drop the shared object there: _internal/ holds the sources, lib/ the build
  set_target_properties(fk_coupling PROPERTIES
    PREFIX ""
    OUTPUT_NAME "libfk"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../lib/")
  install(TARGETS fk_coupling LIBRARY DESTINATION "${CMAKE_CURRENT_SOURCE_DIR}/../lib")
endif()
