# Tiny wrapper that builds METIS as a single static library.
#
# METIS's own build system is a thin shell around GKlib and is awkward to drive
# non-interactively, so instead we compile libmetis/*.c directly here. The METIS
# source is fetched by the top-level CMakeLists into external/metis (two levels
# up from this wrapper); GKlib has already been built and installed into the
# CMAKE_INSTALL_PREFIX we are configured with, so its headers live in
# ${CMAKE_INSTALL_PREFIX}/include.
cmake_minimum_required(VERSION 3.10)
project(metis_wrapper C)

set(METIS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../metis)
if(NOT EXISTS ${METIS_SRC}/libmetis)
    message(FATAL_ERROR "METIS source not found at ${METIS_SRC}")
endif()

file(GLOB METIS_SOURCE CONFIGURE_DEPENDS "${METIS_SRC}/libmetis/*.c")
add_library(metis STATIC ${METIS_SOURCE})
target_include_directories(metis PRIVATE
    ${METIS_SRC}/include
    ${METIS_SRC}/libmetis
    ${CMAKE_INSTALL_PREFIX}/include)   # GKlib headers (installed earlier)
# consumers of metis.h must see the same integer/real widths metis was built with
target_compile_definitions(metis PUBLIC IDXTYPEWIDTH=64 REALTYPEWIDTH=32)
set_target_properties(metis PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)

install(TARGETS metis ARCHIVE DESTINATION lib)
install(FILES ${METIS_SRC}/include/metis.h DESTINATION include)
