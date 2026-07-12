cmake_minimum_required(VERSION 3.10)
project(metis_wrapper C)

set(METIS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../../external/metis)
if(NOT EXISTS ${METIS_SRC}/libmetis)
    message(FATAL_ERROR "METIS source not found at ${METIS_SRC}")
endif()

file(GLOB METIS_SOURCE CONFIGURE_DEPENDS "${METIS_SRC}/libmetis/*.c")
add_library(metis STATIC ${METIS_SOURCE})
target_include_directories(metis PRIVATE
    ${METIS_SRC}/include
    ${METIS_SRC}/libmetis
    ${CMAKE_INSTALL_PREFIX}/include)
target_compile_definitions(metis PUBLIC IDXTYPEWIDTH=64 REALTYPEWIDTH=32)
set_target_properties(metis PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)

install(TARGETS metis ARCHIVE DESTINATION lib)
install(FILES ${METIS_SRC}/include/metis.h DESTINATION include)
