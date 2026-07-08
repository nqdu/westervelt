file(GLOB SOURCE "*.cpp")

#message("myfile = ${SOURCE}")

add_library(mesh ${SOURCE})
target_link_libraries(mesh ${EXTERNAL_LIBS})

# add_executable(xcube2sph program_cube2sph.cpp)

# # link rules
# target_link_libraries(xcube2sph mesh shared ${HDF5_C_LIBRARIES} ${MPI_C_LIBRARIES}
#                       ${MKL_LIBRARIES} ${BLAS_LIBRARIES} ${GPU_LIB})