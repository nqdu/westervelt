
file(GLOB SOURCE "*.cpp")

if(WSEM_ENABLE_GPU)
    # compile CUDA sources (e.g. quadrature/gll_device.cu) into shared only when
    # GPU support is enabled
    file(GLOB_RECURSE CUDA_SOURCE "*.cu")
    list(APPEND SOURCE ${CUDA_SOURCE})
endif()

add_library(kernels ${SOURCE})
target_link_libraries(kernels ${EXTERNAL_LIBS})

if(WSEM_ENABLE_GPU)
    set_target_properties(kernels PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    set_target_properties(kernels PROPERTIES CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})
endif()
