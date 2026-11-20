
file(GLOB SOURCE "*.cpp")

if(WSEM_ENABLE_GPU)
    # compile the device kernels (gpu/*.cu) only when GPU support is enabled, as
    # CUDA or HIP
    file(GLOB_RECURSE GPU_SOURCE "*.cu")
    list(APPEND SOURCE ${GPU_SOURCE})
    set_source_files_properties(${GPU_SOURCE} PROPERTIES LANGUAGE ${WSEM_GPU_LANG})
endif()

add_library(kernels ${SOURCE})
target_link_libraries(kernels ${EXTERNAL_LIBS})

if(WSEM_ENABLE_GPU AND WSEM_GPU_BACKEND STREQUAL "CUDA")
    set_target_properties(kernels PROPERTIES CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})
endif()
