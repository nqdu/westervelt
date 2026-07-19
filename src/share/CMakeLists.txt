file(GLOB_RECURSE SOURCE "*.cpp")

if(ENABLE_GPU)
    # compile CUDA sources (e.g. quadrature/gll_device.cu) into shared only when
    # GPU support is enabled
    file(GLOB_RECURSE CUDA_SOURCE "*.cu")
    list(APPEND SOURCE ${CUDA_SOURCE})

    # DataManager.cpp uses thrust::fill for the device fill path, so it must be
    # compiled by nvcc rather than the host C++ compiler.
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/DataManager.cpp
                                PROPERTIES LANGUAGE CUDA)
endif()

add_library(shared ${SOURCE})

target_link_libraries(shared ${EXTERNAL_LIBS})

if(ENABLE_GPU)
    set_target_properties(shared PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    set_target_properties(shared PROPERTIES CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})
endif()
