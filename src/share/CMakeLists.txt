file(GLOB_RECURSE SOURCE "*.cpp")

if(WSEM_ENABLE_GPU AND WSEM_GPU_BACKEND STREQUAL "METAL")
    # METAL: no .cu. quadrature/quadrature.metal (C++ only, the device GLL/GRL
    # tables) replaces quadrature.cu; resource_metal.cpp is the backend.
    set(_quad_metal ${CMAKE_CURRENT_SOURCE_DIR}/quadrature/quadrature.metal)
    list(APPEND SOURCE ${_quad_metal})
    set_source_files_properties(${_quad_metal} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/gpu/resource_metal.cpp
                                PROPERTIES INCLUDE_DIRECTORIES ${WSEM_METALCPP_DIR})
else()
    # the Metal backend file only in a METAL build (resource.cpp is in every build)
    list(FILTER SOURCE EXCLUDE REGEX "/gpu/resource_metal\\.cpp$")
endif()

if(WSEM_ENABLE_GPU AND NOT WSEM_GPU_BACKEND STREQUAL "METAL")
    # compile the device sources (e.g. quadrature/quadrature.cu) into shared only
    # when GPU support is enabled, as CUDA or HIP
    file(GLOB_RECURSE GPU_SOURCE "*.cu")
    list(APPEND SOURCE ${GPU_SOURCE})
    set_source_files_properties(${GPU_SOURCE} PROPERTIES LANGUAGE ${WSEM_GPU_LANG})

    # MemoryPool.cpp uses thrust::fill for the device fill path, so it must be
    # compiled by the device compiler rather than the host C++ compiler.
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/MemoryPool.cpp
                                PROPERTIES LANGUAGE ${WSEM_GPU_LANG})
endif()

add_library(shared ${SOURCE})

target_link_libraries(shared ${EXTERNAL_LIBS})

if(WSEM_ENABLE_GPU)
    if(WSEM_GPU_BACKEND STREQUAL "CUDA")
        set_target_properties(shared PROPERTIES CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})
    elseif(WSEM_GPU_BACKEND STREQUAL "HIP")
        # rocThrust/rocPRIM headers only: their CMake targets pull in hip::device,
        # whose -x hip / --hip-link options assume clang is also the C++ compiler
        target_include_directories(shared PRIVATE
            $<TARGET_PROPERTY:roc::rocthrust,INTERFACE_INCLUDE_DIRECTORIES>
            $<TARGET_PROPERTY:roc::rocprim,INTERFACE_INCLUDE_DIRECTORIES>)
    endif()
endif()
