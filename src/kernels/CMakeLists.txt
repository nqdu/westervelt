file(GLOB SOURCE "*.cpp")

if(WSEM_ENABLE_GPU AND WSEM_GPU_BACKEND STREQUAL "METAL")
    # METAL: no .cu. Each metal/<family>.metal holds the Metal launchers (the
    # xxx_gpu that <family>.cpp declares), compiled here as C++, and the MSL
    # kernels, compiled into wsem.metallib below; __METAL_VERSION__ (defined by
    # the Metal compiler only) selects the half.
    file(GLOB METAL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/metal/*.metal")
    # the MSL headers the kernel halves include (common.h, the shared PML helpers)
    file(GLOB METAL_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/metal/*.h")
    list(APPEND SOURCE ${METAL_SOURCE})
    # the compiler does not know the .metal extension: name the language
    set_source_files_properties(${METAL_SOURCE} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
elseif(WSEM_ENABLE_GPU)
    # compile the device kernels (gpu/*.cu) only when GPU support is enabled
    file(GLOB_RECURSE GPU_SOURCE "*.cu")
    list(APPEND SOURCE ${GPU_SOURCE})
    set_source_files_properties(${GPU_SOURCE} PROPERTIES LANGUAGE ${WSEM_GPU_LANG})
endif()

add_library(kernels ${SOURCE})
target_link_libraries(kernels ${EXTERNAL_LIBS})

if(WSEM_ENABLE_GPU AND WSEM_GPU_BACKEND STREQUAL "CUDA")
    set_target_properties(kernels PROPERTIES CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})
endif()

# METAL: the kernel halves of metal/*.metal -> .air -> wsem.metallib next to the
# executables. NGLL is NPOL + 1 in include/constants.hpp, whose plain constexpr
# globals MSL does not accept at program scope, so NPOL is read from it here and
# passed as WSEM_NPOL; WSEM_USE_CURVSYS as in the C++ build. The math mode is
# safe (no reassociation, contraction within a statement as in CUDA, IEEE INF/NaN,
# precise fp32 functions): the ports keep the CUDA accumulation order, and the
# default (fast) would let the compiler reorder the sums.
if(WSEM_ENABLE_GPU AND WSEM_GPU_BACKEND STREQUAL "METAL")
    if(NOT WSEM_DIM EQUAL 3)
        message(FATAL_ERROR "WSEM_GPU_BACKEND=METAL: the GPU kernels are 3-D only (WSEM_DIM=3)")
    endif()
    file(STRINGS ${PROJECT_SOURCE_DIR}/include/constants.hpp _npol_line
         REGEX "constexpr int NPOL = [0-9]+;")
    string(REGEX MATCH "[0-9]+" _npol "${_npol_line}")
    if(NOT _npol)
        message(FATAL_ERROR "cannot read NPOL from include/constants.hpp for the MSL kernels")
    endif()
    set(_metal_defs -DWSEM_NPOL=${_npol})
    if(WSEM_USE_CURVSYS)
        list(APPEND _metal_defs -DWSEM_USE_CURVSYS)
    endif()
    set(_air_dir ${CMAKE_CURRENT_BINARY_DIR}/metal)
    set(_air_files)
    foreach(_src IN LISTS METAL_SOURCE)
        get_filename_component(_name ${_src} NAME_WE)
        set(_air ${_air_dir}/${_name}.air)
        add_custom_command(OUTPUT ${_air}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${_air_dir}
            COMMAND ${WSEM_XCRUN} -sdk macosx metal -std=metal4.0 -O2
                    -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise ${_metal_defs}
                    -I ${CMAKE_CURRENT_SOURCE_DIR}/metal
                    -c ${_src} -o ${_air}
            DEPENDS ${_src} ${METAL_HEADERS}
                    ${PROJECT_SOURCE_DIR}/include/constants.hpp
            COMMENT "MSL ${_name}.metal"
            VERBATIM)
        list(APPEND _air_files ${_air})
    endforeach()
    set(_metallib ${EXECUTABLE_OUTPUT_PATH}/wsem.metallib)
    add_custom_command(OUTPUT ${_metallib}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${EXECUTABLE_OUTPUT_PATH}
        COMMAND ${WSEM_XCRUN} -sdk macosx metallib ${_air_files} -o ${_metallib}
        DEPENDS ${_air_files}
        COMMENT "wsem.metallib"
        VERBATIM)
    add_custom_target(wsem_metallib ALL DEPENDS ${_metallib})
    add_dependencies(kernels wsem_metallib)
    # the tests run from their own directory: they find the library by $WSEM_METALLIB
    set(WSEM_METALLIB_FILE ${_metallib} CACHE INTERNAL "the built Metal kernel library")
endif()
