# tests/CMakeLists.txt

set(EXECUTABLE_OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR})

if(NOT TARGET GTest::gtest_main)
  find_package(GTest REQUIRED)
endif()

# --- host / device split --------------------------------------------------------
# A gtest suite whose name ends in "Device" runs on the GPU. wsem_add_test registers
# `<name>`, which runs every other suite and is labelled `host`. For a target with
# device suites (DEVICE) a WSEM_ENABLE_GPU build also registers `<name>_device`,
# which runs only those and is labelled `device`. `make test-host` and
# `make test-device` run one label each; CI runs the host label only.
#
#   wsem_add_test(<name> <target> [DEVICE] [LAUNCHER <cmd...>])
function(wsem_add_test name target)
  cmake_parse_arguments(ARG "DEVICE" "" "LAUNCHER" ${ARGN})
  add_test(NAME ${name}
           COMMAND ${ARG_LAUNCHER} $<TARGET_FILE:${target}> --gtest_filter=-*Device.*)
  set_tests_properties(${name} PROPERTIES LABELS host)
  if(ARG_DEVICE AND WSEM_ENABLE_GPU)
    add_test(NAME ${name}_device
             COMMAND ${ARG_LAUNCHER} $<TARGET_FILE:${target}> --gtest_filter=*Device.*)
    set_tests_properties(${name}_device PROPERTIES LABELS device)
    if(WSEM_GPU_BACKEND STREQUAL "METAL")
      # the kernels are in the metallib next to the executables, not next to the tests
      set_tests_properties(${name}_device PROPERTIES ENVIRONMENT "WSEM_METALLIB=${WSEM_METALLIB_FILE}")
    endif()
  endif()
endfunction()

add_custom_target(test-host
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -L host
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  USES_TERMINAL)
if(WSEM_ENABLE_GPU)
  add_custom_target(test-device
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -L device
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    USES_TERMINAL)
endif()

# --- unit tests ----------------------------------------------------------------

# unit_jacobian : Jacobian operator tests (plain CPU, no MPI)
add_executable(unit_jacobian unit_tests/jacobian.cpp)
target_link_libraries(unit_jacobian shared GTest::gtest_main)
wsem_add_test(unit_jacobian unit_jacobian)

# unit_get_unique : coincident-point merge used by the mesher (header-only)
add_executable(unit_get_unique unit_tests/get_unique.cpp)
target_link_libraries(unit_get_unique shared GTest::gtest_main)
wsem_add_test(unit_get_unique unit_get_unique)

# unit_hex_gmsh_table : GMSH node order of external meshes, 8- and 27-node (header-only)
add_executable(unit_hex_gmsh_table unit_tests/hex_gmsh_table.cpp)
target_link_libraries(unit_hex_gmsh_table shared GTest::gtest_main)
wsem_add_test(unit_hex_gmsh_table unit_hex_gmsh_table)

# unit_radial_profile : 1-D radial model rows, Q columns and discontinuity sides (header-only)
add_executable(unit_radial_profile unit_tests/radial_profile.cpp)
target_link_libraries(unit_radial_profile shared GTest::gtest_main)
wsem_add_test(unit_radial_profile unit_radial_profile)

# scan_weights : xscan_weights runs through every element type. It checks no timing
add_test(NAME scan_weights COMMAND xscan_weights --seconds 0.02)
set_tests_properties(scan_weights PROPERTIES LABELS host PASS_REGULAR_EXPRESSION "coupling_factor: 1")
if(WSEM_ENABLE_GPU)
  add_test(NAME scan_weights_device COMMAND xscan_weights --gpu_mode --nelem 100 --seconds 0.02)
  set_tests_properties(scan_weights_device PROPERTIES LABELS device PASS_REGULAR_EXPRESSION "coupling_factor: 1")
  if(WSEM_GPU_BACKEND STREQUAL "METAL")
    set_tests_properties(scan_weights_device PROPERTIES ENVIRONMENT "WSEM_METALLIB=${WSEM_METALLIB_FILE}")
  endif()
endif()

# unit_locate_points : mesh point-location (needs MPI)
add_executable(unit_locate_points unit_tests/locate_points.cpp)
target_link_libraries(unit_locate_points mesh shared GTest::gtest_main ${MPI_C_LIBRARIES})
wsem_add_test(unit_locate_points unit_locate_points)

# unit_gpu_api : the byte-level GPU API of share/gpu/gpu.hpp, every backend.
# Own main (GTest::gtest) + MPI: gpu::initialize() picks a device by mpi::rank().
add_executable(unit_gpu_api unit_tests/gpu_api.cpp)
target_link_libraries(unit_gpu_api shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_gpu_api unit_gpu_api DEVICE)

# unit_acoustic_force : compute_internal_force_from_displ_ac, device vs host, and the timings
# of the Metal go/no-go (plan 4.5, MT2). Own main + MPI.
add_executable(unit_acoustic_force unit_tests/acoustic_force_device.cpp)
target_link_libraries(unit_acoustic_force kernels shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_acoustic_force unit_acoustic_force DEVICE)

# unit_elastic_force : compute_internal_force_from_strain_el<LinearElastic>, device vs host
# (the first kernel with a constitutive model; plan 4.10, K1.3). Own main + MPI.
add_executable(unit_elastic_force unit_tests/elastic_force_device.cpp)
target_link_libraries(unit_elastic_force kernels shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_elastic_force unit_elastic_force DEVICE)

# unit_fused_force : the merged strain+force / displ+force routines (regular and PML)
# against the separate ones: bit-identical on the host, device kernels vs device kernels
add_executable(unit_fused_force unit_tests/fused_force.cpp)
target_link_libraries(unit_fused_force kernels database mesh shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_fused_force unit_fused_force DEVICE)

# unit_stf_window : source time functions kept on the device one window at a time
add_executable(unit_stf_window unit_tests/stf_window.cpp)
target_link_libraries(unit_stf_window mesh kernels shared ${EXTERNAL_LIBS} GTest::gtest ${MPI_C_LIBRARIES})
wsem_add_test(unit_stf_window unit_stf_window DEVICE)

# unit_hdf5io : HDF5 I/O wrapper (separate main.cpp manages MPI init)
add_executable(unit_hdf5io unit_tests/hdf5io_main.cpp unit_tests/hdf5io.cpp)
target_link_libraries(unit_hdf5io shared ${HDF5_C_LIBRARIES} ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_hdf5io_serial unit_hdf5io)
wsem_add_test(unit_hdf5io_parallel unit_hdf5io LAUNCHER mpirun --oversubscribe -np 2)

# unit_mpi : the typed mpi:: wrappers, small and large-count paths (own main for MPI)
add_executable(unit_mpi unit_tests/mpi.cpp)
target_link_libraries(unit_mpi shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_mpi unit_mpi LAUNCHER mpirun --oversubscribe -np 3)

# unit_yaml : YAML parsing (no MPI)
add_executable(unit_yaml unit_tests/yaml.cpp)
target_link_libraries(unit_yaml yaml-cpp GTest::gtest_main)
wsem_add_test(unit_yaml unit_yaml)

# unit_partition_weights : section `partition` of mesh.yaml and external_weights.dat
add_executable(unit_partition_weights unit_tests/partition_weights.cpp)
target_link_libraries(unit_partition_weights gen_mesh mesh shared ${EXTERNAL_LIBS}
                      ${MPI_C_LIBRARIES} GTest::gtest_main)
wsem_add_test(unit_partition_weights unit_partition_weights)

# unit_wavefieldio : Wavefield checkpoint I/O (needs solver for WavefieldIO, MPI)
add_executable(unit_wavefieldio unit_tests/wavefieldio.cpp)
target_link_libraries(unit_wavefieldio solver shared ${MPI_C_LIBRARIES} GTest::gtest_main)
wsem_add_test(unit_wavefieldio_serial unit_wavefieldio)

# unit_frechet : anisotropic and acoustic Frechet kernels against the stress law
add_executable(unit_frechet unit_tests/frechet.cpp)
target_link_libraries(unit_frechet kernels database shared
                      ${MPI_C_LIBRARIES} GTest::gtest_main)
wsem_add_test(unit_frechet unit_frechet)

# unit_cij_kernel_rotation : the cij kernel goes to the local frame by the transpose
add_executable(unit_cij_kernel_rotation unit_tests/cij_kernel_rotation.cpp)
target_link_libraries(unit_cij_kernel_rotation adjoint solver kernels database mesh shared
                      ${EXTERNAL_LIBS} GTest::gtest_main)
wsem_add_test(unit_cij_kernel_rotation unit_cij_kernel_rotation)

# unit_reconstruction : which steps a SIMU_TYPE 'C' run reads, replays and weighs (header-only)
add_executable(unit_reconstruction unit_tests/reconstruction.cpp)
target_link_libraries(unit_reconstruction shared GTest::gtest_main)
wsem_add_test(unit_reconstruction unit_reconstruction)

# unit_config : SolverConfig::read() on a scratch DATA/config.yaml (own main, MPI)
add_executable(unit_config unit_tests/config.cpp)
target_link_libraries(unit_config solver shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_config unit_config)

# unit_acoustic_solver_smoke : AcousticSolver build on one element, host and device.
# Own main (GTest::gtest) + MPI: the device case calls gpu::initialize().
add_executable(unit_acoustic_solver_smoke unit_tests/acoustic_solver_smoke.cpp)
target_link_libraries(unit_acoustic_solver_smoke solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_acoustic_solver_smoke unit_acoustic_solver_smoke DEVICE)

# unit_attenuation : SLS reference model, correction recursion and its derivative
add_executable(unit_attenuation unit_tests/attenuation.cpp)
target_link_libraries(unit_attenuation database shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest_main)
wsem_add_test(unit_attenuation unit_attenuation)

# unit_westervelt_kernel : the nodal Newmark/RK step of the Westervelt equation
add_executable(unit_westervelt_kernel unit_tests/westervelt_kernel.cpp)
target_link_libraries(unit_westervelt_kernel kernels shared GTest::gtest_main)
wsem_add_test(unit_westervelt_kernel unit_westervelt_kernel)

# unit_acoustic_physics : acoustic kernel physics validation
add_executable(unit_acoustic_physics unit_tests/acoustic_physics.cpp)
target_link_libraries(unit_acoustic_physics kernels shared GTest::gtest_main)
wsem_add_test(unit_acoustic_physics unit_acoustic_physics)

# unit_heat_solver : heat kernel and standalone solver validation
add_executable(unit_heat_solver unit_tests/heat_solver.cpp)
target_link_libraries(unit_heat_solver solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_heat_solver unit_heat_solver DEVICE)

# unit_pde_smooth : xpde_smooth (solver/heat/smooth.cpp) and the off-diagonal
# heat conductivity it drives; own main (MPI), device cases compare GPU with CPU
add_executable(unit_pde_smooth unit_tests/pde_smooth.cpp)
target_link_libraries(unit_pde_smooth solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_pde_smooth unit_pde_smooth DEVICE)

# unit_gravity_poisson : gravity kernels of Elasto_Gravity.pdf Eq. (107)
add_executable(unit_gravity_poisson unit_tests/gravity_poisson.cpp)
target_link_libraries(unit_gravity_poisson kernels shared GTest::gtest_main)
wsem_add_test(unit_gravity_poisson unit_gravity_poisson)

# unit_gasi_adjoint : the GASI adjoint kernels on a two-element patch: the dot-product
# identities on the host; on the device, every kernel against the host and the same
# identities (.claude/plans/gasi-gpu-adjoint.md). Own main + MPI (gpu::initialize).
add_executable(unit_gasi_adjoint unit_tests/gasi_adjoint_device.cpp)
target_link_libraries(unit_gasi_adjoint kernels shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_gasi_adjoint unit_gasi_adjoint DEVICE)

# unit_gravity_pressure : the two-stage reference pressure and its transpose
# (Elasto_Gravity.pdf Eqs. 82-90, 156-157) on an in-memory box, alone and cut into
# three slabs. Own main + MPI.
add_executable(unit_gravity_pressure unit_tests/gravity_pressure.cpp)
target_link_libraries(unit_gravity_pressure solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_gravity_pressure unit_gravity_pressure DEVICE)
wsem_add_test(unit_gravity_pressure_np3 unit_gravity_pressure DEVICE
              LAUNCHER mpirun --oversubscribe -np 3)

# unit_thermoelastic : TASI coupling operators of heat.pdf (32)-(34), host and device.
# Own main (GTest::gtest, not gtest_main) + MPI: the device cases call
# gpu::initialize(), which picks a device by mpi::rank().
add_executable(unit_thermoelastic unit_tests/thermoelastic.cpp)
target_link_libraries(unit_thermoelastic kernels shared
                      ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_thermoelastic unit_thermoelastic DEVICE)

# unit_frechet_heat : thermal kernels of the TASI adjoint (heat.pdf 94-104), host
# against closed forms, device against host. Own main + MPI, as unit_thermoelastic.
add_executable(unit_frechet_heat unit_tests/frechet_heat.cpp)
target_link_libraries(unit_frechet_heat kernels shared
                      ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_frechet_heat unit_frechet_heat DEVICE)

# --- integration tests ---------------------------------------------------------

# integration_spmat_solvers : CG / GMRES Krylov solvers
add_executable(integration_spmat_solvers integration_tests/spmat_solvers.cpp)
target_link_libraries(integration_spmat_solvers solver kernels shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(integration_spmat_solvers integration_spmat_solvers)

# integration_newmark_implicit : implicit Newmark time stepping
add_executable(integration_newmark_implicit integration_tests/newmark_implicit.cpp)
target_link_libraries(integration_newmark_implicit solver kernels shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(integration_newmark_implicit integration_newmark_implicit)

# integration_block_jacobi : block-Jacobi preconditioned GMRES, heat.pdf section 6.4
add_executable(integration_block_jacobi integration_tests/block_jacobi.cpp)
target_link_libraries(integration_block_jacobi solver kernels shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(integration_block_jacobi integration_block_jacobi)

# integration_tasi_operator : monolithic TASI operator assembly, heat.pdf (43)
add_executable(integration_tasi_operator integration_tests/tasi_operator.cpp)
target_link_libraries(integration_tasi_operator solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
wsem_add_test(integration_tasi_operator integration_tasi_operator DEVICE)

# integration_tasi_blocks : the real A_uu / A_chichi diagonal blocks, heat.pdf (43)
add_executable(integration_tasi_blocks integration_tests/tasi_blocks.cpp)
target_link_libraries(integration_tasi_blocks solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
wsem_add_test(integration_tasi_blocks integration_tasi_blocks DEVICE)

# integration_tasi_step : the whole TASISolver step on a 16-element mesh, forward against
# the same scheme solved for the new fields, adjoint against the forward's transpose.
# The solver reads its mesh from disk, so each case is a directory that three fixture
# steps fill (input files, mesh, database). The meshes have 8-node elements.
add_executable(integration_tasi_step integration_tests/tasi_step.cpp)
target_link_libraries(integration_tasi_step solver kernels database mesh shared
                      ${EXTERNAL_LIBS} ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
if(WSEM_USE_LINEAR_ELEMENT AND NOT WSEM_USE_CURVSYS)
  foreach(region fluid solid)
    foreach(bc free fixed)
      set(name integration_tasi_step_${region}_${bc})
      set(dir ${CMAKE_CURRENT_BINARY_DIR}/${name})
      file(MAKE_DIRECTORY ${dir})
      add_test(NAME ${name}_setup
               COMMAND integration_tasi_step --setup ${region} ${bc} ${dir})
      add_test(NAME ${name}_mesh COMMAND xmesh3D WORKING_DIRECTORY ${dir})
      add_test(NAME ${name}_database COMMAND xgen_database WORKING_DIRECTORY ${dir})
      set_tests_properties(${name}_mesh PROPERTIES DEPENDS ${name}_setup)
      set_tests_properties(${name}_database PROPERTIES DEPENDS ${name}_mesh)
      set_tests_properties(${name}_setup ${name}_mesh ${name}_database
                           PROPERTIES FIXTURES_SETUP ${name} LABELS "host;device")
      wsem_add_test(${name} integration_tasi_step DEVICE)
      set_tests_properties(${name} PROPERTIES
                           WORKING_DIRECTORY ${dir} FIXTURES_REQUIRED ${name} RESOURCE_LOCK ${name})
      if(TEST ${name}_device)
        set_tests_properties(${name}_device PROPERTIES
                             WORKING_DIRECTORY ${dir} FIXTURES_REQUIRED ${name} RESOURCE_LOCK ${name})
      endif()
    endforeach()
  endforeach()
endif()

# integration_mixed_solids : xgen_database with a fluid, an isotropic and an anisotropic
# solid. Prepared like integration_tasi_step; a curvilinear build would need xcube2sph.
add_executable(integration_mixed_solids integration_tests/mixed_solids.cpp)
target_link_libraries(integration_mixed_solids database mesh shared
                      ${EXTERNAL_LIBS} ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
if(WSEM_USE_LINEAR_ELEMENT AND NOT WSEM_USE_CURVSYS)
  set(name integration_mixed_solids)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/${name}_case)
  file(MAKE_DIRECTORY ${dir})
  add_test(NAME ${name}_setup COMMAND integration_mixed_solids --setup ${dir})
  add_test(NAME ${name}_mesh COMMAND xmesh3D WORKING_DIRECTORY ${dir})
  add_test(NAME ${name}_database COMMAND xgen_database WORKING_DIRECTORY ${dir})
  set_tests_properties(${name}_mesh PROPERTIES DEPENDS ${name}_setup)
  set_tests_properties(${name}_database PROPERTIES DEPENDS ${name}_mesh)
  set_tests_properties(${name}_setup ${name}_mesh ${name}_database
                       PROPERTIES FIXTURES_SETUP ${name} LABELS host)
  wsem_add_test(${name} integration_mixed_solids)
  set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY ${dir} FIXTURES_REQUIRED ${name})
endif()

# integration_crank_nicolson : Crank-Nicolson (parabolic / heat) time stepping
add_executable(integration_crank_nicolson integration_tests/crank_nicolson.cpp)
target_link_libraries(integration_crank_nicolson solver kernels shared ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(integration_crank_nicolson integration_crank_nicolson)

# Physical/injection interface intersections: element-side lifts and shared nodes.
add_executable(unit_coupling_injection unit_tests/coupling_injection.cpp)
target_link_libraries(unit_coupling_injection kernels shared
                      ${MPI_C_LIBRARIES} GTest::gtest)
wsem_add_test(unit_coupling_injection unit_coupling_injection DEVICE)

# integration_state_replay : SIMU_TYPE 'C' against the forward field. Needs a meshed
# model in the working directory, so it is run by hand and not registered with ctest.
add_executable(integration_state_replay integration_tests/state_replay.cpp)
target_link_libraries(integration_state_replay solver kernels database mesh shared
                      ${EXTERNAL_LIBS} ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES})
