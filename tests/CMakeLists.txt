# tests/CMakeLists.txt

set(EXECUTABLE_OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR})

if(NOT TARGET GTest::gtest_main)
  find_package(GTest REQUIRED)
endif()

# --- unit tests ----------------------------------------------------------------

# unit_jacobian : Jacobian operator tests (plain CPU, no MPI)
add_executable(unit_jacobian unit_tests/jacobian.cpp)
target_link_libraries(unit_jacobian shared fmt GTest::gtest_main)
add_test(NAME unit_jacobian COMMAND unit_jacobian)

# unit_get_unique : coincident-point merge used by the mesher (header-only)
add_executable(unit_get_unique unit_tests/get_unique.cpp)
target_link_libraries(unit_get_unique shared fmt GTest::gtest_main)
add_test(NAME unit_get_unique COMMAND unit_get_unique)

# unit_hex_gmsh_table : GMSH node order of external meshes, 8- and 27-node (header-only)
add_executable(unit_hex_gmsh_table unit_tests/hex_gmsh_table.cpp)
target_link_libraries(unit_hex_gmsh_table shared fmt GTest::gtest_main)
add_test(NAME unit_hex_gmsh_table COMMAND unit_hex_gmsh_table)

# unit_radial_profile : 1-D radial model rows, Q columns and discontinuity sides (header-only)
add_executable(unit_radial_profile unit_tests/radial_profile.cpp)
target_link_libraries(unit_radial_profile shared fmt GTest::gtest_main)
add_test(NAME unit_radial_profile COMMAND unit_radial_profile)

# unit_locate_points : mesh point-location (needs MPI)
add_executable(unit_locate_points unit_tests/locate_points.cpp)
target_link_libraries(unit_locate_points mesh shared GTest::gtest_main ${MPI_C_LIBRARIES})
add_test(NAME unit_locate_points COMMAND unit_locate_points)

# unit_hdf5io : HDF5 I/O wrapper (separate main.cpp manages MPI init)
add_executable(unit_hdf5io unit_tests/hdf5io_main.cpp unit_tests/hdf5io.cpp)
target_link_libraries(unit_hdf5io shared fmt ${HDF5_C_LIBRARIES} ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME unit_hdf5io_serial COMMAND unit_hdf5io)
add_test(NAME unit_hdf5io_parallel
  COMMAND mpirun --oversubscribe -np 2
          $<TARGET_FILE:unit_hdf5io>)

# unit_mpi : the typed mpi:: wrappers, small and large-count paths (own main for MPI)
add_executable(unit_mpi unit_tests/mpi.cpp)
target_link_libraries(unit_mpi shared ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME unit_mpi COMMAND mpirun --oversubscribe -np 3 $<TARGET_FILE:unit_mpi>)

# unit_yaml : YAML parsing (no MPI)
add_executable(unit_yaml unit_tests/yaml.cpp)
target_link_libraries(unit_yaml yaml-cpp GTest::gtest_main)
add_test(NAME unit_yaml COMMAND unit_yaml)

# unit_wavefieldio : Wavefield checkpoint I/O (needs solver for WavefieldIO, MPI)
add_executable(unit_wavefieldio unit_tests/wavefieldio.cpp)
target_link_libraries(unit_wavefieldio solver shared fmt ${MPI_C_LIBRARIES} GTest::gtest_main)
add_test(NAME unit_wavefieldio_serial COMMAND unit_wavefieldio)

# unit_frechet : anisotropic and acoustic Frechet kernels against the stress law
add_executable(unit_frechet unit_tests/frechet.cpp)
target_link_libraries(unit_frechet kernels database shared
                      ${MPI_C_LIBRARIES} fmt GTest::gtest_main)
add_test(NAME unit_frechet COMMAND unit_frechet)

# unit_reconstruction : which steps a SIMU_TYPE 'C' run reads, replays and weighs (header-only)
add_executable(unit_reconstruction unit_tests/reconstruction.cpp)
target_link_libraries(unit_reconstruction shared fmt GTest::gtest_main)
add_test(NAME unit_reconstruction COMMAND unit_reconstruction)

# unit_acoustic_solver_smoke : AcousticSolver build + init smoke test
add_executable(unit_acoustic_solver_smoke unit_tests/acoustic_solver_smoke.cpp)
target_link_libraries(unit_acoustic_solver_smoke solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} fmt GTest::gtest_main)
add_test(NAME unit_acoustic_solver_smoke COMMAND unit_acoustic_solver_smoke)

# unit_attenuation : SLS reference model, correction recursion and its derivative
add_executable(unit_attenuation unit_tests/attenuation.cpp)
target_link_libraries(unit_attenuation database shared fmt
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest_main)
add_test(NAME unit_attenuation COMMAND unit_attenuation)

# unit_acoustic_physics : acoustic kernel physics validation
add_executable(unit_acoustic_physics unit_tests/acoustic_physics.cpp)
target_link_libraries(unit_acoustic_physics kernels shared GTest::gtest_main)
add_test(NAME unit_acoustic_physics COMMAND unit_acoustic_physics)

# unit_heat_solver : heat kernel and standalone solver validation
add_executable(unit_heat_solver unit_tests/heat_solver.cpp)
target_link_libraries(unit_heat_solver solver kernels database mesh shared
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} fmt GTest::gtest)
add_test(NAME unit_heat_solver COMMAND unit_heat_solver)

# unit_gravity_poisson : gravity kernels of Elasto_Gravity.pdf Eq. (118)
add_executable(unit_gravity_poisson unit_tests/gravity_poisson.cpp)
target_link_libraries(unit_gravity_poisson kernels shared GTest::gtest_main)
add_test(NAME unit_gravity_poisson COMMAND unit_gravity_poisson)

# unit_thermoelastic : TASI coupling operators of heat.pdf (24), host and device.
# Own main (GTest::gtest, not gtest_main) + MPI: the device cases call
# gpu::initialize(), which picks a device by mpi::rank().
add_executable(unit_thermoelastic unit_tests/thermoelastic.cpp)
target_link_libraries(unit_thermoelastic kernels shared
                      ${MPI_C_LIBRARIES} fmt GTest::gtest)
add_test(NAME unit_thermoelastic COMMAND unit_thermoelastic)

# --- integration tests ---------------------------------------------------------

# integration_spmat_solvers : CG / GMRES Krylov solvers
add_executable(integration_spmat_solvers integration_tests/spmat_solvers.cpp)
target_link_libraries(integration_spmat_solvers solver kernels shared fmt ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_spmat_solvers COMMAND integration_spmat_solvers)

# integration_newmark_implicit : implicit Newmark time stepping
add_executable(integration_newmark_implicit integration_tests/newmark_implicit.cpp)
target_link_libraries(integration_newmark_implicit solver kernels shared fmt ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_newmark_implicit COMMAND integration_newmark_implicit)

# integration_block_jacobi : block-Jacobi preconditioned GMRES, heat.pdf section 6
add_executable(integration_block_jacobi integration_tests/block_jacobi.cpp)
target_link_libraries(integration_block_jacobi solver kernels shared fmt ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_block_jacobi COMMAND integration_block_jacobi)

# integration_tasi_operator : monolithic TASI operator assembly, heat.pdf (29)
add_executable(integration_tasi_operator integration_tests/tasi_operator.cpp)
target_link_libraries(integration_tasi_operator solver kernels database mesh shared fmt
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_tasi_operator COMMAND integration_tasi_operator)

# integration_tasi_blocks : the real A_uu / A_chichi diagonal blocks, heat.pdf (32)
add_executable(integration_tasi_blocks integration_tests/tasi_blocks.cpp)
target_link_libraries(integration_tasi_blocks solver kernels database mesh shared fmt
                      ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_tasi_blocks COMMAND integration_tasi_blocks)

# integration_crank_nicolson : Crank-Nicolson (parabolic / heat) time stepping
add_executable(integration_crank_nicolson integration_tests/crank_nicolson.cpp)
target_link_libraries(integration_crank_nicolson solver kernels shared fmt ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_crank_nicolson COMMAND integration_crank_nicolson)

# Physical/injection interface intersections: element-side lifts and shared nodes.
add_executable(unit_coupling_injection unit_tests/coupling_injection.cpp)
target_link_libraries(unit_coupling_injection kernels shared
                      ${MPI_C_LIBRARIES} fmt GTest::gtest)
add_test(NAME unit_coupling_injection COMMAND unit_coupling_injection)

# integration_state_replay : SIMU_TYPE 'C' against the forward field. Needs a meshed
# model in the working directory, so it is run by hand and not registered with ctest.
add_executable(integration_state_replay integration_tests/state_replay.cpp)
target_link_libraries(integration_state_replay solver kernels database mesh shared
                      ${EXTERNAL_LIBS} ${MPI_C_LIBRARIES} ${HDF5_C_LIBRARIES} fmt)
