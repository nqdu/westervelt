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

# unit_yaml : YAML parsing (no MPI)
add_executable(unit_yaml unit_tests/yaml.cpp)
target_link_libraries(unit_yaml yaml-cpp GTest::gtest_main)
add_test(NAME unit_yaml COMMAND unit_yaml)

# unit_wavefieldio : Wavefield checkpoint I/O (needs solver for WavefieldIO, MPI)
add_executable(unit_wavefieldio unit_tests/wavefieldio.cpp)
target_link_libraries(unit_wavefieldio solver shared fmt ${MPI_C_LIBRARIES} GTest::gtest_main)
add_test(NAME unit_wavefieldio_serial COMMAND unit_wavefieldio)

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

# --- integration tests ---------------------------------------------------------

# integration_spmat_solvers : CG / GMRES Krylov solvers
add_executable(integration_spmat_solvers integration_tests/spmat_solvers.cpp)
target_link_libraries(integration_spmat_solvers solver kernels shared fmt ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_spmat_solvers COMMAND integration_spmat_solvers)

# integration_newmark_implicit : implicit Newmark time stepping
add_executable(integration_newmark_implicit integration_tests/newmark_implicit.cpp)
target_link_libraries(integration_newmark_implicit solver kernels shared fmt ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_newmark_implicit COMMAND integration_newmark_implicit)

# integration_crank_nicolson : Crank-Nicolson (parabolic / heat) time stepping
add_executable(integration_crank_nicolson integration_tests/crank_nicolson.cpp)
target_link_libraries(integration_crank_nicolson solver kernels shared fmt ${MPI_C_LIBRARIES} GTest::gtest)
add_test(NAME integration_crank_nicolson COMMAND integration_crank_nicolson)
