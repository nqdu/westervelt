# xgen_mesh: generate mesh from input parameters
add_executable(xmesh3D gen_mesh.cpp)
target_link_libraries(xmesh3D PRIVATE gen_mesh mesh shared ${EXTERNAL_LIBS})

# xgen_database: generate material database from input model
add_executable(xgen_database gen_database.cpp)
target_link_libraries(xgen_database PRIVATE database mesh shared ${EXTERNAL_LIBS})

# xscan_weights: time one element of each type and suggest partition weights
add_executable(xscan_weights scan_weights.cpp)
target_link_libraries(xscan_weights PRIVATE kernels shared ${EXTERNAL_LIBS})

# cube2sph: transform cube data to spherical data
add_executable(xcube2sph cube2sph_trans.cpp)
target_link_libraries(xcube2sph cube2sph database mesh shared ${EXTERNAL_LIBS})

# trans_src_rec: transform source/receiver coordinates
add_executable(xtrans_src_rec trans_src_rec.cpp )
target_link_libraries(xtrans_src_rec cube2sph database mesh shared ${EXTERNAL_LIBS})

# xcreate_slice: create slice
add_executable(xcreate_slice create_slice_mpi.cpp)
target_link_libraries(xcreate_slice mesh shared ${EXTERNAL_LIBS})


# xinterp_slice: interpolate on slice
add_executable(xinterp_slice interp_slice.cpp)
target_link_libraries(xinterp_slice mesh shared ${EXTERNAL_LIBS})

# xpde_smooth: PDE (diffusion) smoothing of kernels with the heat solver,
# solver/heat/smooth.cpp
add_executable(xpde_smooth xpde_smooth.cpp)
target_link_libraries(xpde_smooth solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xfwd_el: forward elastic modeling (--adjoint: sensitivity kernels)
add_executable(xfwd_el xfwd_el.cpp)
target_link_libraries(xfwd_el adjoint solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xfwd_ac: forward acoustic modeling (--adjoint: sensitivity kernels)
add_executable(xfwd_ac xfwd_ac.cpp)
target_link_libraries(xfwd_ac adjoint solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xwestervelt: Westervelt equation (pressure form, nonlinear, power-law attenuation),
# docs/theory/Westervelt.pdf (--adjoint: sensitivity kernels)
add_executable(xwestervelt xwestervelt.cpp)
target_link_libraries(xwestervelt adjoint solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xfwd_heat: forward heat conduction modeling
add_executable(xfwd_heat xfwd_heat.cpp)
target_link_libraries(xfwd_heat solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xtasi: thermo-acoustic-solid (TASI) modeling, docs/theory/heat.pdf (--adjoint: sensitivity kernels)
add_executable(xtasi xtasi.cpp)
target_link_libraries(xtasi adjoint solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xasi: ASI modeling (--adjoint: sensitivity kernels)
add_executable(xasi xasi.cpp)
target_link_libraries(xasi adjoint solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xgasi: gravitational-acoustic-solid (GASI) modeling, Elasto_Gravity.pdf (--adjoint: sensitivity kernels)
add_executable(xgasi xgasi.cpp)
target_link_libraries(xgasi adjoint solver kernels database mesh shared ${EXTERNAL_LIBS} )

# xfwd_grav0: reference (0-th order) gravity field solver
add_executable(xfwd_grav0 xfwd_grav0.cpp)
target_link_libraries(xfwd_grav0 solver kernels database mesh shared ${EXTERNAL_LIBS} )

