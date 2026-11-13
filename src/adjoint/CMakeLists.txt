# adjoint: the sensitivity-kernel driver shared by every supported solver
file(GLOB SOURCE CONFIGURE_DEPENDS "*.cpp")

add_library(adjoint ${SOURCE})
target_link_libraries(adjoint ${EXTERNAL_LIBS})
