
file(GLOB_RECURSE SOURCE "*.cpp")
add_library(cube2sph ${SOURCE})
target_link_libraries(cube2sph ${EXTERNAL_LIBS})