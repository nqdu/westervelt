
file(GLOB SOURCE "*.cpp")

add_library(gen_mesh ${SOURCE})
target_link_libraries(gen_mesh PRIVATE ${EXTERNAL_LIBS})