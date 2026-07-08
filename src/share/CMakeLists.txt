file(GLOB_RECURSE SOURCE "*.cpp")
add_library(shared ${SOURCE})

target_link_libraries(shared ${EXTERNAL_LIBS})