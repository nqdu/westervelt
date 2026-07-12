file(GLOB SOURCE "*.cpp")

#message("myfile = ${SOURCE}")

add_library(gpu ${SOURCE})
target_link_libraries(gpu ${EXTERNAL_LIBS})