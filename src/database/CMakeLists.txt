
file(GLOB SOURCE "*.cpp")

add_library(database ${SOURCE})
target_link_libraries(database ${EXTERNAL_LIBS})
