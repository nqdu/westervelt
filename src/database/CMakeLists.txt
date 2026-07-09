
file(GLOB SOURCE "*.cpp")

add_library(material ${SOURCE})
target_link_libraries(material ${EXTERNAL_LIBS})
