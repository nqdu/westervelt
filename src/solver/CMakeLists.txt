
file(GLOB SOURCE CONFIGURE_DEPENDS
    "*.cpp"
    "utils/*.cpp"
    "elastic/*.cpp"
    "acoustic/*.cpp"
    "heat/*.cpp"
    "ASI/*.cpp"
    "TASI/*.cpp"
    "spmat/*.cpp"
    "timescheme/*.cpp")

add_library(solver ${SOURCE})
target_link_libraries(solver ${EXTERNAL_LIBS})
