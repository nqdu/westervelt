
file(GLOB SOURCE CONFIGURE_DEPENDS
    "*.cpp"
    "utils/*.cpp"
    "elastic/*.cpp"
    "acoustic/*.cpp"
    "heat/*.cpp"
    "gravity/*.cpp"
    "ASI/*.cpp"
    "GASI/*.cpp"
    "TASI/*.cpp"
    "westervelt/*.cpp"
    "spmat/*.cpp"
    "timescheme/*.cpp")

add_library(solver ${SOURCE})
target_link_libraries(solver ${EXTERNAL_LIBS})
