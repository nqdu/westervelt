cmake_minimum_required(VERSION 3.10)
project(gtest_wrapper CXX)

set(GTEST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../../external/googletest)
if(NOT EXISTS ${GTEST_SRC}/googletest/src/gtest-all.cc)
    message(FATAL_ERROR "googletest source not found at ${GTEST_SRC}")
endif()

add_library(gtest STATIC
    ${GTEST_SRC}/googletest/src/gtest-all.cc
)
target_include_directories(gtest PRIVATE
    ${GTEST_SRC}/googletest
    ${GTEST_SRC}/googletest/include
)
target_include_directories(gtest INTERFACE ${GTEST_SRC}/googletest/include)

add_library(gtest_main STATIC
    ${GTEST_SRC}/googletest/src/gtest_main.cc
)
target_include_directories(gtest_main PRIVATE
    ${GTEST_SRC}/googletest/include
)
target_include_directories(gtest_main INTERFACE ${GTEST_SRC}/googletest/include)
target_link_libraries(gtest_main gtest)

set_target_properties(gtest gtest_main PROPERTIES
    CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES
    POSITION_INDEPENDENT_CODE ON
)

install(TARGETS gtest gtest_main ARCHIVE DESTINATION lib)
install(DIRECTORY ${GTEST_SRC}/googletest/include/gtest DESTINATION include)
