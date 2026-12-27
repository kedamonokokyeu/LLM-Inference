cmake_minimum_required(VERSION 3.20)
project(llm_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(hello hello.cpp)
target_compile_options(hello PRIVATE -Wall -Wextra)

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(ops_test tests/ops_test.cpp)
target_include_directories(ops_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(ops_test PRIVATE GTest::gtest_main)
target_compile_definitions(ops_test PRIVATE REFERENCE_DIR="${CMAKE_SOURCE_DIR}/reference/data")
target_compile_options(ops_test PRIVATE -Wall -Wextra)

include(GoogleTest)
gtest_discover_tests(ops_test)

add_executable(bench bench.cpp)
target_compile_definitions(bench PRIVATE REFERENCE_DIR="${CMAKE_SOURCE_DIR}/reference/data")
target_compile_options(bench PRIVATE -Wall -Wextra)
