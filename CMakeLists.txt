cmake_minimum_required(VERSION 3.16)
project(cfr_poker CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)
add_library(cfr_core src/games.cpp src/solver.cpp)
target_compile_options(cfr_core PRIVATE -Wall -Wextra)
target_link_libraries(cfr_core PUBLIC Threads::Threads)

add_executable(cfr src/main.cpp)
target_link_libraries(cfr PRIVATE cfr_core)

enable_testing()
add_executable(test_solver tests/test_solver.cpp)
target_link_libraries(test_solver PRIVATE cfr_core)
add_test(NAME solver COMMAND test_solver)
