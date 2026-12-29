cmake_minimum_required(VERSION 3.16)
project(online_tuning CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(PkgConfig REQUIRED)
pkg_check_modules(NLOPT REQUIRED IMPORTED_TARGET nlopt)

add_executable(main
  main.cpp
  bayesian_polynomial_regression.cpp
  log_simulator.cpp
  random.cpp
)
target_link_libraries(main PRIVATE Eigen3::Eigen PkgConfig::NLOPT)
target_compile_options(main PRIVATE -Wall -Wextra
  # -march=native tunes for this CPU; drop it if the binary must run elsewhere.
  $<$<CONFIG:Release>:-O3 -march=native>)
