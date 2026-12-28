# The trace reader of scripts/trace. scripts/tracy-lib builds it with the server
# library and the dependency versions of the pinned Tracy source (TRACY_SOURCE).
cmake_minimum_required(VERSION 3.16)
set(NO_STATISTICS ON)
include(${TRACY_SOURCE}/cmake/version.cmake)
set(CMAKE_CXX_STANDARD 20)
project(tracy-report LANGUAGES C CXX VERSION ${TRACY_VERSION_STRING})
include(${TRACY_SOURCE}/cmake/config.cmake)
include(${TRACY_SOURCE}/cmake/vendor.cmake)
include(${TRACY_SOURCE}/cmake/server.cmake)
add_executable(tracy-report report.cpp)
target_link_libraries(tracy-report PRIVATE TracyServer)
