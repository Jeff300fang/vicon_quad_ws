cmake_minimum_required(VERSION 3.8)
project(quad_interface)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(quad_state_reader src/quad_state_reader.cpp)

ament_target_dependencies(
  quad_state_reader
  rclcpp
  sensor_msgs
  std_msgs
)

install(TARGETS
  quad_state_reader
  DESTINATION lib/${PROJECT_NAME}
)

# --- Unitree SDK2 discovery ---
# Set UNITREE_SDK_ROOT in your shell or pass -DUNITREE_SDK_ROOT=...
# Example: export UNITREE_SDK_ROOT=$HOME/unitree_sdk2/install
#if(NOT DEFINED UNITREE_SDK_ROOT)
#  message(FATAL_ERROR "UNITREE_SDK_ROOT is not set. "
#    "Set it to your Unitree SDK install prefix (with include/ and lib/).")
#endif()

target_include_directories(quad_state_reader PRIVATE
  /usr/local/include/ddscxx
)

target_include_directories(quad_state_reader PRIVATE
  ${UNITREE_SDK_ROOT}/include
)

target_link_directories(quad_state_reader PRIVATE
  ${UNITREE_SDK_ROOT}/lib
)

# The exact libs vary by Unitree SDK2 version/build.
# Start with these typical ones and adjust if the linker complains.
target_link_libraries(quad_state_reader
  unitree_sdk2        # example name (may differ)
  ddsc
  ddscxx
)


if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
