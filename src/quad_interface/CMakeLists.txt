cmake_minimum_required(VERSION 3.8)
project(quad_interface)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# --- ROS 2 deps ---
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# --- Executables (ONE per add_executable) ---
add_executable(quad_state_reader src/quad_state_reader.cpp)
add_executable(imu_publish      src/imu_publish.cpp)

# --- ROS deps per-target ---
ament_target_dependencies(quad_state_reader rclcpp sensor_msgs std_msgs)
ament_target_dependencies(imu_publish      rclcpp sensor_msgs std_msgs)

# --- Unitree SDK2 / CycloneDDS linkage (apply only where needed) ---
# Set in shell or pass -DUNITREE_SDK_ROOT=...
# Example: export UNITREE_SDK_ROOT=$HOME/unitree_sdk2/install
#if(NOT DEFINED UNITREE_SDK_ROOT)
#  message(FATAL_ERROR
#    "UNITREE_SDK_ROOT is not set. Set it to your Unitree SDK install prefix "
#    "(must contain include/ and lib/).")
#endif()

# Includes
target_include_directories(quad_state_reader PRIVATE
  #${UNITREE_SDK_ROOT}/include
  /usr/local/include/ddscxx
)
# Includes
target_include_directories(imu_publish PRIVATE
  /usr/local/include/ddscxx
)

# Libraries
#target_link_directories(quad_state_reader PRIVATE
#  ${UNITREE_SDK_ROOT}/lib
#)

# NOTE: library names vary by your SDK build. Adjust to match your files in ${UNITREE_SDK_ROOT}/lib.
target_link_libraries(quad_state_reader
  unitree_sdk2
  ddsc
  ddscxx
)
target_link_libraries(imu_publish
  unitree_sdk2
  ddsc
  ddscxx
)

# --- Install ---
install(TARGETS
  quad_state_reader
  imu_publish
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
