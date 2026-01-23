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
find_package(nav_msgs REQUIRED)
find_package(quad_msgs REQUIRED)

# --- Executables (ONE per add_executable) ---
add_executable(quad_state_reader src/quad_state_reader.cpp)
add_executable(imu_publish      src/imu_publish.cpp)
add_executable(motor_command      src/motor_command.cpp)
add_executable(off      src/off.cpp)
add_executable(on      src/on.cpp)
add_executable(command_safety_filter src/command_safety_filter.cpp)

# --- ROS deps per-target ---
ament_target_dependencies(quad_state_reader rclcpp sensor_msgs std_msgs)
ament_target_dependencies(imu_publish      rclcpp sensor_msgs std_msgs)
ament_target_dependencies(motor_command      rclcpp sensor_msgs std_msgs nav_msgs quad_msgs)
ament_target_dependencies(off  rclcpp sensor_msgs std_msgs)
ament_target_dependencies(on  rclcpp sensor_msgs std_msgs)
ament_target_dependencies(command_safety_filter rclcpp sensor_msgs std_msgs quad_msgs)


# Includes
target_include_directories(quad_state_reader PRIVATE
  /usr/local/include/ddscxx
)
# Includes
target_include_directories(imu_publish PRIVATE
  /usr/local/include/ddscxx
)

target_include_directories(off PRIVATE
  /usr/local/include/ddscxx
)

target_include_directories(on PRIVATE
  /usr/local/include/ddscxx
)

target_include_directories(motor_command PRIVATE
  /usr/local/include/ddscxx
)

target_include_directories(command_safety_filter PRIVATE
  /usr/local/include/ddscxx
)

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

target_link_libraries(off
  unitree_sdk2
  ddsc
  ddscxx
)

target_link_libraries(on
  unitree_sdk2
  ddsc
  ddscxx
)

target_link_libraries(motor_command
  unitree_sdk2
  ddsc
  ddscxx
)

target_link_libraries(command_safety_filter
  unitree_sdk2
  ddsc
  ddscxx
)

# --- Install ---
install(TARGETS
  quad_state_reader
  imu_publish
  motor_command
  off
  on
  command_safety_filter
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
