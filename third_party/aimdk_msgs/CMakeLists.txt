# aimdk_msgs: the AgiBot X2 ROS 2 interface definitions.
#
# interface/ is a verbatim copy of src/aimdk_msgs/interface from the public AgiBot SDK
# "aimdk-sdk v1.1.0" (aimdk-aarch64-faf4c945-artifacts.zip, listed in
# https://x2-aimdk.agibot.com/sdk-downloads.json); the definitions are AgiBot's, nothing in them was edited.
# This build file replaces the vendor's, which loads a pre-built aarch64 tree that an x86 development PC
# cannot use.  The package name, the directory layout and therefore the DDS type names are the vendor's:
# a node built against this package talks to the robot's own nodes.
#
# The interface version must match the robot's firmware.  To build from another SDK release:
#   AIMDK_MSGS_SRC=<sdk>/src/aimdk_msgs scripts/setup_x2_ros2.sh
cmake_minimum_required(VERSION 3.8)
project(aimdk_msgs)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)

file(GLOB_RECURSE INTERFACE_FILES RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
     CONFIGURE_DEPENDS "interface/*.msg" "interface/*.srv")
list(SORT INTERFACE_FILES)
list(LENGTH INTERFACE_FILES INTERFACE_COUNT)
if(INTERFACE_COUNT EQUAL 0)
  message(FATAL_ERROR "no .msg / .srv files under ${CMAKE_CURRENT_SOURCE_DIR}/interface")
endif()
message(STATUS "aimdk_msgs: ${INTERFACE_COUNT} interface files")

rosidl_generate_interfaces(${PROJECT_NAME}
  ${INTERFACE_FILES}
  DEPENDENCIES std_msgs geometry_msgs sensor_msgs nav_msgs)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
