cmake_minimum_required(VERSION 3.8)
project(embodied_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/SafetyStatus.msg"
  "msg/TaskStatus.msg"
  "msg/ObjectDetection.msg"
  "msg/ObjectNode.msg"
  "msg/SpatialRelation.msg"
  "msg/SceneGraph.msg"
  "srv/ResetScenario.srv"
  "srv/TriggerEstop.srv"
  "srv/ResetSafety.srv"
  "srv/SolveIK.srv"
  "srv/PlanJointPath.srv"
  "srv/UpdatePlanningScene.srv"
  "srv/GetSceneGraph.srv"
  "srv/GetGroundTruth.srv"
  "srv/GetBehaviorTreeSnapshot.srv"
  "srv/GetSkillState.srv"
  "srv/InjectSimFault.srv"
  "action/DetectObjects.action"
  "action/UpdateScene.action"
  "action/ExecuteSkill.action"
  "action/PlanTask.action"
  "action/ExecuteInstruction.action"
  DEPENDENCIES
    builtin_interfaces
    std_msgs
    geometry_msgs
    trajectory_msgs
)

ament_export_dependencies(rosidl_default_runtime)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_interfaces_generation test/test_interfaces.py
    APPEND_ENV PYTHONPATH="${CMAKE_CURRENT_BINARY_DIR}/rosidl_generator_py"
    TIMEOUT 60
  )
endif()

ament_package()
