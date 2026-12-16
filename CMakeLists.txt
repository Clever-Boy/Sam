cmake_minimum_required(VERSION 3.20)
project(Sam CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CPU-side checks: no GPU or Vulkan headers needed.
add_executable(cpu_checks tests/cpu_checks.cpp)
enable_testing()
add_test(NAME cpu_checks COMMAND cpu_checks)

find_package(Vulkan REQUIRED)

find_package(glfw3 QUIET)
if(NOT glfw3_FOUND)
    include(FetchContent)
    FetchContent_Declare(glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.4)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(glfw)
endif()

# Shaders: GLSL -> SPIR-V at build time (glslangValidator ships with the
# Vulkan SDK). Release builds will ship the .spv files precompiled, so end
# users need only a GPU driver.
find_program(GLSLANG_VALIDATOR glslangValidator
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
if(NOT GLSLANG_VALIDATOR)
    message(FATAL_ERROR "glslangValidator not found — install the Vulkan SDK")
endif()
set(SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})
set(SPV_FILES "")
foreach(shader cube.vert cube.frag)
    add_custom_command(
        OUTPUT ${SHADER_OUT}/${shader}.spv
        COMMAND ${GLSLANG_VALIDATOR} -V ${CMAKE_SOURCE_DIR}/shaders/${shader}
                -o ${SHADER_OUT}/${shader}.spv
        DEPENDS ${CMAKE_SOURCE_DIR}/shaders/${shader})
    list(APPEND SPV_FILES ${SHADER_OUT}/${shader}.spv)
endforeach()
add_custom_target(sam_shaders DEPENDS ${SPV_FILES})

add_executable(sam src/main.cpp src/VulkanDevice.cpp)
add_dependencies(sam sam_shaders)
target_link_libraries(sam PRIVATE Vulkan::Vulkan glfw)
target_compile_definitions(sam PRIVATE SAM_SHADER_DIR="${SHADER_OUT}")
if(MSVC)
    target_compile_options(sam PRIVATE /W4)
else()
    target_compile_options(sam PRIVATE -Wall -Wextra)
endif()
