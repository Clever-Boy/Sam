cmake_minimum_required(VERSION 3.20)
# Sam's Metal baseline is macOS 13 (argument buffers tier 2 + Metal 3
# direct resource-ID encoding). Must be set before project().
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin" AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "macOS deployment target")
endif()
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin")
    # OBJCXX must be enabled in project(): enable_language(OBJCXX) later
    # leaves CMAKE_OBJCXX_COMPILE_OBJECT unset on some CMake versions.
    project(Sam CXX OBJCXX)
else()
    project(Sam CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Phase 3: job system threads (ECS/scene checks + the engine itself).
find_package(Threads REQUIRED)

# CPU-side checks: no GPU or Vulkan headers needed.
add_executable(cpu_checks tests/cpu_checks.cpp)
target_link_libraries(cpu_checks PRIVATE Threads::Threads)
enable_testing()
add_test(NAME cpu_checks COMMAND cpu_checks)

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

set(SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})

if(APPLE)
    # Phase 2: native Metal backend. MSL -> .air -> .metallib at build
    # time (the SPIR-V equivalent); release builds ship the .metallib
    # precompiled, so end users need no Xcode.
    enable_language(OBJCXX)
    add_custom_command(
        OUTPUT ${SHADER_OUT}/cube.air
        COMMAND xcrun -sdk macosx metal -mmacosx-version-min=13.0
                -c ${CMAKE_SOURCE_DIR}/shaders/cube.metal
                -o ${SHADER_OUT}/cube.air
        DEPENDS ${CMAKE_SOURCE_DIR}/shaders/cube.metal)
    add_custom_command(
        OUTPUT ${SHADER_OUT}/cube.metallib
        COMMAND xcrun -sdk macosx metallib ${SHADER_OUT}/cube.air
                -o ${SHADER_OUT}/cube.metallib
        DEPENDS ${SHADER_OUT}/cube.air)
    add_custom_target(sam_shaders DEPENDS ${SHADER_OUT}/cube.metallib)

    add_executable(sam src/main.cpp src/MetalDevice.mm)
    add_dependencies(sam sam_shaders)
    set_source_files_properties(src/MetalDevice.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(sam PRIVATE glfw Threads::Threads
        "-framework Metal" "-framework QuartzCore" "-framework Cocoa")
    target_compile_definitions(sam PRIVATE SAM_SHADER_DIR="${SHADER_OUT}")
    target_compile_options(sam PRIVATE -Wall -Wextra)
else()
    find_package(Vulkan REQUIRED)

    # Shaders: GLSL -> SPIR-V at build time (glslangValidator ships with
    # the Vulkan SDK). Release builds will ship the .spv files
    # precompiled, so end users need only a GPU driver.
    find_program(GLSLANG_VALIDATOR glslangValidator
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    if(NOT GLSLANG_VALIDATOR)
        message(FATAL_ERROR "glslangValidator not found — install the Vulkan SDK")
    endif()
    set(SPV_FILES "")
    foreach(shader cube.vert cube.frag lightculling.comp)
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
    target_link_libraries(sam PRIVATE Vulkan::Vulkan glfw Threads::Threads)
    target_compile_definitions(sam PRIVATE SAM_SHADER_DIR="${SHADER_OUT}")
    if(MSVC)
        target_compile_options(sam PRIVATE /W4)
    else()
        target_compile_options(sam PRIVATE -Wall -Wextra)
    endif()
endif()
