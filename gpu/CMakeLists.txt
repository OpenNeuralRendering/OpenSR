# SPDX-License-Identifier: GPL-3.0-or-later
# OpenSR GPU harness (docs/FASE3-K-GPU.md). Layout as OpenFG gpu/CMakeLists.txt (ours, commit 907f283).
# The shaders are compiled by gpu/tools/job.py (glslangValidator -> out/gpu/spv), not here: the generated hiluma
# GLSL lives in out/ and the layer kernels take per-layer defines.
cmake_minimum_required(VERSION 3.24)
project(opensr_gpu LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Vulkan REQUIRED)

add_executable(osr_run src/main.cpp src/vk.cpp)
target_link_libraries(osr_run PRIVATE Vulkan::Vulkan)
if(MSVC)
    target_compile_definitions(osr_run PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(osr_run PRIVATE /W4 /permissive-)
endif()
