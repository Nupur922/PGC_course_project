cmake_minimum_required(VERSION 3.24)

if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
endif()

if(NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded" CACHE STRING "MSVC debug info format (Embedded uses /Z7 without mspdbsrv.exe)")
endif()

if(NOT DEFINED CMAKE_TRY_COMPILE_CONFIGURATION)
    set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "Target CUDA SM architecture (RTX 5060 Ti = 120)")
endif()

project(gpu_workload_manager
    VERSION 0.1.0
    DESCRIPTION "Performance-Aware GPU Workload Co-location and Execution Management"
    LANGUAGES CXX CUDA
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

find_path(NVML_INCLUDE_DIR
    NAMES nvml.h
    HINTS ${CUDAToolkit_INCLUDE_DIRS}
)

if(NVML_INCLUDE_DIR)
    message(STATUS "Found nvml.h at: ${NVML_INCLUDE_DIR}")
    set(GPU_MANAGER_HAS_NVML_HEADER 1)
else()
    message(WARNING "nvml.h not found; building GpuMonitor with NVML disabled.")
    set(GPU_MANAGER_HAS_NVML_HEADER 0)
endif()

add_library(gpu_monitor STATIC
    src/monitor/gpu_monitor.cpp
)

target_include_directories(gpu_monitor
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
)

if(NVML_INCLUDE_DIR)
    target_include_directories(gpu_monitor PUBLIC ${NVML_INCLUDE_DIR})
endif()

target_compile_definitions(gpu_monitor
    PUBLIC
        GPU_MANAGER_HAS_NVML_HEADER=${GPU_MANAGER_HAS_NVML_HEADER}
)

target_link_libraries(gpu_monitor
    PUBLIC
        CUDA::cudart
)

if(UNIX)
    target_link_libraries(gpu_monitor PUBLIC ${CMAKE_DL_LIBS})
endif()

if(MSVC)
    target_compile_options(gpu_monitor PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /WX- /EHsc>)
endif()

add_library(gpu_foundation STATIC
    src/foundation_check.cu
)

target_include_directories(gpu_foundation
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(gpu_foundation
    PUBLIC
        gpu_monitor
        CUDA::cudart
)

set_target_properties(gpu_foundation PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

if(MSVC)
    target_compile_options(gpu_foundation PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
    )
endif()

add_library(gpu_workloads STATIC
    src/workloads/workload_base.cpp
    src/workloads/matrix_multiplication.cu
    src/workloads/convolution.cu
    src/workloads/vector_addition.cu
    src/workloads/reduction.cu
)

target_include_directories(gpu_workloads
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(gpu_workloads
    PUBLIC
        CUDA::cudart
)

set_target_properties(gpu_workloads PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

if(MSVC)
    target_compile_options(gpu_workloads PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
    )
endif()

add_library(gpu_profiler STATIC
    src/profiler/profiler.cpp
)

target_include_directories(gpu_profiler
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(gpu_profiler
    PUBLIC
        gpu_workloads
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(gpu_profiler PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_library(gpu_scheduler STATIC
    src/scheduler/scheduler_common.cpp
    src/scheduler/sequential_scheduler.cpp
    src/scheduler/concurrent_scheduler.cpp
    src/scheduler/pairwise_analyzer.cpp
    src/scheduler/heuristic_scheduler.cpp
)

target_include_directories(gpu_scheduler
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(gpu_scheduler
    PUBLIC
        gpu_profiler
        gpu_workloads
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(gpu_scheduler PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_library(gpu_execution STATIC
    src/execution/execution_manager.cpp
)

target_include_directories(gpu_execution
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(gpu_execution
    PUBLIC
        gpu_scheduler
        gpu_profiler
        gpu_workloads
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(gpu_execution PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_executable(gpu_manager
    src/main.cpp
)

target_link_libraries(gpu_manager
    PRIVATE
        gpu_foundation
        gpu_execution
        gpu_scheduler
        gpu_profiler
        gpu_workloads
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(gpu_manager PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

enable_testing()

add_executable(foundation_tests
    tests/foundation_tests.cpp
)

target_link_libraries(foundation_tests
    PRIVATE
        gpu_foundation
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(foundation_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_test(NAME foundation_tests COMMAND foundation_tests)

add_executable(workload_tests
    tests/workload_tests.cpp
)

target_link_libraries(workload_tests
    PRIVATE
        gpu_workloads
        CUDA::cudart
)

if(MSVC)
    target_compile_options(workload_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_test(NAME workload_tests COMMAND workload_tests)

add_executable(profiler_tests
    tests/profiler_tests.cpp
)

target_link_libraries(profiler_tests
    PRIVATE
        gpu_profiler
        gpu_workloads
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(profiler_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_test(NAME profiler_tests COMMAND profiler_tests)

add_executable(scheduler_tests
    tests/scheduler_tests.cpp
)

target_link_libraries(scheduler_tests
    PRIVATE
        gpu_scheduler
        gpu_profiler
        gpu_workloads
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(scheduler_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_test(NAME scheduler_tests COMMAND scheduler_tests)

add_executable(execution_tests
    tests/execution_tests.cpp
)

target_link_libraries(execution_tests
    PRIVATE
        gpu_execution
        gpu_scheduler
        gpu_profiler
        gpu_workloads
        gpu_monitor
        CUDA::cudart
)

if(MSVC)
    target_compile_options(execution_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
endif()

add_test(NAME execution_tests COMMAND execution_tests)
