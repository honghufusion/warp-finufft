cmake_minimum_required(VERSION 3.24...3.30)

project(warp_finufft VERSION 0.0.1 LANGUAGES CXX)

message(STATUS "warp_finufft: CMake ${CMAKE_VERSION}")
message(STATUS "warp_finufft: source ${CMAKE_CURRENT_SOURCE_DIR}")

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(WARP_FINUFFT_USE_CUDA "Build the CUDA/cuFINUFFT backend" ON)
option(WARP_FINUFFT_USE_CPU "Build the FINUFFT CPU backend" OFF)
option(WARP_FINUFFT_BUILD_TESTS "Build native test executables" OFF)
option(WARP_FINUFFT_USE_OPENMP "Enable OpenMP for FINUFFT CPU code" ON)

# The default wheel is CUDA-only so it does not pull in FFTW.  CPU FINUFFT is
# an optional backend; when it is off, the Python layer falls back to the
# direct-DFT oracle.  See docs/TASKS.md.
set(FINUFFT_USE_CPU ${WARP_FINUFFT_USE_CPU} CACHE BOOL "" FORCE)
set(FINUFFT_USE_CUDA ${WARP_FINUFFT_USE_CUDA} CACHE BOOL "" FORCE)
set(FINUFFT_USE_OPENMP ${WARP_FINUFFT_USE_OPENMP} CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_FORTRAN OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_MATLAB OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_OCTAVE OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_DEVEL OFF CACHE BOOL "" FORCE)
set(FINUFFT_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
set(FINUFFT_STATIC_LINKING ON CACHE BOOL "" FORCE)

# ---------------------------------------------------------------------------
# CUDA
# ---------------------------------------------------------------------------
if(WARP_FINUFFT_USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
            "warp_finufft: WARP_FINUFFT_USE_CUDA=ON but no CUDA compiler was found. "
            "Install the CUDA toolkit or configure with -DWARP_FINUFFT_USE_CUDA=OFF.")
    endif()
    enable_language(CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "native")
    endif()
    message(STATUS "warp_finufft: CUDA architectures ${CMAKE_CUDA_ARCHITECTURES}")
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
endif()

# ---------------------------------------------------------------------------
# Vendored FINUFFT / cuFINUFFT
# ---------------------------------------------------------------------------
set(_finufft_dir "${CMAKE_CURRENT_SOURCE_DIR}/vendor/finufft")
if(NOT EXISTS "${_finufft_dir}/CMakeLists.txt")
    message(FATAL_ERROR
        "warp_finufft: vendor/finufft is empty. Run "
        "'git submodule update --init --recursive' first.")
endif()
add_subdirectory("${_finufft_dir}" "${CMAKE_CURRENT_BINARY_DIR}/finufft")

# ---------------------------------------------------------------------------
# Python extension
# ---------------------------------------------------------------------------
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

set(_warp_finufft_sources csrc/bindings.cpp)
if(WARP_FINUFFT_USE_CUDA)
    list(APPEND _warp_finufft_sources csrc/cufinufft_wrapper.cc csrc/plan.cc)
endif()
if(WARP_FINUFFT_USE_CPU)
    list(APPEND _warp_finufft_sources csrc/finufft_wrapper.cc csrc/cpu_plan.cc)
endif()

nanobind_add_module(_warp_finufft ${_warp_finufft_sources})

target_include_directories(_warp_finufft PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${_finufft_dir}/include"
)

target_compile_definitions(_warp_finufft PRIVATE
    WARP_FINUFFT_VERSION="${PROJECT_VERSION}"
    WARP_FINUFFT_FINUFFT_VERSION="2.6.0"
)

if(WARP_FINUFFT_USE_CUDA)
    target_compile_definitions(_warp_finufft PRIVATE WARP_FINUFFT_HAVE_CUDA=1)
    target_link_libraries(_warp_finufft PRIVATE cufinufft)
endif()

if(WARP_FINUFFT_USE_CPU)
    target_compile_definitions(_warp_finufft PRIVATE WARP_FINUFFT_HAVE_CPU=1)
    target_link_libraries(_warp_finufft PRIVATE finufft)
endif()

install(TARGETS _warp_finufft LIBRARY DESTINATION .)

if(WARP_FINUFFT_BUILD_TESTS)
    enable_testing()
endif()
