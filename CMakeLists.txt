cmake_minimum_required(VERSION 3.24...3.30)

# When built through scikit-build-core the project name/version come from the
# Python package metadata.  Fall back to fixed values for standalone CMake
# invocations (for example IDE opens or developer builds).
if(NOT DEFINED SKBUILD_PROJECT_NAME)
    set(SKBUILD_PROJECT_NAME warp_finufft)
endif()
if(NOT DEFINED SKBUILD_PROJECT_VERSION)
    set(SKBUILD_PROJECT_VERSION 0.0.1)
endif()

project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

if(DEFINED SKBUILD_PROJECT_VERSION_FULL)
    set(WARP_FINUFFT_PACKAGE_VERSION "${SKBUILD_PROJECT_VERSION_FULL}")
else()
    set(WARP_FINUFFT_PACKAGE_VERSION "${PROJECT_VERSION}")
endif()

message(STATUS "warp_finufft: CMake ${CMAKE_VERSION}")
message(STATUS "warp_finufft: package version ${WARP_FINUFFT_PACKAGE_VERSION}")
message(STATUS "warp_finufft: source ${CMAKE_CURRENT_SOURCE_DIR}")

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(WARP_FINUFFT_USE_CUDA "Build the CUDA/cuFINUFFT extension module" ON)
option(WARP_FINUFFT_USE_CPU "Build the FINUFFT CPU extension module" ON)
option(WARP_FINUFFT_BUILD_TESTS "Build native test executables" OFF)
option(WARP_FINUFFT_USE_OPENMP "Enable OpenMP for FINUFFT CPU code" ON)
option(WARP_FINUFFT_USE_DUCC0 "Use DUCC0 instead of FFTW for CPU FFTs" OFF)

# Both extension modules may be built into the same wheel.  They are separate
# Python modules so a missing CUDA runtime does not prevent the CPU module
# from loading.  See docs/INSTALL.md and docs/RELEASING.md.
set(FINUFFT_USE_CPU ${WARP_FINUFFT_USE_CPU} CACHE BOOL "" FORCE)
set(FINUFFT_USE_CUDA ${WARP_FINUFFT_USE_CUDA} CACHE BOOL "" FORCE)
set(FINUFFT_USE_OPENMP ${WARP_FINUFFT_USE_OPENMP} CACHE BOOL "" FORCE)
set(FINUFFT_USE_DUCC0 ${WARP_FINUFFT_USE_DUCC0} CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_FORTRAN OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_MATLAB OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_OCTAVE OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(FINUFFT_BUILD_DEVEL OFF CACHE BOOL "" FORCE)
set(FINUFFT_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
set(FINUFFT_STATIC_LINKING ON CACHE BOOL "" FORCE)

# Ship the FINUFFT CMake package, headers, static libraries, examples, and
# license inside the Python package, matching the jax-finufft installation
# layout.  Downstream CMake projects can then use find_package(finufft) from
# the installed wheel.
set(FINUFFT_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
set(CMAKE_INSTALL_LIBDIR "lib" CACHE PATH "" FORCE)
set(CMAKE_INSTALL_INCLUDEDIR "include" CACHE PATH "" FORCE)
set(CMAKE_INSTALL_DATAROOTDIR "share" CACHE PATH "" FORCE)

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

    if(NOT DEFINED CUDAToolkit_ROOT AND EXISTS "/usr/local/cuda")
        set(CUDAToolkit_ROOT "/usr/local/cuda")
    endif()

    enable_language(CUDA)
    # cuFINUFFT links CUDA::cufft, and cuFFT may depend on cuBLAS.  Request
    # the components explicitly so a toolkit without the required development
    # files fails with a clear message instead of a later
    # "CUDA::cufft not found" generator expression error.
    find_package(CUDAToolkit REQUIRED COMPONENTS cudart cufft cublas)

    if(NOT CMAKE_CUDA_ARCHITECTURES AND DEFINED ENV{CMAKE_CUDA_ARCHITECTURES})
        set(CMAKE_CUDA_ARCHITECTURES "$ENV{CMAKE_CUDA_ARCHITECTURES}")
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        if(DEFINED ENV{CIBUILDWHEEL} AND "$ENV{CIBUILDWHEEL}" STREQUAL "1")
            # Release wheel default: Ada Lovelace and newer (RTX 40 series,
            # Hopper, Blackwell).  Override with CMAKE_CUDA_ARCHITECTURES for
            # faster build-only validation, e.g. CMAKE_CUDA_ARCHITECTURES=120.
            set(CMAKE_CUDA_ARCHITECTURES "89;90;100;120")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "native")
        endif()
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
# Python extensions
# ---------------------------------------------------------------------------
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

set(_common_compile_definitions
    WARP_FINUFFT_VERSION="${WARP_FINUFFT_PACKAGE_VERSION}"
    WARP_FINUFFT_FINUFFT_VERSION="2.6.0"
)

if(WARP_FINUFFT_USE_CUDA)
    nanobind_add_module(_warp_finufft_cuda
        csrc/bindings.cpp
        csrc/module_cuda.cpp
        csrc/cufinufft_wrapper.cc
        csrc/plan.cc
    )

    target_include_directories(_warp_finufft_cuda PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
        "${_finufft_dir}/include"
    )
    target_compile_definitions(_warp_finufft_cuda PRIVATE
        ${_common_compile_definitions}
        WARP_FINUFFT_HAVE_CUDA=1
    )
    target_link_libraries(_warp_finufft_cuda PRIVATE cufinufft)
    install(TARGETS _warp_finufft_cuda LIBRARY DESTINATION .)
endif()

if(WARP_FINUFFT_USE_CPU)
    nanobind_add_module(_warp_finufft_cpu
        csrc/bindings.cpp
        csrc/module_cpu.cpp
        csrc/finufft_wrapper.cc
        csrc/cpu_plan.cc
    )

    target_include_directories(_warp_finufft_cpu PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
        "${_finufft_dir}/include"
    )
    target_compile_definitions(_warp_finufft_cpu PRIVATE
        ${_common_compile_definitions}
        WARP_FINUFFT_HAVE_CPU=1
    )
    target_link_libraries(_warp_finufft_cpu PRIVATE finufft)
    install(TARGETS _warp_finufft_cpu LIBRARY DESTINATION .)
endif()

if(NOT WARP_FINUFFT_USE_CUDA AND NOT WARP_FINUFFT_USE_CPU)
    message(WARNING
        "warp_finufft: both WARP_FINUFFT_USE_CUDA and WARP_FINUFFT_USE_CPU are "
        "OFF; the Python package will use the direct-DFT fallback only.")
endif()

if(WARP_FINUFFT_BUILD_TESTS)
    enable_testing()
endif()
