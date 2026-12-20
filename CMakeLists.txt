# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.31)

project(dufolium)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/CMakeModules")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/CMakeModules/find")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/externals/cmake-modules")

set(CPM_SOURCE_CACHE ${CMAKE_SOURCE_DIR}/.cache/cpm)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_SCAN_FOR_MODULES 0)

# Keep build-machine folders out of the binaries: __FILE__ (log and assert sites) and debug info
# name sources relative to neutral roots instead of the absolute checkout, build and package
# cache paths. Every result is neutral whichever map a compiler applies first.
if (CMAKE_C_COMPILER_ID MATCHES "Clang|GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    foreach(prefix_map IN ITEMS "${CPM_SOURCE_CACHE}=cpm" "${CMAKE_BINARY_DIR}=build"
                                "${CMAKE_SOURCE_DIR}=.")
        add_compile_options("-ffile-prefix-map=${prefix_map}" "-fmacro-prefix-map=${prefix_map}")
    endforeach()
endif()

include(DetectPlatform)
include(DetectArchitecture)
include(DefaultConfig)
include(UseLTO)
include(FasterLinker)
include(UseCcache)
include(CMakeDependentOption)
include(CTest)
include(CPMUtil)

if (NOT DEFINED ARCHITECTURE)
    message(FATAL_ERROR "Architecture didn't make it out of scope, did you delete DetectArchitecture.cmake?")
endif()

option(ENABLE_UPDATE_CHECKER "Enable update checker (for Qt and Android)" OFF)
set(DUFOLIUM_BUILD_TAG "" CACHE STRING "Published build-N release tag; empty for local builds")
set(DUFOLIUM_BUILD_PLATFORM "" CACHE STRING "Release asset platform and variant, such as linux-x86_64-pgo")

option(ENABLE_WERROR "Enable -Werror diagnostics" ON)

# Handle specific -Werror downgrades safely across platforms
if(ENABLE_WERROR)
    if(CMAKE_COMPILER_IS_GNUCC OR CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        if(CMAKE_C_FLAGS MATCHES "-Werror=unused")
            string(REPLACE "-Werror=unused" "-Wno-error=unused" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
        endif()
        if(CMAKE_CXX_FLAGS MATCHES "-Werror=unused")
            string(REPLACE "-Werror=unused" "-Wno-error=unused" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        endif()

        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wno-error=unused -Wno-error=unused-function")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-error=unused -Wno-error=unused-function")
    endif()
endif()


# Lossless Scaling frame generation. Only Android.
option(ENABLE_LSFG "Enable frame generation (LSFG and FSR 3 Fluid Motion)" ON)

option(ENABLE_RESHADE "Enable ReShade FX post-processing effects" ON)

option(DUFOLIUM_FLASH_WATCH "Build the flash-watch debug tool (DUFOLIUM_FLASH_WATCH=dir); off for public releases" ON)

option(DUFOLIUM_RELEASE_BUILD "Public release: Android ignores env.txt, only the built-in defaults apply" OFF)

# TODO(crueter): Cleanup, each dep that has a bundled option should allow to choose between bundled, external, system
option(ENABLE_CUBEB "Enables the cubeb audio backend" ON)

set(EXT_DEFAULT OFF)
if (ANDROID)
    set(EXT_DEFAULT ON)
endif()

option(DUFOLIUM_USE_BUNDLED_SDL3 "Download bundled SDL3 build" ${EXT_DEFAULT})

# ffmpeg
option(DUFOLIUM_USE_BUNDLED_FFMPEG "Download bundled FFmpeg" ${EXT_DEFAULT})

# sirit
set(BUNDLED_SIRIT_DEFAULT OFF)
if (ANDROID)
    set(BUNDLED_SIRIT_DEFAULT ON)
endif()

option(DUFOLIUM_USE_BUNDLED_SIRIT "Download bundled sirit" ${BUNDLED_SIRIT_DEFAULT})

option(ENABLE_WEB_SERVICE "Enable web services (telemetry, etc.)" ON)

option(DUFOLIUM_TESTS "Compile tests" "${BUILD_TESTING}")

option(DUFOLIUM_DOWNLOAD_ANDROID_VVL "Download validation layer binary for android" ON)

option(DUFOLIUM_LEGACY "Apply patches that improve compatibility with older GPUs (e.g. Snapdragon 865) at the cost of performance" OFF)

option(NIGHTLY_BUILD "Use Nightly qualifiers in the update checker and build metadata" OFF)

option(DUFOLIUM_DOWNLOAD_TIME_ZONE_DATA "Always download time zone binaries" ON)
set(DUFOLIUM_TZDB_PATH "" CACHE STRING "Path to a pre-downloaded timezone database")

option(DUFOLIUM_DISABLE_LLVM "Disable LLVM (useful for CI)" OFF)

set(DEFAULT_DUFOLIUM_USE_BUNDLED_OPENSSL OFF)
if (EXT_DEFAULT)
    set(DEFAULT_DUFOLIUM_USE_BUNDLED_OPENSSL ON)
endif()

option(DUFOLIUM_USE_BUNDLED_OPENSSL "Download bundled OpenSSL build" ${DEFAULT_DUFOLIUM_USE_BUNDLED_OPENSSL})

if (ANDROID AND DUFOLIUM_DOWNLOAD_ANDROID_VVL)
    AddJsonPackage(vulkan-validation-layers)

    set(abi ${CMAKE_ANDROID_ARCH_ABI})

    set(vvl_lib_path "${CMAKE_CURRENT_SOURCE_DIR}/src/android/app/src/main/jniLibs/${abi}/")
    file(COPY "${vulkan-validation-layers_SOURCE_DIR}/${abi}/libVkLayer_khronos_validation.so"
        DESTINATION "${vvl_lib_path}")
endif()

if(EXISTS ${PROJECT_SOURCE_DIR}/hooks/pre-commit AND NOT EXISTS ${PROJECT_SOURCE_DIR}/.git/hooks/pre-commit)
    if (IS_DIRECTORY ${PROJECT_SOURCE_DIR}/.git)
        message(STATUS "Copying pre-commit hook")
        file(COPY hooks/pre-commit DESTINATION ${PROJECT_SOURCE_DIR}/.git/hooks)
    endif()
endif()

if (ARCHITECTURE_arm64)
    set(HAS_NCE 1)
    add_compile_definitions(HAS_NCE=1)
endif()

# libc++ has stop_token and jthread as experimental
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fexperimental-library")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fexperimental-library")

# Build/optimization presets
if (CXX_GCC OR CXX_CLANG)
    if (ARCHITECTURE_arm64)
        # See https://gcc.gnu.org/onlinedocs/gcc/AArch64-Options.html
        set(DUFOLIUM_BUILD_PRESET "custom" CACHE STRING "Build preset to use. One of: custom, generic, optimized, armv9, native")
        set(mtune generic)
        if (${DUFOLIUM_BUILD_PRESET} STREQUAL "generic")
            set(march armv8-a)
        elseif (${DUFOLIUM_BUILD_PRESET} STREQUAL "optimized")
            set(march armv8.2-a+lse+rcpc)
        elseif (${DUFOLIUM_BUILD_PRESET} STREQUAL "armv9")
            set(march armv9-a)
        endif()
    endif()

    if ("${DUFOLIUM_BUILD_PRESET}" STREQUAL "native")
        set(march native)
        set(mtune native)
    endif()

    if (DEFINED march AND DEFINED mtune)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=${march} -mtune=${mtune}")
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=${march} -mtune=${mtune}")
    endif()
endif()

# Configure C++ standard
# ===========================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Output binaries to bin/
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

# System imported libraries
# =======================================================================

# Prefer the -pthread flag on Linux.
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

find_package(RenderDoc MODULE)

# openssl funniness
if (DUFOLIUM_USE_BUNDLED_OPENSSL)
    set(BUILD_SHARED_LIBS OFF)
    AddJsonPackage(openssl-ci)
else()
    AddJsonPackage(openssl)
    set(OPENSSL_BUILD_VERBOSE ON)
    set(OPENSSL_CONFIGURE_VERBOSE ON)

    if (OpenSSL_ADDED)
        AddJsonPackage(openssl-cmake)
    endif()
endif()

if (OpenSSL_ADDED)
    add_compile_definitions(DUFOLIUM_BUNDLED_OPENSSL)
endif()

message(STATUS "Fetching needed dependencies with CPM")

set(BUILD_SHARED_LIBS OFF)
set(BUILD_TESTING OFF)
set(ENABLE_TESTING OFF)

# boost
set(BOOST_INCLUDE_LIBRARIES algorithm icl pool container heap asio headers process filesystem crc variant)

AddJsonPackage(boost)

# really annoying thing where boost::headers doesn't work with cpm
# TODO(crueter) investigate
set(BOOST_NO_HEADERS ${Boost_ADDED})

if (Boost_ADDED)
    add_compile_definitions(DUFOLIUM_BOOST_v1)
    target_compile_options(boost_heap INTERFACE $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-shadow>)
    target_compile_options(boost_icl INTERFACE $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-shadow>)
    target_compile_options(boost_asio INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-conversion>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-implicit-fallthrough>)
endif()

# fmt
AddJsonPackage(fmt)

# lz4
AddJsonPackage(lz4)

if (lz4_ADDED)
    add_library(lz4::lz4 ALIAS lz4_static)
endif()

# zstd
# Always bundled: NUP archives are only byte-identical across platforms when every build
# compresses with the same zstd version.
set(zstd_FORCE_BUNDLED ON)
AddJsonPackage(zstd)

if (zstd_ADDED)
    add_library(zstd::zstd ALIAS libzstd_static)
    add_library(zstd::libzstd ALIAS libzstd_static)
endif()

# nlohmann
AddJsonPackage(nlohmann)

# zlib
AddJsonPackage(zlib)

if (ZLIB_ADDED)
    add_library(ZLIB::ZLIB ALIAS zlibstatic)
endif()

# Opus
AddJsonPackage(opus)

if (NOT TARGET Opus::opus)
    add_library(Opus::opus ALIAS opus)
endif()

if(NOT TARGET Boost::headers)
    AddJsonPackage(boost_headers)
endif()

# List of all FFmpeg components required
set(FFmpeg_COMPONENTS
    avcodec
    avfilter
    avutil
    swscale)

# This function should be passed a list of all files in a target. It will automatically generate
# file groups following the directory hierarchy, so that the layout of the files in IDEs matches the
# one in the filesystem.
function(create_target_directory_groups target_name)
    # Place any files that aren't in the source list in a separate group so that they don't get in
    # the way.
    source_group("Other Files" REGULAR_EXPRESSION ".")

    get_target_property(target_sources "${target_name}" SOURCES)

    foreach(file_name IN LISTS target_sources)
        get_filename_component(dir_name "${file_name}" PATH)
        # Group names use '\' as a separator even though the entire rest of CMake uses '/'...
        string(REPLACE "/" "\\" group_name "${dir_name}")
        source_group("${group_name}" FILES "${file_name}")
    endforeach()
endfunction()

# Profile-guided build (clang): DUFOLIUM_PGO=generate builds counters in (the Android app writes
# them to its files dir, see jni/pgo_dump.cpp); DUFOLIUM_PGO=use with DUFOLIUM_PGO_PROFILE (a
# .profdata merged by the same toolchain's llvm-profdata) optimizes from them. Empty: off.
set(DUFOLIUM_PGO "" CACHE STRING "Profile-guided build: generate, use or empty")
set(DUFOLIUM_PGO_PROFILE "" CACHE FILEPATH "Merged .profdata for DUFOLIUM_PGO=use")
# DUFOLIUM_PGO_SCOPE=<targets> (with DUFOLIUM_PGO=use; default empty = every target): apply the
# profile only to these targets (e.g. video_core, where the GPU thread's dispatch and bind code
# lives), and build the rest plain. The whole-tree pgo-use builds died in the NCE fault path
# (core: memory, kernel, signal handlers) about 2 min in; scoping keeps that code as it was.
set(DUFOLIUM_PGO_SCOPE "" CACHE STRING "Targets DUFOLIUM_PGO=use applies to (empty: all)")
# Commas also separate targets (one -D argument through the Android build): video_core,core.
string(REPLACE "," ";" DUFOLIUM_PGO_SCOPE "${DUFOLIUM_PGO_SCOPE}")
# DUFOLIUM_PGO_PROFILE_ID: the first 8 hex of the profile's md5 (set by the build script), or "none"
# for a build without a profile. The app logs it once at start ("PGO profile <id>"), so every log
# shows which build it came from.
set(DUFOLIUM_PGO_PROFILE_ID "none" CACHE STRING "md5 prefix of the PGO profile used, or none")
if (NOT DUFOLIUM_PGO STREQUAL "use")
    set(DUFOLIUM_PGO_PROFILE_ID "none")
endif()
add_compile_definitions(DUFOLIUM_PGO_PROFILE_ID="${DUFOLIUM_PGO_PROFILE_ID}")
if (DUFOLIUM_PGO STREQUAL "generate")
    # Atomic counter updates: the GPU, render, worker and guest threads run the same code, and
    # plain increments drop counts when they race.
    add_compile_options(-fprofile-generate -fprofile-update=atomic)
    add_link_options(-fprofile-generate)
    add_compile_definitions(DUFOLIUM_PGO_GENERATE)
elseif (DUFOLIUM_PGO STREQUAL "use")
    if (NOT EXISTS "${DUFOLIUM_PGO_PROFILE}")
        message(FATAL_ERROR "DUFOLIUM_PGO=use needs DUFOLIUM_PGO_PROFILE, a .profdata file")
    endif()
    # Code changed since the profile keeps the compiler's default weights for those functions.
    # The out-of-date (functions with mismatched data, one line per file) and unprofiled (a file the
    # profile has no data for) warnings stay on: the build script counts them at the end.
    set(DUFOLIUM_PGO_USE_FLAGS "-fprofile-use=${DUFOLIUM_PGO_PROFILE}" -Wprofile-instr-unprofiled
        -Wprofile-instr-out-of-date -Wno-profile-instr-missing -Wno-backend-plugin)
    if (DUFOLIUM_PGO_SCOPE STREQUAL "")
        add_compile_options(${DUFOLIUM_PGO_USE_FLAGS})
        add_link_options("-fprofile-use=${DUFOLIUM_PGO_PROFILE}")
    else()
        message(STATUS "DUFOLIUM_PGO=use only for: ${DUFOLIUM_PGO_SCOPE}")
    endif()
    # With a profile clang names functions .text.hot. / .text.unlikely.; lld merges them back into
    # .text unless told to keep the prefixes (hot code grouped together).
    add_link_options(-Wl,-z,keep-text-section-prefix)
elseif (NOT DUFOLIUM_PGO STREQUAL "")
    message(FATAL_ERROR "DUFOLIUM_PGO must be generate, use or empty")
endif()

# DUFOLIUM_THIN_LTO=ON (clang + lld; default OFF): ThinLTO for every target built here, our code
# and the bundled externals compiled in this tree. Inlines across files (the per-draw helpers are
# small out-of-line calls spread over the library) and lets the linker drop dead code. Its cache
# keeps relinks short. src/core keeps kernel.cpp out of LTO (its thread-local accessors must not
# be inlined into code a fiber switch can move to another host thread).
option(DUFOLIUM_THIN_LTO "ThinLTO (clang + lld)" OFF)
if (DUFOLIUM_THIN_LTO)
    if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "DUFOLIUM_THIN_LTO needs clang (and lld)")
    endif()
    add_compile_options(-flto=thin)
    add_link_options(-flto=thin -fuse-ld=lld
                     "-Wl,--thinlto-cache-dir=${CMAKE_BINARY_DIR}/thinlto-cache"
                     -Wl,--thinlto-cache-policy=cache_size_bytes=4g)
    message(STATUS "DUFOLIUM_THIN_LTO: ThinLTO on")
endif()

# DUFOLIUM_SYMBOL_ORDER=<file> (lld; default empty): lays out the listed functions first, in the
# file's order (one mangled name a line, hottest first, e.g. made from a
# simpleperf record). Meant to run on top of DUFOLIUM_PGO=use. Empty builds exactly as before.
set(DUFOLIUM_SYMBOL_ORDER "" CACHE FILEPATH "lld symbol ordering file (hot functions first)")
if (NOT DUFOLIUM_SYMBOL_ORDER STREQUAL "")
    if (NOT EXISTS "${DUFOLIUM_SYMBOL_ORDER}")
        message(FATAL_ERROR "DUFOLIUM_SYMBOL_ORDER: ${DUFOLIUM_SYMBOL_ORDER} does not exist")
    endif()
    add_compile_options(-ffunction-sections)
    add_link_options(-fuse-ld=lld "-Wl,--symbol-ordering-file=${DUFOLIUM_SYMBOL_ORDER}"
                     -Wl,--no-warn-symbol-ordering)
    message(STATUS "DUFOLIUM_SYMBOL_ORDER: ${DUFOLIUM_SYMBOL_ORDER}")
endif()

add_subdirectory(externals)

# pass targets from externals
# TODO(crueter): CPMUtil Propagate func?
find_package(enet)

find_package(VulkanMemoryAllocator)
find_package(VulkanUtilityLibraries)
find_package(SimpleIni)
find_package(sirit)
find_package(frozen)

if (ENABLE_WEB_SERVICE OR ENABLE_UPDATE_CHECKER)
    find_package(cpp-jwt)
endif()

if (ARCHITECTURE_arm64 OR DYNARMIC_TESTS)
    find_package(oaknut)
endif()

if (ENABLE_CUBEB)
    find_package(cubeb)
endif()

if (DUFOLIUM_TESTS OR DYNARMIC_TESTS)
    find_package(Catch2)
endif()

if (NOT DUFOLIUM_USE_BUNDLED_FFMPEG)
    # Use system installed FFmpeg
    find_package(FFmpeg REQUIRED QUIET COMPONENTS ${FFmpeg_COMPONENTS})

    # TODO(crueter): Version
    set_property(GLOBAL APPEND PROPERTY CPM_PACKAGE_NAMES FFmpeg)
    set_property(GLOBAL APPEND PROPERTY CPM_PACKAGE_SHAS "unknown (system)")
    set_property(GLOBAL APPEND PROPERTY CPM_PACKAGE_URLS "https://github.com/FFmpeg/FFmpeg")
endif()

# Include source code
# ===================

add_subdirectory(src)

if (DUFOLIUM_PGO STREQUAL "use" AND NOT DUFOLIUM_PGO_SCOPE STREQUAL "")
    foreach(pgo_target IN LISTS DUFOLIUM_PGO_SCOPE)
        if (NOT TARGET ${pgo_target})
            message(FATAL_ERROR "DUFOLIUM_PGO_SCOPE: no target ${pgo_target}")
        endif()
        target_compile_options(${pgo_target} PRIVATE ${DUFOLIUM_PGO_USE_FLAGS})
    endforeach()
endif()
