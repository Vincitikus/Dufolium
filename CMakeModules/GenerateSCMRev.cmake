# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2019 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

# generate git/build information
include(GetSCMRev)

# Re-run configure when HEAD or the checked-out branch moves, so the build hash shown in the app
# never goes stale on incremental builds (worktrees keep HEAD and refs in different folders).
if (GIT_FOUND)
    foreach(kind git-dir git-common-dir)
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --path-format=absolute --${kind}
                        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" RESULT_VARIABLE res
                        OUTPUT_VARIABLE dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if (res EQUAL 0)
            set(scm_${kind} "${dir}")
        endif()
    endforeach()
    if (DEFINED scm_git-dir AND EXISTS "${scm_git-dir}/HEAD")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${scm_git-dir}/HEAD")
        file(READ "${scm_git-dir}/HEAD" scm_head)
        if (scm_head MATCHES "^ref: ([^\n\r]+)" AND DEFINED scm_git-common-dir)
            set(scm_ref "${scm_git-common-dir}/${CMAKE_MATCH_1}")
            if (EXISTS "${scm_ref}")
                set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${scm_ref}")
            endif()
            if (EXISTS "${scm_git-common-dir}/packed-refs")
                set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                             "${scm_git-common-dir}/packed-refs")
            endif()
        endif()
    endif()
endif()

function(get_timestamp _var)
    string(TIMESTAMP timestamp UTC)
    set(${_var} "${timestamp}" PARENT_SCOPE)
endfunction()

get_timestamp(BUILD_DATE)

if (DUFOLIUM_BUILD_TAG MATCHES "^build-[0-9]+$")
    set(BUILD_VERSION "${DUFOLIUM_BUILD_TAG}")
    set(IS_DEV_BUILD false)
elseif (DEFINED GIT_RELEASE)
    set(BUILD_VERSION "${GIT_TAG}")
    set(GIT_REFSPEC "${GIT_RELEASE}")
    set(IS_DEV_BUILD false)
else()
    string(SUBSTRING ${GIT_COMMIT} 0 10 BUILD_VERSION)
    set(BUILD_VERSION "${BUILD_VERSION}-${GIT_REFSPEC}")
    set(IS_DEV_BUILD true)
endif()

if (NIGHTLY_BUILD)
    set(IS_NIGHTLY_BUILD true)
else()
    set(IS_NIGHTLY_BUILD false)
endif()

set(GIT_DESC ${BUILD_VERSION})

# Generate cpp with Git revision from template

set(BUILD_AUTO_UPDATE_STABLE_REPO "Vincitikus/Dufolium")
set(BUILD_AUTO_UPDATE_STABLE_API "api.github.com")
set(BUILD_AUTO_UPDATE_API_PATH "/repos/Vincitikus/Dufolium/releases?per_page=100")
set(BUILD_AUTO_UPDATE_WEBSITE "https://github.com")
set(BUILD_AUTO_UPDATE_REPO "Vincitikus/Dufolium")
if (NIGHTLY_BUILD)
    set(REPO_NAME "Dufolium Nightly")
else()
    set(REPO_NAME "Dufolium")
endif()

set(BUILD_ID ${GIT_REFSPEC})
set(BUILD_FULLNAME "${REPO_NAME} ${BUILD_VERSION} ")
set(CXX_COMPILER "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")

configure_file(scm_rev.cpp.in scm_rev.cpp @ONLY)
