# cmake/python_env.cmake - optional Python environment target (`python_env`).
#
# Hardened on the Moonshine branch for offline / supply-chain safety:
# - BASALT_PYTHON_ENV defaults to OFF (neither CMake configure nor `cmake --build` touches `.venv` or the network).
# - Configure-time `file(DOWNLOAD ...)` of `uv` binaries from GitHub is completely disabled; if BASALT_PYTHON_ENV=ON
#   is explicitly requested, `uv` must already be installed locally on PATH (or given via -DBASALT_UV=/path/to/uv).
# - BASALT_UV_OFFLINE defaults to ON so `uv sync` uses `--offline` unless explicitly overridden.

option(BASALT_PYTHON_ENV "Make the server's Python environment (.venv in the source tree) with local uv as part of the build" OFF)
option(BASALT_UV_OFFLINE "Pass --offline to uv sync when BASALT_PYTHON_ENV=ON" ON)

function(_basalt_find_uv)
  find_program(BASALT_UV uv DOC "Local uv binary used when BASALT_PYTHON_ENV=ON")
  if(BASALT_UV)
    return()
  endif()
  message(FATAL_ERROR "basalt: BASALT_PYTHON_ENV=ON was requested, but `uv` is not on PATH (automatic network download "
                      "is disabled on the moonshine branch). Install `uv` locally, pass -DBASALT_UV=/path/to/uv, "
                      "or leave -DBASALT_PYTHON_ENV=OFF.")
endfunction()

if(BASALT_PYTHON_ENV)
  _basalt_find_uv()
  set(_uv_offline_arg "")
  if(BASALT_UV_OFFLINE)
    set(_uv_offline_arg "--offline")
  endif()
  message(STATUS "basalt: Python environment ${CMAKE_SOURCE_DIR}/.venv, made by ${BASALT_UV} (offline=${BASALT_UV_OFFLINE})")
  set(_stamp "${CMAKE_SOURCE_DIR}/.venv/.basalt-synced")
  add_custom_command(OUTPUT "${_stamp}"
    COMMAND ${CMAKE_COMMAND} -E env --unset=UV_PROJECT_ENVIRONMENT --unset=VIRTUAL_ENV
            "${BASALT_UV}" sync --locked --inexact ${_uv_offline_arg} --project "${CMAKE_SOURCE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E touch "${_stamp}"
    DEPENDS "${CMAKE_SOURCE_DIR}/pyproject.toml" "${CMAKE_SOURCE_DIR}/uv.lock"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Syncing the server's Python environment (.venv) with uv.lock"
    VERBATIM)
  add_custom_target(python_env ALL DEPENDS "${_stamp}")
endif()
