cmake_minimum_required(VERSION 3.16)
project(qnn_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(QAIRT_SDK_ROOT "/opt/qcom/qairt-new/qairt/2.48.0.260626" CACHE PATH "Path to QAIRT SDK root")
set(QNN_INCLUDE_DIR "${QAIRT_SDK_ROOT}/include/QNN")

if(NOT EXISTS "${QNN_INCLUDE_DIR}/QnnInterface.h")
    message(FATAL_ERROR "QNN headers not found at ${QNN_INCLUDE_DIR}")
endif()

add_library(qnn_runner SHARED
    src/qnn_runner.cpp
)

target_include_directories(qnn_runner
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${QNN_INCLUDE_DIR}
)

target_compile_options(qnn_runner PRIVATE -O3 -ffast-math -ftree-vectorize -Wall -Wextra)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(qnn_runner PRIVATE -march=armv8.2-a)
endif()
target_link_libraries(qnn_runner PRIVATE dl pthread)
