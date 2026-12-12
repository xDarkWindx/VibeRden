cmake_minimum_required(VERSION 3.20)
project(viberden_dynarmic_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

set(VIBERDEN_CXX_COMPILER_DESC "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
file(WRITE "${CMAKE_BINARY_DIR}/cxx_compiler.txt" "${VIBERDEN_CXX_COMPILER_DESC}\n")

function(viberden_configure_smoke_target target_name)
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    target_compile_definitions(
        ${target_name}
        PRIVATE VIBERDEN_SMOKE_CXX_COMPILER="${VIBERDEN_CXX_COMPILER_DESC}"
    )
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /EHsc /GR- /W4)
    else()
        target_compile_options(${target_name} PRIVATE -fno-rtti -Wall -Wextra)
    endif()
endfunction()

add_library(viberden_dynarmic_smoke SHARED smoke/viberden_dynarmic_smoke.cpp)
viberden_configure_smoke_target(viberden_dynarmic_smoke)

add_library(viberden_dynarmic_smoke_broken SHARED smoke/viberden_dynarmic_smoke.cpp)
viberden_configure_smoke_target(viberden_dynarmic_smoke_broken)
target_compile_definitions(viberden_dynarmic_smoke_broken PRIVATE VIBERDEN_SMOKE_OMIT_CLEAR_CACHE=1)

file(
    GENERATE
    OUTPUT "${CMAKE_BINARY_DIR}/artifact_paths_$<CONFIG>.txt"
    CONTENT "SMOKE=$<TARGET_FILE:viberden_dynarmic_smoke>\nSMOKE_BROKEN=$<TARGET_FILE:viberden_dynarmic_smoke_broken>\n"
)
