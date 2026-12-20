cmake_minimum_required(VERSION 3.20)
project(viberden_dynarmic_bridge LANGUAGES CXX)

if(MSVC)
  # Keep release symbols so profilers can name JIT functions; code generation is unchanged.
  add_compile_options(/Zi)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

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

# --- Real dynarmic-base C ABI v1 shared library ---
set(VIBERDEN_TP "${CMAKE_CURRENT_SOURCE_DIR}/../third_party")
set(VIBERDEN_DYN "${VIBERDEN_TP}/dynarmic-base")

add_library(viberden_fmt STATIC
    "${VIBERDEN_TP}/fmt/src/format.cc"
    "${VIBERDEN_TP}/fmt/src/os.cc"
)
target_include_directories(viberden_fmt PUBLIC "${VIBERDEN_TP}/fmt/include")
target_compile_definitions(viberden_fmt PUBLIC FMT_USE_USER_DEFINED_LITERALS=1)
if(WIN32)
    target_compile_definitions(viberden_fmt PUBLIC FMT_USE_WINDOWS_H=0)
endif()
if(MSVC)
    target_compile_options(viberden_fmt PRIVATE /EHsc /GR- /utf-8 /W0)
else()
    target_compile_options(viberden_fmt PRIVATE -fPIC -fno-rtti -w)
endif()

set(DYNARMIC_BASE_SOURCES
    "${VIBERDEN_DYN}/dynarmic/backend/block_range_information.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/crypto/aes.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/crypto/crc32.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/fused.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPCompare.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPConvert.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPMulAdd.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPRecipEstimate.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPRecipExponent.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPRecipStepFused.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPRoundInt.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPRSqrtEstimate.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPRSqrtStepFused.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/op/FPToFixed.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/process_exception.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/process_nan.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/fp/unpacked.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/llvm_disassemble.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/math_util.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/spin_lock_x64.cpp"
    "${VIBERDEN_DYN}/dynarmic/common/u128.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A32/a32_ir_emitter.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A32/a32_location_descriptor.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A32/a32_types.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A32/translate/a32_translate.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A32/translate/conditional_state.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A32/translate/translate_arm.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A32/translate/translate_thumb.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A64/a64_ir_emitter.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A64/a64_location_descriptor.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A64/a64_types.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/A64/translate/a64_translate.cpp"
    "${VIBERDEN_DYN}/dynarmic/frontend/imm.cpp"
    "${VIBERDEN_DYN}/dynarmic/ir/basic_block.cpp"
    "${VIBERDEN_DYN}/dynarmic/ir/location_descriptor.cpp"
    "${VIBERDEN_DYN}/dynarmic/ir/microinstruction.cpp"
    "${VIBERDEN_DYN}/dynarmic/ir/opcodes.cpp"
    "${VIBERDEN_DYN}/dynarmic/ir/opt_passes.cpp"
    "${VIBERDEN_DYN}/dynarmic/ir/type.cpp"
    "${VIBERDEN_DYN}/dynarmic/ir/value.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/abi.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/block_of_code.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/callback.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/constant_pool.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_aes.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_crc32.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_data_processing.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_floating_point.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_packed.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_saturation.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_sha.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_sm4.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_vector.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_vector_floating_point.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/emit_x64_vector_saturation.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/exclusive_monitor.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/perf_map.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/reg_alloc.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/verbose_debugging_output.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a32_emit_x64.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a32_emit_x64_memory.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a32_interface.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a32_jitstate.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a64_emit_x64.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a64_emit_x64_memory.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a64_interface.cpp"
    "${VIBERDEN_DYN}/dynarmic/backend/x64/a64_jitstate.cpp"
)

if(WIN32)
    list(APPEND DYNARMIC_BASE_SOURCES "${VIBERDEN_DYN}/dynarmic/backend/exception_handler_windows.cpp")
elseif(UNIX)
    list(APPEND DYNARMIC_BASE_SOURCES "${VIBERDEN_DYN}/dynarmic/backend/exception_handler_posix.cpp")
else()
    list(APPEND DYNARMIC_BASE_SOURCES "${VIBERDEN_DYN}/dynarmic/backend/exception_handler_generic.cpp")
endif()

add_library(viberden_dynarmic_base_core STATIC ${DYNARMIC_BASE_SOURCES})
target_include_directories(viberden_dynarmic_base_core PUBLIC
    "${VIBERDEN_DYN}"
    "${CMAKE_CURRENT_SOURCE_DIR}/compat"
    "${VIBERDEN_TP}/xbyak"
)
target_link_libraries(viberden_dynarmic_base_core PUBLIC viberden_fmt)
target_compile_definitions(viberden_dynarmic_base_core PUBLIC
    ARCHITECTURE_x86_64=1
    DYNARMIC_ENABLE_CPU_FEATURE_DETECTION=1
    XBYAK_STRICT_CHECK_MEM_REG_SIZE=0
    XBYAK_OLD_DISP_CHECK=1
    XBYAK_NO_OP_NAMES=1
)
if(WIN32)
    target_compile_definitions(viberden_dynarmic_base_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    target_compile_options(viberden_dynarmic_base_core PRIVATE /EHsc /GR- /utf-8 /bigobj /MP /W0)
else()
    target_compile_options(viberden_dynarmic_base_core PRIVATE -fPIC -fno-rtti -w)
endif()

add_library(viberden_dynarmic_base SHARED dynarmic_bridge.cpp)
target_include_directories(viberden_dynarmic_base PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_link_libraries(viberden_dynarmic_base PRIVATE viberden_dynarmic_base_core)
target_compile_definitions(
    viberden_dynarmic_base
    PRIVATE VIBERDEN_BRIDGE_CXX_COMPILER="${VIBERDEN_CXX_COMPILER_DESC}"
)
if(MSVC)
    target_compile_options(viberden_dynarmic_base PRIVATE /EHsc /GR- /utf-8 /W4)
else()
    target_compile_options(viberden_dynarmic_base PRIVATE -fno-rtti -Wall -Wextra)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(viberden_dynarmic_base PRIVATE rt)
endif()

# --- Optimized dynarmic-fast C ABI v1 shared library ---
set(VIBERDEN_DYN_FAST "${VIBERDEN_TP}/dynarmic-fast")

set(DYNARMIC_FAST_SOURCES)
foreach(_src IN LISTS DYNARMIC_BASE_SOURCES)
    string(REPLACE "${VIBERDEN_DYN}/" "${VIBERDEN_DYN_FAST}/" _fast_src "${_src}")
    list(APPEND DYNARMIC_FAST_SOURCES "${_fast_src}")
endforeach()

add_library(viberden_dynarmic_fast_core STATIC ${DYNARMIC_FAST_SOURCES})
target_include_directories(viberden_dynarmic_fast_core PUBLIC
    "${VIBERDEN_DYN_FAST}"
    "${CMAKE_CURRENT_SOURCE_DIR}/compat"
    "${VIBERDEN_TP}/xbyak"
)
target_link_libraries(viberden_dynarmic_fast_core PUBLIC viberden_fmt)
target_compile_definitions(viberden_dynarmic_fast_core PUBLIC
    ARCHITECTURE_x86_64=1
    DYNARMIC_ENABLE_CPU_FEATURE_DETECTION=1
    XBYAK_STRICT_CHECK_MEM_REG_SIZE=0
    XBYAK_OLD_DISP_CHECK=1
    XBYAK_NO_OP_NAMES=1
)
if(WIN32)
    target_compile_definitions(viberden_dynarmic_fast_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    target_compile_options(viberden_dynarmic_fast_core PRIVATE /EHsc /GR- /utf-8 /bigobj /MP /W0)
else()
    target_compile_options(viberden_dynarmic_fast_core PRIVATE -fPIC -fno-rtti -w)
endif()

add_library(viberden_dynarmic_fast SHARED dynarmic_bridge.cpp)
target_include_directories(viberden_dynarmic_fast PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_link_libraries(viberden_dynarmic_fast PRIVATE viberden_dynarmic_fast_core)
target_compile_definitions(
    viberden_dynarmic_fast
    PRIVATE
        VIBERDEN_BRIDGE_CXX_COMPILER="${VIBERDEN_CXX_COMPILER_DESC}"
        VIBERDEN_DYNARMIC_FAST=1
)
if(MSVC)
    target_compile_options(viberden_dynarmic_fast PRIVATE /EHsc /GR- /utf-8 /W4)
else()
    target_compile_options(viberden_dynarmic_fast PRIVATE -fno-rtti -Wall -Wextra)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(viberden_dynarmic_fast PRIVATE rt)
endif()

file(
    GENERATE
    OUTPUT "${CMAKE_BINARY_DIR}/artifact_paths_$<CONFIG>.txt"
    CONTENT "SMOKE=$<TARGET_FILE:viberden_dynarmic_smoke>\nSMOKE_BROKEN=$<TARGET_FILE:viberden_dynarmic_smoke_broken>\nBASE=$<TARGET_FILE:viberden_dynarmic_base>\nFAST=$<TARGET_FILE:viberden_dynarmic_fast>\n"
)
