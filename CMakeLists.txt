cmake_minimum_required(VERSION 3.20)
project(gfuse LANGUAGES CXX)

add_library(gfuse gfuse/compiler.cpp gfuse/gfx1201.cpp gfuse/assembler.cpp)
add_library(gfuse::gfuse ALIAS gfuse)
target_compile_features(gfuse PUBLIC cxx_std_20)
target_include_directories(gfuse PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(gfuse PROPERTIES CXX_EXTENSIONS OFF)

option(GFUSE_BUILD_PYTHON "Build the Python bindings" OFF)
if(GFUSE_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    find_package(nanobind CONFIG REQUIRED)
    set_target_properties(gfuse PROPERTIES POSITION_INDEPENDENT_CODE ON)
    nanobind_add_module(_core src/bindings.cpp)
    target_link_libraries(_core PRIVATE gfuse::gfuse)
    install(TARGETS _core LIBRARY DESTINATION gfuse)
endif()

add_executable(gfuse_assembler_example example/assembler.cpp)
target_link_libraries(gfuse_assembler_example PRIVATE gfuse::gfuse)

include(CTest)
if(BUILD_TESTING)
    add_executable(gfuse_test tests/compiler_test.cpp)
    target_link_libraries(gfuse_test PRIVATE gfuse::gfuse)
    add_test(NAME gfuse.compiler COMMAND gfuse_test)

    add_executable(gfuse_assembler_test tests/assembler/assembler_test.cpp)
    target_link_libraries(gfuse_assembler_test PRIVATE gfuse::gfuse)
    add_test(NAME gfuse.assembler COMMAND gfuse_assembler_test)

    find_program(GFUSE_LLVM_MC llvm-mc HINTS /opt/rocm/llvm/bin)
    if(GFUSE_LLVM_MC)
        add_test(NAME gfuse.assembly COMMAND ${CMAKE_COMMAND}
            -DTEST_PROGRAM=$<TARGET_FILE:gfuse_test>
            -DLLVM_MC=${GFUSE_LLVM_MC}
            -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/assembler/assemble.cmake)
    endif()
    find_program(GFUSE_LLVM_OBJCOPY llvm-objcopy HINTS /opt/rocm/llvm/bin)
    if(GFUSE_LLVM_MC AND GFUSE_LLVM_OBJCOPY)
        add_test(NAME gfuse.encoding COMMAND ${CMAKE_COMMAND}
            -DTEST_PROGRAM=$<TARGET_FILE:gfuse_assembler_test>
            -DLLVM_MC=${GFUSE_LLVM_MC}
            -DLLVM_OBJCOPY=${GFUSE_LLVM_OBJCOPY}
            -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/assembler/compare_encoding.cmake)
        add_test(NAME gfuse.spill_encoding COMMAND ${CMAKE_COMMAND}
            -DTEST_PROGRAM=$<TARGET_FILE:gfuse_test>
            -DLLVM_MC=${GFUSE_LLVM_MC}
            -DLLVM_OBJCOPY=${GFUSE_LLVM_OBJCOPY}
            -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/assembler/compare_spill.cmake)
    endif()
endif()
