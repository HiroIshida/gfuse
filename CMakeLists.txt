cmake_minimum_required(VERSION 3.20)
project(gfuse LANGUAGES CXX)

add_library(gfuse gfuse/compiler.cpp gfuse/gfx1201.cpp)
add_library(gfuse::gfuse ALIAS gfuse)
target_compile_features(gfuse PUBLIC cxx_std_20)
target_include_directories(gfuse PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(gfuse PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
if(BUILD_TESTING)
    add_executable(gfuse_test tests/compiler_test.cpp)
    target_link_libraries(gfuse_test PRIVATE gfuse::gfuse)
    add_test(NAME gfuse.compiler COMMAND gfuse_test)

    find_program(GFUSE_LLVM_MC llvm-mc HINTS /opt/rocm/llvm/bin)
    if(GFUSE_LLVM_MC)
        add_test(NAME gfuse.assembly COMMAND ${CMAKE_COMMAND}
            -DTEST_PROGRAM=$<TARGET_FILE:gfuse_test>
            -DLLVM_MC=${GFUSE_LLVM_MC}
            -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/assemble.cmake)
    endif()
endif()
