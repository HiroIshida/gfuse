execute_process(COMMAND "${TEST_PROGRAM}" --assembly
    OUTPUT_FILE "${OUTPUT_DIR}/assembler.s" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${LLVM_MC}" -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj
    "${OUTPUT_DIR}/assembler.s" -o "${OUTPUT_DIR}/assembler.o" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${LLVM_OBJCOPY}" --dump-section .text=${OUTPUT_DIR}/llvm.bin
    "${OUTPUT_DIR}/assembler.o" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${TEST_PROGRAM}" --binary
    OUTPUT_FILE "${OUTPUT_DIR}/native.bin" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files
    "${OUTPUT_DIR}/llvm.bin" "${OUTPUT_DIR}/native.bin" COMMAND_ERROR_IS_FATAL ANY)
