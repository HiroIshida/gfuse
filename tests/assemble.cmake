execute_process(COMMAND "${TEST_PROGRAM}" --assembly
    OUTPUT_FILE "${OUTPUT_DIR}/test.s" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${LLVM_MC}"
    -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj
    "${OUTPUT_DIR}/test.s" -o "${OUTPUT_DIR}/test.o"
    COMMAND_ERROR_IS_FATAL ANY)
