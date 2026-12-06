# The native encoding of a program with spills must match what llvm-mc makes of its assembly.
execute_process(COMMAND "${TEST_PROGRAM}" --spill-assembly
    OUTPUT_FILE "${OUTPUT_DIR}/spill.s" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${LLVM_MC}"
    -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj
    "${OUTPUT_DIR}/spill.s" -o "${OUTPUT_DIR}/spill.o" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${LLVM_OBJCOPY}" --dump-section .text=${OUTPUT_DIR}/spill_llvm.bin
    "${OUTPUT_DIR}/spill.o" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${TEST_PROGRAM}" --spill-binary
    OUTPUT_FILE "${OUTPUT_DIR}/spill_native.bin" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files
    "${OUTPUT_DIR}/spill_llvm.bin" "${OUTPUT_DIR}/spill_native.bin" COMMAND_ERROR_IS_FATAL ANY)
