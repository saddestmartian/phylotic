#if OPTC_NVFP4_CODEC_HW_E2M1
    asm("{ .reg .b8 __c_b0, __c_b1, __c_b2, __c_b3;\n"
        "  mov.b32 {__c_b0, __c_b1, __c_b2, __c_b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __c_b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __c_b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, __c_b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, __c_b3; }\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
        : "r"(w32));
#else
    e2m1x8_to_fp16x8_u32_prmt(w32, out);
#endif
}
