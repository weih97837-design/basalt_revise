// tests/models/qwen4exp/cli/kv_batch_test.cpp - which --kv formats run their slots' rows in shared windows (the rest take turns)
#include "models/qwen4exp/cli/kv_batch.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::cli::kv_has_batch_kernels;
    check(kv_has_batch_kernels("int8", 0), "int8 runs shared windows");
    check(kv_has_batch_kernels("int8", 1024), "a resident-budget int8 runs shared windows");
    check(kv_has_batch_kernels("fp16", 0), "a resident fp16 runs shared windows");
    check(!kv_has_batch_kernels("fp16", 1024), "a streamed fp16 takes turns");
    check(kv_has_batch_kernels("k8v5", 0), "k8v5 runs shared windows");
    check(kv_has_batch_kernels("k8v5", 1024), "a resident-budget k8v5 runs shared windows");
    check(kv_has_batch_kernels("nvfp4", 0), "a resident nvfp4 runs shared windows");
    check(!kv_has_batch_kernels("nvfp4", 1024), "a streamed nvfp4 takes turns");
    for (const char* kv : {"q4_0", "k8v4"}) check(!kv_has_batch_kernels(kv, 0), "a format without segment attention takes turns");
    using basalt::models::qwen4exp::cli::kv_accepted;
    using basalt::models::qwen4exp::cli::kv_quark_format;
    check(kv_accepted("quark", false) && kv_accepted("quark", true), "every build takes quark");
    for (const char* kv : {"fp16", "nvfp4", "int8", "q4_0", "k8v4", "k8v5"})
        check(!kv_accepted(kv, false) && kv_accepted(kv, true), "the other formats open in a test build only");
    check(!kv_accepted("c2b", true) && !kv_accepted("c2b", false), "c2b is gone");
    check(kv_quark_format(nullptr) == 0x32 && kv_quark_format("") == 0x32, "QuarkKV is k3v2");
    check(kv_quark_format("k2v2") == 0x22 && kv_quark_format("k4v3") == 0x43, "the measurement widths");
    check(kv_quark_format("k5v2") == -1 && kv_quark_format("c2b") == -1 && kv_quark_format("k3v2x") == -1,
          "anything else is refused");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
