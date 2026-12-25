#ifndef QNN_RUNNER_H
#define QNN_RUNNER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QnnTensorInfo {
    char name[128];
    uint32_t rank;
    uint32_t dims[8];
    uint32_t data_type;
    float scale;
    int32_t offset;
    uint64_t num_elements;
} QnnTensorInfo;

/**
 * Create a QNN HTP context-binary runner.
 * @param context_bin_path Path to compiled QNN context binary (.bin).
 * @param qnn_lib_dir Directory containing libQnnHtp.so and libQnnSystem.so.
 * @param enable_burst Non-zero to request HTP BURST/TURBO performance mode.
 * @return Opaque handle, or NULL on failure.
 */
void* qnn_runner_create(const char* context_bin_path, const char* qnn_lib_dir, int enable_burst);

int qnn_runner_num_inputs(void* handle);
int qnn_runner_num_outputs(void* handle);
int qnn_runner_get_input_info(void* handle, int idx, QnnTensorInfo* info);
int qnn_runner_get_output_info(void* handle, int idx, QnnTensorInfo* info);

/**
 * Execute one inference pass using float32 host arrays.
 * Native quantization/dequantization (fp16, ufixed8/16, sfixed8/16) is handled internally in C++.
 * @return 0 on success, non-zero error code on failure.
 */
int qnn_runner_infer(
    void* handle,
    const float** inputs,
    int num_inputs,
    float** outputs,
    int num_outputs
);

/**
 * Zero-overhead fast path for uint8 quantized image input (skips float32->uint8 encoding).
 * Outputs are still dequantized into caller-provided float32 buffers.
 */
int qnn_runner_infer_u8(
    void* handle,
    const uint8_t** inputs,
    int num_inputs,
    float** outputs,
    int num_outputs
);

void qnn_runner_destroy(void* handle);

#ifdef __cplusplus
}
#endif

#endif // QNN_RUNNER_H
