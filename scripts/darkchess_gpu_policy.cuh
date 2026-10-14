#pragma once
// Batched FP32 inference for exported PufferNet policies. This preserves each
// archive's original width, depth and 899/901-input encoding.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void dc_cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA evaluation: %s\n", cudaGetErrorString(status));
        exit(2);
    }
}

static void dc_blas_check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS evaluation failed: %d\n", (int)status);
        exit(2);
    }
}

__global__ static void dc_gpu_mingru(const float* combined, const float* input,
        float* state, float* output, int hidden, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int b = i / hidden, h = i % hidden;
    const float* c = combined + b * 3 * hidden;
    float gate = 1.0f / (1.0f + expf(-c[hidden + h]));
    float proposed = c[h] >= 0 ? c[h] + 0.5f : 1.0f / (1.0f + expf(-c[h]));
    float next = state[i] + gate * (proposed - state[i]);
    float highway = 1.0f / (1.0f + expf(-c[2 * hidden + h]));
    output[i] = highway * next + (1.0f - highway) * input[i];
    state[i] = next;
}

class DCGpuPolicy {
    cublasHandle_t blas;
    float *weights = nullptr, *input = nullptr, *encoded = nullptr;
    float *projected = nullptr, *carry = nullptr, *output = nullptr, *logits = nullptr;
    float *decoder = nullptr, *recurrent = nullptr;

    static void allocate(float** ptr, size_t count) {
        dc_cuda_check(cudaMalloc(ptr, count * sizeof(float)));
    }

    void linear(const float* w, const float* x, float* y, int in, int out) {
        const float one = 1, zero = 0;
        // Row-major W[out,in] and X[batch,in], viewed as column-major.
        dc_blas_check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
            out, batch, in, &one, w, in, x, in, &zero, y, out));
    }

public:
    const int hidden, layers, batch;
    int observations = 0;
    std::vector<float> host_input, host_logits;

    DCGpuPolicy(const char* path, int h, int l, int b) : hidden(h), layers(l), batch(b) {
        if (h < 8 || h > 2048 || h % 8 || l < 1 || l > 16 || b < 1 || b > 512) {
            fprintf(stderr, "Invalid GPU policy dimensions\n"); exit(2);
        }
        FILE* file = fopen(path, "rb");
        if (!file) { perror(path); exit(2); }
        if (fseek(file, 0, SEEK_END)) { perror(path); exit(2); }
        long bytes = ftell(file);
        rewind(file);
        size_t tail = (size_t)(DC_ACTIONS + 1) * h + (size_t)l * 3 * h * h;
        for (int size : {DC_OBS_SIZE, DC_LEGACY_OBS_SIZE})
            if (bytes == (long)(((size_t)size * h + tail) * sizeof(float))) observations = size;
        if (!observations) { fprintf(stderr, "Incorrect policy file size: %s\n", path); exit(2); }
        size_t count = (size_t)bytes / sizeof(float);
        std::vector<float> host_weights(count);
        if (fread(host_weights.data(), sizeof(float), count, file) != count) {
            fprintf(stderr, "Incomplete policy: %s\n", path); exit(2);
        }
        fclose(file);
        for (float w : host_weights) if (!std::isfinite(w)) {
            fprintf(stderr, "Nonfinite policy weights: %s\n", path); exit(2);
        }
        allocate(&weights, count);
        dc_cuda_check(cudaMemcpy(weights, host_weights.data(), bytes, cudaMemcpyHostToDevice));
        decoder = weights + (size_t)h * observations;
        recurrent = decoder + (size_t)(DC_ACTIONS + 1) * h;
        allocate(&input, (size_t)b * observations);
        allocate(&encoded, (size_t)b * h);
        allocate(&projected, (size_t)b * 3 * h);
        allocate(&carry, (size_t)l * b * h);
        allocate(&output, (size_t)b * h);
        allocate(&logits, (size_t)b * (DC_ACTIONS + 1));
        host_input.resize((size_t)b * observations);
        host_logits.resize((size_t)b * (DC_ACTIONS + 1));
        dc_blas_check(cublasCreate(&blas));
        // Disable TF32 and reduced-precision math: compare exported FP32 policies.
        dc_blas_check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
        reset();
    }

    DCGpuPolicy(const DCGpuPolicy&) = delete;
    DCGpuPolicy& operator=(const DCGpuPolicy&) = delete;

    void reset() { dc_cuda_check(cudaMemset(carry, 0, (size_t)layers * batch * hidden * sizeof(float))); }

    void forward() {
        dc_cuda_check(cudaMemcpy(input, host_input.data(), host_input.size() * sizeof(float), cudaMemcpyHostToDevice));
        linear(weights, input, encoded, observations, hidden);
        const float* x = encoded;
        for (int layer = 0; layer < layers; layer++) {
            linear(recurrent + (size_t)layer * 3 * hidden * hidden, x, projected, hidden, 3 * hidden);
            int count = batch * hidden;
            dc_gpu_mingru<<<(count + 255) / 256, 256>>>(projected, x,
                carry + (size_t)layer * count, output, hidden, count);
            dc_cuda_check(cudaGetLastError());
            x = output;
        }
        linear(decoder, x, logits, hidden, DC_ACTIONS + 1);
        dc_cuda_check(cudaMemcpy(host_logits.data(), logits, host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }

    // Optional diagnostic readback. True-board labels never enter this method
    // or forward(); it exposes only the final recurrent policy features.
    std::vector<float> features() const {
        std::vector<float> host((size_t)batch * hidden);
        dc_cuda_check(cudaMemcpy(host.data(), output, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return host;
    }

    ~DCGpuPolicy() {
        cublasDestroy(blas);
        cudaFree(logits); cudaFree(output); cudaFree(carry); cudaFree(projected);
        cudaFree(encoded); cudaFree(input); cudaFree(weights);
    }
};
