// Actual CUDA losses plus the production-size rollout transpose regression.
#include "../src/pufferl.cu"
#include <vector>

static std::vector<void*> allocations;
template <typename T> static T* managed(size_t count) {
    T* data = NULL;
    assert(cudaMallocManaged((void**)&data, count * sizeof(T)) == cudaSuccess);
    memset(data, 0, count * sizeof(T));
    allocations.push_back(data);
    return data;
}
static double objective(const double* logits, double beta) {
    double sum = 0, loss = 0;
    for (int i = 0; i < 3; i++) sum += exp(logits[i]);
    for (int i = 0; i < 3; i++) {
        double p = exp(logits[i]) / sum;
        loss += beta * p * log(3 * p);
    }
    return loss;
}

static double teacher_objective(const double* logits, const double* q, double beta, double coefficient) {
    double sum = 0, loss = objective(logits, beta);
    for (int i = 0; i < 3; i++) sum += exp(logits[i]);
    for (int i = 0; i < 3; i++) loss += coefficient * q[i] * (log(q[i]) - logits[i] + log(sum));
    return loss;
}

__global__ static void transpose_pattern(precision_t* data, int64_t elements) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) data[i] = from_float((float)(i % 251 - 125));
}

__global__ static void verify_transpose(const precision_t* data, int A, int B, int C,
        unsigned long long* errors) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)A * B * C) return;
    int64_t b = i / ((int64_t)A * C), a = i / C % A, c = i % C;
    int64_t source = (a * B + b) * C + c;
    if (to_float(data[i]) != (float)(source % 251 - 125)) atomicAdd(errors, 1ULL);
}

static void large_rollout_transpose() {
    constexpr int T = 64, B = 8192, C = DC_ACTIONS;
    constexpr int64_t elements = (int64_t)T * B * C;
    static_assert(elements > INT_MAX, "Regression must cross the signed 32-bit indexing boundary");
    precision_t *source, *destination;
    unsigned long long* errors;
    assert(cudaMalloc(&source, elements * sizeof(precision_t)) == cudaSuccess);
    assert(cudaMalloc(&destination, elements * sizeof(precision_t)) == cudaSuccess);
    assert(cudaMallocManaged(&errors, sizeof(*errors)) == cudaSuccess);
    *errors = 0;
    transpose_pattern<<<grid_size(elements), BLOCK_SIZE>>>(source, elements);
    transpose_102<<<grid_size(elements), BLOCK_SIZE>>>(destination, source, T, B, C);
    verify_transpose<<<grid_size(elements), BLOCK_SIZE>>>(destination, T, B, C, errors);
    assert(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    assert(*errors == 0 && "Production-size action masks were transposed incorrectly");
    cudaFree(errors); cudaFree(destination); cudaFree(source);
    printf("64-bit rollout transpose: all %lld entries verified\n", (long long)elements);
}
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        fprintf(stderr, "SKIP: CUDA device required for entropy test\n"); return 77;
    }
    assert(cudaSetDevice(0) == cudaSuccess);
    constexpr int rows = 3;
    const int legal[3] = {0, 17, 40};
    const double logits[3] = {0, 0.7, -0.5};
    double norm = log(exp(logits[0]) + exp(logits[1]) + exp(logits[2]));
    Prec dec = {.data = managed<precision_t>(rows * (DC_ACTIONS + 1)), .shape = {1, rows, DC_ACTIONS + 1}};
    Prec logstd = {};
    TrainGraph graph = {};
    graph.mb_obs = {.data = managed<precision_t>(rows * OBS_SIZE), .shape = {1, rows, OBS_SIZE}};
    graph.mb_actions = {.data = managed<float>(rows), .shape = {1, rows, 1}};
    graph.mb_logprobs = {.data = managed<precision_t>(rows), .shape = {1, rows}};
    graph.mb_advantages = {.data = managed<precision_t>(rows), .shape = {1, rows}};
    graph.mb_values = {.data = managed<precision_t>(rows), .shape = {1, rows}};
    graph.mb_returns = {.data = managed<precision_t>(rows), .shape = {1, rows}};
    graph.mb_action_mask = {.data = managed<precision_t>(rows * DC_ACTIONS), .shape = {1, rows, DC_ACTIONS}};
    PPOBufs bufs = {};
    bufs.grad_logits.data = managed<float>(rows * DC_ACTIONS);
    bufs.grad_values.data = managed<float>(rows);
    bufs.ppo_partials.data = managed<float>(LOSS_N);
    bufs.ent_coef = managed<float>(1);
    float* losses = managed<float>(NUM_LOSSES);
    int* sizes = managed<int>(1); sizes[0] = DC_ACTIONS;
    for (int row = 0; row < rows; row++) {
        if (row < 2) for (int a : legal) graph.mb_action_mask.data[row * DC_ACTIONS + a] = from_float(1);
        else {
            graph.mb_actions.data[row] = DC_NOOP;
            graph.mb_action_mask.data[row * DC_ACTIONS + DC_NOOP] = from_float(1);
        }
    }
    cudaStream_t stream;
    assert(cudaStreamCreate(&stream) == cudaSuccess);
    assert(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    ppo_loss_fwd_bwd(dec, logstd, graph, sizes, losses, 0.2f, 0.2f, 0, bufs.ent_coef, bufs, false, stream);
    cudaGraph_t captured;
    cudaGraphExec_t executable;
    assert(cudaStreamEndCapture(stream, &captured) == cudaSuccess);
    assert(cudaGraphInstantiate(&executable, captured, 0) == cudaSuccess);
    for (int epoch : {0, 3, 99}) {
        float beta = puf_power_law_beta(0.08, 0.5, epoch);
        for (int row = 0; row < rows; row++) {
            for (int a = 0; a < DC_ACTIONS; a++) bufs.grad_logits.data[row * DC_ACTIONS + a] = -1e9f;
            if (row < 2) for (int j = 0; j < 3; j++)
                bufs.grad_logits.data[row * DC_ACTIONS + legal[j]] = (float)(logits[j] - norm);
            else bufs.grad_logits.data[row * DC_ACTIONS + DC_NOOP] = 0;
        }
        assert(cudaMemsetAsync(losses, 0, NUM_LOSSES * sizeof(float), stream) == cudaSuccess);
        assert(cudaMemcpyAsync(bufs.ent_coef, &beta, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        assert(cudaGraphLaunch(executable, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
        for (int row = 0; row < 2; row++) for (int j = 0; j < 3; j++) {
            double plus[3] = {logits[0], logits[1], logits[2]}, minus[3] = {logits[0], logits[1], logits[2]};
            plus[j] += 1e-4; minus[j] -= 1e-4;
            double expected = (objective(plus, beta) - objective(minus, beta)) / (2e-4 * rows);
            assert(fabs(bufs.grad_logits.data[row * DC_ACTIONS + legal[j]] - expected) < 1e-6);
        }
        assert(fabs(losses[LOSS_TOTAL] - objective(logits, beta) * 2 / rows) < 1e-6);
        for (int row = 0; row < rows; row++) for (int a = 0; a < DC_ACTIONS; a++) {
            float value = bufs.grad_logits.data[row * DC_ACTIONS + a];
            assert(isfinite(value));
            if (row == 2 || to_float(graph.mb_action_mask.data[row * DC_ACTIONS + a]) == 0) assert(value == 0);
        }
    }
    cudaGraphExecDestroy(executable); cudaGraphDestroy(captured); cudaStreamDestroy(stream);

    // Distinct targets in the two active rows detect misaligned targets. A large
    // illegal teacher logit must never receive probability or student gradient.
    Prec teacher_dec = {.data = managed<precision_t>(rows * (DC_ACTIONS + 1)), .shape = {rows, DC_ACTIONS + 1}};
    graph.mb_teacher_probs = {.data = managed<precision_t>(rows * DC_ACTIONS), .shape = {1, rows, DC_ACTIONS}};
    bufs.teacher_coef = managed<float>(1);
    for (int i = 0; i < rows * (DC_ACTIONS + 1); i++) teacher_dec.data[i] = from_float(10000);
    const double desired[2][3] = {{0.7, 0.2, 0.1}, {0.1, 0.2, 0.7}};
    for (int row = 0; row < 2; row++) for (int j = 0; j < 3; j++)
        teacher_dec.data[row * (DC_ACTIONS + 1) + legal[j]] = from_float(log(desired[row][j]));
    teacher_probabilities<<<rows, 256>>>(teacher_dec.data, graph.mb_action_mask.data,
        graph.mb_teacher_probs.data, DC_ACTIONS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    double targets[2][3];
    for (int row = 0; row < 2; row++) {
        double total = 0;
        for (int j = 0; j < 3; j++) total += to_float(graph.mb_teacher_probs.data[row * DC_ACTIONS + legal[j]]);
        for (int j = 0; j < 3; j++) {
            targets[row][j] = to_float(graph.mb_teacher_probs.data[row * DC_ACTIONS + legal[j]]) / total;
            assert(fabs(targets[row][j] - desired[row][j]) < 0.003);
        }
    }
    for (int row = 0; row < rows; row++) for (int a = 0; a < DC_ACTIONS; a++)
        if (to_float(graph.mb_action_mask.data[row * DC_ACTIONS + a]) == 0)
            assert(to_float(graph.mb_teacher_probs.data[row * DC_ACTIONS + a]) == 0);
    assert(to_float(graph.mb_teacher_probs.data[2 * DC_ACTIONS + DC_NOOP]) == 1);
    assert(cudaStreamCreate(&stream) == cudaSuccess);
    assert(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    ppo_loss_fwd_bwd(dec, logstd, graph, sizes, losses, 0.2f, 0.2f, 0, bufs.ent_coef, bufs, false, stream);
    assert(cudaStreamEndCapture(stream, &captured) == cudaSuccess);
    assert(cudaGraphInstantiate(&executable, captured, 0) == cudaSuccess);
    for (int epoch : {-1, 0, 4, 99}) {
        float beta = 0.03f;
        float coefficient = epoch < 0 ? 0 : puf_power_law_beta(1.3, 0.8, epoch);
        for (int row = 0; row < rows; row++) {
            for (int a = 0; a < DC_ACTIONS; a++) bufs.grad_logits.data[row * DC_ACTIONS + a] = -1e9f;
            if (row < 2) for (int j = 0; j < 3; j++)
                bufs.grad_logits.data[row * DC_ACTIONS + legal[j]] = logits[j] - norm;
            else bufs.grad_logits.data[row * DC_ACTIONS + DC_NOOP] = 0;
        }
        assert(cudaMemsetAsync(losses, 0, NUM_LOSSES * sizeof(float), stream) == cudaSuccess);
        assert(cudaMemcpyAsync(bufs.ent_coef, &beta, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        assert(cudaMemcpyAsync(bufs.teacher_coef, &coefficient, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        assert(cudaGraphLaunch(executable, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
        double expected_loss = 0, expected_kl = 0;
        for (int row = 0; row < 2; row++) {
            expected_loss += teacher_objective(logits, targets[row], beta, coefficient) / rows;
            expected_kl += teacher_objective(logits, targets[row], 0, 1) / rows;
            for (int j = 0; j < 3; j++) {
                double plus[3] = {logits[0], logits[1], logits[2]}, minus[3] = {logits[0], logits[1], logits[2]};
                plus[j] += 1e-4; minus[j] -= 1e-4;
                double expected = (teacher_objective(plus, targets[row], beta, coefficient)
                    - teacher_objective(minus, targets[row], beta, coefficient)) / (2e-4 * rows);
                assert(fabs(bufs.grad_logits.data[row * DC_ACTIONS + legal[j]] - expected) < 2e-6);
            }
        }
        assert(fabs(losses[LOSS_TOTAL] - expected_loss) < 2e-6);
        assert(fabs(losses[LOSS_TEACHER_KL] - expected_kl) < 2e-6);
        for (int row = 0; row < rows; row++) for (int a = 0; a < DC_ACTIONS; a++) {
            float value = bufs.grad_logits.data[row * DC_ACTIONS + a];
            assert(isfinite(value));
            if (row == 2 || to_float(graph.mb_action_mask.data[row * DC_ACTIONS + a]) == 0) assert(value == 0);
        }
    }
    cudaGraphExecDestroy(executable); cudaGraphDestroy(captured); cudaStreamDestroy(stream);
    for (void* p : allocations) cudaFree(p);
    large_rollout_transpose();
    puts("CUDA entropy/teacher KL: schedules, graph updates, finite differences, masks and NOOP passed");
}
