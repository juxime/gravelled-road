// Actual CUDA PPO loss: scheduled scalar beta, graph replay, masks and NOOP.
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
    for (void* p : allocations) cudaFree(p);
    puts("CUDA entropy loss: power-law beta, graph updates, finite differences, masks and NOOP passed");
}
