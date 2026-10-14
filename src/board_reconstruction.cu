// Darkchess-only auxiliary head. The only input is the policy decoder's saved
// RNN features; board truth is used exclusively as a cross-entropy target.
enum { RECON_CE, RECON_HIDDEN, RECON_PIECES, RECON_TYPE_TP, RECON_OCC_TP,
       RECON_OCC_CORRECT, RECON_OBJECTIVE, RECON_STATS };

struct BoardReconstruction {
    Prec weight, bias, weight_grad, bias_grad;
    Prec logits, logit_grad, hidden_grad;
    Int hidden_count;
    Float stats;
};

static void reconstruction_register(BoardReconstruction* r, Allocator* params,
        Allocator* grads, Allocator* acts, int hidden, int batch) {
    r->weight = {.shape = {DC_RECON_OUTPUTS, hidden}};
    r->bias = {.shape = {DC_RECON_OUTPUTS}};
    r->weight_grad = {.shape = {DC_RECON_OUTPUTS, hidden}};
    r->bias_grad = {.shape = {DC_RECON_OUTPUTS}};
    r->logits = {.shape = {batch, DC_RECON_OUTPUTS}};
    r->logit_grad = {.shape = {batch, DC_RECON_OUTPUTS}};
    r->hidden_grad = {.shape = {batch, hidden}};
    r->hidden_count = {.shape = {1}};
    r->stats = {.shape = {RECON_STATS}};
    // Append params and their grads in exactly the same order. One optimizer,
    // clipping norm and NCCL reduction cover both the policy and auxiliary head.
    alloc_register(params, &r->weight);
    alloc_register(params, &r->bias);
    alloc_register(grads, &r->weight_grad);
    alloc_register(grads, &r->bias_grad);
    alloc_register(acts, &r->logits);
    alloc_register(acts, &r->logit_grad);
    alloc_register(acts, &r->hidden_grad);
    alloc_register(acts, &r->hidden_count);
    alloc_register(acts, &r->stats);
}

__global__ static void reconstruction_count(const unsigned char* targets, int n, int* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int sums[256];
    sums[threadIdx.x] = i < n && targets[i] != DC_RECON_IGNORE;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (threadIdx.x < k) sums[threadIdx.x] += sums[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(count, sums[0]);
}

__global__ static void reconstruction_loss(const precision_t* logits, const precision_t* bias,
        const unsigned char* targets, precision_t* grad, const int* count,
        float coefficient, int world_size, int n, float* stats, float* ppo_losses) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float partial[RECON_STATS][256];
    for (int k = 0; k < RECON_STATS; k++) partial[k][tid] = 0;
    if (i < n) {
        int target = targets[i], offset = i * DC_RECON_CLASSES;
        if (target == DC_RECON_IGNORE) {
            for (int c = 0; c < DC_RECON_CLASSES; c++) grad[offset + c] = from_float(0);
        } else {
            assert(target < DC_RECON_CLASSES);
            float z[DC_RECON_CLASSES], maximum = -INFINITY, sum = 0;
            int predicted = 0;
            for (int c = 0; c < DC_RECON_CLASSES; c++) {
                z[c] = to_float(logits[offset + c])
                    + to_float(bias[(i % DC_RECON_SQUARES) * DC_RECON_CLASSES + c]);
                if (z[c] > maximum) { maximum = z[c]; predicted = c; }
            }
            for (int c = 0; c < DC_RECON_CLASSES; c++) sum += expf(z[c] - maximum);
            float loss = logf(sum) + maximum - z[target];
            float scale = coefficient * world_size / max(1, *count);
            for (int c = 0; c < DC_RECON_CLASSES; c++)
                grad[offset + c] = from_float(scale * (expf(z[c] - maximum) / sum - (c == target)));
            int occupied = 1.0f - expf(z[0] - maximum) / sum >= 0.5f;
            partial[RECON_CE][tid] = loss;
            partial[RECON_HIDDEN][tid] = 1;
            partial[RECON_PIECES][tid] = target > 0;
            partial[RECON_TYPE_TP][tid] = target > 0 && predicted == target;
            partial[RECON_OCC_TP][tid] = target > 0 && occupied;
            partial[RECON_OCC_CORRECT][tid] = occupied == (target > 0);
            partial[RECON_OBJECTIVE][tid] = scale * loss;
        }
    }
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (tid < stride)
            for (int k = 0; k < RECON_STATS; k++) partial[k][tid] += partial[k][tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        for (int k = 0; k < RECON_STATS; k++) atomicAdd(stats + k, partial[k][0]);
        if (ppo_losses) atomicAdd(ppo_losses + LOSS_TOTAL, partial[RECON_OBJECTIVE][0]);
    }
}

__global__ static void reconstruction_bias_grad(precision_t* grad, const precision_t* logits_grad, int rows) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= DC_RECON_OUTPUTS) return;
    float sum = 0;
    for (int row = 0; row < rows; row++) sum += to_float(logits_grad[row * DC_RECON_OUTPUTS + c]);
    grad[c] = from_float(sum);
}

__global__ static void reconstruction_transpose(unsigned char* dst, const unsigned char* src,
        int T, int B) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * B * DC_RECON_SQUARES) return;
    int t = i / ((int64_t)B * DC_RECON_SQUARES);
    int b = i / DC_RECON_SQUARES % B, square = i % DC_RECON_SQUARES;
    dst[((int64_t)b * T + t) * DC_RECON_SQUARES + square] = src[i];
}

static Prec reconstruction_backward(BoardReconstruction* r, Prec features,
        const unsigned char* targets, float coefficient, float* losses,
        cudaStream_t stream, ncclComm_t communicator, int world_size) {
    int rows = features.shape[0], n = rows * DC_RECON_SQUARES;
    puf_mm(&features, &r->weight, &r->logits, stream);
    cudaMemsetAsync(r->hidden_count.data, 0, sizeof(int), stream);
    reconstruction_count<<<grid_size(n), 256, 0, stream>>>(targets, n, r->hidden_count.data);
    if (communicator && world_size > 1)
        ncclAllReduce(r->hidden_count.data, r->hidden_count.data, 1, ncclInt,
            ncclSum, communicator, stream);
    reconstruction_loss<<<grid_size(n), 256, 0, stream>>>(r->logits.data, r->bias.data,
        targets, r->logit_grad.data, r->hidden_count.data, coefficient, world_size,
        n, r->stats.data, losses);
    puf_mm_tn(&r->logit_grad, &features, &r->weight_grad, stream);
    reconstruction_bias_grad<<<grid_size(DC_RECON_OUTPUTS), 256, 0, stream>>>(
        r->bias_grad.data, r->logit_grad.data, rows);
    puf_mm_nn(&r->logit_grad, &r->weight, &r->hidden_grad, stream);
    return r->hidden_grad;
}
