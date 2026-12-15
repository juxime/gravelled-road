#include "../ocean/darkchess/rules.h"
#include "../scripts/darkchess_gpu_policy.cuh"

int main(int argc, char** argv) {
    if (argc != 8) return 2;
    DCGpuPolicy policy(argv[1], atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    int steps = atoi(argv[5]);
    FILE* input = fopen(argv[6], "rb");
    FILE* output = fopen(argv[7], "wb");
    if (!input || !output || steps < 1) return 2;
    for (int t = 0; t < steps; t++) {
        if (t % 7 == 0) policy.reset();
        size_t count = policy.host_input.size();
        if (fread(policy.host_input.data(), sizeof(float), count, input) != count) return 2;
        policy.forward();
        count = policy.host_logits.size();
        if (fwrite(policy.host_logits.data(), sizeof(float), count, output) != count) return 2;
    }
    fclose(input); fclose(output);
    return 0;
}
