// Time the exact portable arena inference code on one CPU thread.
#define main darkchess_arena_main
#include "../ocean/darkchess/arena.c"
#undef main
#include <sys/resource.h>

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int compare_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int hidden = atoi(argv[2]), layers = atoi(argv[3]), iterations = atoi(argv[4]);
    if (hidden < 8 || hidden % 8 || layers < 1 || iterations < 100) return 2;
    double start = seconds();
    Weights* weights = load_weights(argv[1]);
    if (!weights) return 2;
    int sizes[] = {DC_ACTIONS};
    PufferNet* net = make_puffernet(weights, 1, DC_OBS_SIZE, hidden, layers, sizes, 1);
    float observations[DC_OBS_SIZE] = {0};
    for (int square = 0; square < 64; square++) observations[square*14 + square%14] = 1;
    observations[DC_CONSTANT_FEATURE] = 1;
    double initialization = seconds() - start;
    for (int i = 0; i < 16; i++) infer(net, observations);
    double* samples = calloc(iterations, sizeof(double));
    double total = 0;
    for (int i = 0; i < iterations; i++) {
        observations[896] = (i % 1000) / 1000.0f;
        double t = seconds();
        infer(net, observations);
        samples[i] = seconds() - t;
        total += samples[i];
    }
    for (int i = 0; i < DC_ACTIONS+1; i++) if (!isfinite(net->decoder->output[i])) return 3;
    qsort(samples, iterations, sizeof(double), compare_double);
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    printf("{\"hidden\":%d,\"layers\":%d,\"iterations\":%d,\"initialization_ms\":%.6f,"
        "\"mean_ms\":%.6f,\"p95_ms\":%.6f,\"p99_ms\":%.6f,\"max_ms\":%.6f,\"max_rss_kib\":%ld}\n",
        hidden,layers,iterations,1000*initialization,1000*total/iterations,
        1000*samples[(int)(iterations*0.95)],1000*samples[(int)(iterations*0.99)],
        1000*samples[iterations-1],usage.ru_maxrss);
    free(samples);
    free_puffernet(net);
    free(weights);
    return 0;
}
