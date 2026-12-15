// Standalone, observation-only MIT arena bot. No network or training dependency.
#include "arena_state.h"
#include "../../src/puffercpu.c"
#include <errno.h>
#include <limits.h>

static int read_line(char* line, size_t capacity) {
    if (!fgets(line, (int)capacity, stdin)) return 0;
    if (!strchr(line, '\n') && !feof(stdin)) return -1;
    line[strcspn(line, "\r\n")] = 0;
    return 1;
}

static double number(const char* text) {
    char* end;
    errno = 0;
    double value = strtod(text, &end);
    if (errno || end == text || *end || !isfinite(value)) {
        fprintf(stderr, "Invalid numeric argument\n");
        exit(2);
    }
    return value;
}

static void infer(PufferNet* net, float* observation) {
    linear(net->encoder, observation);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
}

int main(int argc, char** argv) {
    if (argc != 8 && argc != 9) {
        fprintf(stderr, "Usage: bot WEIGHTS HIDDEN LAYERS ENTROPY_COEF SAMPLING_TEMPERATURE SEED FORMAT [--check]\n");
        return 2;
    }
    double h = number(argv[2]), l = number(argv[3]), coefficient = number(argv[4]);
    double temperature = number(argv[5]), seed = number(argv[6]);
    if (h < 8 || h > 2048 || h != floor(h) || (int)h % 8 || l < 1 || l > 16 || l != floor(l)
            || coefficient <= 0 || temperature < 0 || seed < 0 || seed > UINT32_MAX
            || seed != floor(seed) || (strcmp(argv[7], "1") && strcmp(argv[7], "2"))) {
        fprintf(stderr, "Invalid policy configuration\n");
        return 2;
    }
    int hidden = (int)h, layers = (int)l, legacy = !strcmp(argv[7], "1");
    int input_size = legacy ? DC_LEGACY_OBS_SIZE : DC_OBS_SIZE;
    size_t count = (size_t)hidden * input_size + (size_t)(DC_ACTIONS + 1) * hidden
        + (size_t)layers * 3 * hidden * hidden;
    struct stat st;
    if (stat(argv[1], &st) || st.st_size != (off_t)(count * sizeof(float))) {
        fprintf(stderr, "Weight file size does not match the model contract\n");
        return 2;
    }
    Weights* weights = load_weights(argv[1]);
    if (!weights) return 2;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(weights->data[i])) { fprintf(stderr, "Nonfinite model weights\n"); free(weights); return 2; }
    }
    int sizes[1] = {DC_ACTIONS};
    PufferNet* net = make_puffernet(weights, 1, input_size, hidden, layers, sizes, 1);
    float observation[DC_LEGACY_OBS_SIZE];
    uint64_t rng = (uint64_t)seed;
    if (argc == 9) {
        if (strcmp(argv[8], "--check")) return 2;
        memset(observation, 0, sizeof(observation));
        observation[DC_CONSTANT_FEATURE] = 1;
        observation[DC_LOG_COEF_FEATURE] = logf((float)coefficient);
        observation[DC_COEF_FEATURE] = (float)coefficient;
        infer(net, observation);
        for (int i = 0; i < DC_ACTIONS + 1; i++) if (!isfinite(net->decoder->output[i])) return 2;
        printf("policy_ok weights=%zu hidden=%d layers=%d\n", count, hidden, layers);
        free_puffernet(net);
        free(weights);
        return 0;
    }
    char line[256], color_char, extra;
    double base, increment;
    if (read_line(line, sizeof(line)) != 1 || strcmp(line, "fow")) {
        fprintf(stderr, "Expected fow header\n"); return 2;
    }
    if (read_line(line, sizeof(line)) != 1 || sscanf(line, "%c %lf %lf %c", &color_char, &base, &increment, &extra) != 3
            || (color_char != 'w' && color_char != 'b') || !isfinite(base) || !isfinite(increment)
            || base < 0 || increment < 0) {
        fprintf(stderr, "Invalid color/time-control header\n"); return 2;
    }
    DCArenaState state;
    dc_arena_init(&state, color_char == 'w' ? 1 : -1);
    puts("ready");
    fflush(stdout);
    int status, prompted = -1;
    while ((status = read_line(line, sizeof(line))) == 1) {
        if (strlen(line) == 64 && strspn(line, "?-PNBRQKpnbrqk") == 64) {
            if (dc_arena_observe(&state, line)) { fprintf(stderr, "Invalid observation history\n"); return 2; }
            if (legacy) dc_encode_view_legacy(line, state.color, state.board.ply, (float)coefficient, observation);
            else dc_encode_view(line, state.color, state.board.ply, 0, observation);
            infer(net, observation);
            continue;
        }
        double remaining = number(line);
        if (!state.have_view || remaining < 0 || state.board.turn != state.color || prompted == state.board.ply) {
            fprintf(stderr, "Unexpected clock prompt\n"); return 2;
        }
        DCMove moves[DC_MAX_MOVES];
        int n = dc_moves(&state.board, state.color, moves), chosen = 0;
        if (n <= 0) { fprintf(stderr, "No legal move at clock prompt\n"); return 2; }
        double max_score = -INFINITY, probs[DC_MAX_MOVES], sum = 0;
        for (int i = 0; i < n; i++) {
            double value = net->decoder->output[dc_action(moves[i], state.color)];
            if (!isfinite(value)) { fprintf(stderr, "Nonfinite policy output\n"); return 2; }
            probs[i] = value;
            if (value > max_score) { max_score = value; chosen = i; }
        }
        if (temperature > 0) {
            for (int i = 0; i < n; i++) { probs[i] = exp((probs[i] - max_score) / temperature); sum += probs[i]; }
            double sample = (double)(dc_random(&rng) >> 11) * 0x1.0p-53 * sum;
            chosen = n - 1;
            for (int i = 0; i < n; i++) { sample -= probs[i]; if (sample < 0) { chosen = i; break; } }
        }
        char uci[6];
        dc_uci(moves[chosen], uci);
        dc_arena_record_move(&state, moves[chosen]);
        prompted = state.board.ply;
        printf("move %s\n", uci);
        fflush(stdout);
    }
    free_puffernet(net);
    free(weights);
    return status < 0 ? 2 : 0;
}
