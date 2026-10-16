// FP32 analytic checks of the exact training kernels and recurrent backward path.
#include "../src/pufferl.cu"
#include <vector>

static void checked_copy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
    assert(cudaMemcpy(dst, src, n, kind) == cudaSuccess);
}

static void test_loss_mask_and_empty_batch() {
    constexpr int rows = 2, squares = rows * 64;
    Allocator params = {}, grads = {}, acts = {};
    BoardReconstruction r = {};
    reconstruction_register(&r, &params, &grads, &acts, 8, rows);
    Byte labels = {.shape = {rows, 64}};
    alloc_register(&acts, &labels);
    alloc_create(&params); alloc_create(&grads); alloc_create(&acts);
    std::vector<unsigned char> targets(squares, DC_RECON_IGNORE);
    targets[0] = 0; targets[1] = 6;
    checked_copy(labels.data, targets.data(), targets.size(), cudaMemcpyHostToDevice);
    reconstruction_count<<<grid_size(squares), 256>>>(labels.data, squares, r.hidden_count.data);
    reconstruction_loss<<<grid_size(squares), 256>>>(r.logits.data, r.bias.data, labels.data,
        r.logit_grad.data, r.hidden_count.data, 0.3f, 1, squares, r.stats.data, nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> gradient(rows * DC_RECON_OUTPUTS);
    float stats[RECON_STATS];
    checked_copy(gradient.data(), r.logit_grad.data, gradient.size() * sizeof(float), cudaMemcpyDeviceToHost);
    checked_copy(stats, r.stats.data, sizeof(stats), cudaMemcpyDeviceToHost);
    assert(fabs(stats[RECON_CE] - 2 * logf(7)) < 1e-6);
    assert(stats[RECON_HIDDEN] == 2 && stats[RECON_PIECES] == 1);
    assert(stats[RECON_TYPE_TP] == 0 && stats[RECON_OCC_TP] == 1 && stats[RECON_OCC_CORRECT] == 1);
    for (int i = 0; i < squares; i++) for (int c = 0; c < 7; c++) {
        float expected = i < 2 ? 0.15f * (1.0f / 7 - (c == targets[i])) : 0;
        assert(fabsf(gradient[i * 7 + c] - expected) < 1e-7);
    }
    std::fill(targets.begin(), targets.end(), DC_RECON_IGNORE);
    checked_copy(labels.data, targets.data(), targets.size(), cudaMemcpyHostToDevice);
    cudaMemset(r.hidden_count.data, 0, sizeof(int)); cudaMemset(r.stats.data, 0, sizeof(stats));
    reconstruction_count<<<grid_size(squares), 256>>>(labels.data, squares, r.hidden_count.data);
    reconstruction_loss<<<grid_size(squares), 256>>>(r.logits.data, r.bias.data, labels.data,
        r.logit_grad.data, r.hidden_count.data, 0.3f, 1, squares, r.stats.data, nullptr);
    checked_copy(stats, r.stats.data, sizeof(stats), cudaMemcpyDeviceToHost);
    checked_copy(gradient.data(), r.logit_grad.data, gradient.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (float s : stats) assert(s == 0);
    for (float g : gradient) assert(g == 0 && std::isfinite(g));
    cudaFree(params.mem); cudaFree(grads.mem); cudaFree(acts.mem);
}

static void test_recurrent_gradient_and_boundaries() {
    constexpr int H = 8, T = 4, B = 1, M = B * T;
    Allocator params = {}, grads = {}, acts = {};
    Arch arch = build_arch(DC_OBS_SIZE, H, 1, DC_ACTIONS, false, T);
    Weights weights = weights_create(&arch, &params);
    Activations a = arch_reg_train(&arch, weights, &acts, &grads, M);
    BoardReconstruction r = {};
    reconstruction_register(&r, &params, &grads, &acts, H, M);
    Prec obs = {.shape = {B, T, DC_OBS_SIZE}}, state = {.shape = {1, B, H}}, terminals = {.shape = {B, T}};
    Byte labels = {.shape = {M, 64}};
    Float pg = {.shape = {B, T, DC_ACTIONS}}, vg = {.shape = {B, T}};
    alloc_register(&acts, &obs); alloc_register(&acts, &state); alloc_register(&acts, &terminals);
    alloc_register(&acts, &labels); alloc_register(&acts, &pg); alloc_register(&acts, &vg);
    alloc_create(&params); alloc_create(&grads); alloc_create(&acts);
    ulong seed = 73;
    weights_init(&arch, weights, &seed, 0);
    puf_kaiming_init(&r.weight, 1.0f, seed++, 0);
    std::vector<float> inputs(M * DC_OBS_SIZE, 0), terminal(M, 0);
    inputs[0] = 1;  // Only the FIRST observation depends on encoder weights.
    std::vector<unsigned char> targets(M * 64, DC_RECON_IGNORE);
    targets[(T - 1) * 64] = DC_KING; // Supervise only the LAST timestep.
    checked_copy(obs.data, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice);
    checked_copy(labels.data, targets.data(), targets.size(), cudaMemcpyHostToDevice);
    auto forward = [&](float lambda) {
        cudaMemset(state.data, 0, B * H * sizeof(float));
        cudaMemset(r.stats.data, 0, RECON_STATS * sizeof(float));
        Prec flat = {.data = obs.data, .shape = {M, DC_OBS_SIZE}};
        Prec enc = arch.encoder.forward(weights.encoder, a.encoder, flat, 0);
        enc.shape[0] = B; enc.shape[1] = T; enc.shape[2] = H;
        Prec hidden = arch.network.forward_train(weights.network, enc, state, terminals, a.network, 0, 0);
        flat = {.data = hidden.data, .shape = {M, H}};
        arch.decoder.forward(weights.decoder, a.decoder, flat, 0);
        reconstruction_backward(&r, ((DecoderActivations*)a.decoder)->saved_input,
            labels.data, lambda, nullptr, 0, nullptr, 1);
        float stats[RECON_STATS];
        checked_copy(stats, r.stats.data, sizeof(stats), cudaMemcpyDeviceToHost);
        return lambda * stats[RECON_CE] / fmaxf(1, stats[RECON_HIDDEN]);
    };
    auto backward = [&]() {
        Float zero = {};
        arch_backward(&arch, weights, a, pg, zero, vg, 0, r.hidden_grad);
        assert(cudaDeviceSynchronize() == cudaSuccess);
    };
    forward(0.4f); backward();
    EncoderActivations* ea = (EncoderActivations*)a.encoder;
    MinGRUActivations* ma = (MinGRUActivations*)a.network;
    std::vector<float> encoder_gradient(H * DC_OBS_SIZE), rnn_gradient(3 * H * H);
    checked_copy(encoder_gradient.data(), ea->wgrad_scratch.data, encoder_gradient.size() * sizeof(float), cudaMemcpyDeviceToHost);
    checked_copy(rnn_gradient.data(), ma->wgrad_scratch[0].data, rnn_gradient.size() * sizeof(float), cudaMemcpyDeviceToHost);
    int largest = 0;
    for (int i = 0; i < (int)encoder_gradient.size(); i++)
        if (fabs(encoder_gradient[i]) > fabs(encoder_gradient[largest])) largest = i;
    float analytic = encoder_gradient[largest], norm = 0;
    for (float x : rnn_gradient) norm += fabs(x);
    assert(fabs(analytic) > 1e-6 && norm > 1e-6 && "Auxiliary loss did not reach shared recurrent encoder");
    EncoderWeights* ew = (EncoderWeights*)weights.encoder;
    float original;
    checked_copy(&original, ew->weight.data + largest, sizeof(float), cudaMemcpyDeviceToHost);
    const float epsilon = 0.002f;
    float perturbed = original + epsilon;
    checked_copy(ew->weight.data + largest, &perturbed, sizeof(float), cudaMemcpyHostToDevice);
    float plus = forward(0.4f);
    perturbed = original - epsilon;
    checked_copy(ew->weight.data + largest, &perturbed, sizeof(float), cudaMemcpyHostToDevice);
    float minus = forward(0.4f);
    checked_copy(ew->weight.data + largest, &original, sizeof(float), cudaMemcpyHostToDevice);
    float numeric = (plus - minus) / (2 * epsilon);
    assert(fabs(analytic - numeric) < fmaxf(0.0001f, fabs(analytic) * 0.03f));
    forward(0); backward();
    checked_copy(encoder_gradient.data(), ea->wgrad_scratch.data, encoder_gradient.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (float x : encoder_gradient) assert(x == 0 && "lambda=0 changed PPO gradients");
    // A terminal before the supervised frame must cut the earlier gradient.
    terminal[2] = 1;
    checked_copy(terminals.data, terminal.data(), terminal.size() * sizeof(float), cudaMemcpyHostToDevice);
    forward(0.4f); backward();
    checked_copy(encoder_gradient.data(), ea->wgrad_scratch.data, encoder_gradient.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (float x : encoder_gradient) assert(fabs(x) < 1e-8 && "Gradient crossed an episode boundary");
    puts("Auxiliary-only loss reaches the encoder THROUGH recurrent time; finite differences, lambda=0 and terminal boundaries passed");
}

static void test_async_target_slots_and_carry() {
    Ini ini = {};
    puf_ini_load_env(&ini, "darkchess", 0, nullptr);
    const char* overrides[][2] = {
        {"auxiliary.board_reconstruction", "1"}, {"train.reconstruction_lambda", "0.1"},
        {"base.async", "1"}, {"base.cudagraphs", "1"},
        {"env.num_agents", "1"}, {"env.num_bots", "1"}, {"env.bot_policy", "1"},
        {"selfplay.enabled", "0"}, {"vec.num_policies", "1"}, {"vec.hist_policy_percent", "0"},
        {"vec.total_agents", "128"}, {"vec.num_threads", "2"},
        {"policy.hidden_size", "64"}, {"policy.num_layers", "1"},
        {"train.horizon", "8"}, {"train.minibatch_size", "256"}};
    for (auto& item : overrides) puf_ini_put(&ini, item[0], item[1]);
    TrainContext context = {.rank = 0, .world_size = 1, .gpu_id = 0, .artifact_owner = 1};
    PuffeRL* p = create_pufferl(&ini, &context);
    constexpr int elements = 8 * 128 * 64;
    std::vector<unsigned char> first(elements), unchanged(elements), second(elements);
    for (int slot = 0; slot < 2; slot++) {
        double start = rollout_start(p, slot);
        rollout_finish(p, start);
        RolloutBuf view = rollout_time_view(&p->rollouts, slot * 8, 8);
        auto& targets = slot ? second : first;
        checked_copy(targets.data(), view.auxiliary_targets.data, elements, cudaMemcpyDeviceToHost);
        std::vector<float> observations(8 * 128 * DC_OBS_SIZE);
        checked_copy(observations.data(), view.observations.data, observations.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int sample = 0; sample < 8 * 128; sample++) for (int square = 0; square < 64; square++) {
            int target = targets[sample * 64 + square];
            bool hidden = observations[sample * DC_OBS_SIZE + square * 14 + 13] > 0.5f;
            assert(hidden == (target != DC_RECON_IGNORE));
            assert(target == DC_RECON_IGNORE || target < DC_RECON_CLASSES);
        }
    }
    checked_copy(unchanged.data(), p->rollouts.auxiliary_targets.data, elements, cudaMemcpyDeviceToHost);
    assert(first == unchanged && first != second && "Async target slots overlap or do not advance");
    std::vector<float> carry(128 * 64);
    checked_copy(carry.data(), p->rollouts.initial_states.data + 128 * 64,
        carry.size() * sizeof(float), cudaMemcpyDeviceToHost);
    bool nonzero = false;
    for (float x : carry) nonzero |= x != 0;
    assert(nonzero && "Recurrent state was lost between rollout slots");
    close_pufferl(p);
    puts("Async target/observation alignment, slot isolation and recurrent carry passed");
}


static void test_hybrid_sparring_layout_and_recurrent_carry() {
    Ini ini = {};
    puf_ini_load_env(&ini,"darkchess",0,nullptr);
    const char* options[][2]={
        {"auxiliary.board_reconstruction","0"},{"base.async","0"},{"base.cudagraphs","1"},
        {"env.num_agents","2"},{"env.num_bots","0"},{"env.bot_policy","3"},
        {"env.engine_move_probability","0"},{"env.engine_neural_fallback","1"},
        {"env.random_opponent_percent","0.2"},
        {"selfplay.enabled","0"},{"vec.num_policies","10"},{"vec.hist_policy_percent","1"},
        {"vec.league_layout","1"},{"vec.engine_sparring_share","0.2"},{"vec.engine_opening_share","0.1"},{"vec.engine_opening_moves","7"},
        {"vec.total_agents","512"},{"vec.num_buffers","2"},{"vec.num_threads","2"},
        {"vec.hist_policy_hidden_size","64"},{"vec.hist_policy_num_layers","1"},
        {"policy.hidden_size","64"},{"policy.num_layers","1"},
        {"train.horizon","8"},{"train.minibatch_size","256"}};
    for(auto& item:options)puf_ini_put(&ini,item[0],item[1]);
    TrainContext context={.rank=0,.world_size=1,.gpu_id=0,.artifact_owner=1};
    PuffeRL* p=create_pufferl(&ini,&context);
    assert(p->num_policies==10);
    assert(p->vec->policy_layout[1]==128);
    assert(p->vec->policy_layout[10]-p->vec->policy_layout[9]==26);
    int opening_count=0,neural_count=0;
    for(int e=0;e<p->vec->size;e++) {
        Env* env=&p->vec->envs[e];
        bool sparring=env->agents[1].policy==9;
        opening_count+=env->engine_opening_moves==7;
        neural_count+=!sparring;
        for(int episode=0;episode<4;episode++) {
            puf_reset(env);
            assert(env->num_bots==sparring);
            assert(env->opponent_moves==0);
        }
    }
    assert(opening_count==26&&neural_count==204);
    env_restart(p);  // Upload observations after the manual reset assertions.
    uint64_t frozen=policy_parameter_hash(&p->policies[9]);
    rollouts(p);
    Prec st=p->policies[9].buffer_states[0];
    std::vector<float> carry(numel(st.shape));
    checked_copy(carry.data(),st.data,carry.size()*sizeof(float),cudaMemcpyDeviceToHost);
    bool nonzero=false;for(float value:carry)nonzero|=value!=0;
    assert(nonzero && "Frozen baseline RNN did not advance during sparring");
    train_impl(p,NULL);
    assert(policy_parameter_hash(&p->policies[9])==frozen);
    for(int e=0;e<p->vec->size;e++)assert(p->vec->envs[e].log.invalids==0);
    close_pufferl(p);
    puts("80/10/10 layout retains eight neural opponents, both engine variants, frozen weights and recurrent carry");
}

int main() {
    assert(!USE_BF16 && "Compile this analytic test with -DPRECISION_FLOAT");
    assert(cudaSetDevice(0) == cudaSuccess);
    cublas_init_handle();
    test_loss_mask_and_empty_batch();
    test_recurrent_gradient_and_boundaries();
    test_async_target_slots_and_carry();
    test_hybrid_sparring_layout_and_recurrent_carry();
    puts("Board reconstruction CUDA tests passed");
}
