#include "../src/pufferl.cu"
#include <vector>

static void copy(void* dst,const void* src,size_t n,cudaMemcpyKind kind) {
    assert(cudaMemcpy(dst,src,n,kind)==cudaSuccess);
}

static void test_interior_seed_and_gradient_cut(int T,bool tiled) {
    const int H=8,at=T/2,supervised=at+1;
    Allocator alloc={};
    Prec combined={.shape={1,T,3*H}},input={.shape={1,T,H}},state={.shape={1,1,H}};
    Prec terminals={.shape={1,T}},seeds={.shape={1,1,H}},go={.shape={1,T,H}},gn={.shape={1,1,H}};
    Int ids={.shape={1,T}};
    PrefixScan scan={.B=1,.T=T,.H=H,.scan_h={.shape={1,T,H}},.out={.shape={1,T,H}},
        .next_state={.shape={1,1,H}},.grad_combined={.shape={1,T,3*H}},
        .grad_state={.shape={1,1,H}},.grad_input={.shape={1,T,H}}};
    for(auto* tensor:{&combined,&input,&state,&terminals,&seeds,&go,&gn,&scan.scan_h,
            &scan.out,&scan.next_state,&scan.grad_combined,&scan.grad_state,&scan.grad_input}) alloc_register(&alloc,tensor);
    alloc_register(&alloc,&ids);alloc_create(&alloc);
    std::vector<float> gates(T*3*H,0.2f),x(T*H,0.1f),initial(H,0.7f),seed(H,2.3f),done(T,0),grad(T*H,0);
    std::vector<int> restores(T,-1);restores[at]=0;grad[supervised*H]=1;
    copy(combined.data,gates.data(),gates.size()*4,cudaMemcpyHostToDevice);
    copy(input.data,x.data(),x.size()*4,cudaMemcpyHostToDevice);
    copy(state.data,initial.data(),H*4,cudaMemcpyHostToDevice);
    copy(seeds.data,seed.data(),H*4,cudaMemcpyHostToDevice);
    copy(terminals.data,done.data(),T*4,cudaMemcpyHostToDevice);
    copy(ids.data,restores.data(),T*4,cudaMemcpyHostToDevice);
    copy(go.data,grad.data(),grad.size()*4,cudaMemcpyHostToDevice);
    scan.combined_ptr=combined.data;scan.input_ptr=input.data;scan.state_ptr=state.data;
    scan.terminals_ptr=terminals.data;scan.restore_ids=ids.data;scan.restore_states=seeds.data;
    scan.restore_stride=H;
    auto forward=[&]() {
        if(tiled) mingru_scan_forward_row<<<dim3(1,1),dim3(32,32)>>>(scan);
        else mingru_scan_forward<<<1,256>>>(scan);
        float value;
        copy(&value,scan.out.data+supervised*H,4,cudaMemcpyDeviceToHost);return value;
    };
    forward();
    std::vector<float> output(T*H);
    copy(output.data(),scan.out.data,output.size()*4,cudaMemcpyDeviceToHost);
    float h=0.7f,z=1/(1+expf(-0.2f)),s=z;
    for(int t=0;t<T;t++) {
        if(t==at) h=2.3f;
        h=h+z*(0.7f-h);
        assert(fabsf(output[t*H]-(s*h+(1-s)*0.1f))<2e-6);
    }
    if(tiled) mingru_scan_backward_row<<<dim3(1,1),dim3(32,32)>>>(scan,go.data,gn.data);
    else mingru_scan_backward<<<1,256>>>(scan,go.data,gn.data);
    std::vector<float> derivatives(gates.size());
    copy(derivatives.data(),scan.grad_combined.data,derivatives.size()*4,cudaMemcpyDeviceToHost);
    for(int t=0;t<at;t++) for(int j=0;j<3*H;j++) assert(derivatives[t*3*H+j]==0);
    float analytic=derivatives[at*3*H+H],perturb=0.201f;
    copy(combined.data+at*3*H+H,&perturb,4,cudaMemcpyHostToDevice);float plus=forward();
    perturb=0.199f;copy(combined.data+at*3*H+H,&perturb,4,cudaMemcpyHostToDevice);float minus=forward();
    assert(fabsf(analytic-(plus-minus)/0.002f)<0.0001f);
    cudaFree(alloc.mem);
}

static PuffeRL* create_test_trainer(bool distinct=false,int captures=1,bool spaced=false) {
    Ini ini={};puf_ini_load_env(&ini,"darkchess",0,nullptr);
    const char* options[][2]={
        {"base.async","0"},{"base.cudagraphs","1"},{"base.reset_every_horizon","0"},
        {"env.num_agents","2"},{"env.num_bots","0"},{"env.bot_policy","1"},
        {"env.visible_king_safety","1"},{"env.random_opponent_percent","0"},
        {"vec.total_agents","128"},{"vec.num_buffers","2"},{"vec.num_threads","2"},
        {"vec.num_policies","9"},{"vec.hist_policy_percent","1"},{"vec.league_layout","1"},
        {"vec.hist_policy_hidden_size","64"},{"vec.hist_policy_num_layers","2"},
        {"policy.hidden_size","64"},{"policy.num_layers","2"},
        {"train.horizon","64"},{"train.minibatch_size","512"},
        {"train.learning_rate","0"},
        {"branching.enabled","1"},{"branching.capture_probability","1"},
        {"branching.capacity_per_stage","64"},{"branching.restore_capacity","256"},
        {"branching.middle_min_ply","2"},{"branching.middle_max_pieces","32"},
        {"branching.end_min_ply","6"},{"branching.end_max_pieces","32"},
        {"branching.min_remaining_plies","1"},{"branching.verify_clones","1"},
        {"selfplay.enabled","0"},{"selfplay.eval_bot_games","0"}};
    for(auto& option:options) puf_ini_put(&ini,option[0],option[1]);
    puf_ini_put(&ini,"branching.distinct_first_moves",distinct?"1":"0");
    puf_ini_put(&ini,"branching.max_captures_per_stage",captures==1?"1":"5");
    puf_ini_put(&ini,"branching.max_captures_per_game",captures==1?"0":"5");
    puf_ini_put(&ini,"branching.capture_interval_min",spaced?"2":"1");
    puf_ini_put(&ini,"branching.capture_interval_max",spaced?"4":"1");
    if(captures>1) {
        puf_ini_put(&ini,"branching.capacity_per_stage","256");
        puf_ini_put(&ini,"branching.restore_capacity","1024");
    }
    TrainContext context={.rank=0,.world_size=1,.gpu_id=0,.artifact_owner=1};
    return create_pufferl(&ini,&context);
}

static void verify_recorded_probability(PuffeRL* p) {
    int T=p->hypers.horizon,B=p->hypers.total_agents,H=p->hypers.hidden_size,L=p->hypers.num_layers;
    std::vector<int> ids(T*B);std::vector<float> masks((long)T*B*DC_ACTIONS);
    copy(ids.data(),p->rollouts.state_restores.data,ids.size()*4,cudaMemcpyDeviceToHost);
    copy(masks.data(),p->rollouts.action_mask.data,masks.size()*4,cudaMemcpyDeviceToHost);
    long chosen=-1;
    for(long i=0;i<T*B;i++) {
        int row=i%B;
        if(ids[i]>=0&&row%p->vec->agents_per_buf<p->vec->policy_layout[1]
                &&(p->branching->distinct_first_moves||!masks[i*DC_ACTIONS+DC_NOOP])) {chosen=i;break;}
    }
    assert(chosen>=0&&"No active learner branch collected");
    Allocator alloc={};
    auto& policy=p->policies[0];
    Activations a=arch_reg_rollout(&policy.arch,policy.weights,&alloc,1);
    Prec obs={.shape={1,DC_OBS_SIZE}},state={.shape={L,1,H}};
    alloc_register(&alloc,&obs);alloc_register(&alloc,&state);alloc_create(&alloc);
    cudaMemcpy(obs.data,p->rollouts.observations.data+chosen*DC_OBS_SIZE,DC_OBS_SIZE*4,cudaMemcpyDeviceToDevice);
    cudaMemcpy(state.data,p->branching->restore_states+(long)ids[chosen]*L*H,L*H*4,cudaMemcpyDeviceToDevice);
    Prec result=arch_forward(&policy.arch,policy.weights,a,obs,state,0);
    std::vector<float> logits(DC_ACTIONS+1);
    copy(logits.data(),result.data,logits.size()*4,cudaMemcpyDeviceToHost);
    float action,old_probability,value,terminal;
    copy(&action,p->rollouts.actions.data+chosen,4,cudaMemcpyDeviceToHost);
    copy(&old_probability,p->rollouts.logprobs.data+chosen,4,cudaMemcpyDeviceToHost);
    copy(&value,p->rollouts.values.data+chosen,4,cudaMemcpyDeviceToHost);
    copy(&terminal,p->rollouts.terminals.data+chosen,4,cudaMemcpyDeviceToHost);
    assert(terminal==1&&"GAE episode boundary was lost");
    double maximum=-INFINITY,sum=0;
    for(int j=0;j<DC_ACTIONS;j++) if(masks[chosen*DC_ACTIONS+j]) maximum=fmax(maximum,logits[j]);
    for(int j=0;j<DC_ACTIONS;j++) if(masks[chosen*DC_ACTIONS+j]) sum+=exp(logits[j]-maximum);
    double logp=logits[(int)action]-maximum-log(sum);
    assert(fabs(logp-old_probability)<0.0001&&"Branch log-probability used wrong or double-processed memory");
    assert(fabs(logits[DC_ACTIONS]-value)<0.00001);
    if(p->branching->distinct_first_moves) {
        assert((int)action==DC_NOOP&&masks[chosen*DC_ACTIONS+DC_NOOP]);
        float ply;copy(&ply,obs.data+DC_PLY_FEATURE,4,cudaMemcpyDeviceToHost);
        auto& point=p->branching->points[ids[chosen]/2];
        assert(fabs(ply*DC_PLY_SCALE-(point.game.board.ply+1))<0.001
            &&"The setup move leaked into the PPO rollout");
    }
    cudaFree(alloc.mem);
}

static void test_live_mode(bool distinct,int captures=1,bool spaced=false) {
    auto* p=create_test_trainer(distinct,captures,spaced);auto* b=p->branching;
    uint64_t frozen=policy_parameter_hash(&p->policies[1]);
    rollouts(p);
    assert(b->stats.verified_captures>0&&b->stats.verified_restores>0);
    assert(b->stats.consumed>0&&b->stats.generated[1]>0&&b->stats.generated[2]>0);
    assert(b->stats.divergent_first_actions>0&&"Independent branch RNG failed to diverge");
    assert(p->global_step==p->hypers.horizon*p->hypers.total_agents);
    for(auto& point:b->points) {
        assert(point.uses<=b->max_continuations);
        if(distinct&&point.ready) {
            assert(point.game.board.turn==point.colors[0]);
            assert(point.uses<=point.first_count);
            for(int k=0;k<point.first_count;k++) {
                assert(point.first_actions[k]!=point.parent_action);
                if(k) assert(point.first_probabilities[k]<=point.first_probabilities[k-1]);
                for(int j=0;j<k;j++) assert(point.first_actions[k]!=point.first_actions[j]);
            }
        }
    }
    if(distinct) {
        assert(b->stats.setup_moves==b->stats.consumed+b->stats.setup_terminal);
        assert(b->stats.compared_first_actions==b->stats.divergent_first_actions);
        assert(b->stats.generated_colors[0][1]==0&&b->stats.generated_colors[1][0]==0);
        assert(b->stats.consumed_colors[0][0]==0&&b->stats.consumed_colors[1][1]==0);
    }
    for(auto& env:b->environments) assert(env.depth<=1);
    if(captures>1) {
        bool multiple=false;
        for(size_t i=0;i<b->points.size();i++) if(b->points[i].ready)
            for(size_t j=0;j<i;j++) if(b->points[j].ready&&b->points[i].root==b->points[j].root
                    &&b->points[i].stage==b->points[j].stage) multiple=true;
        assert(multiple&&"No multiple live points from the same root were captured");
        for(auto& env:b->environments) for(int count:env.captured) assert(count<=captures);
        for(size_t i=0;i<b->points.size();i++) if(b->points[i].ready) {
            int same_root=0;
            for(auto& point:b->points) if(point.ready&&point.root==b->points[i].root) same_root++;
            assert(same_root<=captures&&"Per-game snapshot cap was exceeded across stages");
            if(spaced) for(size_t j=0;j<i;j++) if(b->points[j].ready&&b->points[j].root==b->points[i].root)
                assert(abs(b->points[i].eligible_index-b->points[j].eligible_index)>=2
                    &&"Adjacent eligible positions were captured despite minimum spacing");
        }
    }
    verify_recorded_probability(p);
    auto* old_state=&b->points[0];uint64_t previous_phase=b->phase;
    train_impl(p,nullptr);
    float losses[NUM_LOSSES];copy(losses,p->losses,sizeof(losses),cudaMemcpyDeviceToHost);
    assert(losses[LOSS_N]>0&&fabs(losses[LOSS_IMP]/losses[LOSS_N]-1)<0.001
        &&"Sequence replay differs from the on-policy branch collection");
    assert(policy_parameter_hash(&p->policies[1])==frozen);
    rollouts(p);
    assert(b->phase==previous_phase+1);
    for(auto& point:b->points) if(point.ready) assert(point.phase==b->phase);
    assert(b->stats.rejected_stale==0);
    b->entropy_priority=true;
    rollouts(p); // Tiny correctness check, not an uncertainty training experiment.
    assert(b->stats.rejected_stale==0);
    double black=(double)b->stats.starts_colors[1]/(b->stats.starts_colors[0]+b->stats.starts_colors[1]);
    assert(black>0.4&&black<0.6);
    Dict log={};dc_branch_log(p,&log);
    if(spaced) {
        assert(dict_get(&log,"branch/capture_adjacent_fraction")==0);
        assert(dict_get(&log,"branch/capture_mean_eligible_gap")>=2);
    }
    printf("Live branching: generated=%g consumed=%g verified=%g divergence=%g black_starts=%.4f\n",
        dict_get(&log,"branch/generated"),dict_get(&log,"branch/consumed"),dict_get(&log,"branch/verified_restores"),
        dict_get(&log,"branch/first_action_divergence"),black);
    env_restart(p); // The same path is used after an external pool change.
    for(auto& env:b->environments) assert(!env.initialized&&env.root==0);
    rollouts(p);
    for(auto& point:b->points) if(point.ready) assert(point.phase==b->phase);
    close_pufferl(p);
}

static void test_random_capture_spacing() {
    DCBranching b;b.rng.resize(1);b.rng[0]=UINT64_C(123456789);
    DCBranchEnv greedy;
    for(int i=1;i<=12;i++) {assert(dc_branch_capture_due(&b,&greedy,0));assert(greedy.eligible_seen==i);}
    assert(b.rng[0]==UINT64_C(123456789)&&"Default scheduling changed legacy RNG");
    b.capture_interval_min=2;b.capture_interval_max=4;
    int first_counts[5]={},gaps[5]={};double span=0;
    for(int game=0;game<2000;game++) {
        DCBranchEnv env;int first=0,last=0,count=0;
        for(int t=1;t<=32;t++) if(dc_branch_capture_due(&b,&env,0)&&count<5) {
            if(!count) {first=t;first_counts[t]++;assert(t>=1&&t<=4);}
            else {int gap=t-last;assert(gap>=2&&gap<=4);gaps[gap]++;}
            last=t;count++;
        }
        assert(count==5);span+=last-first;
    }
    for(int t=1;t<=4;t++) assert(first_counts[t]>350&&first_counts[t]<650);
    for(int t=2;t<=4;t++) assert(gaps[t]>2300&&gaps[t]<3000);
    assert(span/2000>11.5&&span/2000<12.5); // Greedy spans only four eligible turns.
}

static void test_ranked_alternatives() {
    std::vector<float> logits(DC_ACTIONS+1,-100),actions(1,10),probabilities(16);
    std::vector<unsigned char> mask(DC_ACTIONS,0);
    for(int a:{4,10,20,40,80}) mask[a]=1;
    logits[4]=3;logits[10]=10;logits[20]=7;logits[40]=9;logits[80]=8;
    logits[999]=100; // A high-logit masked action must never be selected.
    float *d_logits,*d_actions,*d_entropy,*d_probabilities;int *d_rows,*d_first;
    unsigned char* d_mask;
    cudaMalloc((void**)&d_logits,logits.size()*4);cudaMalloc((void**)&d_actions,4);
    cudaMalloc((void**)&d_entropy,4);cudaMalloc((void**)&d_probabilities,16*4);
    cudaMalloc((void**)&d_rows,4);cudaMalloc((void**)&d_first,16*4);cudaMalloc((void**)&d_mask,DC_ACTIONS);
    int row=0;
    copy(d_logits,logits.data(),logits.size()*4,cudaMemcpyHostToDevice);
    copy(d_actions,actions.data(),4,cudaMemcpyHostToDevice);copy(d_rows,&row,4,cudaMemcpyHostToDevice);
    copy(d_mask,mask.data(),DC_ACTIONS,cudaMemcpyHostToDevice);
    dc_branch_entropy<<<1,256>>>(d_logits,d_mask,d_rows,d_entropy,DC_ACTIONS,d_actions,d_first,d_probabilities,3);
    int first[16];copy(first,d_first,sizeof(first),cudaMemcpyDeviceToHost);
    copy(probabilities.data(),d_probabilities,16*4,cudaMemcpyDeviceToHost);
    assert(first[0]==40&&first[1]==80&&first[2]==20&&first[3]==-1);
    double sum=0;for(int a:{4,10,20,40,80}) sum+=exp(logits[a]-10);
    for(int k=0;k<3;k++) assert(fabs(probabilities[k]-exp(logits[first[k]]-10)/sum)<1e-6);
    for(void* ptr:{(void*)d_logits,(void*)d_actions,(void*)d_entropy,(void*)d_probabilities,
            (void*)d_rows,(void*)d_first,(void*)d_mask}) cudaFree(ptr);
}

static void test_setup_game() {
    DCBranchPoint point;dc_reset(&point.game);point.colors[0]=1;point.policies[0]=0;
    DCMove moves[DC_MAX_MOVES];assert(dc_moves(&point.game.board,1,moves)>1);
    point.parent_action=dc_action(moves[0],1);DCGame original=point.game,next;
    assert(dc_branch_setup_game(point,dc_action(moves[1],1),10000,&next));
    assert(next.board.ply==1&&next.board.turn==-1);
    assert(memcmp(&original,&point.game,sizeof(original))==0);
    point.game={};point.game.board.turn=1;point.game.board.cells[0]=DC_KING;
    point.game.board.cells[8]=DC_ROOK;point.game.board.cells[56]=-DC_KING;
    point.parent_action=dc_action(DCMove{0,1,0},1);
    assert(!dc_branch_setup_game(point,dc_action(DCMove{8,56,0},1),10000,&next));
    assert(next.board.done&&next.board.winner==1&&!point.game.board.done);
}

int main() {
    assert(!USE_BF16);assert(cudaSetDevice(0)==cudaSuccess);cublas_init_handle();
    test_interior_seed_and_gradient_cut(4,false);
    test_interior_seed_and_gradient_cut(128,true);
    test_ranked_alternatives();test_setup_game();
    test_random_capture_spacing();
    test_live_mode(false);test_live_mode(true);test_live_mode(true,5);test_live_mode(true,5,true);
    puts("Interior RNN restore, finite differences, gradient boundaries, live two-player memory, on-policy logp/value, pool compatibility, version expiry and parallel color checks passed");
}
