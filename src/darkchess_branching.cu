// CPU-game / GPU-memory live branching. Cache entries are immutable after first
// use and all entries expire before the next policy update can be collected.
#include <algorithm>
#include <mutex>
#include <unordered_set>
#include <vector>

static double dc_branch_clock() {
    timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;
}

struct DCBranchPoint {
    DCGame game={};
    uint64_t root=0,phase=0,policy_version[2]={},environment_rng=0;
    int policies[2]={},colors[2]={},num_bots=0,depth=0,stage=0,uses=0;
    int source_env=-1,parent_action=-1,eligible_index=0;
    int first_actions[16]={},first_count=0;
    float first_probabilities[16]={};
    float entropy=0;
    uint64_t observation_hash[2]={},mask_hash[2]={};
    bool ready=false;
};
struct DCBranchEnv {
    uint64_t root=0;
    int depth=0,captured[3]={},color=0,start_ply=0,steps=0;
    int eligible_seen=0,next_capture_at=0,last_capture_at=0;
    int pending_child=-1;
    bool initialized=false;
};
struct DCBranchPending {int slot,environment,row;};
struct DCBranchStats {
    uint64_t requested[3]={},started[3]={},fallback[3]={},generated[3]={};
    uint64_t generated_colors[2][2]={},consumed_colors[2][2]={};
    uint64_t starts_colors[2]={},transitions_colors[2]={},active_colors[2]={};
    uint64_t consumed=0,rejected_full=0,rejected_stale=0,completed=0,completion_steps=0;
    uint64_t divergent_first_actions=0,compared_first_actions=0,held=0;
    uint64_t verified_captures=0,verified_restores=0;
    uint64_t setup_moves=0,setup_terminal=0;
    uint64_t capture_ply_sum=0,capture_first_ply_sum=0,capture_first_count=0;
    uint64_t capture_gap_sum=0,capture_gap_count=0,capture_adjacent=0,capture_bins[4]={};
    double environment_clone_seconds=0,prepare_seconds=0,rnn_clone_seconds=0;
    double selected_entropy=0,selected_ply[3]={};
    double setup_probability=0,setup_seconds=0;
};
struct DCBranching {
    std::mutex mutex;
    int capacity=0,total_slots=0,max_continuations=0,max_depth=0,max_captures_per_stage=1,max_captures_per_game=0;
    int capture_interval_min=1,capture_interval_max=1;
    int middle_ply=0,middle_pieces=0,end_ply=0,end_pieces=0,min_pieces=0,remaining=0;
    int used[2]={};
    bool entropy_priority=false,balance=false,verify=false,distinct_first_moves=false;
    double probabilities[3]={},capture_probability=0,random_fraction=0,color_tolerance=0;
    uint64_t phase=0,next_root=0;
    int learner_stride=0,other_stride=0;
    std::vector<DCBranchPoint> points;
    std::vector<DCBranchEnv> environments;
    std::vector<std::vector<int>> queues;
    std::vector<std::vector<DCBranchPending>> pending;
    std::vector<uint64_t> rng;
    std::unordered_set<uint64_t> consumed_roots;
    precision_t* restore_states=nullptr;
    precision_t* opponent_states=nullptr;
    int* step_ids=nullptr;
    int* host_ids=nullptr;
    float* host_resets=nullptr;
    std::vector<int*> entropy_rows_device;
    std::vector<int*> entropy_rows_host;
    std::vector<float*> entropy_device,entropy_host;
    std::vector<int*> first_actions_device,first_actions_host;
    std::vector<float*> first_probabilities_device,first_probabilities_host;
    std::vector<cudaEvent_t> copy_start,copy_end;
    std::vector<cudaEvent_t> post_copy_start,post_copy_end;
    std::vector<bool> copied;
    DCBranchStats stats;
};

static uint64_t dc_branch_policy_version(PuffeRL* p,int policy) {
    return policy==0?(uint64_t)p->epoch:p->policies[policy].load_generation;
}
static int dc_branch_physical(PuffeRL* p,Agent* agent) {
    return (agent->observations-p->vec->observations)/DC_OBS_SIZE;
}
static int dc_branch_key(PuffeRL* p,int stage,int opponent,int black,int turn) {
    return (((stage-1)*p->num_policies+opponent)*2+black)*2+turn;
}
static int dc_branch_stage(const DCBoard* board,DCBranching* b,int max_plies) {
    if(board->done||board->ply<b->middle_ply||max_plies-board->ply<b->remaining
            ||100-board->halfmove<b->remaining) return 0;
    int pieces=0,sides[2]={},kings=0;
    for(int i=0;i<64;i++) if(board->cells[i]) {
        pieces++;sides[board->cells[i]<0]++;kings+=abs(board->cells[i])==DC_KING;
    }
    if(kings!=2||pieces-2<b->min_pieces||sides[0]<2||sides[1]<2) return 0;
    if(board->ply>=b->end_ply&&pieces<=b->end_pieces) return 2;
    return pieces<=b->middle_pieces?1:0;
}
static double dc_branch_random(DCBranching* b,int buffer) {
    return (double)(dc_random(&b->rng[buffer])>>11)*0x1.0p-53;
}
static int dc_branch_interval(DCBranching* b,int buffer,int low,int high) {
    return low==high?low:low+(int)(dc_branch_random(b,buffer)*(high-low+1));
}
// Online randomized spacing: no future game length, replay, or saved-memory
// replacement is needed. A 1/1 interval retains the original greedy schedule
// without consuming any extra random numbers. Counters span PPO updates.
static bool dc_branch_capture_due(DCBranching* b,DCBranchEnv* env,int buffer) {
    env->eligible_seen++;
    if(!env->next_capture_at)
        env->next_capture_at=dc_branch_interval(b,buffer,1,b->capture_interval_max);
    if(env->eligible_seen<env->next_capture_at) return false;
    env->next_capture_at=env->eligible_seen+
        dc_branch_interval(b,buffer,b->capture_interval_min,b->capture_interval_max);
    return true;
}
static int dc_branch_desired_black(DCBranching* b,int buffer,int current_color) {
    if(!b->balance) return current_color==-1;
    double starts=b->stats.starts_colors[0]+b->stats.starts_colors[1];
    double steps=b->stats.transitions_colors[0]+b->stats.transitions_colors[1];
    if(starts>0) {
        double black=b->stats.starts_colors[1]/starts;
        if(black<0.5-b->color_tolerance) return 1;
        if(black>0.5+b->color_tolerance) return 0;
    }
    double bias=starts?b->stats.starts_colors[1]/starts-0.5:0;
    if(steps) bias+=b->stats.transitions_colors[1]/steps-0.5;
    return bias==0?dc_branch_random(b,buffer)<0.5:bias<0;
}

__global__ static void dc_branch_state_copy(precision_t* actual,precision_t* bank,
        int rows,int hidden,int layers,bool restore) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=layers*hidden) return;
    int address=(i/hidden)*rows*hidden+i%hidden;
    if(restore) actual[address]=bank[i];
    else bank[i]=actual[address];
}
static void dc_branch_copy_state(PuffeRL* p,Agent* agent,precision_t* bank,
        bool restore,cudaStream_t stream) {
    int physical=dc_branch_physical(p,agent),buffer=physical/p->vec->agents_per_buf;
    int relative=physical%p->vec->agents_per_buf-p->vec->policy_layout[agent->policy];
    Prec state=p->policies[agent->policy].buffer_states[buffer];
    int layers=state.shape[0],rows=state.shape[1],hidden=state.shape[2];
    precision_t* actual=state.data+(long)relative*hidden;
    assert(relative>=0&&relative<rows);
    dc_branch_state_copy<<<(layers*hidden+255)/256,256,0,stream>>>(actual,bank,rows,hidden,layers,restore);
    cudaError_t status=cudaGetLastError();
    if(status!=cudaSuccess) {
        fprintf(stderr,"Branch RNN copy failed: %s (%d), restore=%d policy=%d buffer=%d row=%d/%d layers=%d hidden=%d actual=%p bank=%p\n",
            cudaGetErrorString(status),(int)status,restore,agent->policy,buffer,relative,rows,layers,hidden,actual,bank);
        abort();
    }
}
static precision_t* dc_branch_bank(DCBranching* b,int slot,int side,int policy) {
    return policy==0?b->restore_states+(long)(2*slot+side)*b->learner_stride
        :b->opponent_states+(long)slot*b->other_stride;
}
static uint64_t dc_branch_hash(const void* data,size_t bytes) {
    uint64_t hash=UINT64_C(14695981039346656037);auto* p=(const unsigned char*)data;
    for(size_t i=0;i<bytes;i++) hash=(hash^p[i])*UINT64_C(1099511628211);
    return hash;
}
static void dc_branch_verify_state(PuffeRL* p,Agent* agent,precision_t* bank,cudaStream_t stream) {
    int physical=dc_branch_physical(p,agent),buffer=physical/p->vec->agents_per_buf;
    int relative=physical%p->vec->agents_per_buf-p->vec->policy_layout[agent->policy];
    Prec state=p->policies[agent->policy].buffer_states[buffer];
    int L=state.shape[0],B=state.shape[1],H=state.shape[2];
    std::vector<unsigned char> actual(L*H*sizeof(precision_t)),expected(actual.size());
    cudaMemcpy2DAsync(actual.data(),H*sizeof(precision_t),state.data+(long)relative*H,
        B*H*sizeof(precision_t),H*sizeof(precision_t),L,cudaMemcpyDeviceToHost,stream);
    cudaMemcpyAsync(expected.data(),bank,expected.size(),cudaMemcpyDeviceToHost,stream);
    assert(cudaStreamSynchronize(stream)==cudaSuccess);
    assert(actual==expected&&"Branch memory differs from its live trajectory");
}

static DCBranching* dc_branch_create(PuffeRL* p,Ini* ini) {
    assert(PUF_BACKEND!=PUF_GPU&&"Live branching currently requires the CPU Darkchess environment");
    assert(p->vec->envs[0].num_agents==2&&"Branching needs two observable player slots");
    auto* b=new DCBranching;
    b->capacity=puf_ini_get(ini,"branching","capacity_per_stage");
    b->total_slots=2*b->capacity;
    b->max_continuations=puf_ini_get(ini,"branching","max_continuations");
    b->max_depth=puf_ini_get(ini,"branching","max_depth");
    b->max_captures_per_stage=puf_ini_get(ini,"branching","max_captures_per_stage");
    b->max_captures_per_game=puf_ini_get(ini,"branching","max_captures_per_game");
    b->capture_interval_min=puf_ini_get(ini,"branching","capture_interval_min");
    b->capture_interval_max=puf_ini_get(ini,"branching","capture_interval_max");
    b->middle_ply=puf_ini_get(ini,"branching","middle_min_ply");
    b->middle_pieces=puf_ini_get(ini,"branching","middle_max_pieces");
    b->end_ply=puf_ini_get(ini,"branching","end_min_ply");
    b->end_pieces=puf_ini_get(ini,"branching","end_max_pieces");
    b->min_pieces=puf_ini_get(ini,"branching","min_nonking_pieces");
    b->remaining=puf_ini_get(ini,"branching","min_remaining_plies");
    b->capture_probability=puf_ini_get(ini,"branching","capture_probability");
    b->random_fraction=puf_ini_get(ini,"branching","random_fraction");
    b->color_tolerance=puf_ini_get(ini,"branching","episode_color_tolerance");
    b->balance=puf_ini_get(ini,"branching","balance_colors")!=0;
    b->verify=puf_ini_get(ini,"branching","verify_clones")!=0;
    b->distinct_first_moves=puf_ini_get(ini,"branching","distinct_first_moves")!=0;
    const char* strategy=puf_ini_get_str(ini,"branching","strategy");
    assert(!strcmp(strategy,"random")||!strcmp(strategy,"entropy"));
    b->entropy_priority=!strcmp(strategy,"entropy");
    b->probabilities[0]=puf_ini_get(ini,"branching","initial_probability");
    b->probabilities[1]=puf_ini_get(ini,"branching","middle_probability");
    b->probabilities[2]=puf_ini_get(ini,"branching","end_probability");
    double sum=0;for(double probability:b->probabilities) {assert(isfinite(probability)&&probability>=0);sum+=probability;}
    assert(fabs(sum-1)<1e-6&&b->capacity>0&&b->max_continuations>=1&&b->max_continuations<=16);
    assert(b->max_depth>=1&&b->middle_ply>=1&&b->end_ply>=b->middle_ply&&b->remaining>=1);
    assert(b->max_captures_per_stage>=1&&b->max_captures_per_stage<=64);
    assert(b->max_captures_per_game>=0&&b->max_captures_per_game<=64);
    assert(b->capture_interval_min>=1&&b->capture_interval_min<=b->capture_interval_max
        &&b->capture_interval_max<=1024);
    assert(isfinite(b->capture_probability)&&b->capture_probability>=0&&b->capture_probability<=1);
    assert(isfinite(b->random_fraction)&&b->random_fraction>=0&&b->random_fraction<=1);
    assert(b->color_tolerance>=0&&b->color_tolerance<=0.25);
    assert(2*b->total_slots<=puf_ini_get(ini,"branching","restore_capacity"));
    b->points.resize(b->total_slots);b->environments.resize(p->vec->size);
    b->queues.resize(2*p->num_policies*4);b->pending.resize(p->vec->buffers);
    int buffers=p->vec->buffers;
    b->rng.resize(buffers);b->entropy_rows_device.resize(buffers);
    b->entropy_rows_host.resize(buffers);
    b->entropy_device.resize(buffers);b->entropy_host.resize(buffers);
    b->first_actions_device.resize(buffers);b->first_actions_host.resize(buffers);
    b->first_probabilities_device.resize(buffers);b->first_probabilities_host.resize(buffers);
    b->copy_start.resize(buffers);b->copy_end.resize(buffers);b->copied.resize(buffers);
    b->post_copy_start.resize(buffers);b->post_copy_end.resize(buffers);
    b->learner_stride=p->hypers.num_layers*p->hypers.hidden_size;
    b->other_stride=b->learner_stride;
    for(int i=1;i<p->num_policies;i++) {
        Prec state=p->policies[i].buffer_states[0];
        b->other_stride=std::max(b->other_stride,(int)(state.shape[0]*state.shape[2]));
    }
    assert(cudaMalloc((void**)&b->restore_states,(long)2*b->total_slots*b->learner_stride*sizeof(precision_t))==cudaSuccess);
    assert(cudaMalloc((void**)&b->opponent_states,(long)b->total_slots*b->other_stride*sizeof(precision_t))==cudaSuccess);
    int agents=p->hypers.total_agents;
    assert(cudaMalloc((void**)&b->step_ids,agents*sizeof(int))==cudaSuccess);
    assert(cudaHostAlloc((void**)&b->host_ids,agents*sizeof(int),cudaHostAllocPortable)==cudaSuccess);
    assert(cudaHostAlloc((void**)&b->host_resets,agents*sizeof(float),cudaHostAllocPortable)==cudaSuccess);
    p->env.recurrent_terminals={.shape={agents}};
    assert(cudaMalloc((void**)&p->env.recurrent_terminals.data,agents*sizeof(float))==cudaSuccess);
    for(int i=0;i<buffers;i++) {
        int count=p->vec->env_counts[i];
        b->rng[i]=((uint64_t)p->hypers.seed<<32)^UINT64_C(0x8627bc59ef0213a4)^(uint64_t)i;
        assert(cudaMalloc((void**)&b->entropy_rows_device[i],count*sizeof(int))==cudaSuccess);
        assert(cudaHostAlloc((void**)&b->entropy_rows_host[i],count*sizeof(int),cudaHostAllocPortable)==cudaSuccess);
        assert(cudaMalloc((void**)&b->entropy_device[i],count*sizeof(float))==cudaSuccess);
        assert(cudaHostAlloc((void**)&b->entropy_host[i],count*sizeof(float),cudaHostAllocPortable)==cudaSuccess);
        if(b->distinct_first_moves) {
            assert(cudaMalloc((void**)&b->first_actions_device[i],count*16*sizeof(int))==cudaSuccess);
            assert(cudaHostAlloc((void**)&b->first_actions_host[i],count*16*sizeof(int),cudaHostAllocPortable)==cudaSuccess);
            assert(cudaMalloc((void**)&b->first_probabilities_device[i],count*16*sizeof(float))==cudaSuccess);
            assert(cudaHostAlloc((void**)&b->first_probabilities_host[i],count*16*sizeof(float),cudaHostAllocPortable)==cudaSuccess);
            cudaEventCreate(&b->post_copy_start[i]);cudaEventCreate(&b->post_copy_end[i]);
        }
        cudaEventCreate(&b->copy_start[i]);cudaEventCreate(&b->copy_end[i]);
    }
    return b;
}

static void dc_branch_begin(PuffeRL* p) {
    auto* b=p->branching;
    assert(cudaStreamSynchronize(p->train_stream)==cudaSuccess);
    std::lock_guard<std::mutex> guard(b->mutex);
    // Unconsumed points that expire do not exhaust an original game's quota.
    for(auto& point:b->points) if(point.ready&&point.uses==0&&point.source_env>=0) {
        auto& env=b->environments[point.source_env];
        if(env.root==point.root) {
            env.captured[point.stage]=std::max(0,env.captured[point.stage]-1);
            env.captured[0]=std::max(0,env.captured[0]-1);
        }
    }
    for(auto& point:b->points) point.ready=false;
    for(auto& queue:b->queues) queue.clear();
    for(auto& pending:b->pending) {assert(pending.empty());pending.clear();}
    b->used[0]=b->used[1]=0;b->consumed_roots.clear();b->phase++;
}

static int dc_branch_choose(PuffeRL* p,int buffer,int stage,int opponent,int black) {
    auto* b=p->branching;
    int first=dc_branch_random(b,buffer)<0.5?0:1;
    for(int pass=0;pass<2;pass++) {
        auto& queue=b->queues[dc_branch_key(p,stage,opponent,black,first^pass)];
        while(!queue.empty()) {
            size_t chosen=(size_t)(dc_branch_random(b,buffer)*queue.size());
            if(b->entropy_priority&&dc_branch_random(b,buffer)>=b->random_fraction) {
                double total=0;
                for(int id:queue) total+=0.001+b->points[id].entropy*b->points[id].entropy;
                double draw=dc_branch_random(b,buffer)*total;
                for(size_t i=0;i<queue.size();i++) {
                    draw-=0.001+b->points[queue[i]].entropy*b->points[queue[i]].entropy;
                    if(draw<=0) {chosen=i;break;}
                }
            }
            int id=queue[chosen];auto& point=b->points[id];
            bool stale=point.phase!=b->phase;
            for(int side=0;side<2;side++) stale|=point.policy_version[side]!=dc_branch_policy_version(p,point.policies[side]);
            int limit=b->distinct_first_moves?point.first_count:b->max_continuations;
            if(stale||!point.ready||point.uses>=limit) {
                if(stale) b->stats.rejected_stale++;
                queue[chosen]=queue.back();queue.pop_back();continue;
            }
            return id;
        }
    }
    return -1;
}

// The forced learner move belongs to reset preparation, never to PPO. In this
// mode the bank contains BOTH players' carries after observing point.game.
// Applying an action does not advance either RNN; the resulting observations
// are processed normally by the first collected step.
static bool dc_branch_setup_game(const DCBranchPoint& point,int action,int max_plies,DCGame* next) {
    assert(point.game.board.turn==point.colors[0]&&point.policies[0]==0);
    assert(action>=0&&action<DC_NOOP&&action!=point.parent_action);
    *next=point.game;
    assert(dc_step(next,action,max_plies)==0&&"Invalid forced setup move");
    return !next->board.done;
}

static void dc_branch_prepare(PuffeRL* p,int buffer,int timestep,cudaStream_t stream) {
    auto* b=p->branching;
    double started=dc_branch_clock();
    std::lock_guard<std::mutex> lock(b->mutex);
    auto* vec=p->vec;
    int offset=buffer*vec->agents_per_buf,count=vec->agents_per_buf;
    for(int row=offset;row<offset+count;row++) {b->host_ids[row]=-1;b->host_resets[row]=vec->terminals[row];}
    b->copied[buffer]=false;
    cudaEventRecord(b->copy_start[buffer],stream);
    for(int e=vec->env_starts[buffer];e<vec->env_starts[buffer]+vec->env_counts[buffer];e++) {
        auto& env=vec->envs[e];auto& meta=b->environments[e];
        assert(env.agents[0].policy==0);
        int physical=dc_branch_physical(p,&env.agents[0]);
        bool begins=!meta.initialized||vec->terminals[physical]!=0;
        if(!begins) continue;
        int black=dc_branch_desired_black(b,buffer,env.agent_color[0]);
        double draw=dc_branch_random(b,buffer);
        int requested=draw<b->probabilities[0]?0:draw<b->probabilities[0]+b->probabilities[1]?1:2;
        b->stats.requested[requested]++;
        int selected=-1;
        if(requested) {
            selected=dc_branch_choose(p,buffer,requested,env.agents[1].policy,black);
            if(selected<0) selected=dc_branch_choose(p,buffer,3-requested,env.agents[1].policy,black);
        }
        DCGame prepared={};
        if(b->distinct_first_moves) {
            int attempts=0;
            while(selected>=0) {
                auto& point=b->points[selected];
                int index=point.uses++;
                assert(index<point.first_count);
                int action=point.first_actions[index];
                double setup_start=dc_branch_clock();
                bool continues=dc_branch_setup_game(point,action,env.max_plies,&prepared);
                b->stats.setup_seconds+=dc_branch_clock()-setup_start;
                b->stats.setup_moves++;b->stats.setup_probability+=point.first_probabilities[index];
                b->stats.compared_first_actions++;
                b->stats.divergent_first_actions+=action!=point.parent_action;
                if(continues) break;
                // There is no next position to train on after a terminal setup.
                // Do not publish its reward or count it as a collected game.
                b->stats.setup_terminal++;
                if(++attempts>=b->max_continuations) {selected=-1;break;}
                selected=dc_branch_choose(p,buffer,requested,env.agents[1].policy,black);
                if(selected<0) selected=dc_branch_choose(p,buffer,3-requested,env.agents[1].policy,black);
            }
        }
        meta.initialized=true;meta.steps=0;std::fill_n(meta.captured,3,0);meta.pending_child=-1;
        meta.eligible_seen=0;meta.next_capture_at=0;meta.last_capture_at=0;
        int actual=0;
        if(selected>=0) {
            auto& point=b->points[selected];
            double copy_start=dc_branch_clock();
            env.game=b->distinct_first_moves?prepared:point.game;
            env.agent_color[0]=point.colors[0];env.agent_color[1]=point.colors[1];
            env.num_bots=point.num_bots;
            env.random_state=point.environment_rng^dc_random(&b->rng[buffer])^((uint64_t)e<<32);
            meta.root=point.root;meta.depth=point.depth+1;meta.start_ply=env.game.board.ply;
            meta.color=env.agent_color[0];meta.pending_child=b->distinct_first_moves?-1:selected;actual=point.stage;
            if(!b->distinct_first_moves) point.uses++;
            if(point.uses==1) b->stats.held++;
            for(int side=0;side<2;side++) {
                assert(env.agents[side].policy==point.policies[side]);
                int row=dc_branch_physical(p,&env.agents[side]);
                dc_branch_copy_state(p,&env.agents[side],dc_branch_bank(b,selected,side,point.policies[side]),true,stream);
                b->host_resets[row]=0;
                if(env.agents[side].policy==0) b->host_ids[row]=2*selected+side;
            }
            b->copied[buffer]=true;
            // Keep incoming rewards and terminal flags from the completed game.
            dc_write_observations(&env);
            if(b->verify) {
                for(int side=0;side<2;side++) {
                    if(!b->distinct_first_moves) {
                        assert(dc_branch_hash(env.agents[side].observations,DC_OBS_SIZE*sizeof(float))==point.observation_hash[side]);
                        assert(dc_branch_hash(env.agents[side].action_mask,DC_ACTIONS)==point.mask_hash[side]);
                    }
                    dc_branch_verify_state(p,&env.agents[side],dc_branch_bank(b,selected,side,point.policies[side]),stream);
                }
                b->stats.verified_restores++;
            }
            b->stats.environment_clone_seconds+=dc_branch_clock()-copy_start;
            b->stats.consumed++;b->stats.selected_entropy+=point.entropy;
            b->consumed_roots.insert(point.root);
            b->stats.consumed_colors[env.agent_color[0]<0][env.game.board.turn<0]++;
        } else {
            meta.root=++b->next_root;meta.depth=0;meta.start_ply=0;
            if(b->balance) {
                env.agent_color[0]=black?-1:1;env.agent_color[1]=-env.agent_color[0];
                dc_write_observations(&env);
            }
            meta.color=env.agent_color[0];
        }
        b->stats.started[actual]++;b->stats.starts_colors[meta.color<0]++;
        if(env.agents[1].policy==0) b->stats.starts_colors[env.agent_color[1]<0]++;
        b->stats.selected_ply[actual]+=env.game.board.ply;
        if(actual!=requested) b->stats.fallback[requested]++;
    }
    auto& pending=b->pending[buffer];assert(pending.empty());
    for(int e=vec->env_starts[buffer];e<vec->env_starts[buffer]+vec->env_counts[buffer];e++) {
        auto& env=vec->envs[e];auto& meta=b->environments[e];
        for(int side=0;side<2;side++) if(env.agents[side].policy==0) {
            b->stats.transitions_colors[env.agent_color[side]<0]++;
            b->stats.active_colors[env.agent_color[side]<0]+=env.game.board.turn==env.agent_color[side];
        }
        if(meta.depth>=b->max_depth) continue;
        bool spaced=b->capture_interval_max>1;
        // Preserve the legacy RNG stream in the default 1/1 mode. In spaced
        // mode probability thinning comes after the eligibility clock.
        if(!spaced&&dc_branch_random(b,buffer)>=b->capture_probability) continue;
        if(b->distinct_first_moves&&env.game.board.turn!=env.agent_color[0]) continue;
        int stage=dc_branch_stage(&env.game.board,b,env.max_plies);
        if(!stage) continue;
        Agent* moving=&env.agents[env.game.board.turn==env.agent_color[0]?0:1];
        int legal=0;for(int a=0;a<DC_NOOP;a++) legal+=moving->action_mask[a]!=0;
        if(legal<=1) continue;
        if(!dc_branch_capture_due(b,&meta,buffer)) continue;
        if(meta.captured[stage]>=b->max_captures_per_stage) continue;
        if(b->max_captures_per_game&&meta.captured[0]>=b->max_captures_per_game) continue;
        if(spaced&&dc_branch_random(b,buffer)>=b->capture_probability) continue;
        if(b->used[stage-1]>=b->capacity) {b->stats.rejected_full++;continue;}
        int slot=(stage-1)*b->capacity+b->used[stage-1]++;
        auto& point=b->points[slot];point=DCBranchPoint();
        double copy_start=dc_branch_clock();
        point.game=env.game;point.root=meta.root;point.phase=b->phase;
        point.environment_rng=env.random_state;point.num_bots=env.num_bots;
        point.depth=meta.depth;point.stage=stage;point.source_env=e;point.eligible_index=meta.eligible_seen;
        auto& stats=b->stats;int ply=env.game.board.ply;
        stats.capture_ply_sum+=ply;
        stats.capture_bins[ply<24?0:ply<32?1:ply<48?2:3]++;
        if(meta.last_capture_at) {
            int gap=meta.eligible_seen-meta.last_capture_at;
            stats.capture_gap_sum+=gap;stats.capture_gap_count++;stats.capture_adjacent+=gap==1;
        }else {stats.capture_first_ply_sum+=ply;stats.capture_first_count++;}
        meta.last_capture_at=meta.eligible_seen;
        for(int side=0;side<2;side++) {
            point.colors[side]=env.agent_color[side];point.policies[side]=env.agents[side].policy;
            point.policy_version[side]=dc_branch_policy_version(p,point.policies[side]);
            if(!b->distinct_first_moves)
                dc_branch_copy_state(p,&env.agents[side],dc_branch_bank(b,slot,side,point.policies[side]),false,stream);
            if(b->verify) {
                point.observation_hash[side]=dc_branch_hash(env.agents[side].observations,DC_OBS_SIZE*sizeof(float));
                point.mask_hash[side]=dc_branch_hash(env.agents[side].action_mask,DC_ACTIONS);
                if(!b->distinct_first_moves)
                    dc_branch_verify_state(p,&env.agents[side],dc_branch_bank(b,slot,side,point.policies[side]),stream);
            }
        }
        b->stats.environment_clone_seconds+=dc_branch_clock()-copy_start;
        b->copied[buffer]=true;meta.captured[stage]++;meta.captured[0]++;
        if(b->verify) b->stats.verified_captures++;
        int row=dc_branch_physical(p,&env.agents[0])-offset;
        b->entropy_rows_host[buffer][pending.size()]=row;
        pending.push_back({slot,e,row});
    }
    if(!pending.empty()) cudaMemcpyAsync(b->entropy_rows_device[buffer],b->entropy_rows_host[buffer],pending.size()*sizeof(int),cudaMemcpyHostToDevice,stream);
    cudaMemcpyAsync(b->step_ids+offset,b->host_ids+offset,count*sizeof(int),cudaMemcpyHostToDevice,stream);
    cudaMemcpyAsync(p->env.recurrent_terminals.data+offset,b->host_resets+offset,count*sizeof(float),cudaMemcpyHostToDevice,stream);
    cudaEventRecord(b->copy_end[buffer],stream);
    b->stats.prepare_seconds+=dc_branch_clock()-started;
}

__global__ static void dc_branch_entropy(const precision_t* logits,const unsigned char* mask,
        const int* rows,float* output,int mask_size,const float* actions,
        int* first_actions,float* first_probabilities,int max_first) {
    int point=blockIdx.x,row=rows[point],tid=threadIdx.x;
    __shared__ float maximum[256],sums[256],moments[256];
    __shared__ int counts[256];
    float local=-INFINITY;int count=0;
    for(int a=tid;a<mask_size;a+=256) if(mask[(long)row*mask_size+a]) {
        local=fmaxf(local,to_float(logits[(long)row*(mask_size+1)+a]));count++;
    }
    maximum[tid]=local;counts[tid]=count;__syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(tid<stride) {maximum[tid]=fmaxf(maximum[tid],maximum[tid+stride]);counts[tid]+=counts[tid+stride];}
        __syncthreads();
    }
    float sum=0,moment=0;
    for(int a=tid;a<mask_size;a+=256) if(mask[(long)row*mask_size+a]) {
        float shifted=to_float(logits[(long)row*(mask_size+1)+a])-maximum[0];
        float weight=expf(shifted);sum+=weight;moment+=weight*(-shifted);
    }
    sums[tid]=sum;moments[tid]=moment;__syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(tid<stride) {sums[tid]+=sums[tid+stride];moments[tid]+=moments[tid+stride];}
        __syncthreads();
    }
    if(tid==0) {
        output[point]=counts[0]>1?fminf(1,fmaxf(0,(logf(sums[0])+moments[0]/sums[0])/logf((float)counts[0]))):0;
        if(first_actions) {
            int parent=(int)actions[row*NUM_ATNS];
            float best[16];int chosen[16];
            for(int k=0;k<16;k++) {best[k]=-INFINITY;chosen[k]=-1;}
            // Softmax preserves logit ordering. Keep only the highest-probability
            // legal alternatives; the original trajectory already tries parent.
            for(int a=0;a<mask_size;a++) if(a!=parent&&a!=DC_NOOP&&mask[(long)row*mask_size+a]) {
                float value=to_float(logits[(long)row*(mask_size+1)+a]);
                for(int k=0;k<max_first;k++) if(value>best[k]) {
                    for(int j=max_first-1;j>k;j--) {best[j]=best[j-1];chosen[j]=chosen[j-1];}
                    best[k]=value;chosen[k]=a;break;
                }
            }
            for(int k=0;k<16;k++) {
                first_actions[point*16+k]=chosen[k];
                first_probabilities[point*16+k]=chosen[k]>=0?expf(best[k]-maximum[0])/sums[0]:0;
            }
        }
    }
}
static void dc_branch_measure(PuffeRL* p,int buffer,cudaStream_t stream) {
    auto* b=p->branching;int count=b->pending[buffer].size();if(!count) return;
    if(b->distinct_first_moves) {
        cudaEventRecord(b->post_copy_start[buffer],stream);
        for(auto item:b->pending[buffer]) {
            auto& point=b->points[item.slot];auto& env=p->vec->envs[item.environment];
            assert(env.game.board.turn==env.agent_color[0]);
            for(int side=0;side<2;side++) {
                dc_branch_copy_state(p,&env.agents[side],dc_branch_bank(b,item.slot,side,point.policies[side]),false,stream);
                if(b->verify) dc_branch_verify_state(p,&env.agents[side],dc_branch_bank(b,item.slot,side,point.policies[side]),stream);
            }
        }
        cudaEventRecord(b->post_copy_end[buffer],stream);
    }
    auto* acts=(DecoderActivations*)p->policies[0].buf_acts[buffer].decoder;
    dc_branch_entropy<<<count,256,0,stream>>>(acts->out.data,
        p->env.action_mask.data+(long)buffer*p->vec->agents_per_buf*DC_ACTIONS,
        b->entropy_rows_device[buffer],b->entropy_device[buffer],DC_ACTIONS,
        p->env.actions.data+(long)buffer*p->vec->agents_per_buf*NUM_ATNS,
        b->first_actions_device[buffer],b->first_probabilities_device[buffer],b->max_continuations);
    cudaMemcpyAsync(b->entropy_host[buffer],b->entropy_device[buffer],count*sizeof(float),cudaMemcpyDeviceToHost,stream);
    if(b->distinct_first_moves) {
        cudaMemcpyAsync(b->first_actions_host[buffer],b->first_actions_device[buffer],count*16*sizeof(int),cudaMemcpyDeviceToHost,stream);
        cudaMemcpyAsync(b->first_probabilities_host[buffer],b->first_probabilities_device[buffer],count*16*sizeof(float),cudaMemcpyDeviceToHost,stream);
    }
}
static void dc_branch_publish(PuffeRL* p,int buffer,int timestep) {
    auto* b=p->branching;std::lock_guard<std::mutex> lock(b->mutex);
    if(b->copied[buffer]) {
        float ms=0;cudaEventElapsedTime(&ms,b->copy_start[buffer],b->copy_end[buffer]);
        b->stats.rnn_clone_seconds+=ms*0.001;
    }
    if(b->distinct_first_moves&&!b->pending[buffer].empty()) {
        float ms=0;cudaEventElapsedTime(&ms,b->post_copy_start[buffer],b->post_copy_end[buffer]);
        b->stats.rnn_clone_seconds+=ms*0.001;
    }
    int index=0;
    for(auto item:b->pending[buffer]) {
        auto& point=b->points[item.slot];point.entropy=b->entropy_host[buffer][index];
        assert(isfinite(point.entropy)&&point.entropy>=0&&point.entropy<=1);
        auto& env=p->vec->envs[item.environment];
        int mover=point.game.board.turn==point.colors[0]?0:1;
        point.parent_action=(int)env.agents[mover].actions[0];point.ready=true;
        if(b->distinct_first_moves) {
            assert(mover==0);
            for(int k=0;k<b->max_continuations;k++) {
                int action=b->first_actions_host[buffer][index*16+k];
                if(action<0) break;
                assert(action!=point.parent_action&&env.agents[0].action_mask[action]);
                for(int j=0;j<k;j++) assert(action!=point.first_actions[j]);
                point.first_actions[k]=action;
                point.first_probabilities[k]=b->first_probabilities_host[buffer][index*16+k];
                point.first_count++;
            }
            assert(point.first_count>0);
        }
        index++;
        b->queues[dc_branch_key(p,point.stage,point.policies[1],point.colors[0]<0,point.game.board.turn<0)].push_back(item.slot);
        b->stats.generated[point.stage]++;
        b->stats.generated_colors[point.colors[0]<0][point.game.board.turn<0]++;
    }
    b->pending[buffer].clear();
    for(int e=p->vec->env_starts[buffer];e<p->vec->env_starts[buffer]+p->vec->env_counts[buffer];e++) {
        auto& meta=b->environments[e];if(meta.pending_child<0) continue;
        auto& point=b->points[meta.pending_child];auto& env=p->vec->envs[e];
        int mover=point.game.board.turn==point.colors[0]?0:1;
        b->stats.compared_first_actions++;
        b->stats.divergent_first_actions+=(int)env.agents[mover].actions[0]!=point.parent_action;
        meta.pending_child=-1;
    }
}
static void dc_branch_after_step(PuffeRL* p,int buffer) {
    auto* b=p->branching;std::lock_guard<std::mutex> lock(b->mutex);
    for(int e=p->vec->env_starts[buffer];e<p->vec->env_starts[buffer]+p->vec->env_counts[buffer];e++) {
        auto& meta=b->environments[e];meta.steps++;
        int row=dc_branch_physical(p,&p->vec->envs[e].agents[0]);
        if(p->vec->terminals[row]!=0) {b->stats.completed++;b->stats.completion_steps+=meta.steps;}
    }
}
__global__ static void dc_branch_transpose(int* dst,const int* src,int T,int B) {
    long i=(long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(long)T*B) return;
    dst[(i%B)*T+i/B]=src[i];
}
static void dc_branch_log(PuffeRL* p,Dict* log) {
    auto* b=p->branching;auto& s=b->stats;
    const char* names[]={"initial","middle","end"};
    double starts=s.started[0]+s.started[1]+s.started[2];
    for(int stage=0;stage<3;stage++) {
        char key[128];
        snprintf(key,sizeof(key),"branch/start_%s",names[stage]);dict_set(log,key,s.started[stage]);
        snprintf(key,sizeof(key),"branch/start_%s_fraction",names[stage]);dict_set(log,key,starts?s.started[stage]/starts:0);
        snprintf(key,sizeof(key),"branch/request_%s",names[stage]);dict_set(log,key,s.requested[stage]);
        snprintf(key,sizeof(key),"branch/fallback_%s",names[stage]);dict_set(log,key,s.fallback[stage]);
        snprintf(key,sizeof(key),"branch/generated_%s",names[stage]);dict_set(log,key,s.generated[stage]);
        snprintf(key,sizeof(key),"branch/start_%s_mean_ply",names[stage]);dict_set(log,key,s.started[stage]?s.selected_ply[stage]/s.started[stage]:0);
        snprintf(key,sizeof(key),"branch/target_%s_fraction",names[stage]);dict_set(log,key,b->probabilities[stage]);
    }
    dict_set(log,"branch/generated",s.generated[1]+s.generated[2]);dict_set(log,"branch/consumed",s.consumed);
    dict_set(log,"branch/distinct_roots_this_rollout",b->consumed_roots.size());
    dict_set(log,"branch/rejected_full",s.rejected_full);dict_set(log,"branch/rejected_stale",s.rejected_stale);
    dict_set(log,"branch/environment_clone_seconds",s.environment_clone_seconds);
    dict_set(log,"branch/rnn_clone_seconds",s.rnn_clone_seconds);dict_set(log,"branch/prepare_seconds",s.prepare_seconds);
    dict_set(log,"branch/selected_normalized_entropy",s.consumed?s.selected_entropy/s.consumed:0);
    dict_set(log,"branch/first_action_divergence",s.compared_first_actions?(double)s.divergent_first_actions/s.compared_first_actions:0);
    dict_set(log,"branch/completed_games",s.completed);
    dict_set(log,"branch/mean_new_episode_transitions",s.completed?(double)s.completion_steps/s.completed:0);
    dict_set(log,"branch/white_transitions",s.transitions_colors[0]);dict_set(log,"branch/black_transitions",s.transitions_colors[1]);
    dict_set(log,"branch/white_starts",s.starts_colors[0]);dict_set(log,"branch/black_starts",s.starts_colors[1]);
    double transitions=s.transitions_colors[0]+s.transitions_colors[1];
    dict_set(log,"branch/black_transition_fraction",transitions?s.transitions_colors[1]/transitions:0);
    double active=s.active_colors[0]+s.active_colors[1];
    dict_set(log,"branch/black_active_transition_fraction",active?s.active_colors[1]/active:0);
    double color_starts=s.starts_colors[0]+s.starts_colors[1];
    dict_set(log,"branch/black_start_fraction",color_starts?s.starts_colors[1]/color_starts:0);
    dict_set(log,"branch/verified_captures",s.verified_captures);
    dict_set(log,"branch/verified_restores",s.verified_restores);
    dict_set(log,"branch/distinct_first_moves",b->distinct_first_moves);
    dict_set(log,"branch/setup_moves",s.setup_moves);
    dict_set(log,"branch/setup_terminal",s.setup_terminal);
    dict_set(log,"branch/setup_seconds",s.setup_seconds);
    dict_set(log,"branch/setup_action_probability",s.setup_moves?s.setup_probability/s.setup_moves:0);
    dict_set(log,"branch/setup_training_transitions",0);
    dict_set(log,"branch/capture_probability",b->capture_probability);
    dict_set(log,"branch/max_captures_per_stage",b->max_captures_per_stage);
    dict_set(log,"branch/max_captures_per_game",b->max_captures_per_game);
    dict_set(log,"branch/capture_interval_min",b->capture_interval_min);
    dict_set(log,"branch/capture_interval_max",b->capture_interval_max);
    double captures=s.generated[1]+s.generated[2];
    dict_set(log,"branch/capture_mean_ply",captures?s.capture_ply_sum/captures:0);
    dict_set(log,"branch/capture_first_mean_ply",s.capture_first_count?(double)s.capture_first_ply_sum/s.capture_first_count:0);
    dict_set(log,"branch/capture_mean_eligible_gap",s.capture_gap_count?(double)s.capture_gap_sum/s.capture_gap_count:0);
    dict_set(log,"branch/capture_adjacent_fraction",s.capture_gap_count?(double)s.capture_adjacent/s.capture_gap_count:0);
    const char* capture_names[]={"before_24","24_to_31","32_to_47","48_plus"};
    for(int i=0;i<4;i++) {
        char key[128];snprintf(key,sizeof(key),"branch/capture_ply_%s_fraction",capture_names[i]);
        dict_set(log,key,captures?s.capture_bins[i]/captures:0);
    }
    for(int color=0;color<2;color++) for(int turn=0;turn<2;turn++) {
        char key[128];snprintf(key,sizeof(key),"branch/generated_%s_%s_to_move",color?"black":"white",turn?"black":"white");
        dict_set(log,key,s.generated_colors[color][turn]);
        snprintf(key,sizeof(key),"branch/consumed_%s_%s_to_move",color?"black":"white",turn?"black":"white");
        dict_set(log,key,s.consumed_colors[color][turn]);
    }
}
