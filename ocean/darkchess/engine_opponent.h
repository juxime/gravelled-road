#pragma once
#include "rules.h"

// Privileged sparring opponent only. Never called by policy inference or used
// to construct learner observations. One persistent local UCI engine per thread.
#ifdef __linux__
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern char** environ;

typedef struct {
    int fd;
    pid_t pid;
    int skill;
    char buffer[8192];
    size_t used;
} DCUCI;
static __thread DCUCI dc_uci_client={-1,0,-1,{0},0};

// Optional, bounded PPO-only memoization. Four engine samples per exact FEN
// retain skill-level variation. Search settings are part of the key; every hit
// is still checked against the native referee. Offline teachers leave it off.
#define DC_ENGINE_CACHE_SLOTS 8192
typedef struct {char fen[128];int skill,nodes,depth,count,actions[4];} DCEngineCacheEntry;
static __thread DCEngineCacheEntry* dc_engine_cache=NULL;
static __thread uint64_t dc_engine_cache_rng=UINT64_C(0x9e3779b97f4a7c15);
static __thread unsigned long dc_engine_cache_hits=0,dc_engine_cache_queries=0;

static double dc_engine_clock(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}

// Reload once per second per environment thread, then apply only on new games.
// The shared controller atomically replaces this tiny, non-secret settings file.
static int dc_engine_curriculum(float* share,float* advice,int* skill,int* neural_fallback,int* opening_moves) {
    static __thread double checked=-2;
    static __thread int valid=0;
    static __thread float cached_share=0,cached_advice=0;
    static __thread int cached_skill=-1,cached_fallback=0,cached_opening=0;
    const char* path=getenv("DARKCHESS_ENGINE_CURRICULUM_FILE");
    if(!path||!*path)return 0;
    double now=dc_engine_clock();
    if(now-checked>=1) {
        checked=now;FILE* file=fopen(path,"r");
        if(file) {
            int level,next_skill=-1,next_fallback=0,next_opening=0;float next_share,next_advice;
            char line[256];
            int fields=fgets(line,sizeof(line),file)?sscanf(line,"%d %f %f %d %d %d",&level,&next_share,&next_advice,&next_skill,&next_fallback,&next_opening):0;
            if((fields==3||fields==5||fields==6)&&level>=0
                    &&next_skill>=-1&&next_skill<=20&&(next_fallback==0||next_fallback==1)
                    &&(fields<6||(next_opening>0&&next_opening<=DC_MAX_PLIES))
                    &&isfinite(next_share)&&next_share>=0&&next_share<=.25f
                    &&isfinite(next_advice)&&next_advice>=0&&next_advice<=1) {
                cached_share=next_share;cached_advice=next_advice;
                cached_skill=next_skill;cached_fallback=next_fallback;cached_opening=next_opening;valid=1;
            }
            fclose(file);
        }
    }
    if(valid){*share=cached_share;*advice=cached_advice;
        if(cached_skill>=0)*skill=cached_skill;
        *neural_fallback=cached_fallback;
        // A zero prefix identifies a mixed or ordinary frozen-pool lane.
        if(*opening_moves>0&&cached_opening>0)*opening_moves=cached_opening;}
    return valid;
}

static void dc_engine_close(void) {
    DCUCI* c=&dc_uci_client;
    if(c->fd>=0)close(c->fd);
    if(c->pid>0) {
        kill(c->pid,SIGKILL);
        while(waitpid(c->pid,NULL,0)<0&&errno==EINTR){}
    }
    c->fd=-1;c->pid=0;c->used=0;
}

static int dc_engine_send(const char* message) {
    size_t length=strlen(message),sent=0;
    while(sent<length) {
        ssize_t n=send(dc_uci_client.fd,message+sent,length-sent,MSG_NOSIGNAL);
        if(n<0&&errno==EINTR)continue;
        if(n<=0)return 0;
        sent+=(size_t)n;
    }
    return 1;
}

static int dc_engine_line(char* output,size_t capacity,double deadline) {
    DCUCI* c=&dc_uci_client;
    for(;;) {
        char* newline=(char*)memchr(c->buffer,'\n',c->used);
        if(newline) {
            size_t length=(size_t)(newline-c->buffer)+1;
            if(length>=capacity)return 0;
            memcpy(output,c->buffer,length);output[length]=0;
            memmove(c->buffer,c->buffer+length,c->used-length);c->used-=length;
            return 1;
        }
        int milliseconds=(int)((deadline-dc_engine_clock())*1000);
        if(milliseconds<=0||c->used==sizeof(c->buffer))return 0;
        struct pollfd poller={c->fd,POLLIN,0};
        int ready=poll(&poller,1,milliseconds);
        if(ready<0&&errno==EINTR)continue;
        if(ready<=0)return 0;
        ssize_t n=read(c->fd,c->buffer+c->used,sizeof(c->buffer)-c->used);
        if(n<0&&errno==EINTR)continue;
        if(n<=0)return 0;
        c->used+=(size_t)n;
    }
}

static int dc_engine_number(const char* key,int fallback,int maximum) {
    const char* text=getenv(key);
    if(!text)return fallback;
    char* end=NULL;long value=strtol(text,&end,10);
    assert(end&&!*end&&value>=0&&value<=maximum);
    return (int)value;
}

static int dc_engine_start(int skill) {
    DCUCI* c=&dc_uci_client;
    if(c->fd>=0) {
        if(c->skill!=skill) {
            char option[80];snprintf(option,sizeof(option),"setoption name Skill Level value %d\n",skill);
            if(!dc_engine_send(option))return 0;
            c->skill=skill;
        }
        return 1;
    }
    const char* path=getenv("DARKCHESS_ENGINE");
    if(!path||!*path)return 0;
    int sockets[2];
    if(socketpair(AF_UNIX,SOCK_STREAM,0,sockets))return 0;
    fcntl(sockets[0],F_SETFD,FD_CLOEXEC);fcntl(sockets[1],F_SETFD,FD_CLOEXEC);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions,sockets[1],STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions,sockets[1],STDOUT_FILENO);
    posix_spawn_file_actions_addopen(&actions,STDERR_FILENO,"/dev/null",O_WRONLY,0);
    posix_spawn_file_actions_addclose(&actions,sockets[0]);
    posix_spawn_file_actions_addclose(&actions,sockets[1]);
    char* argv[]={(char*)path,NULL};
    int error=posix_spawn(&c->pid,path,&actions,NULL,argv,environ);
    posix_spawn_file_actions_destroy(&actions);close(sockets[1]);
    if(error){close(sockets[0]);c->pid=0;return 0;}
    c->fd=sockets[0];c->used=0;
    char line[8192],settings[256];double deadline=dc_engine_clock()+3;
    if(!dc_engine_send("uci\n"))return 0;
    do {if(!dc_engine_line(line,sizeof(line),deadline))return 0;} while(strncmp(line,"uciok",5));
    snprintf(settings,sizeof(settings),"setoption name Threads value 1\nsetoption name Hash value 1\n"
        "setoption name Skill Level value %d\nsetoption name Minimum Thinking Time value 0\nisready\n",
        skill);
    c->skill=skill;
    if(!dc_engine_send(settings))return 0;
    do {if(!dc_engine_line(line,sizeof(line),deadline))return 0;} while(strncmp(line,"readyok",7));
    return 1;
}

static void dc_engine_fen(const DCBoard* board,char fen[128]) {
    char* p=fen;const char* symbols=" PNBRQK";
    for(int rank=7;rank>=0;rank--) {
        int empty=0;
        for(int file=0;file<8;file++) {
            int piece=board->cells[rank*8+file];assert(abs(piece)<=DC_KING);
            if(!piece){empty++;continue;}
            if(empty){*p++=(char)('0'+empty);empty=0;}
            char ch=symbols[abs(piece)];*p++=piece>0?ch:(char)(ch+'a'-'A');
        }
        if(empty)*p++=(char)('0'+empty);
        if(rank)*p++='/';
    }
    *p++=' ';*p++=board->turn==1?'w':'b';*p++=' ';
    if(!board->castling)*p++='-';
    else for(int i=0;i<4;i++)if(board->castling&(1<<i))*p++="KQkq"[i];
    *p++=' ';
    if(board->ep<0)*p++='-';
    else {*p++=(char)('a'+board->ep%8);*p++=(char)('1'+board->ep/8);}
    snprintf(p,(size_t)(fen+128-p)," %d %d",board->halfmove,board->ply/2+1);
}

// -1: engine unavailable/protocol error; -2: standard terminal unsupported by
// UCI. The environment handles either through its native referee and logs it.
static int dc_engine_action_at_skill(const DCBoard* board,int skill) {
    DCMove moves[DC_MAX_MOVES];int count=dc_moves(board,board->turn,moves);
    for(int i=0;i<count;i++)if(board->cells[moves[i].to]==-board->turn*DC_KING)
        return dc_action(moves[i],board->turn);
    char fen[128],command[256],line[8192],move[16];dc_engine_fen(board,fen);
    int nodes=dc_engine_number("DARKCHESS_ENGINE_NODES",64,4096);
    int depth=dc_engine_number("DARKCHESS_ENGINE_DEPTH",1,8);
    assert(nodes>0&&depth>0);
    DCEngineCacheEntry* entry=NULL;
    dc_engine_cache_queries++;
    if(dc_engine_number("DARKCHESS_ENGINE_CACHE",0,1)) {
        if(!dc_engine_cache)dc_engine_cache=(DCEngineCacheEntry*)calloc(DC_ENGINE_CACHE_SLOTS,sizeof(DCEngineCacheEntry));
        assert(dc_engine_cache);
        uint64_t hash=UINT64_C(14695981039346656037);
        for(const char* p=fen;*p;p++){hash^=(unsigned char)*p;hash*=UINT64_C(1099511628211);}
        entry=&dc_engine_cache[hash%DC_ENGINE_CACHE_SLOTS];
        if(strcmp(entry->fen,fen)||entry->skill!=skill||entry->nodes!=nodes||entry->depth!=depth) {
            memset(entry,0,sizeof(*entry));strcpy(entry->fen,fen);
            entry->skill=skill;entry->nodes=nodes;entry->depth=depth;
        }
        if(entry->count==4) {
            int action=entry->actions[dc_random(&dc_engine_cache_rng)%4];
            for(int i=0;i<count;i++)if(dc_action(moves[i],board->turn)==action) {
                dc_engine_cache_hits++;return action;
            }
            entry->count=0;
        }
    }
    if(!dc_engine_start(skill)){dc_engine_close();return -1;}
    snprintf(command,sizeof(command),"position fen %s\ngo depth %d nodes %d\n",fen,depth,nodes);
    if(!dc_engine_send(command)){dc_engine_close();return -1;}
    double deadline=dc_engine_clock()+.25;
    for(;;) {
        if(!dc_engine_line(line,sizeof(line),deadline)){dc_engine_close();return -1;}
        if(sscanf(line,"bestmove %15s",move)!=1)continue;
        if(!strcmp(move,"0000")||!strcmp(move,"(none)"))return -2;
        for(int i=0;i<count;i++) {
            char uci[6];dc_uci(moves[i],uci);
            if(!strcmp(uci,move)) {
                int action=dc_action(moves[i],board->turn);
                if(entry&&entry->count<4)entry->actions[entry->count++]=action;
                return action;
            }
        }
        dc_engine_close();return -1;
    }
}
static int dc_engine_action(const DCBoard* board) {
    return dc_engine_action_at_skill(board,dc_engine_number("DARKCHESS_ENGINE_SKILL",0,20));
}
#else
static unsigned long dc_engine_cache_hits=0;
static double dc_engine_clock(void){return 0;}
static int dc_engine_curriculum(float* share,float* advice,int* skill,int* neural_fallback,int* opening_moves){(void)share;(void)advice;(void)skill;(void)neural_fallback;(void)opening_moves;return 0;}
static void dc_engine_close(void){}
static int dc_engine_action_at_skill(const DCBoard* board,int skill){(void)board;(void)skill;return -1;}
static int dc_engine_action(const DCBoard* board){(void)board;return -1;}
#endif
