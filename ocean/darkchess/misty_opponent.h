#pragma once
#include "rules.h"

// Experimental, redacted, stateful IPC. Neither a FEN nor hidden cells cross
// this boundary. The separate Python/Rust process owns each engine belief.
typedef struct {
    unsigned long long episode;
    int own_ply;
    char own_move[6],own_view[65];
} DCMistyState;

#ifdef __linux__
#include <sys/un.h>
#include <sys/time.h>
static __thread int dc_misty_fd=-1;
static int dc_misty_action(const DCBoard* board,DCMistyState* state,const void* lane) {
    const char* path=getenv("DARKCHESS_MISTY_SOCKET");
    if(!path||strlen(path)>=sizeof(((struct sockaddr_un*)0)->sun_path))return -1;
    if(dc_misty_fd<0) {
        dc_misty_fd=socket(AF_UNIX,SOCK_STREAM,0);
        if(dc_misty_fd<0)return -1;
        fcntl(dc_misty_fd,F_SETFD,FD_CLOEXEC);
        struct timeval timeout={60,0};
        setsockopt(dc_misty_fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
        setsockopt(dc_misty_fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
        struct sockaddr_un address={0};address.sun_family=AF_UNIX;
        strcpy(address.sun_path,path);
        if(connect(dc_misty_fd,(struct sockaddr*)&address,sizeof(address))) {
            close(dc_misty_fd);dc_misty_fd=-1;return -1;
        }
    }
    char view[65],request[8192],response[128];dc_view(board,board->turn,view);
    int used=snprintf(request,sizeof(request),"%ld:%llx %llu %d %d %d %s %s %s ",
        (long)getpid(),(unsigned long long)(uintptr_t)lane,state->episode,board->turn,board->ply,
        state->own_ply,state->own_ply<0?"-":state->own_move,
        state->own_ply<0?"-":state->own_view,view);
    DCMove moves[DC_MAX_MOVES];int count=dc_moves(board,board->turn,moves);
    for(int i=0;i<count;i++) {
        char uci[6];dc_uci(moves[i],uci);
        used+=snprintf(request+used,sizeof(request)-used,"%s%d:%s",i?",":"",dc_action(moves[i],board->turn),uci);
        if(used>=(int)sizeof(request)-2)return -1;
    }
    request[used++]='\n';int sent=0,action=-1;
    while(sent<used) {
        ssize_t n=send(dc_misty_fd,request+sent,used-sent,MSG_NOSIGNAL);
        if(n<=0)goto fail;sent+=(int)n;
    }
    used=0;
    while(used<(int)sizeof(response)-1) {
        ssize_t n=read(dc_misty_fd,response+used,1);
        if(n<=0)goto fail;
        if(response[used++]=='\n')break;
    }
    response[used]=0;
    if(sscanf(response,"%d",&action)!=1)return -1;
    for(int i=0;i<count;i++)if(dc_action(moves[i],board->turn)==action) {
        dc_uci(moves[i],state->own_move);return action;
    }
    return -1;
fail:
    close(dc_misty_fd);dc_misty_fd=-1;return -1;
}
#else
static int dc_misty_action(const DCBoard* b,DCMistyState* s,const void* lane) {
    (void)b;(void)s;(void)lane;return -1;
}
#endif

static void dc_opponent_latency(int kind,double seconds) {
    // Per-thread files avoid a shared writer lock in measured environment code.
    static __thread FILE* output=NULL;
    static __thread int checked=0;
    if(!checked) {
        checked=1;const char* prefix=getenv("DARKCHESS_OPPONENT_LATENCY_PREFIX");
        if(prefix&&*prefix) {
            char path[4096];snprintf(path,sizeof(path),"%s-%ld-%lu.csv",prefix,(long)getpid(),(unsigned long)pthread_self());
            output=fopen(path,"w");
        }
    }
    if(output){fprintf(output,"%d,%.9f\n",kind,seconds);fflush(output);}
}
