#pragma once

// Optional machine-readable scalar stream. Consumed by the lightweight Python
// TensorBoard bridge; no logging dependency enters the native trainer.
static FILE* puf_metrics_open(Ini* ini) {
    const char* path=puf_ini_get_str(ini,"base","metrics_jsonl");
    if(!path||!strcmp(path,"None")) return NULL;
    FILE* stream=fopen(path,"w");assert(stream&&"Create the metrics JSONL parent directory first");
    return stream;
}
static void puf_metrics_write(FILE* stream,const Dict* log) {
    if(!stream) return;
    timespec now;clock_gettime(CLOCK_REALTIME,&now);
    fprintf(stream,"{\"wall_time\":%.9f,\"metrics\":{",now.tv_sec+now.tv_nsec*1e-9);
    int first=1;
    for(int i=0;i<log->size;i++) {
        const DictItem* item=&log->items[i];
        if(!isfinite(item->value)) continue;
        if(!first) fputc(',',stream);first=0;fputc('"',stream);
        for(const char* c=item->key;*c;c++) {
            if(*c=='"'||*c=='\\') fputc('\\',stream);
            if((unsigned char)*c<32) fprintf(stream,"\\u%04x",(unsigned char)*c);
            else fputc(*c,stream);
        }
        fprintf(stream,"\":%.17g",item->value);
    }
    fputs("}}\n",stream);assert(fflush(stream)==0);
}
