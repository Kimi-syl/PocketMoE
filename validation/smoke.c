#include "pocketmoe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int32_t record(void *ctx, uint32_t id, const uint8_t *bytes, size_t n) {
    uint32_t *token = ctx;
    *token = id;
    printf("id=%u piece=%.*s\n",id,(int)n,(const char *)bytes);
    return 0;
}
#define CHECK(test) do { if (!(test)) { fprintf(stderr,"line %d: %s (%s)\n",__LINE__,#test,pmoe_error()); return 1; } } while (0)

int main(int argc,char **argv) {
    CHECK(pmoe_open(NULL)==NULL);
    CHECK(strlen(pmoe_error())>0);
    if (argc==1) return 0;
    CHECK(argc==4);
    PmoeConfig cfg={PMOE_ABI,98304,128,4,PMOE_PREFETCH,0,argv[1],argv[2],NULL,argv[3]};
    PmoeHandle *handle=pmoe_open(&cfg);
    CHECK(handle);
    PmoeStats stats={0};
    uint32_t token=0;
    const uint8_t prompt[]="Hello\n";
    CHECK(pmoe_run(handle,prompt,sizeof(prompt)-1,98304,0,NULL,NULL,&stats)==PMOE_OVERFLOW);
    CHECK(pmoe_run(handle,prompt,sizeof(prompt)-1,3,0,record,&token,&stats)==0);
    CHECK(stats.stopped && stats.generated==1 && stats.prompt==2 && token==40);
    PmoeLayer layer={0};
    CHECK(pmoe_layer(handle,39,&layer)==0);
    CHECK(layer.requests==24 && layer.total_us>0);
    CHECK(pmoe_layer(handle,40,&layer)==PMOE_ERROR);
    CHECK(pmoe_reset(handle)==0);
    CHECK(pmoe_restore(handle)==0);
    CHECK(pmoe_run(handle,NULL,0,1,PMOE_RESUME,record,&token,&stats)==0);
    CHECK(stats.prompt==3 && stats.cached==3 && stats.generated==1);
    printf("restored prefix=%llu tokens, layer 39 requests=%llu, prefetch hits=%llu\n",
        (unsigned long long)stats.cached,(unsigned long long)layer.requests,(unsigned long long)layer.prefetch_hits);
    pmoe_close(handle);
    return 0;
}
