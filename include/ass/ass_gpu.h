#ifndef LIBASS_ASS_GPU_H
#define LIBASS_ASS_GPU_H

#include <libplacebo/gpu.h>

#include "ass.h"

typedef struct ass_gpu ASS_GPU;

typedef struct ass_gpu_place {
    int x, y, w, h;
} ASS_GPUPlace;

ASS_GPU *ass_gpu_create(pl_gpu gpu);
void ass_gpu_destroy(ASS_GPU *g);
bool ass_gpu_draw(ASS_GPU *g, const ASS_Scene *scene, pl_tex *atlas, ASS_GPUPlace *places);
uint64_t ass_gpu_elapsed(ASS_GPU *g);
bool ass_gpu_behind(ASS_GPU *g);

#endif
