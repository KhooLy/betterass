#pragma once

struct ba_pool;

typedef void (*ba_job)(void *ctx, int index, int worker);

struct ba_pool *ba_pool_create(int threads);
void ba_pool_free(struct ba_pool *pool);
void ba_pool_run(struct ba_pool *pool, ba_job job, void *ctx, int n);
