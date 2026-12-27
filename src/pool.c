#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>

#include "pool.h"

struct worker {
    struct ba_pool *pool;
    pthread_t thread;
    int id;
};

struct ba_pool {
    struct worker *workers;
    int n_threads;
    pthread_mutex_t lock;
    pthread_cond_t wake, idle;
    unsigned round;
    int busy;
    bool open, quit;
    ba_job job;
    void *ctx;
    int n;
    atomic_int next;
};

static void drain(struct ba_pool *p, int id)
{
    int i;
    while ((i = atomic_fetch_add(&p->next, 1)) < p->n)
        p->job(p->ctx, i, id);
}

static void *work(void *arg)
{
    struct worker *self = arg;
    struct ba_pool *p = self->pool;
    unsigned seen = 0;
    void *volatile arena = malloc(4096);
    free(arena);
    pthread_mutex_lock(&p->lock);
    while (true) {
        while (!p->quit && p->round == seen)
            pthread_cond_wait(&p->wake, &p->lock);
        if (p->quit)
            break;
        seen = p->round;
        if (!p->open)
            continue;
        p->busy++;
        pthread_mutex_unlock(&p->lock);
        drain(p, self->id);
        pthread_mutex_lock(&p->lock);
        if (!--p->busy)
            pthread_cond_signal(&p->idle);
    }
    pthread_mutex_unlock(&p->lock);
    return NULL;
}

struct ba_pool *ba_pool_create(int threads)
{
    struct ba_pool *p = calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->wake, NULL);
    pthread_cond_init(&p->idle, NULL);
    p->workers = calloc(threads, sizeof(*p->workers));
    for (int i = 1; p->workers && i < threads; i++) {
        struct worker *w = &p->workers[p->n_threads];
        *w = (struct worker) {.pool = p, .id = i};
        if (pthread_create(&w->thread, NULL, work, w))
            break;
        p->n_threads++;
    }
    return p;
}

void ba_pool_free(struct ba_pool *p)
{
    if (!p)
        return;
    pthread_mutex_lock(&p->lock);
    p->quit = true;
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->lock);
    for (int i = 0; i < p->n_threads; i++)
        pthread_join(p->workers[i].thread, NULL);
    pthread_mutex_destroy(&p->lock);
    pthread_cond_destroy(&p->wake);
    pthread_cond_destroy(&p->idle);
    free(p->workers);
    free(p);
}

void ba_pool_run(struct ba_pool *p, ba_job job, void *ctx, int n)
{
    if (!p || !p->n_threads || n < 2) {
        for (int i = 0; i < n; i++)
            job(ctx, i, 0);
        return;
    }
    pthread_mutex_lock(&p->lock);
    p->job = job;
    p->ctx = ctx;
    p->n = n;
    atomic_store(&p->next, 0);
    p->open = true;
    p->round++;
    if (n > p->n_threads)
        pthread_cond_broadcast(&p->wake);
    for (int i = 1; n <= p->n_threads && i < n; i++)
        pthread_cond_signal(&p->wake);
    pthread_mutex_unlock(&p->lock);
    drain(p, 0);
    pthread_mutex_lock(&p->lock);
    p->open = false;
    while (p->busy)
        pthread_cond_wait(&p->idle, &p->lock);
    pthread_mutex_unlock(&p->lock);
}
