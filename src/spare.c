#include <pthread.h>
#include <stdbool.h>

#include "spare.h"
#include "sys.h"

#define ALIGN 64
#define SMALLEST 9
#define PAGED ((size_t) 1 << 16)
#define STEPS 4
#define CLASSES (19 * STEPS)
#define ROOMIER 3
#define MOST ((size_t) 96 << 20)

struct spare {
    struct spare *next;
};

static struct {
    pthread_mutex_t lock;
    struct spare *list[CLASSES];
    int n[CLASSES], idle[CLASSES];
    size_t held;
    int users;
} spares = {.lock = PTHREAD_MUTEX_INITIALIZER};

static size_t class_size(int c)
{
    return (size_t) (STEPS + c % STEPS) << (SMALLEST - 2 + c / STEPS);
}

static int class_of(size_t size)
{
    if (size > class_size(CLASSES - 1))
        return -1;
    int c = 0;
    while (class_size(c + STEPS) <= size)
        c += STEPS;
    while (class_size(c) < size)
        c++;
    return c;
}

static void *get_room(size_t size)
{
    return size < PAGED ? ba_aligned_alloc(ALIGN, size) : ba_pages_alloc(size);
}

static void free_room(void *px, size_t size)
{
    if (size < PAGED)
        ba_aligned_free(px);
    else
        ba_pages_free(px, size);
}

static struct spare *take(int c)
{
    struct spare *s = spares.list[c];
    if (!s)
        return NULL;
    spares.list[c] = s->next;
    spares.held -= class_size(c);
    if (--spares.n[c] < spares.idle[c])
        spares.idle[c] = spares.n[c];
    return s;
}

static void release(int c, int n)
{
    while (n-- > 0)
        free_room(take(c), class_size(c));
}

void ba_spare_open(void)
{
    pthread_mutex_lock(&spares.lock);
    spares.users++;
    pthread_mutex_unlock(&spares.lock);
}

void ba_spare_close(void)
{
    pthread_mutex_lock(&spares.lock);
    if (!--spares.users) {
        for (int c = 0; c < CLASSES; c++)
            release(c, spares.n[c]);
    }
    pthread_mutex_unlock(&spares.lock);
}

void ba_spare_tidy(void)
{
    pthread_mutex_lock(&spares.lock);
    for (int c = 0; c < CLASSES; c++) {
        release(c, spares.idle[c]);
        spares.idle[c] = spares.n[c];
    }
    pthread_mutex_unlock(&spares.lock);
}

uint8_t *ba_spare_get(size_t size, size_t *room)
{
    *room = size;
    int c = class_of(size), fit = c;
    if (c < 0)
        return ba_aligned_alloc(ALIGN, size);
    pthread_mutex_lock(&spares.lock);
    while (fit < CLASSES - 1 && fit < c + ROOMIER && !spares.list[fit])
        fit++;
    struct spare *s = take(fit);
    pthread_mutex_unlock(&spares.lock);
    *room = class_size(s ? fit : c);
    return s ? (uint8_t *) s : get_room(*room);
}

void ba_spare_put(uint8_t *px, size_t room)
{
    int c = px ? class_of(room) : -1;
    if (c < 0) {
        ba_aligned_free(px);
        return;
    }
    pthread_mutex_lock(&spares.lock);
    bool keep = spares.users && spares.held + class_size(c) <= MOST;
    if (keep) {
        struct spare *s = (struct spare *) px;
        s->next = spares.list[c];
        spares.list[c] = s;
        spares.n[c]++;
        spares.held += class_size(c);
    }
    pthread_mutex_unlock(&spares.lock);
    if (!keep)
        free_room(px, class_size(c));
}
