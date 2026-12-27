#include <limits.h>
#include <stdlib.h>

#include "index.h"

struct keyed {
    uint64_t key;
    int i;
};

static long long event_end(const ASS_Event *e)
{
    return e->Start + e->Duration;
}

static uint64_t stack_key(const ASS_Event *e)
{
    return (uint64_t) ((uint32_t) e->Layer ^ 1u << 31) << 32 | ((uint32_t) e->ReadOrder ^ 1u << 31);
}

static struct keyed *sort_keyed(struct keyed *v, struct keyed *spare, int n)
{
    uint64_t low = UINT64_MAX, high = 0;
    for (int i = 0; i < n; i++) {
        low = v[i].key < low ? v[i].key : low;
        high = v[i].key > high ? v[i].key : high;
    }
    for (int shift = 0; shift < 64 && (high - low) >> shift; shift += 11) {
        int at[2048] = {0}, sum = 0;
        for (int i = 0; i < n; i++)
            at[(v[i].key - low) >> shift & 2047]++;
        for (int i = 0; i < 2048; i++) {
            int count = at[i];
            at[i] = sum;
            sum += count;
        }
        for (int i = 0; i < n; i++)
            spare[at[(v[i].key - low) >> shift & 2047]++] = v[i];
        struct keyed *swap = v;
        v = spare;
        spare = swap;
    }
    return v;
}

static void refresh_ends(struct ba_index *x, const ASS_Event *events, int from, int to)
{
    for (int i = from; i < to; i++)
        x->max_end[x->leaves + i] = event_end(&events[x->order[i]]);
    from += x->leaves;
    to += x->leaves - 1;
    while (from <= to && from > 1) {
        from /= 2;
        to /= 2;
        for (int i = from; i <= to; i++) {
            long long a = x->max_end[2 * i], b = x->max_end[2 * i + 1];
            x->max_end[i] = a > b ? a : b;
        }
    }
}

void ba_index_free(struct ba_index *x)
{
    free(x->order);
    free(x->stacked);
    free(x->rank);
    free(x->max_end);
    *x = (struct ba_index) {0};
}

static bool rebuild(struct ba_index *x, const ASS_Track *t)
{
    int n = t->n_events;
    ba_index_free(x);
    x->leaves = 1;
    while (x->leaves < n)
        x->leaves *= 2;
    struct keyed *room = malloc(2 * (size_t) n * sizeof(*room));
    x->order = malloc(x->leaves * sizeof(*x->order));
    x->stacked = malloc(x->leaves * sizeof(*x->stacked));
    x->rank = malloc(x->leaves * sizeof(*x->rank));
    x->max_end = malloc(2 * (size_t) x->leaves * sizeof(*x->max_end));
    if (!room || !x->order || !x->stacked || !x->rank || !x->max_end) {
        free(room);
        ba_index_free(x);
        return false;
    }
    for (int i = 0; i < n; i++)
        room[i] = (struct keyed) {(uint64_t) t->events[i].Start ^ 1ull << 63, i};
    const struct keyed *sorted = sort_keyed(room, room + n, n);
    for (int i = 0; i < n; i++)
        x->order[i] = sorted[i].i;
    for (int i = 0; i < n; i++)
        room[i] = (struct keyed) {stack_key(&t->events[i]), i};
    sorted = sort_keyed(room, room + n, n);
    for (int i = 0; i < n; i++) {
        x->stacked[i] = sorted[i].i;
        x->rank[sorted[i].i] = i;
    }
    free(room);
    for (int i = 0; i < 2 * x->leaves; i++)
        x->max_end[i] = LLONG_MIN;
    refresh_ends(x, t->events, 0, n);
    x->n = n;
    x->generation = t->parser_priv->generation;
    x->checked = true;
    return true;
}

static bool still_true(const struct ba_index *x, const ASS_Event *events)
{
    long long last = LLONG_MIN;
    for (int i = 0; i < x->n; i++) {
        const ASS_Event *e = &events[x->order[i]];
        if (e->Start < last || event_end(e) != x->max_end[x->leaves + i])
            return false;
        last = e->Start;
    }
    return true;
}

static void insert(struct ba_index *x, const ASS_Event *events, int i)
{
    int at = x->n++;
    for (; at > 0 && events[x->order[at - 1]].Start > events[i].Start; at--)
        x->order[at] = x->order[at - 1];
    x->order[at] = i;
    refresh_ends(x, events, at, x->n);

    uint64_t key = stack_key(&events[i]);
    for (at = i; at > 0 && stack_key(&events[x->stacked[at - 1]]) > key; at--) {
        x->stacked[at] = x->stacked[at - 1];
        x->rank[x->stacked[at]] = at;
    }
    x->stacked[at] = i;
    x->rank[i] = at;
}

static bool update(struct ba_index *x, const ASS_Track *t)
{
    if (!x->order || x->generation != t->parser_priv->generation || x->n > t->n_events ||
        t->n_events > x->leaves || t->n_events - x->n > 64)
        return rebuild(x, t);
    if ((!x->checked || x->n < t->n_events) && !still_true(x, t->events))
        return rebuild(x, t);
    x->checked = true;
    while (x->n < t->n_events)
        insert(x, t->events, x->n);
    return true;
}

const struct ba_index *ba_index_of(ASS_Track *t)
{
    struct parser_priv *pp = t->parser_priv;
    if (!t->n_events)
        return NULL;
    pthread_mutex_lock(&pp->index_lock);
    bool ok = update(&pp->index, t);
    pthread_mutex_unlock(&pp->index_lock);
    return ok ? &pp->index : NULL;
}

int ba_index_started(const struct ba_index *x, const ASS_Track *t, long long now)
{
    int lo = 0, hi = x->n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (t->events[x->order[mid]].Start <= now)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}
