#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <zlib.h>

#include "sheet.h"

#define HEAD_SIZE 4096
#define PEEK_MS 600
#define LINGER_MS 300
#define FORGET_MS 3000
#define MAX_SHEETS 600
#define CHUNK_FIELDS 8
#define ADOPT_MIN (256 << 10)

struct ba_unpacker {
    pthread_mutex_t lock;
    pthread_cond_t wake;
    pthread_t threads[4];
    int n_threads;
    bool quit;
    struct ba_sheet *head, **tail;
    struct ba_sheet **sheets;
    int n, cap;
    long long now;
};

struct ba_sheet *ba_sheet_of(const ASS_Event *event)
{
    return event->render_priv ? event->render_priv->sheet : NULL;
}

static struct ba_sheet *new_sheet(void)
{
    struct ba_sheet *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    pthread_mutex_init(&s->lock, NULL);
    pthread_cond_init(&s->done, NULL);
    return s;
}

static void free_sheet(struct ba_sheet *s)
{
    pthread_mutex_destroy(&s->lock);
    pthread_cond_destroy(&s->done);
    ba_mosaic_free(&s->m);
    free(s->packed);
    free(s->text);
    free(s);
}

static char *inflate_text(const uint8_t *data, size_t size)
{
    z_stream z = {.next_in = (uint8_t *) data, .avail_in = size};
    size_t cap = size * 4 + 256;
    char *buf = malloc(cap + 1);
    if (!buf || inflateInit(&z) != Z_OK) {
        free(buf);
        return NULL;
    }
    int status = Z_OK;
    while (status == Z_OK) {
        if (z.total_out == cap) {
            char *grown = realloc(buf, cap * 2 + 1);
            if (!grown)
                break;
            buf = grown;
            cap *= 2;
        }
        z.next_out = (uint8_t *) buf + z.total_out;
        z.avail_out = cap - z.total_out < UINT_MAX ? cap - z.total_out : UINT_MAX;
        status = inflate(&z, Z_NO_FLUSH);
    }
    buf[z.total_out] = 0;
    inflateEnd(&z);
    char *text = buf;
    for (int i = 0; text && i < CHUNK_FIELDS; i++) {
        text = strchr(text, ',');
        text = text ? text + 1 : NULL;
    }
    if (text)
        memmove(buf, text, strlen(text) + 1);
    else
        buf[0] = 0;
    return buf;
}

static void unpack(struct ba_sheet *s)
{
    struct ba_mosaic m = {0};
    char *text = NULL;
    bool ok = ba_mosaic_inflate(&m, s->packed, s->size, CHUNK_FIELDS);
    if (!ok)
        text = inflate_text(s->packed, s->size);
    pthread_mutex_lock(&s->lock);
    s->m = m;
    s->text = text;
    s->state = ok ? SHEET_READY : SHEET_FAILED;
    pthread_cond_broadcast(&s->done);
    pthread_mutex_unlock(&s->lock);
}

static bool claim(struct ba_sheet *s)
{
    pthread_mutex_lock(&s->lock);
    bool mine = s->state == SHEET_PACKED || s->state == SHEET_QUEUED;
    if (mine)
        s->state = SHEET_BUSY;
    pthread_mutex_unlock(&s->lock);
    return mine;
}

bool ba_sheet_pin(struct ba_sheet *s)
{
    pthread_mutex_lock(&s->lock);
    s->pins++;
    pthread_mutex_unlock(&s->lock);
    if (claim(s))
        unpack(s);
    pthread_mutex_lock(&s->lock);
    while (s->state != SHEET_READY && s->state != SHEET_FAILED)
        pthread_cond_wait(&s->done, &s->lock);
    bool ok = s->state == SHEET_READY;
    pthread_mutex_unlock(&s->lock);
    return ok;
}

static void release(struct ba_sheet *s, bool drop)
{
    pthread_mutex_lock(&s->lock);
    if (drop)
        s->dropped = true;
    else
        s->pins--;
    bool gone = s->dropped && !s->pins;
    pthread_mutex_unlock(&s->lock);
    if (gone)
        free_sheet(s);
}

void ba_sheet_unpin(struct ba_sheet *s)
{
    release(s, false);
}

void ba_sheet_drop(ASS_Track *track, struct ba_sheet *s)
{
    struct ba_unpacker *u = track->parser_priv->unpacker;
    if (u) {
        pthread_mutex_lock(&u->lock);
        for (int i = 0; i < u->n; i++) {
            if (u->sheets[i] == s) {
                u->sheets[i] = u->sheets[--u->n];
                break;
            }
        }
        pthread_mutex_unlock(&u->lock);
    }
    release(s, true);
}

static void *unpack_loop(void *arg)
{
    struct ba_unpacker *u = arg;
    pthread_mutex_lock(&u->lock);
    while (true) {
        while (!u->quit && !u->head)
            pthread_cond_wait(&u->wake, &u->lock);
        if (u->quit)
            break;
        struct ba_sheet *s = u->head;
        u->head = s->next;
        if (!u->head)
            u->tail = &u->head;
        pthread_mutex_unlock(&u->lock);
        if (claim(s))
            unpack(s);
        ba_sheet_unpin(s);
        pthread_mutex_lock(&u->lock);
    }
    pthread_mutex_unlock(&u->lock);
    return NULL;
}

static struct ba_unpacker *start(ASS_Track *track)
{
    struct parser_priv *pp = track->parser_priv;
    if (pp->unpacker)
        return pp->unpacker;
    struct ba_unpacker *u = calloc(1, sizeof(*u));
    if (!u)
        return NULL;
    pthread_mutex_init(&u->lock, NULL);
    pthread_cond_init(&u->wake, NULL);
    u->tail = &u->head;
    u->now = LLONG_MIN;
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    for (int i = 0; i < 4 && i < cpus; i++) {
        if (pthread_create(&u->threads[i], NULL, unpack_loop, u))
            break;
        u->n_threads++;
    }
    pp->unpacker = u;
    return u;
}

void ba_sheets_stop(ASS_Track *track)
{
    struct ba_unpacker *u = track->parser_priv->unpacker;
    if (!u)
        return;
    pthread_mutex_lock(&u->lock);
    u->quit = true;
    pthread_cond_broadcast(&u->wake);
    pthread_mutex_unlock(&u->lock);
    for (int i = 0; i < u->n_threads; i++)
        pthread_join(u->threads[i], NULL);
    for (struct ba_sheet *s = u->head, *next; s; s = next) {
        next = s->next;
        ba_sheet_unpin(s);
    }
    pthread_mutex_destroy(&u->lock);
    pthread_cond_destroy(&u->wake);
    free(u->sheets);
    free(u);
    track->parser_priv->unpacker = NULL;
}

static void enqueue(struct ba_unpacker *u, struct ba_sheet *s)
{
    pthread_mutex_lock(&s->lock);
    bool idle = s->state == SHEET_PACKED;
    if (idle) {
        s->state = SHEET_QUEUED;
        s->pins++;
    }
    pthread_mutex_unlock(&s->lock);
    if (!idle)
        return;
    s->next = NULL;
    *u->tail = s;
    u->tail = &s->next;
    pthread_cond_signal(&u->wake);
}

static void repack(struct ba_sheet *s)
{
    pthread_mutex_lock(&s->lock);
    if (s->state == SHEET_READY && !s->pins && s->packed) {
        ba_mosaic_free(&s->m);
        s->state = SHEET_PACKED;
    }
    pthread_mutex_unlock(&s->lock);
}

static void visit(struct ba_unpacker *u, struct ba_sheet *s)
{
    if (s->start <= u->now + PEEK_MS && s->end >= u->now)
        enqueue(u, s);
    else if (s->end < u->now - LINGER_MS || s->start > u->now + 2 * PEEK_MS)
        repack(s);
}

void ba_sheets_seek(ASS_Track *track, long long now)
{
    struct ba_unpacker *u = track->parser_priv->unpacker;
    if (!u)
        return;
    pthread_mutex_lock(&u->lock);
    if (u->now != now) {
        u->now = now;
        for (int i = 0; i < u->n; i++)
            visit(u, u->sheets[i]);
    }
    pthread_mutex_unlock(&u->lock);
}

static long long distance(const struct ba_unpacker *u, const struct ba_sheet *s)
{
    return s->start > u->now ? s->start - u->now : (u->now - s->end) * 4;
}

static void forget(ASS_Track *track, struct ba_unpacker *u)
{
    pthread_mutex_lock(&u->lock);
    bool full = u->n >= MAX_SHEETS, idle = u->now == LLONG_MIN;
    long long limit = full ? 0 : 4 * FORGET_MS;
    for (int i = 0; full && i < u->n; i++)
        limit = distance(u, u->sheets[i]) > limit ? distance(u, u->sheets[i]) : limit;
    pthread_mutex_unlock(&u->lock);
    if (idle)
        return;
    int kept = 0;
    for (int i = 0; i < track->n_events; i++) {
        struct ba_sheet *s = ba_sheet_of(&track->events[i]);
        if (s && s->packed && (full ? distance(u, s) >= limit :
                               s->end < u->now && distance(u, s) > limit)) {
            ba_unmark_seen(track, track->events[i].ReadOrder);
            ass_free_event(track, i);
        } else {
            track->events[kept++] = track->events[i];
        }
    }
    track->n_events = kept;
}

static bool attach(ASS_Event *event, struct ba_sheet *s)
{
    if (!event->render_priv)
        event->render_priv = calloc(1, sizeof(*event->render_priv));
    if (!event->render_priv)
        return false;
    event->render_priv->sheet = s;
    return true;
}

bool ba_sheet_adopt(ASS_Event *event)
{
    size_t len = strlen(event->Text);
    if (len < ADOPT_MIN)
        return false;
    struct ba_mosaic m;
    if (!ba_mosaic_parse(&m, event->Text, len))
        return false;
    struct ba_sheet *s = new_sheet();
    char *sample = strdup(m.sample);
    if (!s || !sample || !attach(event, s)) {
        free(sample);
        free(s);
        ba_mosaic_free(&m);
        return false;
    }
    s->m = m;
    s->state = SHEET_READY;
    free(event->Text);
    event->Text = sample;
    return true;
}

static char *read_head(const uint8_t *data, size_t size, int *order)
{
    char head[HEAD_SIZE + 1];
    z_stream z = {
        .next_in = (uint8_t *) data, .avail_in = size,
        .next_out = (uint8_t *) head, .avail_out = HEAD_SIZE,
    };
    if (inflateInit(&z) != Z_OK)
        return NULL;
    inflate(&z, Z_SYNC_FLUSH);
    size_t n = HEAD_SIZE - z.avail_out;
    inflateEnd(&z);
    head[n] = 0;
    char *text = head;
    for (int i = 0; text && i < CHUNK_FIELDS; i++) {
        text = strchr(text, ',');
        text = text ? text + 1 : NULL;
    }
    if (n < HEAD_SIZE || !text)
        return NULL;
    struct ba_tiler t = {0};
    ba_tiler_feed(&t, text, head + n - text, false);
    char *out = NULL;
    if (t.started && !t.broken && (out = malloc(text - head + strlen(t.m.sample) + 1))) {
        memcpy(out, head, text - head);
        strcpy(out + (text - head), t.m.sample);
        *order = atoi(head);
    }
    ba_mosaic_free(&t.m);
    return out;
}

int ass_process_packed_chunk(ASS_Track *track, const char *data, int size,
                             long long start_ms, long long duration)
{
    int order = 0;
    char *head = read_head((const uint8_t *) data, size, &order);
    if (!head)
        return 0;
    struct ba_unpacker *u = start(track);
    if (!u) {
        free(head);
        return 0;
    }
    forget(track, u);
    for (int i = 0; i < u->n; i++) {
        if (u->sheets[i]->order == order && u->sheets[i]->start == start_ms) {
            free(head);
            return 1;
        }
    }
    if (u->n == u->cap) {
        struct ba_sheet **grown = realloc(u->sheets, (u->cap * 2 + 64) * sizeof(*grown));
        if (!grown) {
            free(head);
            return 0;
        }
        u->sheets = grown;
        u->cap = u->cap * 2 + 64;
    }
    int before = track->n_events;
    ass_process_chunk(track, head, strlen(head), start_ms, duration);
    free(head);
    if (track->n_events == before)
        return 1;
    ASS_Event *event = &track->events[track->n_events - 1];
    struct ba_sheet *s = new_sheet();
    if (s)
        s->packed = malloc(size);
    if (!s || !s->packed || !attach(event, s)) {
        if (s)
            free_sheet(s);
        ass_free_event(track, --track->n_events);
        return 0;
    }
    memcpy(s->packed, data, size);
    s->size = size;
    s->order = order;
    s->start = start_ms;
    s->end = start_ms + duration;
    pthread_mutex_lock(&u->lock);
    u->sheets[u->n++] = s;
    if (u->now != LLONG_MIN)
        visit(u, s);
    else if (u->n <= 8)
        enqueue(u, s);
    pthread_mutex_unlock(&u->lock);
    return 1;
}
