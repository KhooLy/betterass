#include <stdlib.h>
#include <string.h>

#include "map.h"

static uint64_t mix(uint64_t h, uint64_t v)
{
    h = (h ^ v) * 0x9e3779b97f4a7c15u;
    return h ^ h >> 32;
}

static uint64_t hash_bytes(const void *data, size_t len)
{
    const uint8_t *p = data;
    uint64_t h = len;
    for (; len >= 8; p += 8, len -= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        h = mix(h, v);
    }
    uint64_t tail = 0;
    memcpy(&tail, p, len);
    return mix(h, tail);
}

static char *node_key(const struct ba_map *map, struct ba_node *n)
{
    return (char *) (n + 1) + map->value_size;
}

static bool rehash(struct ba_map *map)
{
    uint32_t cap = map->cap ? map->cap * 2 : 256;
    struct ba_node **slots = calloc(cap, sizeof(*slots));
    if (!slots)
        return map->cap;
    for (uint32_t i = 0; i < map->cap; i++) {
        struct ba_node *next;
        for (struct ba_node *n = map->slots[i]; n; n = next) {
            next = n->next;
            n->next = slots[n->hash & (cap - 1)];
            slots[n->hash & (cap - 1)] = n;
        }
    }
    free(map->slots);
    map->slots = slots;
    map->cap = cap;
    return true;
}

void *ba_map_get(struct ba_map *map, const void *key, size_t len, uint32_t now,
                 bool *fresh)
{
    *fresh = false;
    uint64_t hash = hash_bytes(key, len);
    if (map->cap) {
        struct ba_node *n = map->slots[hash & (map->cap - 1)];
        for (; n; n = n->next) {
            if (n->hash == hash && n->len == len && !memcmp(node_key(map, n), key, len)) {
                n->used = now;
                return n + 1;
            }
        }
    }
    if (map->n >= map->cap && !rehash(map))
        return NULL;
    struct ba_node *n = calloc(1, sizeof(*n) + map->value_size + len);
    if (!n)
        return NULL;
    n->hash = hash;
    n->len = len;
    n->used = now;
    memcpy(node_key(map, n), key, len);
    n->next = map->slots[hash & (map->cap - 1)];
    map->slots[hash & (map->cap - 1)] = n;
    map->n++;
    *fresh = true;
    return n + 1;
}

void ba_map_touch(void *value, uint32_t now)
{
    ((struct ba_node *) value - 1)->used = now;
}

static size_t weight(const struct ba_map *map, struct ba_node *n)
{
    return map->size ? map->size(n + 1) : 1;
}

static size_t sweep(struct ba_map *map, uint32_t now, uint32_t age)
{
    size_t total = 0;
    for (uint32_t i = 0; i < map->cap; i++) {
        struct ba_node **link = &map->slots[i];
        while (*link) {
            struct ba_node *n = *link;
            if (now - n->used <= age) {
                total += weight(map, n);
                link = &n->next;
                continue;
            }
            *link = n->next;
            if (map->drop)
                map->drop(n + 1);
            free(n);
            map->n--;
        }
    }
    return total;
}

size_t ba_map_tidy(struct ba_map *map, uint32_t now, uint32_t age)
{
    size_t freed = 0;
    for (uint32_t i = 0; i < map->cap / 16; i++) {
        struct ba_node **link = &map->slots[map->cursor++ & (map->cap - 1)];
        while (*link) {
            struct ba_node *n = *link;
            if (now - n->used <= age) {
                link = &n->next;
                continue;
            }
            freed += weight(map, n);
            *link = n->next;
            if (map->drop)
                map->drop(n + 1);
            free(n);
            map->n--;
        }
    }
    return freed;
}

size_t ba_map_trim(struct ba_map *map, size_t limit, uint32_t now)
{
    size_t total = sweep(map, now, UINT32_MAX);
    for (uint32_t age = 1024; total > limit && age; age /= 4)
        total = sweep(map, now, age);
    return total;
}

void ba_map_clear(struct ba_map *map)
{
    for (uint32_t i = 0; i < map->cap; i++) {
        struct ba_node *next;
        for (struct ba_node *n = map->slots[i]; n; n = next) {
            next = n->next;
            if (map->drop)
                map->drop(n + 1);
            free(n);
        }
    }
    free(map->slots);
    map->slots = NULL;
    map->n = map->cap = 0;
}
