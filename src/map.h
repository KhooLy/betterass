#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ba_node {
    struct ba_node *next;
    uint64_t hash;
    uint32_t len;
    uint32_t used;
};

struct ba_map {
    struct ba_node **slots;
    uint32_t n, cap;
    uint32_t value_size;
    uint32_t cursor;
    void (*drop)(void *value);
    size_t (*size)(const void *value);
};

void *ba_map_get(struct ba_map *map, const void *key, size_t len, uint32_t now,
                 bool *fresh);
void ba_map_touch(void *value, uint32_t now);
size_t ba_map_tidy(struct ba_map *map, uint32_t now, uint32_t age);
size_t ba_map_trim(struct ba_map *map, size_t limit, uint32_t now);
void ba_map_clear(struct ba_map *map);
