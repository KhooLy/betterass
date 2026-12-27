#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ba_mosaic {
    uint32_t *px;
    int cols, rows;
    char *sample;
};

struct ba_tiler {
    struct ba_mosaic m;
    int row_room, col;
    uint32_t color;
    bool started, drawing, broken;
    char scale;
    char cell[64], plain[96], tint[96];
    int cell_len, plain_len, tint_len, hole;
};

size_t ba_tiler_feed(struct ba_tiler *t, const char *text, size_t len, bool last);
bool ba_tiler_finish(struct ba_tiler *t, struct ba_mosaic *out);
void ba_mosaic_free(struct ba_mosaic *m);

bool ba_mosaic_parse(struct ba_mosaic *out, const char *text, size_t len);
bool ba_mosaic_inflate(struct ba_mosaic *out, const uint8_t *data, size_t len, int skip_fields);
