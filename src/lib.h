#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ass/ass.h"
#include "program.h"

struct hy_font_blob {
    char *name;
    char *data;
    int size;
};

struct ass_library {
    char *fonts_dir;
    bool fonts_dir_loaded;
    int extract_fonts;
    char **overrides;
    struct hy_font_blob *fonts;
    int n_fonts;
    void (*msg)(int level, const char *fmt, va_list args, void *data);
    void *msg_data;
};

enum hy_section {
    SEC_NONE, SEC_INFO, SEC_STYLES, SEC_EVENTS, SEC_FONTS,
};

struct parser_priv {
    enum hy_section section;
    unsigned headers;
    unsigned features;

    char *font_name;
    char *font_data;
    size_t font_len, font_cap;

    bool check_readorder;
    uint32_t *seen;
    size_t n_seen;

    long long prune_delay;
    long long prune_next;

    char *fields_src;
    uint8_t fields[32];
    int n_fields;

    unsigned generation;
};

struct render_priv {
    int top, height, left, width;
    int render_id;
    const char *source;
    struct hy_program *prog;
};

void hy_msg(ASS_Library *lib, int level, const char *fmt, ...);
int hy_casecmp(const char *a, const char *b);
int hy_ncasecmp(const char *a, const char *b, size_t n);
int hy_numpad_align(int v);
void hy_track_defaults(ASS_Track *track);
