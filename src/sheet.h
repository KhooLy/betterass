#pragma once

#include "lib.h"
#include "mosaic.h"

struct ba_sheet {
    pthread_mutex_t lock;
    pthread_cond_t done;
    enum { SHEET_PACKED, SHEET_QUEUED, SHEET_BUSY, SHEET_READY, SHEET_FAILED } state;
    uint8_t *packed;
    size_t size;
    struct ba_mosaic m;
    char *text;
    int pins, order;
    bool dropped;
    long long start, end;
    struct ba_sheet *next;
};

struct ba_unpacker;

struct ba_sheet *ba_sheet_of(const ASS_Event *event);
bool ba_sheet_adopt(ASS_Event *event);
bool ba_sheet_pin(struct ba_sheet *s);
void ba_sheet_unpin(struct ba_sheet *s);
void ba_sheet_drop(ASS_Track *track, struct ba_sheet *s);
void ba_sheets_seek(ASS_Track *track, long long now);
void ba_sheets_stop(ASS_Track *track);
