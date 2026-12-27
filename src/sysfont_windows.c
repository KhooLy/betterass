#define COBJMACROS
#define INITGUID
#include <stdlib.h>
#include <windows.h>
#include <dwrite_2.h>

#include "sysfont.h"

struct ba_sysfont {
    HMODULE dll;
    IDWriteFactory *factory;
    IDWriteGdiInterop *gdi;
    IDWriteFontFallback *fallback;
    HDC hdc;
};

struct search {
    struct ba_sysfont *s;
    ba_found found;
    void *ctx;
};

struct snippet {
    IDWriteTextAnalysisSource iface;
    WCHAR text[2];
    UINT32 len;
};

typedef HRESULT (WINAPI *create_factory)(DWRITE_FACTORY_TYPE, REFIID, IUnknown **);

struct ba_sysfont *ba_sysfont_open(int provider)
{
    if (provider != ASS_FONTPROVIDER_AUTODETECT && provider != ASS_FONTPROVIDER_DIRECTWRITE)
        return NULL;
    struct ba_sysfont *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->dll = LoadLibraryExW(L"dwrite.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    create_factory create = s->dll ?
        (create_factory) (void *) GetProcAddress(s->dll, "DWriteCreateFactory") : NULL;
    if (!create || FAILED(create(DWRITE_FACTORY_TYPE_SHARED, &IID_IDWriteFactory,
                                 (IUnknown **) &s->factory)) ||
        FAILED(IDWriteFactory_GetGdiInterop(s->factory, &s->gdi)))
        goto fail;

    HDC screen = GetDC(NULL);
    s->hdc = CreateCompatibleDC(screen);
    ReleaseDC(NULL, screen);
    if (!s->hdc)
        goto fail;

    IDWriteFactory2 *newer;
    if (SUCCEEDED(IDWriteFactory_QueryInterface(s->factory, &IID_IDWriteFactory2,
                                                (void **) &newer))) {
        if (FAILED(IDWriteFactory2_GetSystemFontFallback(newer, &s->fallback)))
            s->fallback = NULL;
        IDWriteFactory2_Release(newer);
    }
    return s;

fail:
    ba_sysfont_close(s);
    return NULL;
}

void ba_sysfont_close(struct ba_sysfont *s)
{
    if (!s)
        return;
    if (s->fallback)
        IDWriteFontFallback_Release(s->fallback);
    if (s->hdc)
        DeleteDC(s->hdc);
    if (s->gdi)
        IDWriteGdiInterop_Release(s->gdi);
    if (s->factory)
        IDWriteFactory_Release(s->factory);
    if (s->dll)
        FreeLibrary(s->dll);
    free(s);
}

const char *ba_sysfont_alias(const char *family)
{
    return !_stricmp(family, "sans-serif") ? "Arial" :
           !_stricmp(family, "serif") ? "Times New Roman" :
           !_stricmp(family, "monospace") ? "Courier New" : NULL;
}

static void report(IDWriteFontFace *face, ba_found found, void *ctx)
{
    IDWriteFontFile *file = NULL;
    IDWriteFontFileLoader *loader = NULL;
    IDWriteLocalFontFileLoader *local = NULL;
    const void *key;
    UINT32 n = 1, key_size, len;
    WCHAR wide[1024];
    char path[3072];
    if (SUCCEEDED(IDWriteFontFace_GetFiles(face, &n, &file)) && file &&
        SUCCEEDED(IDWriteFontFile_GetReferenceKey(file, &key, &key_size)) &&
        SUCCEEDED(IDWriteFontFile_GetLoader(file, &loader)) &&
        SUCCEEDED(IDWriteFontFileLoader_QueryInterface(loader, &IID_IDWriteLocalFontFileLoader,
                                                       (void **) &local)) &&
        SUCCEEDED(IDWriteLocalFontFileLoader_GetFilePathLengthFromKey(local, key, key_size,
                                                                      &len)) &&
        len < 1024 &&
        SUCCEEDED(IDWriteLocalFontFileLoader_GetFilePathFromKey(local, key, key_size, wide,
                                                                1024)) &&
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, path, sizeof(path), NULL, NULL) > 0)
        found(ctx, path, IDWriteFontFace_GetIndex(face), NULL);
    if (local)
        IDWriteLocalFontFileLoader_Release(local);
    if (loader)
        IDWriteFontFileLoader_Release(loader);
    if (file)
        IDWriteFontFile_Release(file);
}

static int CALLBACK visit(const LOGFONTW *lf, const TEXTMETRICW *tm, DWORD type, LPARAM param)
{
    (void) tm;
    struct search *q = (struct search *) param;
    if (type & RASTER_FONTTYPE)
        return 1;
    LOGFONTW want = *lf;
    lstrcpynW(want.lfFaceName, ((const ENUMLOGFONTW *) lf)->elfFullName, LF_FACESIZE);
    HFONT font = CreateFontIndirectW(&want);
    if (!font)
        return 1;
    HGDIOBJ old = SelectObject(q->s->hdc, font);
    WCHAR got[LF_FACESIZE];
    IDWriteFontFace *face;
    if (GetTextFaceW(q->s->hdc, LF_FACESIZE, got) &&
        (!lstrcmpiW(got, want.lfFaceName) || !lstrcmpiW(got, lf->lfFaceName)) &&
        SUCCEEDED(IDWriteGdiInterop_CreateFontFaceFromHdc(q->s->gdi, q->s->hdc, &face))) {
        report(face, q->found, q->ctx);
        IDWriteFontFace_Release(face);
    }
    SelectObject(q->s->hdc, old);
    DeleteObject(font);
    return 1;
}

static void widen(WCHAR out[LF_FACESIZE], const char *name)
{
    WCHAR full[512] = {0};
    MultiByteToWideChar(CP_UTF8, 0, name, -1, full, 511);
    lstrcpynW(out, full, LF_FACESIZE);
}

void ba_sysfont_find(struct ba_sysfont *s, const char *name, ba_found found, void *ctx)
{
    struct search q = {s, found, ctx};
    WCHAR wide[LF_FACESIZE];
    widen(wide, name);
    if (*wide)
        EnumFontFamiliesW(s->hdc, wide, visit, (LPARAM) &q);
}

static HRESULT STDMETHODCALLTYPE query(IDWriteTextAnalysisSource *src, REFIID id, void **out)
{
    if (!IsEqualGUID(id, &IID_IUnknown) && !IsEqualGUID(id, &IID_IDWriteTextAnalysisSource)) {
        *out = NULL;
        return E_NOINTERFACE;
    }
    *out = src;
    return S_OK;
}

static ULONG STDMETHODCALLTYPE keep(IDWriteTextAnalysisSource *src)
{
    (void) src;
    return 1;
}

static HRESULT STDMETHODCALLTYPE text_at(IDWriteTextAnalysisSource *src, UINT32 pos,
                                         const WCHAR **text, UINT32 *len)
{
    struct snippet *t = (struct snippet *) src;
    *text = pos < t->len ? t->text + pos : NULL;
    *len = pos < t->len ? t->len - pos : 0;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE text_before(IDWriteTextAnalysisSource *src, UINT32 pos,
                                             const WCHAR **text, UINT32 *len)
{
    struct snippet *t = (struct snippet *) src;
    *text = pos && pos <= t->len ? t->text : NULL;
    *len = pos <= t->len ? pos : 0;
    return S_OK;
}

static DWRITE_READING_DIRECTION STDMETHODCALLTYPE direction(IDWriteTextAnalysisSource *src)
{
    (void) src;
    return DWRITE_READING_DIRECTION_LEFT_TO_RIGHT;
}

static HRESULT STDMETHODCALLTYPE locale(IDWriteTextAnalysisSource *src, UINT32 pos, UINT32 *len,
                                        const WCHAR **name)
{
    *len = ((struct snippet *) src)->len - pos;
    *name = L"";
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE digits(IDWriteTextAnalysisSource *src, UINT32 pos, UINT32 *len,
                                        IDWriteNumberSubstitution **out)
{
    *len = ((struct snippet *) src)->len - pos;
    *out = NULL;
    return S_OK;
}

static IDWriteTextAnalysisSourceVtbl snippet_vtbl = {
    query, keep, keep, text_at, text_before, direction, locale, digits,
};

void ba_sysfont_fallback(struct ba_sysfont *s, const char *family, uint32_t cp,
                         unsigned bold, bool italic, ba_found found, void *ctx)
{
    if (!s->fallback)
        return;
    struct snippet t = {{&snippet_vtbl}, {cp}, 1};
    if (cp >= 0x10000) {
        t.text[0] = 0xd800 + ((cp - 0x10000) >> 10);
        t.text[1] = 0xdc00 + (cp & 0x3ff);
        t.len = 2;
    }
    WCHAR wide[LF_FACESIZE];
    widen(wide, family);
    UINT32 mapped;
    FLOAT scale;
    IDWriteFont *font = NULL;
    IDWriteFontFace *face;
    if (FAILED(IDWriteFontFallback_MapCharacters(
            s->fallback, &t.iface, 0, t.len, NULL, wide, bold < 1 ? 1 : bold > 999 ? 999 : bold,
            italic ? DWRITE_FONT_STYLE_ITALIC : DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL, &mapped, &font, &scale)) || !font)
        return;
    if (SUCCEEDED(IDWriteFont_CreateFontFace(font, &face))) {
        report(face, found, ctx);
        IDWriteFontFace_Release(face);
    }
    IDWriteFont_Release(font);
}
