#include <CoreText/CoreText.h>
#include <limits.h>
#include <stdlib.h>
#include <strings.h>

#include "sysfont.h"

struct ba_sysfont {
    int unused;
};

struct ba_sysfont *ba_sysfont_open(int provider)
{
    if (provider != ASS_FONTPROVIDER_AUTODETECT && provider != ASS_FONTPROVIDER_CORETEXT)
        return NULL;
    return calloc(1, sizeof(struct ba_sysfont));
}

void ba_sysfont_close(struct ba_sysfont *s)
{
    free(s);
}

const char *ba_sysfont_alias(const char *family)
{
    return !strcasecmp(family, "sans-serif") ? "Helvetica" :
           !strcasecmp(family, "serif") ? "Times" :
           !strcasecmp(family, "monospace") ? "Courier" : NULL;
}

static void report(CTFontDescriptorRef desc, ba_found found, void *ctx)
{
    char path[PATH_MAX], psname[256];
    CFURLRef url = CTFontDescriptorCopyAttribute(desc, kCTFontURLAttribute);
    CFStringRef ps = CTFontDescriptorCopyAttribute(desc, kCTFontNameAttribute);
    if (url && ps && CFURLGetFileSystemRepresentation(url, true, (UInt8 *) path, sizeof(path)) &&
        CFStringGetCString(ps, psname, sizeof(psname), kCFStringEncodingUTF8))
        found(ctx, path, -1, psname);
    if (url)
        CFRelease(url);
    if (ps)
        CFRelease(ps);
}

static void find_by(CFStringRef key, CFStringRef name, ba_found found, void *ctx)
{
    CFDictionaryRef attrs = CFDictionaryCreate(NULL, (const void **) &key, (const void **) &name,
                                               1, &kCFTypeDictionaryKeyCallBacks,
                                               &kCFTypeDictionaryValueCallBacks);
    CTFontDescriptorRef want = attrs ? CTFontDescriptorCreateWithAttributes(attrs) : NULL;
    CFSetRef keys = CFSetCreate(NULL, (const void **) &key, 1, &kCFTypeSetCallBacks);
    CFArrayRef list = want && keys ? CTFontDescriptorCreateMatchingFontDescriptors(want, keys) : NULL;
    for (CFIndex i = 0; list && i < CFArrayGetCount(list); i++)
        report(CFArrayGetValueAtIndex(list, i), found, ctx);
    if (list)
        CFRelease(list);
    if (keys)
        CFRelease(keys);
    if (want)
        CFRelease(want);
    if (attrs)
        CFRelease(attrs);
}

void ba_sysfont_find(struct ba_sysfont *s, const char *name, ba_found found, void *ctx)
{
    (void) s;
    CFStringRef str = CFStringCreateWithCString(NULL, name, kCFStringEncodingUTF8);
    if (!str)
        return;
    find_by(kCTFontFamilyNameAttribute, str, found, ctx);
    find_by(kCTFontDisplayNameAttribute, str, found, ctx);
    find_by(kCTFontNameAttribute, str, found, ctx);
    CFRelease(str);
}

void ba_sysfont_fallback(struct ba_sysfont *s, const char *family, uint32_t cp,
                         unsigned bold, bool italic, ba_found found, void *ctx)
{
    (void) s, (void) bold, (void) italic;
    UniChar text[2];
    Boolean pair = CFStringGetSurrogatePairForLongCharacter(cp, text);
    if (!pair)
        text[0] = cp;
    CFStringRef name = CFStringCreateWithCString(NULL, family, kCFStringEncodingUTF8);
    CFStringRef str = CFStringCreateWithCharacters(NULL, text, pair ? 2 : 1);
    CTFontRef base = name ? CTFontCreateWithName(name, 0, NULL) : NULL;
    CTFontRef font = base && str ?
        CTFontCreateForString(base, str, CFRangeMake(0, pair ? 2 : 1)) : NULL;
    if (font) {
        CFStringRef full = CTFontCopyFamilyName(font);
        CTFontDescriptorRef desc = CTFontCopyFontDescriptor(font);
        if (full)
            find_by(kCTFontFamilyNameAttribute, full, found, ctx);
        if (desc)
            report(desc, found, ctx);
        if (full)
            CFRelease(full);
        if (desc)
            CFRelease(desc);
        CFRelease(font);
    }
    if (base)
        CFRelease(base);
    if (str)
        CFRelease(str);
    if (name)
        CFRelease(name);
}
