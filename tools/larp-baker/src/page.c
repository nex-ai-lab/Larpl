#include <libdeflate.h>

size_t page_bound(void) {
    size_t pages;
    return libdeflate_gdeflate_compress_bound(NULL, 65536, &pages);
}
void *page_compressor_new(int level) {
    return libdeflate_alloc_gdeflate_compressor(level);
}
void page_compressor_free(void *c) {
    libdeflate_free_gdeflate_compressor(c);
}
size_t page_encode(void *c, const void *src, size_t n, void *out, size_t cap) {
    struct libdeflate_gdeflate_in_page in = {src, n};
    struct libdeflate_gdeflate_out_page page = {out, cap};
    return libdeflate_gdeflate_compress_ex(c, &in, &page, 1) ? page.nbytes : 0;
}
void *page_decompressor_new(void) {
    return libdeflate_alloc_gdeflate_decompressor();
}
void page_decompressor_free(void *d) {
    if (d) libdeflate_free_gdeflate_decompressor(d);
}
size_t page_decode(void *d, const void *src, size_t n, void *out, size_t cap) {
    if (!d) return 0;
    struct libdeflate_gdeflate_in_page page = {src, n};
    size_t bytes = 0;
    return libdeflate_gdeflate_decompress(d, &page, 1, out, cap, &bytes) ? 0 : bytes;
}
