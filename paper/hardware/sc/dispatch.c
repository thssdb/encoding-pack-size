#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#define DECLARE(prefix) \
size_t prefix##varying_bit_width_compress(uint32_t*, size_t, uint8_t*); \
size_t prefix##varying_bit_width_prmq_compress(const uint32_t*, size_t, uint8_t*, int); \
const uint8_t* prefix##varying_bit_width_decompress(const uint8_t*, size_t, uint32_t*); \
const uint8_t* prefix##varying_bit_width_prmq_decompress(const uint8_t*, size_t, uint32_t*);
DECLARE()
DECLARE(scalar_)
#ifdef HARDWARE_TAIL
extern unsigned batch_pages;
#define ValueCount (batch_pages*1024u)
#else
enum { ValueCount = 32*1024 };
#endif
size_t codec_encode(const uint32_t *values, uint8_t *bytes, int adaptive, int simd) {
    if (adaptive)
        return simd ? varying_bit_width_prmq_compress(values, ValueCount, bytes, 1)
                    : scalar_varying_bit_width_prmq_compress(values, ValueCount, bytes, 0);
    return simd ? varying_bit_width_compress((uint32_t*)values, ValueCount, bytes)
                : scalar_varying_bit_width_compress((uint32_t*)values, ValueCount, bytes);
}
void codec_decode(const uint8_t *stream, size_t bytes, uint32_t *values, int adaptive, int simd) {
    const uint8_t *end;
    if (adaptive)
        end = simd ? varying_bit_width_prmq_decompress(stream, ValueCount, values)
                   : scalar_varying_bit_width_prmq_decompress(stream, ValueCount, values);
    else
        end = simd ? varying_bit_width_decompress(stream, ValueCount, values)
                   : scalar_varying_bit_width_decompress(stream, ValueCount, values);
    if (end != stream + bytes) abort();
}
