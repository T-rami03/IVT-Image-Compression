#ifndef ADAPTIVE_ENTROPY_H
#define ADAPTIVE_ENTROPY_H

#include <cstddef>

struct EntropyStats
{
    std::size_t dc_symbols = 0;
    std::size_t ac_symbols = 0;

    std::size_t dc_bits = 0;
    std::size_t ac_bits = 0;

    std::size_t total_bits = 0;
};

EntropyStats encode_matrix(
    const float image[256][256],
    const char* output_filename
);

bool decode_matrix(
    const char* input_filename,
    float decoded_image[256][256]
);

#endif