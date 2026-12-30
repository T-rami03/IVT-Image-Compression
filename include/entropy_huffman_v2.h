
#ifndef ADAPTIVE_ENTROPY_HUFFMAN_H
#define ADAPTIVE_ENTROPY_HUFFMAN_H

#include <cstddef>
#include <cstdint>

struct HuffmanEntropyStats
{
    std::size_t ac_symbols = 0;
    std::uint64_t payload_bits = 0;
    std::uint64_t header_bits = 0;
    std::uint64_t total_bits = 0;
};

// Encode AC coefficients using static Huffman coding.
// DC coefficients are not encoded by this function.
bool encode_ac_huffman(
    const float image[256][256],
    const char* output_filename,
    HuffmanEntropyStats& stats
);

// Decode AC coefficients into an existing coefficient matrix.
// Existing DC coefficients are preserved.
bool decode_ac_huffman(
    const char* input_filename,
    float decoded_image[256][256]
);

#endif
