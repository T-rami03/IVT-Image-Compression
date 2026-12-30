#ifndef ADAPTIVE_ENTROPY_HUFFMAN_COMPACT_H
#define ADAPTIVE_ENTROPY_HUFFMAN_COMPACT_H

#include <cstddef>
#include <cstdint>

struct CompactHuffmanStats
{
    std::size_t ac_symbols = 0;
    std::size_t unique_symbols = 0;

    std::uint64_t payload_bits = 0;
    std::uint64_t header_bits = 0;
    std::uint64_t total_bits = 0;
};

bool encode_ac_huffman_compact(
    const float image[256][256],
    const char* output_filename,
    CompactHuffmanStats& stats
);

bool decode_ac_huffman_compact(
    const char* input_filename,
    float decoded_image[256][256]
);

#endif