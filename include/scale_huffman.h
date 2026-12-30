#ifndef SCALE_HUFFMAN_H
#define SCALE_HUFFMAN_H

#include <cstddef>

struct ScaleHuffmanStats
{
    std::size_t payload_bits = 0;
    std::size_t header_bits = 0;
    std::size_t total_bits = 0;
};

bool encode_scale_map(
    const float scale_map[32][32],
    const char* filename,
    ScaleHuffmanStats& stats
);

bool decode_scale_map(
    const char* filename,
    float decoded_map[32][32],
    ScaleHuffmanStats& stats
);

#endif