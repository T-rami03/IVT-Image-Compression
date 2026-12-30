#include "../include/scale_huffman.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <string>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>

namespace
{
    constexpr int SYMBOL_COUNT = 16;
    constexpr int BLOCK_COUNT = 1024;

    const float scale_values[SYMBOL_COUNT] = {
        0.25f, 0.5f, 0.75f, 1.0f,
        1.5f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 8.0f, 10.0f,
        12.0f, 16.0f, 20.0f, 30.0f
    };

    struct Node
    {
        int frequency;
        int symbol;
        int order;

        std::shared_ptr<Node> left;
        std::shared_ptr<Node> right;
    };

    using NodePtr = std::shared_ptr<Node>;

    struct CompareNodes
    {
        bool operator()(const NodePtr& a, const NodePtr& b) const
        {
            if (a->frequency != b->frequency)
                return a->frequency > b->frequency;

            return a->order > b->order;
        }
    };

    bool get_symbol_index(float scale, int& index)
    {
        for (int i = 0; i < SYMBOL_COUNT; ++i)
        {
            if (std::abs(scale - scale_values[i]) < 1e-6f)
            {
                index = i;
                return true;
            }
        }

        return false;
    }

    NodePtr build_tree(const int counts[SYMBOL_COUNT])
    {
        std::priority_queue<
            NodePtr,
            std::vector<NodePtr>,
            CompareNodes
        > queue;

        int order = 0;

        for (int i = 0; i < SYMBOL_COUNT; ++i)
        {
            if (counts[i] > 0)
            {
                NodePtr node = std::make_shared<Node>();

                node->frequency = counts[i];
                node->symbol = i;
                node->order = order++;

                queue.push(node);
            }
        }

        if (queue.empty())
            return nullptr;

        while (queue.size() > 1)
        {
            NodePtr left = queue.top();
            queue.pop();

            NodePtr right = queue.top();
            queue.pop();

            NodePtr parent = std::make_shared<Node>();

            parent->frequency =
                left->frequency + right->frequency;

            parent->symbol = -1;
            parent->order = order++;

            parent->left = left;
            parent->right = right;

            queue.push(parent);
        }

        return queue.top();
    }

    void generate_codes(
        const NodePtr& node,
        const std::string& prefix,
        std::string codes[SYMBOL_COUNT])
    {
        if (!node)
            return;

        if (node->symbol >= 0)
        {
            codes[node->symbol] =
                prefix.empty() ? "0" : prefix;

            return;
        }

        generate_codes(node->left, prefix + "0", codes);
        generate_codes(node->right, prefix + "1", codes);
    }

    bool write_u16(std::ofstream& file, std::uint16_t value)
    {
        char bytes[2] = {
            static_cast<char>(value & 0xFF),
            static_cast<char>((value >> 8) & 0xFF)
        };

        file.write(bytes, 2);
        return static_cast<bool>(file);
    }

    bool write_u32(std::ofstream& file, std::uint32_t value)
    {
        char bytes[4] = {
            static_cast<char>(value & 0xFF),
            static_cast<char>((value >> 8) & 0xFF),
            static_cast<char>((value >> 16) & 0xFF),
            static_cast<char>((value >> 24) & 0xFF)
        };

        file.write(bytes, 4);
        return static_cast<bool>(file);
    }

    bool read_u16(std::ifstream& file, std::uint16_t& value)
    {
        unsigned char bytes[2];

        file.read(reinterpret_cast<char*>(bytes), 2);

        if (!file)
            return false;

        value = static_cast<std::uint16_t>(
            bytes[0] | (static_cast<unsigned int>(bytes[1]) << 8)
        );

        return true;
    }

    bool read_u32(std::ifstream& file, std::uint32_t& value)
    {
        unsigned char bytes[4];

        file.read(reinterpret_cast<char*>(bytes), 4);

        if (!file)
            return false;

        value =
            static_cast<std::uint32_t>(bytes[0]) |
            (static_cast<std::uint32_t>(bytes[1]) << 8) |
            (static_cast<std::uint32_t>(bytes[2]) << 16) |
            (static_cast<std::uint32_t>(bytes[3]) << 24);

        return true;
    }
}

bool encode_scale_map(
    const float scale_map[32][32],
    const char* filename,
    ScaleHuffmanStats& stats)
{
    int counts[SYMBOL_COUNT] = {0};
    int indices[BLOCK_COUNT];

    // Determine the symbol for every block.
    int position = 0;

    for (int y = 0; y < 32; ++y)
    {
        for (int x = 0; x < 32; ++x)
        {
            int index = 0;

            if (!get_symbol_index(scale_map[y][x], index))
            {
                std::cerr << "Unknown scaling factor.\n";
                return false;
            }

            indices[position++] = index;
            counts[index]++;
        }
    }

    NodePtr root = build_tree(counts);

    if (!root)
        return false;

    std::string codes[SYMBOL_COUNT];
    generate_codes(root, "", codes);

    // Encode the symbols into packed bits.
    std::vector<unsigned char> payload;
    unsigned char current_byte = 0;
    int bit_position = 0;
    std::size_t payload_bits = 0;

    for (int i = 0; i < BLOCK_COUNT; ++i)
    {
        const std::string& code = codes[indices[i]];

        for (char bit : code)
        {
            current_byte <<= 1;

            if (bit == '1')
                current_byte |= 1;

            bit_position++;
            payload_bits++;

            if (bit_position == 8)
            {
                payload.push_back(current_byte);
                current_byte = 0;
                bit_position = 0;
            }
        }
    }

    if (bit_position > 0)
    {
        current_byte <<= (8 - bit_position);
        payload.push_back(current_byte);
    }

    if (payload_bits >
        static_cast<std::size_t>(UINT32_MAX))
        return false;

    // Save header and payload.
    std::ofstream file(filename, std::ios::binary);

    if (!file)
        return false;

    const char magic[4] = {'S', 'H', 'F', '1'};
    file.write(magic, 4);

    for (int i = 0; i < SYMBOL_COUNT; ++i)
    {
        if (!write_u16(
                file,
                static_cast<std::uint16_t>(counts[i])))
            return false;
    }

    if (!write_u32(
            file,
            static_cast<std::uint32_t>(payload_bits)))
        return false;

    file.write(
        reinterpret_cast<const char*>(payload.data()),
        static_cast<std::streamsize>(payload.size())
    );

    if (!file)
        return false;

    // Header: 4-byte magic + 16 x 2-byte counts + 4-byte bit count.
    stats.header_bits = 320;
    stats.payload_bits = payload_bits;
    stats.total_bits = stats.header_bits +
                       stats.payload_bits;

    return true;
}

bool decode_scale_map(
    const char* filename,
    float decoded_map[32][32],
    ScaleHuffmanStats& stats)
{
    std::ifstream file(filename, std::ios::binary);

    if (!file)
        return false;

    char magic[4];
    file.read(magic, 4);

    if (!file ||
        magic[0] != 'S' ||
        magic[1] != 'H' ||
        magic[2] != 'F' ||
        magic[3] != '1')
        return false;

    int counts[SYMBOL_COUNT] = {0};
    int total_symbols = 0;

    for (int i = 0; i < SYMBOL_COUNT; ++i)
    {
        std::uint16_t count = 0;

        if (!read_u16(file, count))
            return false;

        counts[i] = count;
        total_symbols += count;
    }

    if (total_symbols != BLOCK_COUNT)
        return false;

    std::uint32_t payload_bits = 0;

    if (!read_u32(file, payload_bits))
        return false;

    const std::size_t payload_bytes =
        (static_cast<std::size_t>(payload_bits) + 7) / 8;

    std::vector<unsigned char> payload(payload_bytes);

    file.read(
        reinterpret_cast<char*>(payload.data()),
        static_cast<std::streamsize>(payload.size())
    );

    if (!file)
        return false;

    // Reject unexpected trailing data.
    if (file.peek() != std::ifstream::traits_type::eof())
        return false;

    NodePtr root = build_tree(counts);

    if (!root)
        return false;

    std::size_t bit_index = 0;

    for (int i = 0; i < BLOCK_COUNT; ++i)
    {
        NodePtr current = root;

        // Special case: only one scaling factor is used.
        if (root->symbol >= 0)
        {
            if (bit_index >= payload_bits)
                return false;

            const std::size_t byte_index = bit_index / 8;
            const int offset = 7 - static_cast<int>(bit_index % 8);

            const int bit =
                (payload[byte_index] >> offset) & 1;

            if (bit != 0)
                return false;

            ++bit_index;
        }
        else
        {
            while (current->symbol < 0)
            {
                if (bit_index >= payload_bits)
                    return false;

                const std::size_t byte_index = bit_index / 8;
                const int offset = 7 - static_cast<int>(bit_index % 8);

                const int bit =
                    (payload[byte_index] >> offset) & 1;

                ++bit_index;

                current = bit == 0
                    ? current->left
                    : current->right;

                if (!current)
                    return false;
            }
        }

        const int y = i / 32;
        const int x = i % 32;

        decoded_map[y][x] = scale_values[current->symbol];
    }

    if (bit_index != payload_bits)
        return false;

    stats.header_bits = 320;
    stats.payload_bits = payload_bits;
    stats.total_bits = stats.header_bits +
                       stats.payload_bits;

    return true;
}