
#include "../include/entropy_huffman_v3.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <vector>

// ============================================================
// 1. Zigzag scan
// ============================================================

static const int zigzag[64][2] =
{
    {0,0}, {0,1}, {1,0}, {2,0}, {1,1}, {0,2}, {0,3}, {1,2},
    {2,1}, {3,0}, {4,0}, {3,1}, {2,2}, {1,3}, {0,4}, {0,5},
    {1,4}, {2,3}, {3,2}, {4,1}, {5,0}, {6,0}, {5,1}, {4,2},
    {3,3}, {2,4}, {1,5}, {0,6}, {0,7}, {1,6}, {2,5}, {3,4},
    {4,3}, {5,2}, {6,1}, {7,0}, {7,1}, {6,2}, {5,3}, {4,4},
    {3,5}, {2,6}, {1,7}, {2,7}, {3,6}, {4,5}, {5,4}, {6,3},
    {7,2}, {7,3}, {6,4}, {5,5}, {4,6}, {3,7}, {4,7}, {5,6},
    {6,5}, {7,4}, {7,5}, {6,6}, {5,7}, {6,7}, {7,6}, {7,7}
};

// ============================================================
// 2. Signed-to-unsigned mapping
// ============================================================

static std::uint32_t signed_to_unsigned_huffman(int value)
{
    if (value > 0)
        return 2U * static_cast<std::uint32_t>(value) - 1U;

    return 2U * static_cast<std::uint32_t>(-static_cast<std::int64_t>(value));
}

static bool unsigned_to_signed_huffman(
    std::uint32_t value,
    int& result)
{
    if (value % 2U == 1U)
    {
        const std::uint64_t decoded =
            (static_cast<std::uint64_t>(value) + 1U) / 2U;

        if (decoded > static_cast<std::uint64_t>(INT32_MAX))
            return false;

        result = static_cast<int>(decoded);
    }
    else
    {
        const std::uint64_t decoded = value / 2U;

        if (decoded > static_cast<std::uint64_t>(INT32_MAX))
            return false;

        result = -static_cast<int>(decoded);
    }

    return true;
}

// ============================================================
// 3. AC symbol extraction
// ============================================================

// Each block produces:
// number of runs,
// then for every run:
// run length, coefficient count, coefficient values.

static std::vector<std::uint32_t> extract_ac_symbols(
    const float image[256][256])
{
    std::vector<std::uint32_t> symbols;

    for (int by = 0; by < 256; by += 8)
    {
        for (int bx = 0; bx < 256; bx += 8)
        {
            struct Run
            {
                int run_length = 0;
                std::vector<int> coefficients;
            };

            std::vector<Run> runs;

            int zero_run = 0;
            int i = 1;

            while (i < 64)
            {
                int row = by + zigzag[i][0];
                int col = bx + zigzag[i][1];

                int value = static_cast<int>(
                    std::round(image[row][col]));

                if (value == 0)
                {
                    ++zero_run;
                    ++i;
                }
                else
                {
                    Run current;
                    current.run_length = zero_run;

                    while (i < 64)
                    {
                        row = by + zigzag[i][0];
                        col = bx + zigzag[i][1];

                        value = static_cast<int>(
                            std::round(image[row][col]));

                        if (value == 0)
                            break;

                        current.coefficients.push_back(value);
                        ++i;
                    }

                    runs.push_back(current);
                    zero_run = 0;
                }
            }

            symbols.push_back(
                static_cast<std::uint32_t>(runs.size()));

            for (const Run& run : runs)
            {
                symbols.push_back(
                    static_cast<std::uint32_t>(run.run_length));

                symbols.push_back(
                    static_cast<std::uint32_t>(
                        run.coefficients.size()));

                for (int coefficient : run.coefficients)
                {
                    symbols.push_back(
                        signed_to_unsigned_huffman(coefficient));
                }
            }
        }
    }

    return symbols;
}

// ============================================================
// 4. Huffman tree
// ============================================================

struct HuffmanNode
{
    std::uint32_t symbol = 0;
    std::uint64_t frequency = 0;
    std::size_t order = 0;

    HuffmanNode* left = nullptr;
    HuffmanNode* right = nullptr;

    bool is_leaf() const
    {
        return left == nullptr && right == nullptr;
    }
};

struct NodeCompare
{
    bool operator()(
        const HuffmanNode* a,
        const HuffmanNode* b) const
    {
        if (a->frequency != b->frequency)
            return a->frequency > b->frequency;

        return a->order > b->order;
    }
};

static HuffmanNode* build_huffman_tree(
    const std::map<std::uint32_t, std::uint64_t>& frequencies,
    std::vector<std::unique_ptr<HuffmanNode>>& storage)
{
    std::priority_queue<
        HuffmanNode*,
        std::vector<HuffmanNode*>,
        NodeCompare
    > queue;

    std::size_t order = 0;

    for (const auto& entry : frequencies)
    {
        auto node = std::make_unique<HuffmanNode>();

        node->symbol = entry.first;
        node->frequency = entry.second;
        node->order = order++;

        queue.push(node.get());
        storage.push_back(std::move(node));
    }

    if (queue.empty())
        return nullptr;

    while (queue.size() > 1)
    {
        HuffmanNode* left = queue.top();
        queue.pop();

        HuffmanNode* right = queue.top();
        queue.pop();

        auto parent = std::make_unique<HuffmanNode>();

        parent->frequency =
            left->frequency + right->frequency;

        parent->order = order++;
        parent->left = left;
        parent->right = right;

        queue.push(parent.get());
        storage.push_back(std::move(parent));
    }

    return queue.top();
}

// ============================================================
// 5. Generate Huffman codes lengths 
// ============================================================


static void generate_code_lengths(
    const HuffmanNode* node,
    unsigned int depth,
    std::map<std::uint32_t, unsigned int>& lengths)
{
    if (node == nullptr)
        return;

    if (node->is_leaf())
    {
        lengths[node->symbol] = (depth == 0) ? 1U : depth;
        return;
    }

    generate_code_lengths(node->left, depth + 1, lengths);
    generate_code_lengths(node->right, depth + 1, lengths);
}

static void generate_canonical_codes(
    const std::map<std::uint32_t, unsigned int>& lengths,
    std::map<std::uint32_t, std::string>& codes)
{
    std::vector<std::pair<std::uint32_t, unsigned int>> ordered;

    for (const auto& entry : lengths)
        ordered.push_back({entry.first, entry.second});

    std::sort(
        ordered.begin(),
        ordered.end(),
        [](const auto& a, const auto& b)
        {
            if (a.second != b.second)
                return a.second < b.second;

            return a.first < b.first;
        });

    std::uint64_t code = 0;
    unsigned int previous_length = 0;

    for (const auto& entry : ordered)
    {
        const std::uint32_t symbol = entry.first;
        const unsigned int length = entry.second;

        code <<= (length - previous_length);

        std::string binary(length, '0');

        for (unsigned int i = 0; i < length; ++i)
        {
            if ((code >> (length - 1 - i)) & 1ULL)
                binary[i] = '1';
        }

        codes[symbol] = binary;

        ++code;
        previous_length = length;
    }
}


static HuffmanNode* build_canonical_tree(
    const std::map<std::uint32_t, std::string>& codes,
    std::vector<std::unique_ptr<HuffmanNode>>& storage)
{
    auto root_node = std::make_unique<HuffmanNode>();
    HuffmanNode* root = root_node.get();
    storage.push_back(std::move(root_node));

    std::vector<HuffmanNode*> leaves;

    for (const auto& entry : codes)
    {
        const std::uint32_t symbol = entry.first;
        const std::string& code = entry.second;

        HuffmanNode* current = root;

        for (char bit : code)
        {
            // An existing leaf cannot have children.
            if (current->is_leaf() &&
                current != root &&
                std::find(leaves.begin(), leaves.end(), current)
                    != leaves.end())
                return nullptr;

            HuffmanNode*& next =
                (bit == '0') ? current->left : current->right;

            if (next == nullptr)
            {
                auto node = std::make_unique<HuffmanNode>();
                next = node.get();
                storage.push_back(std::move(node));
            }

            current = next;
        }

        if (current->left != nullptr ||
            current->right != nullptr ||
            std::find(leaves.begin(), leaves.end(), current)
                != leaves.end())
            return nullptr;

        current->symbol = symbol;
        leaves.push_back(current);
    }

    return root;
}

// ============================================================
// 6. Binary file helpers
// ============================================================

static void write_u32(
    std::ofstream& output,
    std::uint32_t value)
{
    for (int i = 0; i < 4; ++i)
    {
        output.put(static_cast<char>(
            (value >> (8 * i)) & 0xFFU));
    }
}

static void write_u64(
    std::ofstream& output,
    std::uint64_t value)
{
    for (int i = 0; i < 8; ++i)
    {
        output.put(static_cast<char>(
            (value >> (8 * i)) & 0xFFU));
    }
}

static bool read_u32(
    std::ifstream& input,
    std::uint32_t& value)
{
    value = 0;

    for (int i = 0; i < 4; ++i)
    {
        const int byte = input.get();

        if (byte == EOF)
            return false;

        value |= static_cast<std::uint32_t>(byte)
                 << (8 * i);
    }

    return true;
}

static bool read_u64(
    std::ifstream& input,
    std::uint64_t& value)
{
    value = 0;

    for (int i = 0; i < 8; ++i)
    {
        const int byte = input.get();

        if (byte == EOF)
            return false;

        value |= static_cast<std::uint64_t>(byte)
                 << (8 * i);
    }

    return true;
}

// ============================================================
// 7. Bit writer and reader
// ============================================================

class BitWriter
{
public:
    void write_bit(bool bit)
    {
        current_byte =
            static_cast<std::uint8_t>(
                (current_byte << 1) | (bit ? 1U : 0U));

        ++used_bits;
        ++bit_count;

        if (used_bits == 8)
        {
            bytes.push_back(current_byte);
            current_byte = 0;
            used_bits = 0;
        }
    }

    void write_code(const std::string& code)
    {
        for (char bit : code)
            write_bit(bit == '1');
    }

    void finish()
    {
        if (used_bits > 0)
        {
            current_byte = static_cast<std::uint8_t>(
                current_byte << (8 - used_bits));

            bytes.push_back(current_byte);
            current_byte = 0;
            used_bits = 0;
        }
    }

    std::vector<std::uint8_t> bytes;
    std::uint64_t bit_count = 0;

private:
    std::uint8_t current_byte = 0;
    int used_bits = 0;
};

class BitReader
{
public:
    BitReader(
        const std::vector<std::uint8_t>& data,
        std::uint64_t number_of_bits)
        : bytes(data), bit_limit(number_of_bits)
    {
    }

    bool read_bit(bool& bit)
    {
        if (position >= bit_limit)
            return false;

        const std::size_t byte_index =
            static_cast<std::size_t>(position / 8);

        const int bit_index =
            7 - static_cast<int>(position % 8);

        bit = ((bytes[byte_index] >> bit_index) & 1U) != 0;

        ++position;
        return true;
    }

    std::uint64_t bits_read() const
    {
        return position;
    }

private:
    const std::vector<std::uint8_t>& bytes;
    std::uint64_t bit_limit;
    std::uint64_t position = 0;
};

// ============================================================
// 8. Huffman encoding
// ============================================================

bool encode_ac_huffman_compact(
    const float image[256][256],
    const char* output_filename,
    CompactHuffmanStats& stats)
{
    stats = {};

    const std::vector<std::uint32_t> symbols =
        extract_ac_symbols(image);

    if (symbols.empty())
        return false;

    std::map<std::uint32_t, std::uint64_t> frequencies;

    for (std::uint32_t symbol : symbols)
        ++frequencies[symbol];

    std::vector<std::unique_ptr<HuffmanNode>> storage;

    HuffmanNode* root =
        build_huffman_tree(frequencies, storage);

    if (root == nullptr)
        return false;


    std::map<std::uint32_t, unsigned int> lengths;

    generate_code_lengths(root, 0, lengths);

    std::map<std::uint32_t, std::string> codes;
    generate_canonical_codes(lengths, codes);

    BitWriter writer;

    for (std::uint32_t symbol : symbols)
        writer.write_code(codes.at(symbol));

    writer.finish();

    std::ofstream output(
        output_filename,
        std::ios::binary);

    if (!output)
    {
        std::cerr << "Cannot open Huffman output file.\n";
        return false;
    }


    // V3 compact header:
    // 4 bytes magic
    // 4 bytes number of unique symbols
    // 8 bytes total number of symbols
    // 8 bytes payload bit count
    // For every symbol: 4-byte symbol + 1-byte code length

    output.write("AHC1", 4);

    write_u32(
        output,
        static_cast<std::uint32_t>(lengths.size()));

    write_u64(
        output,
        static_cast<std::uint64_t>(symbols.size()));

    write_u64(output, writer.bit_count);

    for (const auto& entry : lengths)
    {
        if (entry.second > 255)
            return false;

        write_u32(output, entry.first);
        output.put(static_cast<char>(entry.second));
    }

    if (!writer.bytes.empty())
    {
        output.write(
            reinterpret_cast<const char*>(writer.bytes.data()),
            static_cast<std::streamsize>(writer.bytes.size()));
    }

    if (!output)
    {
        std::cerr << "Error writing Huffman bitstream.\n";
        return false;
    }

    const std::uint64_t header_bytes =
        24U + 5U * lengths.size();

    stats.ac_symbols = symbols.size();
    stats.unique_symbols = lengths.size();
    stats.payload_bits = writer.bit_count;
    stats.header_bits = header_bytes * 8U;
    stats.total_bits =
        stats.header_bits + stats.payload_bits;

    return true;
}

// ============================================================
// 9. Huffman decoding
// ============================================================

static bool decode_symbol(
    BitReader& reader,
    const HuffmanNode* root,
    std::uint32_t& symbol)
{
    if (root == nullptr)
        return false;

    if (root->is_leaf())
    {
        bool bit = false;

        if (!reader.read_bit(bit) || bit)
            return false;

        symbol = root->symbol;
        return true;
    }

    const HuffmanNode* current = root;

    while (!current->is_leaf())
    {
        bool bit = false;

        if (!reader.read_bit(bit))
            return false;

        current = bit ? current->right : current->left;

        if (current == nullptr)
            return false;
    }

    symbol = current->symbol;
    return true;
}

bool decode_ac_huffman_compact(
    const char* input_filename,
    float decoded_image[256][256])
{
    std::ifstream input(
        input_filename,
        std::ios::binary);

    if (!input)
    {
        std::cerr << "Cannot open Huffman input file.\n";
        return false;
    }

    char magic[4];

    input.read(magic, 4);

    if (!input || std::string(magic, 4) != "AHC1")
        return false;

    std::uint32_t unique_symbols = 0;
    std::uint64_t total_symbols = 0;
    std::uint64_t payload_bits = 0;

    if (!read_u32(input, unique_symbols) ||
        !read_u64(input, total_symbols) ||
        !read_u64(input, payload_bits))
        return false;

    if (unique_symbols == 0 ||
        unique_symbols > 1000000U ||
        total_symbols == 0 ||
        total_symbols > 100000000U)
        return false;

    // Read symbol and code length pairs.
    std::map<std::uint32_t, unsigned int> lengths;

    for (std::uint32_t i = 0; i < unique_symbols; ++i)
    {
        std::uint32_t symbol = 0;

        if (!read_u32(input, symbol))
            return false;

        const int length = input.get();

        if (length == EOF || length <= 0 || length > 255 ||
            lengths.count(symbol) != 0)
            return false;

        lengths[symbol] = static_cast<unsigned int>(length);
    }

    // Reconstruct canonical Huffman codes.
    std::map<std::uint32_t, std::string> codes;

    generate_canonical_codes(lengths, codes);

    // Rebuild the decoding tree.
    std::vector<std::unique_ptr<HuffmanNode>> storage;

    HuffmanNode* root = build_canonical_tree(codes, storage);

    if (root == nullptr)
        return false;

    // Read the compressed payload.
    const std::uint64_t payload_bytes =
        (payload_bits + 7U) / 8U;

    if (payload_bytes > 1000000000ULL)
        return false;

    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(payload_bytes));

    if (!bytes.empty())
    {
        input.read(
            reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));

        if (!input)
            return false;
    }

    if (input.peek() != EOF)
        return false;

    BitReader reader(bytes, payload_bits);

    std::size_t symbol_position = 0;

    for (int by = 0; by < 256; by += 8)
    {
        for (int bx = 0; bx < 256; bx += 8)
        {
            std::uint32_t number_of_runs = 0;

            if (!decode_symbol(reader, root, number_of_runs))
                return false;

            ++symbol_position;

            if (number_of_runs > 63)
                return false;

            int zigzag_position = 1;

            for (std::uint32_t r = 0;
                 r < number_of_runs; ++r)
            {
                std::uint32_t run_length = 0;
                std::uint32_t coefficient_count = 0;

                if (!decode_symbol(reader, root, run_length) ||
                    !decode_symbol(reader, root, coefficient_count))
                    return false;

                symbol_position += 2;

                if (run_length > 63 ||
                    coefficient_count == 0 ||
                    coefficient_count > 63)
                    return false;

                zigzag_position += static_cast<int>(run_length);

                if (zigzag_position +
                    static_cast<int>(coefficient_count) > 64)
                    return false;

                for (std::uint32_t k = 0;
                     k < coefficient_count; ++k)
                {
                    std::uint32_t mapped = 0;

                    if (!decode_symbol(reader, root, mapped))
                        return false;

                    ++symbol_position;

                    int value = 0;

                    if (!unsigned_to_signed_huffman(mapped, value))
                        return false;

                    if (value == 0)
                        return false;

                    const int row =
                        by + zigzag[zigzag_position][0];

                    const int col =
                        bx + zigzag[zigzag_position][1];

                    decoded_image[row][col] =
                        static_cast<float>(value);

                    ++zigzag_position;
                }
            }
        }
    }

    return symbol_position == total_symbols &&
           reader.bits_read() == payload_bits;
}
