
#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstddef>
#include "../include/entropy_exp_golomb.h"

// ============================================================
// 1. Exp-Golomb coding
// ============================================================

std::string golomb(unsigned int n)
{
    unsigned int value = n + 1;
    std::string binary;

    while (value > 0)
    {
        binary += (value % 2) + '0';
        value /= 2;
    }

    std::reverse(binary.begin(), binary.end());

    std::string prefix(binary.length() - 1, '0');

    return prefix + binary;
}

// ============================================================
// 2. Signed-to-unsigned mapping
// ============================================================

unsigned int signed_to_unsigned(int x)
{
    if (x > 0)
        return 2 * x - 1;

    return -2 * x;
}

int unsigned_to_signed(unsigned int value)
{
    if (value % 2 == 1)
        return static_cast<int>((value + 1) / 2);

    return -static_cast<int>(value / 2);
}

bool decode_golomb(
    const std::string& bits,
    std::size_t& position,
    unsigned int& result)
{
    unsigned int leading_zeros = 0;

    while (position < bits.size() &&
           bits[position] == '0')
    {
        ++leading_zeros;
        ++position;

        if (leading_zeros > 31)
            return false;
    }

    if (position >= bits.size() || bits[position] != '1')
        return false;

    ++position;

    unsigned int value = 1;

    for (unsigned int i = 0; i < leading_zeros; ++i)
    {
        if (position >= bits.size())
            return false;

        value = (value << 1) |
                static_cast<unsigned int>(bits[position] - '0');

        ++position;
    }

    result = value - 1;
    return true;
}

// ============================================================
// 3. Zigzag scan
// ============================================================

const int zigzag[64][2] =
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
// 4. RLE structures
// ============================================================

struct RLERun
{
    int run_length;
    std::vector<int> coefficients;
};

struct RLEBlock
{
    std::vector<RLERun> runs;
};

// ============================================================
// 5. AC run-length encoding
// ============================================================

std::vector<RLEBlock> encode_ac_rle(
    const float image[256][256])
{
    std::vector<RLEBlock> all_blocks;

    for (int by = 0; by < 256; by += 8)
    {
        for (int bx = 0; bx < 256; bx += 8)
        {
            RLEBlock block;
            int run = 0;
            int i = 1;

            while (i < 64)
            {
                int row = by + zigzag[i][0];
                int col = bx + zigzag[i][1];

                int value = static_cast<int>(
                    std::round(image[row][col]));

                if (value == 0)
                {
                    ++run;
                    ++i;
                }
                else
                {
                    RLERun current_run;
                    current_run.run_length = run;

                    while (i < 64)
                    {
                        row = by + zigzag[i][0];
                        col = bx + zigzag[i][1];

                        value = static_cast<int>(
                            std::round(image[row][col]));

                        if (value == 0)
                            break;

                        current_run.coefficients.push_back(value);
                        ++i;
                    }

                    block.runs.push_back(current_run);
                    run = 0;
                }
            }

            all_blocks.push_back(block);
        }
    }

    return all_blocks;
}

// ============================================================
// 6. Encode DC differences and AC RLE symbols
// ============================================================


EntropyStats encode_matrix(
    const float image[256][256],
    const char* output_filename)
{
    EntropyStats stats;
    std::string bitstream;

    // ========================================================
    // PART 1: DC differential coding
    // ========================================================

    int previous_dc = 0;
    bool first_dc = true;

    for (int by = 0; by < 256; by += 8)
    {
        for (int bx = 0; bx < 256; bx += 8)
        {
            int dc = static_cast<int>(
                std::round(image[by][bx]));

            int difference = first_dc
                ? dc
                : dc - previous_dc;

            first_dc = false;
            previous_dc = dc;

            std::string code =
                golomb(signed_to_unsigned(difference));

            bitstream += code;
            stats.dc_bits += code.length();
            ++stats.dc_symbols;
        }
    }

    // ========================================================
    // PART 2: AC RLE coding
    // ========================================================

    std::vector<RLEBlock> all_blocks =
        encode_ac_rle(image);

    for (const RLEBlock& block : all_blocks)
    {
        // Number of RLE runs in this block
        std::string code = golomb(
            static_cast<unsigned int>(block.runs.size()));

        bitstream += code;
        stats.ac_bits += code.length();
        ++stats.ac_symbols;

        for (const RLERun& run : block.runs)
        {
            // Number of zeros before the run
            code = golomb(
                static_cast<unsigned int>(run.run_length));

            bitstream += code;
            stats.ac_bits += code.length();
            ++stats.ac_symbols;

            // Number of consecutive nonzero coefficients
            code = golomb(
                static_cast<unsigned int>(run.coefficients.size()));

            bitstream += code;
            stats.ac_bits += code.length();
            ++stats.ac_symbols;

            // Encode the actual coefficients
            for (int value : run.coefficients)
            {
                code = golomb(signed_to_unsigned(value));

                bitstream += code;
                stats.ac_bits += code.length();
                ++stats.ac_symbols;
            }
        }
    }

    // ========================================================
    // PART 3: Save the bitstream
    // ========================================================

    std::ofstream output(output_filename);

    if (!output)
    {
        std::cerr << "Error opening bitstream file: "
                  << output_filename << '\n';

        return stats;
    }

    output << bitstream;

    if (!output)
    {
        std::cerr << "Error writing bitstream.\n";
        return stats;
    }

    stats.total_bits = bitstream.length();

    return stats;
}

bool decode_matrix(
    const char* input_filename,
    float decoded_image[256][256])
{
    // Read the saved bitstream
    std::ifstream input(input_filename);

    if (!input)
    {
        std::cerr << "Cannot open bitstream file.\n";
        return false;
    }

    std::string bits;
    input >> bits;

    if (!input.eof() && input.fail())
        return false;

    // Check that the file contains only binary characters
    for (char bit : bits)
    {
        if (bit != '0' && bit != '1')
            return false;
    }

    std::size_t position = 0;

    // Initialize reconstructed coefficient matrix
    for (int y = 0; y < 256; ++y)
    {
        for (int x = 0; x < 256; ++x)
        {
            decoded_image[y][x] = 0.0f;
        }
    }

    // ========================================================
    // PART 1: Decode DC differences
    // ========================================================

    int previous_dc = 0;

    for (int by = 0; by < 256; by += 8)
    {
        for (int bx = 0; bx < 256; bx += 8)
        {
            unsigned int mapped = 0;

            if (!decode_golomb(bits, position, mapped))
                return false;

            int difference = unsigned_to_signed(mapped);

            int dc = previous_dc + difference;

            decoded_image[by][bx] =
                static_cast<float>(dc);

            previous_dc = dc;
        }
    }

    // ========================================================
    // PART 2: Decode AC coefficients
    // ========================================================

    for (int by = 0; by < 256; by += 8)
    {
        for (int bx = 0; bx < 256; bx += 8)
        {
            unsigned int number_of_runs = 0;

            if (!decode_golomb(
                    bits, position, number_of_runs))
                return false;

            // A block contains at most 63 AC coefficients.
            if (number_of_runs > 63)
                return false;

            int zigzag_position = 1;

            for (unsigned int r = 0;
                 r < number_of_runs; ++r)
            {
                unsigned int run_length = 0;
                unsigned int coefficient_count = 0;

                if (!decode_golomb(
                        bits, position, run_length))
                    return false;

                if (!decode_golomb(
                        bits, position, coefficient_count))
                    return false;

                if (coefficient_count == 0 ||
                    run_length > 63 ||
                    coefficient_count > 63)
                    return false;

                zigzag_position +=
                    static_cast<int>(run_length);

                if (zigzag_position +
                    static_cast<int>(coefficient_count) > 64)
                    return false;

                for (unsigned int k = 0;
                     k < coefficient_count; ++k)
                {
                    unsigned int mapped = 0;

                    if (!decode_golomb(
                            bits, position, mapped))
                        return false;

                    int value = unsigned_to_signed(mapped);

                    int row = by +
                        zigzag[zigzag_position][0];

                    int col = bx +
                        zigzag[zigzag_position][1];

                    if (value == 0)
                        return false;

                    decoded_image[row][col] =
                        static_cast<float>(value);

                    ++zigzag_position;
                }
            }
        }
    }

    // Ensure the entire file was consumed
    if (position != bits.size())
    {
        std::cerr << "Unexpected remaining bits: "
                  << bits.size() - position << '\n';

        return false;
    }

    return true;
}


 