
#include <iostream>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include "../include/entropy_exp_golomb.h"
#include <queue>
#include <vector>
#include <functional>
#include "../include/scale_huffman.h"
#include "../include/entropy_huffman_v2.h"
#include "../include/entropy_huffman_v3.h"
#include "../include/adaptive_quantization.h"

using namespace std;
int main() {
    float image[256][256];

    load_image("data/cameraman_256x256.raw", image);

    // JPEG quantization matrix at 50% quality
    float Q[8][8] = {
        {16, 11, 10, 16, 24, 40, 51, 61},
        {12, 12, 14, 19, 26, 58, 60, 55},
        {14, 13, 16, 24, 40, 57, 69, 56},
        {14, 17, 22, 29, 51, 87, 80, 62},
        {18, 22, 37, 56, 68, 109, 103, 77},
        {24, 35, 55, 64, 81, 104, 113, 92},
        {49, 64, 78, 87, 103, 121, 120, 101},
        {72, 92, 95, 98, 112, 100, 103, 99}
    };
    
    double baseline_squared_error = evaluate_baseline(image, Q);

    cout << "\nBaseline squared error: "
        << baseline_squared_error << '\n';

    BlockCandidate candidates[32][32][16];

    evaluate_all_candidates(image, Q, candidates);

    float global_encoded[256][256];
    float global_scale_map[32][32];

    // Find the best lambda
    double best_lambda = find_best_lambda(
        candidates,
        baseline_squared_error
    );

    cout << "\nBest lambda: " << best_lambda << '\n';

    // Encode using the selected lambda
    global_adaptive_encode(
        image, Q, candidates,
        global_encoded, global_scale_map,
        best_lambda
    );

    analyze_scale_runs(global_scale_map);


        // Count how often each scaling factor is used
    float scale_values[16] = {
        0.25f, 0.5f, 0.75f, 1.0f,
        1.5f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 8.0f, 10.0f,
        12.0f, 16.0f, 20.0f, 30.0f
    };

    int scale_counts[16] = {0};

    for (int by = 0; by < 32; ++by) {
        for (int bx = 0; bx < 32; ++bx) {
            for (int i = 0; i < 16; ++i) {
                if (std::abs(global_scale_map[by][bx] - scale_values[i]) < 1e-6f) {
                    scale_counts[i]++;
                    break;
                }
            }
        }
    }

    cout << "\n===== SCALING FACTOR DISTRIBUTION =====\n";

    for (int i = 0; i < 16; ++i) {
        cout << "Scale " << scale_values[i]
            << ": " << scale_counts[i] << " blocks\n";
    }

    calculate_scale_entropy(scale_counts);

    int huffman_bits = calculate_huffman_cost(scale_counts);

    cout << "Actual Huffman cost: "
        << huffman_bits << " bits\n";

    cout << "Saving compared with fixed-length: "
        << 4096 - huffman_bits << " bits\n";


    // Evaluate the final result
    cout << "\n===== OPTIMIZED GLOBAL RESULTS =====\n";

    AdaptiveResult global_result = evaluate_adaptive(
        image, global_encoded, Q, global_scale_map
    );

    // Encode the scaling-factor map
ScaleHuffmanStats scale_stats;

    if (!encode_scale_map(
            global_scale_map,
            "results/scale_map.bin",
            scale_stats))
    {
        cerr << "Scaling map encoding failed.\n";
        return EXIT_FAILURE;
    }

    cout << "\n===== SCALING MAP HUFFMAN CODING =====\n";
    cout << "Payload bits: " << scale_stats.payload_bits << '\n';
    cout << "Header bits: " << scale_stats.header_bits << '\n';
    cout << "Total bits: " << scale_stats.total_bits << '\n';

    // Decode and verify the scaling-factor map
    float decoded_scale_map[32][32];
    ScaleHuffmanStats decoded_stats;

    if (!decode_scale_map(
            "results/scale_map.bin",
            decoded_scale_map,
            decoded_stats))
    {
        cerr << "Scaling map decoding failed.\n";
        return EXIT_FAILURE;
    }

    int scale_errors = 0;

    for (int y = 0; y < 32; ++y)
    {
        for (int x = 0; x < 32; ++x)
        {
            if (decoded_scale_map[y][x] != global_scale_map[y][x])
                scale_errors++;
        }
    }

    cout << "Scaling map verification errors: "
        << scale_errors << '\n';

    cout << "Total squared error: "
        << global_result.squared_error << '\n';

    cout << "Nonzero coefficients: "
        << global_result.nonzero_coefficients << '\n';

    
    // the quantized DCT coefficients produced by our adaptive quantization algorithm
    save_raw_float_image(
        global_encoded,
        "results/global_adaptive_encoded.raw"
    );


    // ========================================================
    // Entropy coding: Baseline vs Adaptive
    // ========================================================

    float baseline_encoded[256][256];

    // Load the original Session 5 quantized coefficients
    load_image("../Session_5/encoded.raw", baseline_encoded);

    // Encode baseline coefficients
    EntropyStats baseline_stats = encode_matrix(
        baseline_encoded,
        "results/baseline_bitstream.txt"
    );

    // Encode adaptive coefficients
    EntropyStats adaptive_stats = encode_matrix(
        global_encoded,
        "results/adaptive_bitstream.txt"
    );

    // ========================================================
    // V2: Huffman coding for adaptive AC coefficients
    // ========================================================

    HuffmanEntropyStats adaptive_huffman_stats;

    bool huffman_success = encode_ac_huffman(
        global_encoded,
        "results/adaptive_ac_huffman.bin",
        adaptive_huffman_stats
    );

    if (!huffman_success)
    {
        std::cerr << "V2 Huffman encoding failed.\n";
        return 1;
    }

    // V2 keeps V1 DC coding and replaces only AC coding.
    std::size_t adaptive_v2_total_bits =
        adaptive_stats.dc_bits +
        adaptive_huffman_stats.total_bits;

    double adaptive_v2_bpp =
        static_cast<double>(adaptive_v2_total_bits) / (256.0 * 256.0);

    double adaptive_v2_ratio =
        (256.0 * 256.0 * 8.0) / adaptive_v2_total_bits;

    std::cout << "\n===== V2: Adaptive + Huffman AC =====\n";
    std::cout << "DC bits (V1): "
            << adaptive_stats.dc_bits << '\n';

    std::cout << "AC Huffman payload bits: "
            << adaptive_huffman_stats.payload_bits << '\n';

    std::cout << "AC Huffman header bits: "
            << adaptive_huffman_stats.header_bits << '\n';
            

    std::cout << "Total bits: "
            << adaptive_v2_total_bits << '\n';

    std::cout << "Bits per pixel: "
            << adaptive_v2_bpp << '\n';

    std::cout << "Compression ratio: "
            << adaptive_v2_ratio << ":1\n";


    // ========================================================
    // V3: Adaptive + Compact Canonical Huffman AC
    // ========================================================

    CompactHuffmanStats adaptive_compact_stats;

    bool compact_success = encode_ac_huffman_compact(
        global_encoded,
        "results/adaptive_ac_huffman_compact.bin",
        adaptive_compact_stats
    );

    if (!compact_success)
    {
        std::cerr << "V3 compact Huffman encoding failed.\n";
        return 1;
    }

    std::size_t adaptive_v3_total_bits =
        adaptive_stats.dc_bits +
        adaptive_compact_stats.total_bits;

    double adaptive_v3_bpp =
        static_cast<double>(adaptive_v3_total_bits) / (256.0 * 256.0);

    double adaptive_v3_ratio =
        (256.0 * 256.0 * 8.0) / adaptive_v3_total_bits;

    std::cout << "\n===== V3: Adaptive + Compact Huffman AC =====\n";

    std::cout << "DC bits (V1): "
            << adaptive_stats.dc_bits << '\n';

    std::cout << "Unique AC symbols: "
            << adaptive_compact_stats.unique_symbols << '\n';

    std::cout << "AC Huffman payload bits: "
            << adaptive_compact_stats.payload_bits << '\n';

    std::cout << "Compact header bits: "
            << adaptive_compact_stats.header_bits << '\n';

    std::cout << "Total coefficient bits: "
            << adaptive_v3_total_bits << '\n';

    std::cout << "Bits per pixel: "
            << adaptive_v3_bpp << '\n';

    std::cout << "Compression ratio: "
            << adaptive_v3_ratio << ":1\n";

    // ========================================================
    // Verify independent coefficient decoding
    // ========================================================

    static float decoded_coefficients[256][256];

    bool decoding_success = decode_matrix(
        "results/adaptive_bitstream.txt",
        decoded_coefficients
    );

    if (!decoding_success)
    {
        cerr << "Coefficient decoding failed.\n";
        return EXIT_FAILURE;
    }

    int coefficient_errors = 0;

    for (int y = 0; y < 256; ++y)
    {
        for (int x = 0; x < 256; ++x)
        {
            if (decoded_coefficients[y][x] != global_encoded[y][x])
                coefficient_errors++;
        }
    }

    cout << "\n===== COEFFICIENT DECODING VERIFICATION =====\n";
    cout << "Coefficient errors: "
        << coefficient_errors << '\n';

    // ========================================================
    // V3: Verify compact Huffman AC decoding
    // ========================================================

    static float decoded_v3_coefficients[256][256];

    // Copy original adaptive coefficients (including DC).
    for (int y = 0; y < 256; ++y)
    {
        for (int x = 0; x < 256; ++x)
        {
            decoded_v3_coefficients[y][x] = global_encoded[y][x];
        }
    }

    // Decode V3 AC coefficients.
    bool v3_decoding_success = decode_ac_huffman_compact(
        "results/adaptive_ac_huffman_compact.bin",
        decoded_v3_coefficients
    );

    if (!v3_decoding_success)
    {
        cerr << "V3 Huffman decoding failed.\n";
        return EXIT_FAILURE;
    }

    // Compare every coefficient.
    int v3_coefficient_errors = 0;

    for (int y = 0; y < 256; ++y)
    {
        for (int x = 0; x < 256; ++x)
        {
            if (decoded_v3_coefficients[y][x] != global_encoded[y][x])
            {
                v3_coefficient_errors++;
            }
        }
    }

    cout << "\n===== V3 HUFFMAN DECODING VERIFICATION =====\n";
    cout << "Coefficient errors: "
        << v3_coefficient_errors << '\n';


    // Display results
    cout << "\n===== ENTROPY CODING COMPARISON =====\n";

    cout << "\nBaseline:\n";
    cout << "DC bits: " << baseline_stats.dc_bits << '\n';
    cout << "AC bits: " << baseline_stats.ac_bits << '\n';
    cout << "Total bits: " << baseline_stats.total_bits << '\n';

    cout << "\nAdaptive:\n";
    cout << "DC bits: " << adaptive_stats.dc_bits << '\n';
    cout << "AC bits: " << adaptive_stats.ac_bits << '\n';
    cout << "Total bits: " << adaptive_stats.total_bits << '\n';

    // ========================================================
    // Final compression evaluation

    // Final compression evaluation: Baseline vs V1 vs V2 vs V3
    // ========================================================

    const double image_pixels = 256.0 * 256.0;
    const double original_bits = image_pixels * 8.0;

    // Baseline
    const double baseline_total_bits =
        static_cast<double>(baseline_stats.total_bits);

    // V1: Adaptive + Exp-Golomb AC
    const double v1_total_bits =
        static_cast<double>(
            adaptive_stats.total_bits + scale_stats.total_bits);

    // V2: Adaptive + Huffman AC with frequency table
    const double v2_total_bits =
        static_cast<double>(
            adaptive_v2_total_bits + scale_stats.total_bits);

    // V3: Adaptive + compact canonical Huffman AC
    const double v3_total_bits =
        static_cast<double>(
            adaptive_v3_total_bits + scale_stats.total_bits);

    cout << "\n===== FINAL COMPRESSION EVALUATION =====\n";

    cout << "\nBaseline:\n";
    cout << "Total bits: " << baseline_total_bits << '\n';
    cout << "Bits per pixel: "
         << baseline_total_bits / image_pixels << '\n';
    cout << "Compression ratio: "
         << original_bits / baseline_total_bits << ":1\n";

    cout << "\nV1 - Adaptive + Exp-Golomb AC:\n";
    cout << "Coefficient bits: "
         << adaptive_stats.total_bits << '\n';
    cout << "Scaling map bits: "
         << scale_stats.total_bits << '\n';
    cout << "Total bits: " << v1_total_bits << '\n';
    cout << "Bits per pixel: "
         << v1_total_bits / image_pixels << '\n';
    cout << "Compression ratio: "
         << original_bits / v1_total_bits << ":1\n";
    cout << "Bit reduction vs baseline: "
         << (baseline_total_bits - v1_total_bits)
            / baseline_total_bits * 100.0 << "%\n";

    cout << "\nV2 - Adaptive + Huffman AC:\n";
    cout << "Coefficient bits: "
         << adaptive_v2_total_bits << '\n';
    cout << "Scaling map bits: "
         << scale_stats.total_bits << '\n';
    cout << "Total bits: " << v2_total_bits << '\n';
    cout << "Bits per pixel: "
         << v2_total_bits / image_pixels << '\n';
    cout << "Compression ratio: "
         << original_bits / v2_total_bits << ":1\n";
    cout << "Bit reduction vs baseline: "
         << (baseline_total_bits - v2_total_bits)
            / baseline_total_bits * 100.0 << "%\n";

    cout << "\nV3 - Adaptive + Compact Canonical Huffman AC:\n";
    cout << "Coefficient bits: "
         << adaptive_v3_total_bits << '\n';
    cout << "Scaling map bits: "
         << scale_stats.total_bits << '\n';
    cout << "Total bits: " << v3_total_bits << '\n';
    cout << "Bits per pixel: "
         << v3_total_bits / image_pixels << '\n';
    cout << "Compression ratio: "
         << original_bits / v3_total_bits << ":1\n";
    cout << "Bit reduction vs baseline: "
         << (baseline_total_bits - v3_total_bits)
            / baseline_total_bits * 100.0 << "%\n";



    static float original_map_reconstruction[256][256];

    decode_adaptive(
        global_encoded,
        Q,
        global_scale_map,
        original_map_reconstruction
    );

    // ========================================================
    // Verify reconstruction from decoded bitstream
    // ========================================================

    static float bitstream_reconstruction[256][256];

    decode_adaptive(
        decoded_coefficients,
        Q,
        decoded_scale_map,
        bitstream_reconstruction
    );

    double bitstream_max_difference = 0.0;
    double bitstream_total_difference = 0.0;

    for (int y = 0; y < 256; ++y)
    {
        for (int x = 0; x < 256; ++x)
        {
            double difference = std::abs(
                static_cast<double>(bitstream_reconstruction[y][x]) -
                original_map_reconstruction[y][x]
            );

            if (difference > bitstream_max_difference)
                bitstream_max_difference = difference;

            bitstream_total_difference += difference;
        }
    }

    cout << "\n===== BITSTREAM RECONSTRUCTION VERIFICATION =====\n";

    cout << "Maximum pixel difference: "
        << bitstream_max_difference << '\n';

    cout << "Average pixel difference: "
        << bitstream_total_difference / (256.0 * 256.0) << '\n';

    save_raw_image(
        bitstream_reconstruction,
        "results/global_adaptive_reconstructed.raw"
    );

    save_raw_float_image(
        bitstream_reconstruction,
        "results/global_adaptive_reconstructed_float.raw"
    );

    float baseline_reconstructed[256][256];

    decode_baseline(image, Q, baseline_reconstructed);

    save_raw_float_image(
        baseline_reconstructed,
        "results/baseline_reconstructed_float.raw"
    );

    return EXIT_SUCCESS;
}
