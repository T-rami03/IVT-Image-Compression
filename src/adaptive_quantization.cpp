#include "../include/adaptive_quantization.h"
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

using namespace std;

float dct_basis(const int u, const int x) {
    constexpr double PI = 3.14159265358979323846;

    const float alpha = (u == 0)
        ? sqrt(1.0f / 8.0f)
        : sqrt(2.0f / 8.0f);

    return alpha * cos((2 * x + 1) * u * PI / 16.0);
}

void dct(const float input[8][8], float output[8][8]) {
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            float sum = 0.0f;

            for (int x = 0; x < 8; x++) {
                for (int y = 0; y < 8; y++) {
                    sum += dct_basis(u, x)
                         * input[x][y]
                         * dct_basis(v, y);
                }
            }

            output[u][v] = sum;
        }
    }
}

void idct(const float input[8][8], float output[8][8]) {
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            float sum = 0.0f;

            for (int u = 0; u < 8; u++) {
                for (int v = 0; v < 8; v++) {
                    sum += dct_basis(u, x)
                         * input[u][v]
                         * dct_basis(v, y);
                }
            }

            output[x][y] = sum;
        }
    }
}

void load_image(const char* filename, float image[256][256]) {
    ifstream file(filename, ios::binary);

    if (!file) {
        cerr << "Error opening " << filename << '\n';
        exit(EXIT_FAILURE);
    }

    file.read(reinterpret_cast<char*>(image),
              256 * 256 * sizeof(float));

    if (!file) {
        cerr << "Error reading image\n";
        exit(EXIT_FAILURE);
    }
}

void save_raw_image(
    const float image[256][256], const char* filename)
{
    std::ofstream file(filename, std::ios::binary);

    if (!file) {
        std::cerr << "Error: cannot create " << filename << '\n';
        return;
    }

    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 256; ++x) {

            float value = image[y][x];

            if (value < 0.0f) value = 0.0f;
            if (value > 255.0f) value = 255.0f;

            unsigned char pixel =
                static_cast<unsigned char>(std::round(value));

            file.write(
                reinterpret_cast<const char*>(&pixel),
                sizeof(pixel));
        }
    }

    file.close();
}


void quantize(const float input[8][8],
              const float Q[8][8],
              float s,
              float output[8][8]) {

    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            output[u][v] =
                std::round(input[u][v] / (s * Q[u][v]));
        }
    }
}

void inverse_quantize(const float input[8][8],
                      const float Q[8][8],
                      float s,
                      float output[8][8]) {

    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            output[u][v] = input[u][v] * s * Q[u][v];
        }
    }
}

double evaluate_baseline(const float image[256][256],
                         const float Q[8][8]){

    double total_squared_error = 0.0;
    int nonzero_coefficients = 0;

    float sum_block_psnr = 0.0f;
    float min_block_psnr = INFINITY;
    float max_block_psnr = -INFINITY;
    int block_count = 0;

    for (int by = 0; by < 256; by += 8) {
        for (int bx = 0; bx < 256; bx += 8) {

            float block[8][8];
            float coefficients[8][8];
            float quantized[8][8];
            float dequantized[8][8];
            float reconstructed[8][8];

            // Extract block
            for (int y = 0; y < 8; y++) {
                for (int x = 0; x < 8; x++) {
                    block[y][x] = image[by + y][bx + x];
                }
            }

            // DCT
            dct(block, coefficients);

            // Quantization with s = 1
            quantize(coefficients, Q, 1.0f, quantized);

            // Count nonzero coefficients
            for (int u = 0; u < 8; u++) {
                for (int v = 0; v < 8; v++) {
                    if (quantized[u][v] != 0.0f) {
                        nonzero_coefficients++;
                    }
                }
            }

            // Reconstruction
            inverse_quantize(quantized, Q, 1.0f, dequantized);
            idct(dequantized, reconstructed);

            float block_squared_error = 0.0f;

            for (int y = 0; y < 8; y++) {
                for (int x = 0; x < 8; x++) {
                    float error = block[y][x] - reconstructed[y][x];
                    block_squared_error += error * error;
                }
            }

            total_squared_error += block_squared_error;

            float block_mse = block_squared_error / 64.0f;

            float block_psnr = (block_mse == 0.0f)
                ? INFINITY
                : 10.0f * log10(255.0f * 255.0f / block_mse);

            sum_block_psnr += block_psnr;

            if (block_psnr < min_block_psnr)
                min_block_psnr = block_psnr;

            if (block_psnr > max_block_psnr)
                max_block_psnr = block_psnr;

            block_count++;
        }
    }

    float mse = total_squared_error / (256.0f * 256.0f);
    float psnr = (mse == 0.0f)
        ? INFINITY
        : 10.0f * log10(255.0f * 255.0f / mse);

    cout << "\n===== BASELINE (s = 1) =====\n";
    cout << "Overall MSE: " << mse << '\n';
    cout << "Overall PSNR: " << psnr << " dB\n";
    cout << "Nonzero coefficients: "
         << nonzero_coefficients << " / 65536\n";
    cout << "Zero coefficients: "
         << 65536 - nonzero_coefficients << " / 65536\n";

    cout << "Average block PSNR: "
     << sum_block_psnr / block_count << " dB\n";

    cout << "Minimum block PSNR: "
        << min_block_psnr << " dB\n";

    cout << "Maximum block PSNR: "
        << max_block_psnr << " dB\n";
    
    return static_cast<double>(total_squared_error);
}





BlockCandidate evaluate_block_candidate(
    const float block[8][8],
    const float Q[8][8],
    float s)
{
    float coefficients[8][8];
    float quantized[8][8];
    float reconstructed_coefficients[8][8];
    float reconstructed_block[8][8];

    // 1. DCT
    dct(block, coefficients);

    // 2. Quantization
    quantize(coefficients, Q, s, quantized);

    // 3. Count nonzero quantized coefficients
    int nonzero = 0;

    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            if (quantized[u][v] != 0.0f) {
                ++nonzero;
            }
        }
    }

    // 4. Inverse quantization and IDCT
    inverse_quantize(quantized, Q, s,
                     reconstructed_coefficients);

    idct(reconstructed_coefficients, reconstructed_block);

    // 5. Calculate total squared reconstruction error
    double squared_error = 0.0;

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            double difference =
                block[y][x] - reconstructed_block[y][x];

            squared_error += difference * difference;
        }
    }

    return {s, squared_error, nonzero};
}

void evaluate_all_candidates(
    const float image[256][256],
    const float Q[8][8],
    BlockCandidate candidates[32][32][16])
{
    const float factors[16] = {
        0.25f, 0.5f, 0.75f, 1.0f,
        1.5f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 8.0f, 10.0f,
        12.0f, 16.0f, 20.0f, 30.0f
    };

    for (int by = 0; by < 32; ++by) {
        for (int bx = 0; bx < 32; ++bx) {

            float block[8][8];

            // Extract the 8x8 block
            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    block[y][x] =
                        image[by * 8 + y][bx * 8 + x];
                }
            }

            // Evaluate all 16 scaling factors
            for (int i = 0; i < 16; ++i) {
                candidates[by][bx][i] =
                    evaluate_block_candidate(
                        block, Q, factors[i]);
            }
        }
    }
}

LambdaResult evaluate_lambda(
    const BlockCandidate candidates[32][32][16],
    double lambda)
{
    LambdaResult result = {0.0, 0};

    for (int by = 0; by < 32; ++by) {
        for (int bx = 0; bx < 32; ++bx) {

            int best_index = 0;

            double best_cost =
                candidates[by][bx][0].nonzero_coefficients
                + lambda * candidates[by][bx][0].squared_error;

            for (int i = 1; i < 16; ++i) {

                double cost =
                    candidates[by][bx][i].nonzero_coefficients
                    + lambda * candidates[by][bx][i].squared_error;

                if (cost < best_cost) {
                    best_cost = cost;
                    best_index = i;
                }
            }

            result.squared_error +=
                candidates[by][bx][best_index].squared_error;

            result.nonzero_coefficients +=
                candidates[by][bx][best_index].nonzero_coefficients;
        }
    }

    return result;
}

double find_best_lambda(
    const BlockCandidate candidates[32][32][16],
    double distortion_budget)
{
    double low = 0.0;
    double high = 0.000001;

    // First, find an upper bound that satisfies the quality constraint.
    while (evaluate_lambda(candidates, high).squared_error
           > distortion_budget) {
        high *= 2.0;
    }

    // Binary search for the smallest feasible lambda.
    for (int iteration = 0; iteration < 60; ++iteration) {

        double middle = (low + high) / 2.0;

        LambdaResult result =
            evaluate_lambda(candidates, middle);

        if (result.squared_error <= distortion_budget) {
            high = middle;
        }
        else {
            low = middle;
        }
    }

    return high;
}

void global_adaptive_encode(
    const float image[256][256],
    const float Q[8][8],
    const BlockCandidate candidates[32][32][16],
    float encoded[256][256],
    float scale_map[32][32],
    double lambda)
{
    for (int by = 0; by < 32; ++by) {
        for (int bx = 0; bx < 32; ++bx) {

            int best_index = 0;

            double best_cost =
                candidates[by][bx][0].nonzero_coefficients
                + lambda * candidates[by][bx][0].squared_error;

            for (int i = 1; i < 16; ++i) {

                double cost =
                    candidates[by][bx][i].nonzero_coefficients
                    + lambda * candidates[by][bx][i].squared_error;

                if (cost < best_cost) {
                    best_cost = cost;
                    best_index = i;
                }
            }

            float s = candidates[by][bx][best_index].scale;

            scale_map[by][bx] = s;

            float block[8][8];
            float coefficients[8][8];
            float quantized[8][8];

            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    block[y][x] = image[by * 8 + y][bx * 8 + x];
                }
            }

            dct(block, coefficients);
            quantize(coefficients, Q, s, quantized);

            for (int u = 0; u < 8; ++u) {
                for (int v = 0; v < 8; ++v) {
                    encoded[by * 8 + u][bx * 8 + v] =
                        quantized[u][v];
                }
            }
        }
    }
}

AdaptiveResult evaluate_adaptive(const float image[256][256],
                       const float encoded[256][256],
                       const float Q[8][8],
                       const float scale_map[32][32]) {

    double total_squared_error = 0.0;
    int nonzero_coefficients = 0;

    for (int by = 0; by < 256; by += 8) {
        for (int bx = 0; bx < 256; bx += 8) {

            float quantized[8][8];
            float dequantized[8][8];
            float reconstructed[8][8];

            float s = scale_map[by / 8][bx / 8];

            // Extract the quantized coefficients
            for (int y = 0; y < 8; y++) {
                for (int x = 0; x < 8; x++) {
                    quantized[y][x] = encoded[by + y][bx + x];

                    if (quantized[y][x] != 0.0f)
                        nonzero_coefficients++;
                }
            }

            // Reconstruct using the block's scaling factor
            inverse_quantize(quantized, Q, s, dequantized);
            idct(dequantized, reconstructed);

            // Calculate reconstruction error
            for (int y = 0; y < 8; y++) {
                for (int x = 0; x < 8; x++) {
                    float error = image[by + y][bx + x]
                                - reconstructed[y][x];

                    total_squared_error += error * error;
                }
            }
        }
    }

    float mse = total_squared_error / (256.0f * 256.0f);

    float psnr = (mse == 0.0f)
        ? INFINITY
        : 10.0f * log10(255.0f * 255.0f / mse);

    cout << "Overall MSE: " << mse << '\n';
    cout << "Overall PSNR: " << psnr << " dB\n";

    cout << "Nonzero coefficients: "
         << nonzero_coefficients << " / 65536\n";

    cout << "Zero coefficients: "
         << 65536 - nonzero_coefficients << " / 65536\n";

    return {
    total_squared_error,
    nonzero_coefficients
};
}

void decode_adaptive(
    const float encoded[256][256],
    const float Q[8][8],
    const float scale_map[32][32],
    float reconstructed_image[256][256])
{
    for (int by = 0; by < 256; by += 8) {
        for (int bx = 0; bx < 256; bx += 8) {

            float quantized[8][8];
            float dequantized[8][8];
            float reconstructed[8][8];

            float s = scale_map[by / 8][bx / 8];

            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    quantized[y][x] = encoded[by + y][bx + x];
                }
            }

            inverse_quantize(quantized, Q, s, dequantized);
            idct(dequantized, reconstructed);

            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    reconstructed_image[by + y][bx + x] =
                        reconstructed[y][x];
                }
            }
        }
    }
}

void save_raw_float_image(
    const float image[256][256],
    const char* filename)
{
    std::ofstream file(filename, std::ios::binary);

    if (!file) {
        std::cerr << "Error: cannot create " << filename << '\n';
        return;
    }

    file.write(
        reinterpret_cast<const char*>(image),
        256 * 256 * sizeof(float)
    );
}

void decode_baseline(
    const float image[256][256],
    const float Q[8][8],
    float reconstructed_image[256][256])
{
    for (int by = 0; by < 256; by += 8) {
        for (int bx = 0; bx < 256; bx += 8) {

            float block[8][8];
            float coefficients[8][8];
            float quantized[8][8];
            float dequantized[8][8];
            float reconstructed[8][8];

            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    block[y][x] = image[by + y][bx + x];
                }
            }

            dct(block, coefficients);
            quantize(coefficients, Q, 1.0f, quantized);
            inverse_quantize(quantized, Q, 1.0f, dequantized);
            idct(dequantized, reconstructed);

            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    reconstructed_image[by + y][bx + x] =
                        reconstructed[y][x];
                }
            }
        }
    }
}

void analyze_scale_runs(const float scale_map[32][32])
{
    int runs = 1;

    for (int i = 1; i < 32 * 32; ++i)
    {
        int y = i / 32;
        int x = i % 32;

        int prev_y = (i - 1) / 32;
        int prev_x = (i - 1) % 32;

        if (scale_map[y][x] != scale_map[prev_y][prev_x])
        {
            runs++;
        }
    }

    cout << "\n===== SCALING MAP RUN ANALYSIS =====\n";
    cout << "Total blocks: " << 1024 << '\n';
    cout << "Number of runs: " << runs << '\n';
    cout << "Average run length: "
         << static_cast<double>(1024) / runs << '\n';
}


void calculate_scale_entropy(const int counts[16])
{
    double entropy = 0.0;
    int total = 0;

    for (int i = 0; i < 16; ++i)
        total += counts[i];

    for (int i = 0; i < 16; ++i)
    {
        if (counts[i] == 0)
            continue;

        double p = static_cast<double>(counts[i]) / total;
        entropy -= p * std::log2(p);
    }

    cout << "\n===== SCALING FACTOR ENTROPY =====\n";
    cout << "Entropy: " << entropy << " bits/block\n";
    cout << "Theoretical minimum: "
         << entropy * total << " bits\n";
    cout << "Fixed-length representation: "
         << 4 * total << " bits\n";
}


int calculate_huffman_cost(const int counts[16])
{
    std::priority_queue<
        int,
        std::vector<int>,
        std::greater<int>
    > pq;

    for (int i = 0; i < 16; ++i)
    {
        if (counts[i] > 0)
            pq.push(counts[i]);
    }

    int total_bits = 0;

    while (pq.size() > 1)
    {
        int a = pq.top();
        pq.pop();

        int b = pq.top();
        pq.pop();

        int combined = a + b;

        total_bits += combined;
        pq.push(combined);
    }

    return total_bits;
}

