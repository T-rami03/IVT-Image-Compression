
#ifndef ADAPTIVE_QUANTIZATION_H
#define ADAPTIVE_QUANTIZATION_H

struct BlockCandidate {
    float scale;
    double squared_error;
    int nonzero_coefficients;
};

struct AdaptiveResult {
    double squared_error;
    int nonzero_coefficients;
};

struct LambdaResult {
    double squared_error;
    int nonzero_coefficients;
};

// DCT and IDCT
float dct_basis(const int u, const int x);

void dct(const float input[8][8], float output[8][8]);

void idct(const float input[8][8], float output[8][8]);

// Image I/O
void load_image(const char* filename, float image[256][256]);

void save_raw_image(
    const float image[256][256], const char* filename);

void save_raw_float_image(
    const float image[256][256], const char* filename);

// Quantization
void quantize(
    const float input[8][8],
    const float Q[8][8],
    float s,
    float output[8][8]);

void inverse_quantize(
    const float input[8][8],
    const float Q[8][8],
    float s,
    float output[8][8]);

// Baseline compression
double evaluate_baseline(
    const float image[256][256],
    const float Q[8][8]);

void decode_baseline(
    const float image[256][256],
    const float Q[8][8],
    float reconstructed_image[256][256]);

// Adaptive quantization
BlockCandidate evaluate_block_candidate(
    const float block[8][8],
    const float Q[8][8],
    float s);

void evaluate_all_candidates(
    const float image[256][256],
    const float Q[8][8],
    BlockCandidate candidates[32][32][16]);

LambdaResult evaluate_lambda(
    const BlockCandidate candidates[32][32][16],
    double lambda);

double find_best_lambda(
    const BlockCandidate candidates[32][32][16],
    double distortion_budget);

void global_adaptive_encode(
    const float image[256][256],
    const float Q[8][8],
    const BlockCandidate candidates[32][32][16],
    float encoded[256][256],
    float scale_map[32][32],
    double lambda);

AdaptiveResult evaluate_adaptive(
    const float image[256][256],
    const float encoded[256][256],
    const float Q[8][8],
    const float scale_map[32][32]);

void decode_adaptive(
    const float encoded[256][256],
    const float Q[8][8],
    const float scale_map[32][32],
    float reconstructed_image[256][256]);

// Scaling map analysis
void analyze_scale_runs(const float scale_map[32][32]);

void calculate_scale_entropy(const int counts[16]);

int calculate_huffman_cost(const int counts[16]);

#endif
