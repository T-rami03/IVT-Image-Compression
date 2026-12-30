# IVT Image Compression Project

## Overview

This project implements and evaluates a block-based grayscale image compression pipeline in C++.

The input image is `data/cameraman_256x256.raw` (256 × 256 pixels). The image is divided into 8 × 8 blocks, giving 1,024 blocks. Each block is transformed using the Discrete Cosine Transform (DCT), quantized, and reconstructed using inverse quantization and the Inverse DCT (IDCT).

The project compares a baseline JPEG-like quantization approach with adaptive quantization and different entropy-coding methods.

## Implemented methods

### 1. Baseline quantization

- Uses the standard JPEG luminance quantization matrix at quality factor Q50.
- Applies DCT, quantization, inverse quantization, and IDCT.
- Serves as the reference for reconstruction quality and coefficient coding cost.

### 2. Adaptive quantization (V1)

A scale factor is selected independently for each 8 × 8 block. The block quantization matrix is:

\[
Q_i(u,v) = s_i Q(u,v)
\]

where \(Q\) is the baseline quantization matrix and \(s_i\) is the selected scale factor for block \(i\).

The scale factor is selected by minimizing a rate-distortion cost:

\[
J_i(s_i) = R_i(s_i) + \lambda D_i(s_i)
\]

Here, \(R_i\) is the number of nonzero quantized coefficients (used as a rate proxy), \(D_i\) is the block reconstruction squared error, and \(\lambda\) controls the trade-off. The global search is constrained so that total squared error does not exceed the baseline distortion.

### 3. Exp-Golomb entropy coding (V1)

- Encodes DC coefficients using differences between consecutive blocks.
- Encodes AC coefficients using zigzag scanning and run-length grouping.
- Maps signed integers to unsigned integers before Exp-Golomb coding.
- Uses a text bitstream containing `0` and `1`.

### 4. Huffman AC coding (V2)

- Keeps the DC differential coding with Exp-Golomb codes.
- Replaces Exp-Golomb coding of AC symbols with Huffman coding.
- Stores the Huffman symbol/frequency information in a header.

### 5. Compact canonical Huffman AC coding (V3)

- Keeps the same DC coding as V2.
- Uses Huffman coding for AC symbols.
- Stores each symbol and its code length, then reconstructs canonical Huffman codes at the decoder.
- Reduces the Huffman header compared with V2.

### 6. Scale-map coding

The adaptive quantization scale map is also entropy-coded using Huffman coding. Its cost is included in the complete representation size.

## Main experimental results

The following results are from the current implementation and its latest successful run on the 256 × 256 Cameraman image.

| Method | Coefficient bits | Scale-map bits | Total bits | bpp | Compression ratio |
|---|---:|---:|---:|---:|---:|
| Baseline | 71,480 | — | 71,480 | 1.0907 | 7.33475:1 |
| V1: Exp-Golomb | 63,260 | 3,342 | 66,602 | 1.01627 | 7.87196:1 |
| V2: Huffman AC | 67,388 | 3,342 | 70,730 | 1.07925 | 7.41253:1 |
| V3: Compact canonical Huffman AC | 60,220 | 3,342 | 63,562 | 0.969879 | 8.24845:1 |

Adaptive quantization reduced the number of nonzero coefficients from 9,682 to 7,804 (approximately 19.4%) while keeping total squared reconstruction error slightly below the baseline value.

V3 gives the smallest complete representation among the three entropy-coding variants in this experiment. Its compact header is 5,312 bits, compared with 12,480 bits for V2.

## Verification

The implementation includes decoding and verification checks. In the latest recorded run:

- Scale-map decoding errors: 0.
- V1 coefficient decoding errors: 0.
- V3 AC coefficient decoding errors: 0.
- V1 full reconstruction check: maximum pixel difference 0 and average pixel difference 0.

Note: the V3 verification checks the decoded AC coefficients. The full pixel reconstruction check reported above uses the V1 matrix decoder and adaptive reconstruction path.

## Project structure

```text
Project/
├── src/
│   ├── main.cpp
│   ├── adaptive_quantization.cpp
│   ├── entropy_exp_golomb.cpp
│   ├── entropy_huffman_v2.cpp
│   ├── entropy_huffman_v3.cpp
│   └── scale_huffman.cpp
│
├── include/
│   ├── adaptive_quantization.h
│   ├── entropy_exp_golomb.h
│   ├── entropy_huffman_v2.h
│   ├── entropy_huffman_v3.h
│   └── scale_huffman.h
│
├── data/
│   └── cameraman_256x256.raw
├── results/
├── report/
├── main_before_modularization.cpp
├── README.md
└── .gitignore
```

- `src/` — C++ implementation files.
- `include/` — corresponding header files.
- `data/` — input image.
- `results/` — generated bitstreams, encoded data, and reconstructions.
- `report/` — report PDF and figures.
- `main_before_modularization.cpp` — backup of the original pre-modularization implementation.

## Compilation and execution

Run the following commands from the project root directory using the MSYS2 UCRT64 terminal.

Compile:

```bash
g++ -Wall -Wextra -pedantic -std=c++17 -Iinclude src/main.cpp src/adaptive_quantization.cpp src/entropy_exp_golomb.cpp src/entropy_huffman_v2.cpp src/entropy_huffman_v3.cpp src/scale_huffman.cpp -o ivt_experiment.exe
```

Execute:

```bash
./ivt_experiment.exe
```

Run the executable from the project root, not from `src/`, because the program uses relative paths for the input image and output files.

## Notes

- The reported bit counts are the logical coding costs measured by the implementation. They should not automatically be interpreted as the size of a complete standardized JPEG file.
- V1's adaptive rate term uses the number of nonzero coefficients as a proxy, whereas the later entropy-coding variants measure encoded bitstream costs.
- The compression ratio is calculated relative to the original 8-bit grayscale image.
