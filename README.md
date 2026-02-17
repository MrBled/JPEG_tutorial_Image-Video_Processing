# JPEG Compression Tutorial

A step-by-step walkthrough of the JPEG compression pipeline with visualisations at each stage.

## Requirements

Install the required Python packages:

```bash
pip install numpy matplotlib pillow scipy
```

**Python version**: 3.7 or higher recommended

## How to Run

Simply execute the standalone script:

```bash
python jpeg-tutorial-standalone.py
```

The script will:
1. Load an image (or generate a synthetic one if not found)
2. Process it through all 11 steps of JPEG compression
3. Save visualization images for each step
4. Display interactive plots (close each to proceed to the next)

## What You'll Learn

- How RGB images are converted to YCbCr color space
- What the Discrete Cosine Transform (DCT) does to image blocks
- How quantisation introduces lossy compression
- How entropy coding (Huffman) compresses the data
- How to reconstruct the image and measure quality loss

---

## The JPEG Pipeline - Step by Step

### Step 1: Load the Original Image

The tutorial loads an RGB image and resizes it to 512×512 pixels (ensuring dimensions are divisible by 8 for block processing).

![Original Image](tutorial_01_original.png)

**Key Points:**
- JPEG works on RGB images
- Image dimensions must be multiples of 8 (for 8×8 block processing)
- Pixel values range from 0-255 (8-bit unsigned integers)

---

### Step 2: RGB → YCbCr Color Space Conversion

Human vision is more sensitive to brightness (luminance) than color (chrominance). JPEG exploits this by separating the image into:
- **Y**: Luminance (brightness)
- **Cb**: Blue-difference chroma
- **Cr**: Red-difference chroma

![YCbCr Channels](tutorial_02_ycbcr.png)

**Conversion Formula (ITU-R BT.601):**
```
Y  =  0.299*R + 0.587*G + 0.114*B
Cb = -0.169*R - 0.331*G + 0.500*B + 128
Cr =  0.500*R - 0.419*G - 0.081*B + 128
```

Notice how the Y channel looks like a grayscale version of the original image, while Cb and Cr contain the color information.

---

### Step 3: Level Shift (Center the Data)

The DCT works best with zero-centered data. JPEG subtracts 128 from every pixel value, shifting the range from [0, 255] to [-128, 127].

![Level Shift Histograms](tutorial_03_level_shift.png)

**Why?**
- DCT basis functions oscillate around zero
- Centering reduces DC bias
- More efficient representation of frequency content

---

### Step 4: Block Splitting and 2D DCT

The image is divided into non-overlapping 8×8 pixel blocks. Each block undergoes a 2D Discrete Cosine Transform (DCT), converting spatial pixel values into frequency coefficients.

![Spatial Block vs DCT Coefficients](tutorial_04_dct_block.png)

**Key Observations:**
- **DC coefficient** (top-left): represents the block's average value
- **AC coefficients**: represent frequency content
- Energy concentrates in low frequencies (top-left)
- High frequencies (bottom-right) tend to be smaller

#### DCT Basis Functions

The DCT decomposes each block into a weighted sum of these 64 basis patterns:

![DCT Basis Functions](tutorial_04_dct_basis.png)

Each position represents a different combination of horizontal and vertical frequencies:
- **(0,0)**: DC component (flat, average value)
- **Right**: increasing horizontal frequency
- **Down**: increasing vertical frequency
- **Bottom-right**: highest frequency (rapid oscillations)

---

### Step 5: Bit Expansion

The DCT preserves energy but concentrates it into fewer coefficients. The tradeoff is that some coefficients can exceed the original [-128, 127] range.

![Bit Expansion](tutorial_05_bit_expansion.png)

**What's Happening:**
- Original pixels: ~8 bits dynamic range
- DCT coefficients: ~11-12 bits dynamic range
- Energy is concentrated (sparsity)
- Most coefficients become small, but some grow larger

This is not a problem—quantisation will reduce these values in the next step.

---

### Step 6: Quantisation (The Lossy Step)

**This is the ONLY lossy step in JPEG.** Each DCT coefficient is divided by the corresponding entry in a quantisation matrix and rounded to the nearest integer.

![quantisation Process](tutorial_06_quantization.png)

**Formula:**
```
quantized[i,j] = round(DCT[i,j] / Q[i,j])
```

**Key Points:**
- High-frequency entries in Q are larger → coarser quantisation → often become zero
- Low-frequency entries are smaller → finer quantisation → preserve detail
- Quality parameter (1-100) scales the quantisation matrix
- More zeros = better compression, but more distortion

The quantisation matrix is carefully designed based on human visual perception—we're less sensitive to high-frequency changes.

---

### Step 7: Zig-Zag Scanning

The quantized 8×8 block is read in zig-zag order, producing a 1D array ordered from low to high frequency.

![Zig-Zag Scanning](tutorial_07_zigzag.png)

**Why Zig-Zag?**
- quantisation zeros out many high-frequency coefficients
- Zig-zag order places all the zeros at the end
- Long runs of trailing zeros are perfect for run-length encoding
- Enables efficient entropy coding

---

### Step 8: DC Coefficient Entropy Coding

The DC coefficient (first value) represents the block's average. Neighboring blocks tend to have similar averages, so JPEG encodes the **difference** from the previous block's DC (Differential Pulse Code Modulation).

**Console Output Example:**
```
Current DC     = 42
Previous DC    = 38
DC difference  = 4
Category (SSSS)= 3
Huffman code   = 100          (3 bits)
Magnitude bits = 100          (3 bits)
Total DC bits  = 6
```

The difference is encoded in two parts:
1. **Category (Huffman coded)**: how many bits are needed
2. **Magnitude bits**: the actual value within that range

---

### Step 9: AC Coefficient Entropy Coding

AC coefficients (indices 1-63) are encoded using run-length encoding (RLE) combined with Huffman coding.

**Console Output Example:**
```
  #  | (Run,Size) |  Value |     Huffman    |   Mag bits   | Total
  ---------------------------------------------------------------------------
    0 |      (0,3) |      7 |              100 |          111 |     7
    1 |      (0,2) |      3 |               01 |           11 |     4
    2 |      (1,2) |     -3 |            11011 |           00 |     7
    3 |      (0,2) |     -2 |               01 |           01 |     4
    4 |      (0,1) |      1 |               00 |            1 |     3
    5 |      (2,1) |      1 |            11100 |            1 |     6
    6 |        EOB |      - |             1010 |            - |     4
```

**Special Symbols:**
- **EOB (0,0)**: End of Block—all remaining coefficients are zero
- **ZRL (15,0)**: Zero Run Length—encodes 16 consecutive zeros

---

### Step 10: Bitstream Assembly

The DC and AC bitstrings are concatenated to form the compressed representation of the block.

![Bitstream Breakdown](tutorial_10_bitstream.png)

**Example Output:**
```
DC bits       :    6  [100100]
AC bits       :   35
Total coded   :   41 bits
Original block:  512 bits  (8×8 pixels × 8 bits)
Compression   : 12.5:1
Bits/pixel    : 0.64
```

In this example, a single 8×8 block (512 bits uncompressed) is represented in just 41 bits—**12.5× compression!**

---

### Step 11: Full Image Reconstruction

Now we reverse the process on the entire image:
1. **Dequantize**: multiply by quantisation matrix
2. **Inverse DCT**: transform back to spatial domain
3. **Undo level shift**: add 128
4. **YCbCr → RGB**: convert back to RGB color space

![Reconstruction Comparison](tutorial_11_reconstruction.png)

**Quality Metrics:**
- **MSE**: Mean Squared Error (lower is better)
- **PSNR**: Peak Signal-to-Noise Ratio in dB (higher is better)
  - \>40 dB: excellent quality
  - 30-40 dB: good quality
  - <30 dB: noticeable artifacts

**Compression Statistics:**
```
Uncompressed size   : 6,291,456 bits (786,432 bytes)
Compressed size     : 486,234 bits (60,779 bytes)
Compression ratio   : 12.94:1
Bits per pixel      : 1.86
```

#### Zoomed Detail Comparison

![Zoomed Reconstruction](tutorial_11_reconstruction_zoom.png)

A closer look reveals where compression artifacts appear (typically in high-frequency areas like edges and textures).

---

## Understanding JPEG Artifacts

Common artifacts you might observe:

1. **Blocking**: Visible 8×8 block boundaries (at low quality)
2. **Ringing**: Oscillations near sharp edges (Gibbs phenomenon)
3. **Color bleeding**: Chrominance resolution loss
4. **Smoothing**: Loss of fine texture detail

These artifacts become more pronounced at lower quality settings (higher quantisation).

---

## Things to try

Try modifying the code to explore:

1. **Different quality levels**: Change `quality=50` to values from 1-100
   - Quality 1: Maximum compression, poor quality
   - Quality 100: Minimal compression, best quality

2. **Different images**: Replace `'daala_tiger.png'` with your own image

3. **quantiation matrices**: Modify `JPEG_LUMA_Q50` to see how it affects compression

4. **Without color conversion**: Skip YCbCr conversion and process RGB directly

5. **Larger block sizes**: Change `(8, 8)` to `(16, 16)` or `(4, 4)`

---

## Technical Notes

### Dependencies
- **NumPy**: Array operations and mathematical functions
- **Matplotlib**: Visualization and plotting
- **Pillow (PIL)**: Image loading and basic processing
- **SciPy**: DCT/IDCT implementations

### Image Requirements
- If `daala_tiger.png` is not found, the script generates a synthetic test image
- Image is automatically resized to 512×512 pixels
- All three color channels (RGB) are processed


## Further Reading

### JPEG Standard
- ITU-T T.81 (JPEG specification)
- ISO/IEC 10918-1

### Key Concepts
- **Discrete Cosine Transform (DCT)**: Related to Fourier transform, expresses data as sum of cosine functions
- **Quantisation**: Lossy compression step that discards perceptually less important information
- **Entropy coding**: Lossless compression using variable-length codes (Huffman)
- **YCbCr color space**: Separates luminance from chrominance for perceptual coding


## License

This educational code is provided for learning purposes. Feel free to modify and distribute for educational use.

---

## Questions?

Common questions about JPEG compression:

**Q: Why 8×8 blocks?**
A: A tradeoff between computational efficiency and compression effectiveness. Smaller blocks (4×4) have less redundancy to exploit; larger blocks (16×16) have more ringing artifacts.

**Q: Can JPEG be lossless?**
A: Yes! There's a lossless JPEG mode (rarely used) that skips quantiation. However, PNG is generally preferred for lossless compression.

**Q: Why is JPEG bad for text/graphics?**
A: JPEG is optimized for natural images with smooth gradients. Sharp edges in text/graphics create large high-frequency coefficients that get quantized heavily, causing artifacts.

**Q: What's the best quality setting?**
A: Quality 85-95 is often recommended as a good balance. Above 95, file sizes increase rapidly with minimal visual improvement. Below 70, artifacts become noticeable.
