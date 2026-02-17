"""
JPEG Compression Tutorial (Standalone Version)
================================================
A step-by-step walkthrough of the JPEG compression pipeline.
Each stage is visualised so you can see exactly what happens to the image data.

This is a self-contained version with all necessary functions included.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image
from scipy.fft import dct, idct

# ---------------------------------------------------------------------------
#  Helper functions (from rd-toy-example.py)
# ---------------------------------------------------------------------------

def rescale(image_array):
    """Rescales a NumPy array to the range [0, 1]."""
    min_val = np.min(image_array)
    max_val = np.max(image_array)
    if max_val == min_val:
        return np.zeros_like(image_array)
    return (image_array - min_val) / (max_val - min_val)


def dct2(block):
    """2D DCT implementation using SciPy."""
    return dct(dct(block.T, norm='ortho').T, norm='ortho')


def idct2(block):
    """2D IDCT implementation using SciPy."""
    return idct(idct(block.T, norm='ortho').T, norm='ortho')


def blockproc(image, block_size, func):
    """
    A Python equivalent for MATLAB's blockproc.
    Applies a function to each block and reassembles the image.
    """
    h, w = image.shape
    bh, bw = block_size
    if h % bh != 0 or w % bw != 0:
        raise ValueError(
            "Image dimensions must be divisible by the block size.")

    # Reshape into blocks and apply the function
    blocks = image.reshape(h // bh, bh, w // bw, bw).transpose(0, 2, 1, 3)
    result_blocks = np.zeros_like(blocks, dtype=float)

    for i in range(blocks.shape[0]):
        for j in range(blocks.shape[1]):
            result_blocks[i, j, :, :] = func(blocks[i, j, :, :])

    # Reassemble the image
    return result_blocks.transpose(0, 2, 1, 3).reshape(h, w)


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

# Standard JPEG luminance quantization matrix (quality 50)
JPEG_LUMA_Q50 = np.array([
    [16, 11, 10, 16,  24,  40,  51,  61],
    [12, 12, 14, 19,  26,  58,  60,  55],
    [14, 13, 16, 24,  40,  57,  69,  56],
    [14, 17, 22, 29,  51,  87,  80,  62],
    [18, 22, 37, 56,  68, 109, 103,  77],
    [24, 35, 55, 64,  81, 104, 113,  92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103,  99],
], dtype=np.float64)

# Standard JPEG chrominance quantization matrix (quality 50)
JPEG_CHROMA_Q50 = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float64)

# JPEG zig-zag scan order for an 8x8 block
ZIGZAG_ORDER = np.array([
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
])

# Standard JPEG DC luminance Huffman table (category -> code)
DC_LUMA_HUFFMAN = {
    0:  '00',
    1:  '010',
    2:  '011',
    3:  '100',
    4:  '101',
    5:  '110',
    6:  '1110',
    7:  '11110',
    8:  '111110',
    9:  '1111110',
    10: '11111110',
    11: '111111110',
}

# Standard JPEG AC luminance Huffman table (subset)
# Key = (run_length, size), Value = Huffman code
AC_LUMA_HUFFMAN = {
    (0, 0):  '1010',            # EOB
    (0, 1):  '00',
    (0, 2):  '01',
    (0, 3):  '100',
    (0, 4):  '1011',
    (0, 5):  '11010',
    (0, 6):  '111000',
    (0, 7):  '1111000',
    (0, 8):  '1111110110',
    (0, 9):  '1111111110000010',
    (0, 10): '1111111110000011',
    (1, 1):  '1100',
    (1, 2):  '11011',
    (1, 3):  '1111001',
    (1, 4):  '111110110',
    (1, 5):  '11111110110',
    (2, 1):  '11100',
    (2, 2):  '11111001',
    (2, 3):  '1111110111',
    (3, 1):  '111010',
    (3, 2):  '111110111',
    (3, 3):  '111111110100',
    (4, 1):  '111011',
    (4, 2):  '1111111000',
    (5, 1):  '1111010',
    (5, 2):  '11111110111',
    (6, 1):  '1111011',
    (6, 2):  '111111110101',
    (7, 1):  '11111010',
    (7, 2):  '111111110110',
    (8, 1):  '11111011',
    (8, 2):  '111111110111',
    (9, 1):  '111111000',
    (9, 2):  '111111111000000',
    (10, 1): '111111001',
    (11, 1): '111111010',
    (12, 1): '111111011',
    (13, 1): '1111111010',
    (14, 1): '1111111011',
    (15, 0): '11111111001',     # ZRL (16 zeros)
    (15, 1): '1111111110000000',
}


# ---------------------------------------------------------------------------
#  JPEG-specific functions
# ---------------------------------------------------------------------------

def rgb_to_ycbcr(rgb):
    """Convert an RGB image (uint8) to YCbCr using ITU-R BT.601."""
    rgb = rgb.astype(np.float64)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    Y  =  0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.168736 * R - 0.331264 * G + 0.5 * B + 128.0
    Cr =  0.5 * R - 0.418688 * G - 0.081312 * B + 128.0
    return np.stack([Y, Cb, Cr], axis=-1)


def ycbcr_to_rgb(ycbcr):
    """Convert YCbCr back to RGB."""
    Y  = ycbcr[:, :, 0]
    Cb = ycbcr[:, :, 1] - 128.0
    Cr = ycbcr[:, :, 2] - 128.0
    R = Y + 1.402 * Cr
    G = Y - 0.344136 * Cb - 0.714136 * Cr
    B = Y + 1.772 * Cb
    return np.clip(np.stack([R, G, B], axis=-1), 0, 255).astype(np.uint8)


def scale_quantization_matrix(base_matrix, quality):
    """Scale a JPEG quantization matrix for a given quality factor (1-100)."""
    if quality < 50:
        s = 5000 / quality
    else:
        s = 200 - 2 * quality
    q = np.floor((base_matrix * s + 50) / 100)
    q[q < 1] = 1
    return q


def jpeg_quantize(block, q_matrix):
    """Quantize a DCT block using a quantization matrix."""
    return np.round(block / q_matrix)


def jpeg_dequantize(block, q_matrix):
    """Dequantize a block using a quantization matrix."""
    return block * q_matrix


def zigzag_scan(block):
    """Convert an 8x8 block to a 1D array in zig-zag order."""
    return block.flatten()[ZIGZAG_ORDER]


def inverse_zigzag(arr):
    """Convert a 1D zig-zag-ordered array back to 8x8 block."""
    block = np.zeros(64)
    block[ZIGZAG_ORDER] = arr
    return block.reshape(8, 8)


def value_to_category(value):
    """
    Determine the JPEG category (SSSS) for an integer value.
    Category k means 2^(k-1) <= |value| < 2^k.  Category 0 means value == 0.
    """
    if value == 0:
        return 0
    return int(np.floor(np.log2(abs(value)))) + 1


def value_to_magnitude_bits(value):
    """
    Encode the magnitude of a value within its category.
    For positive values: binary representation in 'category' bits.
    For negative values: one's complement (flip all bits).
    """
    if value == 0:
        return ''
    cat = value_to_category(value)
    if value > 0:
        return format(value, f'0{cat}b')
    else:
        # one's complement: flip bits of |value|
        return format((1 << cat) - 1 + value, f'0{cat}b')


def run_length_encode_ac(coefficients):
    """
    Run-length encode the AC coefficients (indices 1..63 of zig-zag array).
    Returns a list of (run, size, amplitude) tuples.
    A (0, 0, 0) tuple signals EOB.
    Runs > 15 zeros produce ZRL (15, 0, 0) markers.
    """
    symbols = []
    zero_run = 0
    for coeff in coefficients:
        coeff = int(coeff)
        if coeff == 0:
            zero_run += 1
        else:
            # Emit ZRL for every 16 consecutive zeros
            while zero_run > 15:
                symbols.append((15, 0, 0))
                zero_run -= 16
            cat = value_to_category(coeff)
            symbols.append((zero_run, cat, coeff))
            zero_run = 0
    # End of Block
    symbols.append((0, 0, 0))
    return symbols


def encode_dc(dc_diff):
    """Encode a DC difference value.  Returns (huffman_code, magnitude_bits)."""
    cat = value_to_category(int(dc_diff))
    huff = DC_LUMA_HUFFMAN.get(cat, '?')
    mag = value_to_magnitude_bits(int(dc_diff))
    return huff, mag


def encode_ac_symbol(run, size, amplitude):
    """Encode one AC (run, size) symbol.  Returns (huffman_code, magnitude_bits)."""
    key = (run, size)
    huff = AC_LUMA_HUFFMAN.get(key, f'[no table entry for {key}]')
    mag = value_to_magnitude_bits(int(amplitude)) if size > 0 else ''
    return huff, mag


def load_image(path, target_size=(512, 512)):
    """Load an RGB image resized to target_size, or generate a synthetic one."""
    try:
        img = Image.open(path).convert('RGB')
    except FileNotFoundError:
        print(f"  '{path}' not found -- generating a synthetic test image.")
        x = np.linspace(0, 1, target_size[1])
        y = np.linspace(0, 1, target_size[0])
        xx, yy = np.meshgrid(x, y)
        r = (np.sin(2 * np.pi * xx * 3) * 127 + 128).astype(np.uint8)
        g = (np.cos(2 * np.pi * yy * 5) * 127 + 128).astype(np.uint8)
        b = ((xx + yy) / 2 * 255).astype(np.uint8)
        img = Image.fromarray(np.stack([r, g, b], axis=-1))
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    return np.array(img)


# ---------------------------------------------------------------------------
#  Tutorial steps
# ---------------------------------------------------------------------------

def step1_load_image():
    """Step 1: Load and display the original image."""
    print("=" * 70)
    print("STEP 1: Load the original image")
    print("=" * 70)
    print("JPEG operates on RGB images.  We load (or synthesise) one and resize")
    print("to 512x512 so that 8x8 blocks divide evenly.\n")

    img = load_image('daala_tiger.png', (512, 512))
    print(f"  Image shape : {img.shape}")
    print(f"  Dtype       : {img.dtype}")
    print(f"  Pixel range : [{img.min()}, {img.max()}]")

    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.title("Step 1: Original RGB Image")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('tutorial_01_original.png', dpi=150)
    plt.show()
    return img


def step2_rgb_to_ycbcr(img_rgb):
    """Step 2: Convert RGB to YCbCr colour space."""
    print("\n" + "=" * 70)
    print("STEP 2: RGB -> YCbCr colour-space conversion")
    print("=" * 70)
    print("Human vision is far more sensitive to luminance (brightness) than")
    print("chrominance (colour).  JPEG exploits this by converting to YCbCr:")
    print("  Y  = luminance")
    print("  Cb = blue-difference chroma")
    print("  Cr = red-difference chroma")
    print("Using ITU-R BT.601 matrix:\n")
    print("  Y  =  0.299*R + 0.587*G + 0.114*B")
    print("  Cb = -0.169*R - 0.331*G + 0.500*B + 128")
    print("  Cr =  0.500*R - 0.419*G - 0.081*B + 128\n")

    ycbcr = rgb_to_ycbcr(img_rgb)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    titles = ['Y (Luminance)', 'Cb (Blue-difference)', 'Cr (Red-difference)']
    cmaps = ['gray', 'Blues', 'Reds']
    for ax, ch, title, cm in zip(axes, range(3), titles, cmaps):
        ax.imshow(ycbcr[:, :, ch], cmap=cm, vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis('off')
    plt.suptitle("Step 2: YCbCr Channels", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_02_ycbcr.png', dpi=150)
    plt.show()
    return ycbcr


def step3_level_shift(ycbcr):
    """Step 3: Unsigned-to-signed level shift (subtract 128)."""
    print("\n" + "=" * 70)
    print("STEP 3: Level shift (unsigned -> signed)")
    print("=" * 70)
    print("Pixel values are unsigned integers in [0, 255].")
    print("The DCT works best with zero-centred data, so JPEG subtracts 128")
    print("from every sample, giving a signed range of [-128, 127].\n")

    Y_unsigned = ycbcr[:, :, 0]
    Y_shifted = Y_unsigned - 128.0

    print(f"  Before shift: min={Y_unsigned.min():.0f}, max={Y_unsigned.max():.0f}")
    print(f"  After  shift: min={Y_shifted.min():.0f}, max={Y_shifted.max():.0f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(Y_unsigned.ravel(), bins=64, color='steelblue', edgecolor='k', alpha=0.8)
    axes[0].set_title('Before level shift [0, 255]')
    axes[0].set_xlabel('Pixel value')
    axes[0].set_ylabel('Count')
    axes[1].hist(Y_shifted.ravel(), bins=64, color='coral', edgecolor='k', alpha=0.8)
    axes[1].set_title('After level shift [-128, 127]')
    axes[1].set_xlabel('Pixel value')
    axes[1].set_ylabel('Count')
    plt.suptitle("Step 3: Level Shift Histograms (Y channel)", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_03_level_shift.png', dpi=150)
    plt.show()

    shifted = ycbcr.copy()
    shifted -= 128.0
    return shifted


def step4_dct(shifted_ycbcr):
    """Step 4: Block splitting and 2D DCT (reuses dct2 + blockproc)."""
    print("\n" + "=" * 70)
    print("STEP 4: 8x8 block splitting and 2D DCT")
    print("=" * 70)
    print("The image is divided into non-overlapping 8x8 blocks.")
    print("A 2D Type-II DCT is applied to each block, transforming spatial")
    print("pixel values into frequency coefficients.\n")
    print("  - The top-left coefficient (DC) represents the block average.")
    print("  - Moving right/down gives increasing horizontal/vertical frequency.")
    print("  - Uses dct2() and blockproc() functions.\n")

    Y_shifted = shifted_ycbcr[:, :, 0]
    Y_dct = blockproc(Y_shifted, (8, 8), dct2)

    # Pick a representative block (row 8, col 8 -> pixel coords 64:72, 64:72)
    br, bc = 8, 8
    example_block = Y_shifted[br*8:(br+1)*8, bc*8:(bc+1)*8]
    example_dct = Y_dct[br*8:(br+1)*8, bc*8:(bc+1)*8]

    print("  Example 8x8 block (spatial domain, after level shift):")
    print(np.array2string(example_block, precision=1, suppress_small=True))
    print("\n  DCT coefficients for the same block:")
    print(np.array2string(example_dct, precision=1, suppress_small=True))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(example_block, cmap='gray', interpolation='nearest')
    axes[0].set_title('Spatial block (8x8)')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    for (j, i), val in np.ndenumerate(example_block):
        axes[0].text(i, j, f'{val:.0f}', ha='center', va='center', fontsize=6,
                     color='white' if abs(val) > 50 else 'black')

    # im1 = axes[1].imshow(np.log1p(np.abs(example_dct)), cmap='hot',
    im1 = axes[1].imshow(np.abs(example_dct), cmap='hot',
    interpolation='nearest')
    axes[1].set_title('DCT coefficients (log magnitude)')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    for (j, i), val in np.ndenumerate(example_dct):
        axes[1].text(i, j, f'{val:.0f}', ha='center', va='center', fontsize=6,
                     color='white' if np.log1p(abs(val)) < 3 else 'black')

    plt.suptitle("Step 4: Spatial Block vs. DCT Coefficients", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_04_dct_block.png', dpi=150)
    plt.show()

    # -- DCT basis functions --
    print("\n  Generating DCT basis function visualisation...")
    fig, axes = plt.subplots(8, 8, figsize=(8, 8))
    for u in range(8):
        for v in range(8):
            basis = np.zeros((8, 8))
            basis[u, v] = 1.0
            pattern = idct2(basis)
            axes[u][v].imshow(pattern, cmap='gray', interpolation='nearest',
                              vmin=-0.3, vmax=0.3)
            axes[u][v].axis('off')
    plt.suptitle("DCT Basis Functions (each is one frequency component)", fontsize=13)
    plt.tight_layout()
    plt.savefig('tutorial_04_dct_basis.png', dpi=150)
    plt.show()

    return Y_dct, example_block, example_dct


def step5_bit_expansion(Y_shifted, Y_dct):
    """Step 5: Visualise gain / bit expansion from the DCT."""
    print("\n" + "=" * 70)
    print("STEP 5: Gain (bit expansion) of the DCT")
    print("=" * 70)
    print("The DCT is an energy-preserving transform -- it does not add or")
    print("remove information.  However, it *concentrates* energy into fewer")
    print("coefficients.  The trade-off is that some coefficients can exceed")
    print("the original [−128, 127] range (bit expansion).\n")

    spatial_vals = Y_shifted.ravel()
    dct_vals = Y_dct.ravel()
    print(f"  Spatial range: [{spatial_vals.min():.1f}, {spatial_vals.max():.1f}]")
    print(f"  DCT    range: [{dct_vals.min():.1f}, {dct_vals.max():.1f}]")
    spatial_bits = np.ceil(np.log2(np.ptp(spatial_vals) + 1))
    dct_bits = np.ceil(np.log2(np.ptp(dct_vals) + 1))
    print(f"  Spatial dynamic range: ~{spatial_bits:.0f} bits")
    print(f"  DCT     dynamic range: ~{dct_bits:.0f} bits  (bit expansion!)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].hist(spatial_vals, bins=100, color='steelblue', edgecolor='k', alpha=0.8)
    axes[0].set_title(f'Spatial pixel values (~{spatial_bits:.0f}-bit range)')
    axes[0].set_xlabel('Value')
    axes[0].set_ylabel('Count')

    axes[1].hist(dct_vals, bins=200, color='coral', edgecolor='k', alpha=0.8)
    axes[1].set_title(f'DCT coefficients (~{dct_bits:.0f}-bit range)')
    axes[1].set_xlabel('Value')
    axes[1].set_ylabel('Count')

    plt.suptitle("Step 5: Bit Expansion -- DCT widens the value range", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_05_bit_expansion.png', dpi=150)
    plt.show()


def step6_quantization(example_dct, quality=50):
    """Step 6: Quantization using the standard JPEG luminance matrix."""
    print("\n" + "=" * 70)
    print("STEP 6: Quantization")
    print("=" * 70)
    print("This is the ONLY lossy step in JPEG.  Each DCT coefficient is")
    print("divided by the corresponding entry in a quantization matrix and")
    print("rounded to the nearest integer.\n")
    print("  quantized[i,j] = round( dct[i,j] / Q[i,j] )\n")
    print("High-frequency entries in Q are larger, so those coefficients are")
    print("quantised more coarsely (often to zero).  This is where JPEG")
    print("discards information the human eye is less sensitive to.\n")

    Q = scale_quantization_matrix(JPEG_LUMA_Q50, quality)
    quantized = jpeg_quantize(example_dct, Q)

    num_zeros = np.count_nonzero(quantized == 0)
    print(f"  Quality factor: {quality}")
    print(f"  Zeros after quantization: {num_zeros}/64 ({num_zeros/64*100:.0f}%)")
    print("\n  Quantization matrix Q:")
    print(np.array2string(Q.astype(int)))
    print("\n  Quantized coefficients:")
    print(np.array2string(quantized.astype(int)))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Quantization matrix
    im0 = axes[0].imshow(Q, cmap='YlOrRd', interpolation='nearest')
    axes[0].set_title('Quantization Matrix Q')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    for (j, i), val in np.ndenumerate(Q):
        axes[0].text(i, j, f'{val:.0f}', ha='center', va='center', fontsize=7)

    # DCT coefficients before
    im1 = axes[1].imshow(example_dct, cmap='RdBu_r', interpolation='nearest',
                         norm=Normalize(vmin=-200, vmax=200))
    axes[1].set_title('DCT coefficients (before)')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    for (j, i), val in np.ndenumerate(example_dct):
        axes[1].text(i, j, f'{val:.0f}', ha='center', va='center', fontsize=6)

    # Quantized coefficients
    im2 = axes[2].imshow(quantized, cmap='RdBu_r', interpolation='nearest',
                         norm=Normalize(vmin=-20, vmax=20))
    axes[2].set_title(f'Quantized coefficients (Q{quality})')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    for (j, i), val in np.ndenumerate(quantized):
        c = 'limegreen' if val == 0 else 'black'
        axes[2].text(i, j, f'{val:.0f}', ha='center', va='center', fontsize=7, color=c)

    plt.suptitle("Step 6: Quantization -- the lossy step", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_06_quantization.png', dpi=150)
    plt.show()
    return quantized, Q


def step7_zigzag(quantized_block):
    """Step 7: Zig-zag scan."""
    print("\n" + "=" * 70)
    print("STEP 7: Zig-zag scanning")
    print("=" * 70)
    print("The quantized 8x8 block is read in zig-zag order, which traverses")
    print("from low to high frequency.  Because quantization zeroes out many")
    print("high-frequency coefficients, this gives long runs of zeros at the")
    print("end of the 1D array -- ideal for run-length encoding.\n")

    scanned = zigzag_scan(quantized_block)

    # Find last non-zero
    nonzero_positions = np.nonzero(scanned)[0]
    last_nz = nonzero_positions[-1] if len(nonzero_positions) > 0 else -1
    trailing_zeros = 63 - last_nz if last_nz >= 0 else 64
    print(f"  1D zig-zag scanned array ({trailing_zeros} trailing zeros):")
    print(f"  {scanned.astype(int).tolist()}\n")

    # Visualise the zig-zag order
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Zig-zag order map
    order_map = np.zeros((8, 8), dtype=int)
    for idx, pos in enumerate(ZIGZAG_ORDER):
        order_map[pos // 8, pos % 8] = idx
    im0 = axes[0].imshow(order_map, cmap='viridis', interpolation='nearest')
    axes[0].set_title('Zig-zag scan order')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    for (j, i), val in np.ndenumerate(order_map):
        axes[0].text(i, j, str(val), ha='center', va='center', fontsize=8, color='white')

    # 1D scanned coefficients as bar chart
    colors = ['coral' if v != 0 else 'lightgray' for v in scanned]
    axes[1].bar(range(64), scanned, color=colors, edgecolor='k', linewidth=0.3)
    axes[1].set_title('Zig-zag scanned coefficients')
    axes[1].set_xlabel('Zig-zag index (low freq -> high freq)')
    axes[1].set_ylabel('Quantized value')
    axes[1].axhline(0, color='k', linewidth=0.5)

    plt.suptitle("Step 7: Zig-Zag Scanning", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_07_zigzag.png', dpi=150)
    plt.show()
    return scanned


def step8_dc_coding(scanned_array, prev_dc=0):
    """Step 8: DC coefficient coding (DPCM + Huffman + magnitude bits)."""
    print("\n" + "=" * 70)
    print("STEP 8: Entropy coding -- DC coefficients")
    print("=" * 70)
    print("The DC coefficient (index 0) represents the average of the block.")
    print("Neighbouring blocks tend to have similar averages, so JPEG encodes")
    print("the DIFFERENCE from the previous block's DC (DPCM).\n")
    print("The difference is then encoded in two parts:")
    print("  1. Category (SSSS): how many bits are needed (Huffman coded)")
    print("  2. Magnitude bits: the actual value within that category\n")

    dc_value = int(scanned_array[0])
    dc_diff = dc_value - prev_dc
    cat = value_to_category(dc_diff)
    huff_code, mag_bits = encode_dc(dc_diff)

    print(f"  Current DC     = {dc_value}")
    print(f"  Previous DC    = {prev_dc}")
    print(f"  DC difference  = {dc_diff}")
    print(f"  Category (SSSS)= {cat}")
    print(f"  Huffman code   = {huff_code}  ({len(huff_code)} bits)")
    print(f"  Magnitude bits = {mag_bits}  ({len(mag_bits)} bits)")
    print(f"  Total DC bits  = {len(huff_code) + len(mag_bits)}")

    # Show the DC Huffman table
    print("\n  Standard JPEG DC luminance Huffman table:")
    print("  " + "-" * 35)
    print(f"  {'Category':>10} | {'Code':<20}")
    print("  " + "-" * 35)
    for c in range(12):
        marker = " <--" if c == cat else ""
        print(f"  {c:>10} | {DC_LUMA_HUFFMAN[c]:<20}{marker}")
    print("  " + "-" * 35)

    dc_bitstring = huff_code + mag_bits
    return dc_value, dc_bitstring


def step9_ac_coding(scanned_array):
    """Step 9: AC coefficient coding (RLE + Huffman + VLC)."""
    print("\n" + "=" * 70)
    print("STEP 9: Entropy coding -- AC coefficients")
    print("=" * 70)
    print("AC coefficients (indices 1-63) are encoded using run-length coding:")
    print("  - Count consecutive zeros before each non-zero coefficient (run)")
    print("  - Determine the category of the non-zero value (size)")
    print("  - Each (run, size) pair is Huffman coded")
    print("  - The actual value is appended as magnitude bits")
    print("  - EOB (0,0) marks all remaining coefficients as zero\n")
    print("Special symbols:")
    print("  EOB = (0,0)  -- End of Block, everything after is zero")
    print("  ZRL = (15,0) -- 16 consecutive zeros (run > 15)\n")

    ac_coeffs = scanned_array[1:]
    symbols = run_length_encode_ac(ac_coeffs)

    print(f"  Encoding {len(symbols)} AC symbols (including EOB):\n")
    print(f"  {'#':>3} | {'(Run,Size)':>12} | {'Value':>6} | {'Huffman':>18} | {'Mag bits':>12} | {'Total':>5}")
    print("  " + "-" * 75)

    ac_bitstring = ''
    for idx, (run, size, amp) in enumerate(symbols):
        huff, mag = encode_ac_symbol(run, size, amp)
        total = len(huff) + len(mag)
        ac_bitstring += huff + mag

        if run == 0 and size == 0:
            label = 'EOB'
        elif run == 15 and size == 0:
            label = 'ZRL'
        else:
            label = f'({run},{size})'

        amp_str = str(amp) if size > 0 else '-'
        mag_str = mag if mag else '-'
        print(f"  {idx:>3} | {label:>12} | {amp_str:>6} | {huff:>18} | {mag_str:>12} | {total:>5}")

    print("  " + "-" * 75)
    print(f"  Total AC bits: {len(ac_bitstring)}")
    return ac_bitstring


def step10_bitstream(dc_bits, ac_bits):
    """Step 10: Assemble the full bitstream and show compression ratio."""
    print("\n" + "=" * 70)
    print("STEP 10: Full bitstream assembly")
    print("=" * 70)

    total_bits = len(dc_bits) + len(ac_bits)
    original_bits = 8 * 8 * 8  # 64 pixels x 8 bits each

    print(f"  DC bits       : {len(dc_bits):>4}  [{dc_bits}]")
    print(f"  AC bits       : {len(ac_bits):>4}")
    print(f"  Total coded   : {total_bits:>4} bits")
    print(f"  Original block: {original_bits:>4} bits  (8x8 pixels x 8 bits)")
    print(f"  Compression   : {original_bits / total_bits:.1f}:1")
    print(f"  Bits/pixel    : {total_bits / 64:.2f}")

    # Visualise the bitstream layout
    fig, ax = plt.subplots(figsize=(12, 2))
    dc_frac = len(dc_bits) / total_bits
    ac_frac = len(ac_bits) / total_bits
    bars = ax.barh(0, dc_frac, color='steelblue', edgecolor='k', label=f'DC ({len(dc_bits)} bits)')
    ax.barh(0, ac_frac, left=dc_frac, color='coral', edgecolor='k', label=f'AC ({len(ac_bits)} bits)')
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel('Fraction of bitstream')
    ax.legend(loc='upper right')
    ax.set_title(f"Step 10: Bitstream breakdown -- {total_bits} bits total "
                 f"({original_bits / total_bits:.1f}:1 compression)")
    plt.tight_layout()
    plt.savefig('tutorial_10_bitstream.png', dpi=150)
    plt.show()


def count_block_bits(quantized_block, prev_dc, use_chroma=False):
    """
    Count the number of bits needed to entropy-encode a single 8x8 quantized block.
    Returns (total_bits, current_dc_value).
    """
    scanned = zigzag_scan(quantized_block)
    dc_value = int(scanned[0])
    dc_diff = dc_value - prev_dc

    # DC coding
    cat = value_to_category(dc_diff)
    dc_table = DC_LUMA_HUFFMAN  # could use DC_CHROMA_HUFFMAN if needed
    huff_code = dc_table.get(cat, '0' * 16)  # fallback for unseen categories
    mag_bits = value_to_magnitude_bits(dc_diff)
    dc_bits = len(huff_code) + len(mag_bits)

    # AC coding
    ac_coeffs = scanned[1:]
    symbols = run_length_encode_ac(ac_coeffs)
    ac_bits = 0
    for run, size, amp in symbols:
        huff, mag = encode_ac_symbol(run, size, amp)
        ac_bits += len(huff) + len(mag)

    return dc_bits + ac_bits, dc_value


def step11_reconstruction(img_rgb, ycbcr, quality=50):
    """Step 11: Full-image encode/decode and reconstruction comparison."""
    print("\n" + "=" * 70)
    print("STEP 11: Decoder -- full image reconstruction")
    print("=" * 70)
    print("Now we reverse the pipeline on the full image:")
    print("  dequantize -> IDCT -> add 128 (level shift) -> YCbCr to RGB\n")

    Q_luma = scale_quantization_matrix(JPEG_LUMA_Q50, quality)
    Q_chroma = scale_quantization_matrix(JPEG_CHROMA_Q50, quality)

    reconstructed_ycbcr = np.zeros_like(ycbcr)
    total_compressed_bits = 0

    for ch in range(3):
        channel = ycbcr[:, :, ch] - 128.0              # level shift
        ch_dct = blockproc(channel, (8, 8), dct2)       # DCT

        Q = Q_luma if ch == 0 else Q_chroma
        # Quantize block-by-block with matrix
        ch_quant = blockproc(ch_dct, (8, 8), lambda b, q=Q: jpeg_quantize(b, q))

        # Count compressed bits for this channel
        h, w = ch_quant.shape
        num_blocks_h = h // 8
        num_blocks_w = w // 8
        prev_dc = 0
        for i in range(num_blocks_h):
            for j in range(num_blocks_w):
                block = ch_quant[i*8:(i+1)*8, j*8:(j+1)*8]
                bits, prev_dc = count_block_bits(block, prev_dc, use_chroma=(ch > 0))
                total_compressed_bits += bits

        # Dequantize
        ch_dequant = blockproc(ch_quant, (8, 8), lambda b, q=Q: jpeg_dequantize(b, q))

        ch_idct = blockproc(ch_dequant, (8, 8), idct2)  # IDCT
        reconstructed_ycbcr[:, :, ch] = ch_idct + 128.0  # undo level shift

    img_recon = ycbcr_to_rgb(reconstructed_ycbcr)

    # PSNR
    mse = np.mean((img_rgb.astype(float) - img_recon.astype(float)) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 10 * np.log10(255.0 ** 2 / mse)

    # Bit savings calculation
    h, w, _ = img_rgb.shape
    uncompressed_bits = h * w * 3 * 8  # 3 channels, 8 bits per pixel
    bits_saved = uncompressed_bits - total_compressed_bits
    compression_ratio = uncompressed_bits / total_compressed_bits
    bits_per_pixel = total_compressed_bits / (h * w)

    print(f"  Quality factor      : {quality}")
    print(f"  MSE                 : {mse:.2f}")
    print(f"  PSNR                : {psnr:.2f} dB")
    print(f"\n  Compression Analysis:")
    print(f"  Uncompressed size   : {uncompressed_bits:,} bits ({uncompressed_bits//8:,} bytes)")
    print(f"  Compressed size     : {total_compressed_bits:,} bits ({total_compressed_bits//8:,} bytes)")
    print(f"  Bits saved          : {bits_saved:,} bits ({bits_saved//8:,} bytes)")
    print(f"  Compression ratio   : {compression_ratio:.2f}:1")
    print(f"  Bits per pixel      : {bits_per_pixel:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(img_recon)
    axes[1].set_title(f'Reconstructed (Q{quality})')
    axes[1].axis('off')

    diff = np.abs(img_rgb.astype(float) - img_recon.astype(float))
    diff_vis = rescale(diff)  # reuse rescale from rd-toy-example
    axes[2].imshow(diff_vis)
    axes[2].set_title(f'Error (amplified) -- PSNR={psnr:.1f} dB')
    axes[2].axis('off')

    plt.suptitle("Step 11: Original vs. Reconstructed", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_11_reconstruction.png', dpi=150)
    plt.show()

    # Create zoomed-in crops for detailed comparison
    crop_size = 128
    center_y, center_x = h // 2, w // 2
    y1 = center_y - crop_size // 2
    y2 = center_y + crop_size // 2
    x1 = center_x - crop_size // 2
    x2 = center_x + crop_size // 2

    crop_orig = img_rgb[y1:y2, x1:x2]
    crop_recon = img_recon[y1:y2, x1:x2]
    crop_diff = diff_vis[y1:y2, x1:x2]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(crop_orig)
    axes[0].set_title(f'Original (crop {crop_size}×{crop_size})')
    axes[0].axis('off')

    axes[1].imshow(crop_recon)
    axes[1].set_title(f'Reconstructed (crop {crop_size}×{crop_size})')
    axes[1].axis('off')

    axes[2].imshow(crop_diff)
    axes[2].set_title(f'Error (crop {crop_size}×{crop_size})')
    axes[2].axis('off')

    plt.suptitle(f"Step 11: Zoomed Detail -- {compression_ratio:.1f}:1 compression, PSNR={psnr:.1f} dB", fontsize=14)
    plt.tight_layout()
    plt.savefig('tutorial_11_reconstruction_zoom.png', dpi=150)
    plt.show()


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║          JPEG COMPRESSION TUTORIAL -- Step by Step             ║")
    print("╚══════════════════════════════════════════════════════════════════╝\n")

    # Step 1 -- load image
    img_rgb = step1_load_image()

    # Step 2 -- colour space conversion
    ycbcr = step2_rgb_to_ycbcr(img_rgb)

    # Step 3 -- level shift
    shifted = step3_level_shift(ycbcr)

    # Step 4 -- block DCT (reuses dct2/blockproc from rd-toy-example)
    Y_dct, example_spatial, example_dct = step4_dct(shifted)

    # Step 5 -- gain / bit expansion
    step5_bit_expansion(shifted[:, :, 0], Y_dct)

    # Step 6 -- quantization
    quantized_block, Q = step6_quantization(example_dct, quality=50)

    # Step 7 -- zig-zag scan
    scanned = step7_zigzag(quantized_block)

    # Step 8 -- DC coefficient coding
    dc_value, dc_bits = step8_dc_coding(scanned, prev_dc=0)

    # Step 9 -- AC coefficient coding
    ac_bits = step9_ac_coding(scanned)

    # Step 10 -- bitstream assembly
    step10_bitstream(dc_bits, ac_bits)

    # Step 11 -- full reconstruction
    step11_reconstruction(img_rgb, ycbcr, quality=50)

    print("\n" + "=" * 70)
    print("Tutorial complete!  All figures saved as tutorial_*.png")
    print("=" * 70)


if __name__ == '__main__':
    main()
