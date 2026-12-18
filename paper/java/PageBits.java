package encoding.packsize;

import java.io.ByteArrayOutputStream;

/** Bit I/O and predecessor links from OptimizePackSizeImpoveCompressionRatio. */
final class PageBits {
  // Indices 0..1024. As in the benchmark, non-divisor links at 339 and 893 are disabled.
  static final int[] FORWARD = {
    0, 0, 1, 0, 2, 0, 3, 0, 4, 3, 5, 0, 6, 0, 7, 5, 8, 0, 9, 0,
    10, 7, 11, 0, 12, 5, 13, 9, 14, 0, 15, 0, 16, 11, 17, 0, 18, 0, 19, 13,
    20, 0, 21, 0, 22, 15, 23, 0, 24, 7, 25, 17, 26, 0, 27, 11, 28, 19, 29, 0,
    30, 0, 31, 21, 32, 0, 33, 0, 34, 23, 35, 0, 36, 0, 37, 0, 38, 0, 39, 0,
    40, 27, 41, 0, 42, 17, 43, 29, 44, 0, 45, 0, 46, 31, 47, 19, 48, 0, 49, 33,
    50, 0, 51, 0, 52, 0, 53, 0, 54, 0, 55, 37, 56, 0, 57, 23, 58, 39, 59, 0,
    60, 0, 61, 41, 62, 25, 63, 0, 64, 43, 65, 0, 66, 0, 67, 45, 68, 0, 69, 0,
    70, 47, 71, 0, 72, 0, 73, 0, 74, 0, 75, 0, 76, 51, 77, 0, 78, 0, 79, 53,
    80, 0, 81, 0, 82, 0, 83, 0, 84, 0, 85, 57, 86, 0, 87, 0, 88, 59, 89, 0,
    90, 0, 91, 0, 92, 0, 93, 0, 94, 63, 95, 0, 96, 0, 97, 0, 98, 0, 99, 0,
    100, 0, 101, 0, 102, 0, 103, 69, 104, 0, 105, 0, 106, 0, 107, 0, 108, 0, 109, 0,
    110, 0, 111, 0, 112, 0, 113, 0, 114, 0, 115, 0, 116, 0, 117, 0, 118, 0, 119, 0,
    120, 0, 121, 81, 122, 0, 123, 0, 124, 0, 125, 0, 126, 0, 127, 0, 128, 0, 129, 0,
    130, 87, 131, 0, 132, 0, 133, 0, 134, 0, 135, 0, 136, 0, 137, 55, 138, 0, 139, 93,
    140, 0, 141, 0, 142, 0, 143, 0, 144, 0, 145, 0, 146, 0, 147, 0, 148, 99, 149, 0,
    150, 0, 151, 0, 152, 0, 153, 0, 154, 0, 155, 0, 156, 0, 157, 0, 158, 0, 159, 0,
    160, 0, 161, 0, 162, 0, 163, 0, 164, 0, 165, 0, 166, 111, 167, 0, 168, 0, 169, 0,
    170, 0, 171, 0, 172, 0, 173, 0, 174, 0, 175, 117, 176, 0, 177, 0, 178, 0, 179, 0,
    180, 0, 181, 0, 182, 0, 183, 0, 184, 123, 185, 0, 186, 0, 187, 0, 188, 0, 189, 0,
    190, 0, 191, 0, 192, 0, 193, 129, 194, 0, 195, 0, 196, 0, 197, 0, 198, 0, 199, 0,
    200, 0, 201, 0, 202, 135, 203, 0, 204, 0, 205, 0, 206, 0, 207, 0, 208, 0, 209, 0,
    210, 0, 211, 141, 212, 85, 213, 0, 214, 0, 215, 0, 216, 0, 217, 0, 218, 0, 219, 0,
    220, 0, 221, 0, 222, 0, 223, 0, 224, 0, 225, 0, 226, 0, 227, 0, 228, 0, 229, 153,
    230, 0, 231, 0, 232, 0, 233, 0, 234, 0, 235, 0, 236, 0, 237, 95, 238, 159, 239, 0,
    240, 0, 241, 0, 242, 0, 243, 0, 244, 0, 245, 0, 246, 0, 247, 0, 248, 0, 249, 0,
    250, 0, 251, 0, 252, 0, 253, 0, 254, 0, 255, 0, 256, 171, 257, 0, 258, 0, 259, 0,
    260, 0, 261, 0, 262, 0, 263, 0, 264, 0, 265, 177, 266, 0, 267, 0, 268, 0, 269, 0,
    270, 0, 271, 0, 272, 0, 273, 0, 274, 0, 275, 0, 276, 0, 277, 0, 278, 0, 279, 0,
    280, 0, 281, 0, 282, 0, 283, 189, 284, 0, 285, 0, 286, 0, 287, 115, 288, 0, 289, 0,
    290, 0, 291, 0, 292, 0, 293, 0, 294, 0, 295, 0, 296, 0, 297, 0, 298, 0, 299, 0,
    300, 0, 301, 0, 302, 0, 303, 0, 304, 0, 305, 0, 306, 0, 307, 0, 308, 0, 309, 0,
    310, 0, 311, 0, 312, 0, 313, 0, 314, 0, 315, 0, 316, 0, 317, 0, 318, 0, 319, 0,
    320, 0, 321, 0, 322, 0, 323, 0, 324, 0, 325, 0, 326, 0, 327, 0, 328, 0, 329, 0,
    330, 0, 331, 0, 332, 0, 333, 0, 334, 0, 335, 0, 336, 0, 337, 0, 338, 0, 339, 0,
    340, 0, 341, 0, 342, 0, 343, 0, 344, 0, 345, 0, 346, 0, 347, 0, 348, 0, 349, 0,
    350, 0, 351, 0, 352, 0, 353, 0, 354, 0, 355, 0, 356, 0, 357, 0, 358, 0, 359, 0,
    360, 0, 361, 0, 362, 0, 363, 0, 364, 243, 365, 0, 366, 0, 367, 0, 368, 0, 369, 0,
    370, 0, 371, 0, 372, 0, 373, 0, 374, 0, 375, 0, 376, 0, 377, 0, 378, 0, 379, 0,
    380, 0, 381, 0, 382, 0, 383, 0, 384, 0, 385, 0, 386, 0, 387, 0, 388, 0, 389, 0,
    390, 0, 391, 261, 392, 0, 393, 0, 394, 0, 395, 0, 396, 0, 397, 0, 398, 0, 399, 0,
    400, 0, 401, 0, 402, 0, 403, 0, 404, 0, 405, 0, 406, 0, 407, 0, 408, 0, 409, 0,
    410, 0, 411, 0, 412, 0, 413, 0, 414, 0, 415, 0, 416, 0, 417, 0, 418, 279, 419, 0,
    420, 0, 421, 0, 422, 0, 423, 0, 424, 0, 425, 0, 426, 0, 427, 0, 428, 0, 429, 0,
    430, 0, 431, 0, 432, 0, 433, 0, 434, 0, 435, 0, 436, 0, 437, 0, 438, 0, 439, 0,
    440, 0, 441, 0, 442, 0, 443, 0, 444, 0, 445, 0, 446, 0, 447, 0, 448, 0, 449, 0,
    450, 0, 451, 0, 452, 0, 453, 0, 454, 0, 455, 0, 456, 0, 457, 0, 458, 0, 459, 0,
    460, 0, 461, 0, 462, 0, 463, 0, 464, 0, 465, 0, 466, 0, 467, 0, 468, 0, 469, 0,
    470, 0, 471, 0, 472, 0, 473, 0, 474, 0, 475, 0, 476, 0, 477, 0, 478, 0, 479, 0,
    480, 0, 481, 0, 482, 0, 483, 0, 484, 0, 485, 0, 486, 0, 487, 0, 488, 0, 489, 0,
    490, 0, 491, 0, 492, 0, 493, 0, 494, 0, 495, 0, 496, 0, 497, 0, 498, 0, 499, 333,
    500, 0, 501, 0, 502, 0, 503, 0, 504, 0, 505, 0, 506, 0, 507, 0, 508, 0, 509, 0,
    510, 0, 511, 0, 512
  };

  static class BitWriterV2 {
    private ByteArrayOutputStream buffer;
    private int currentByte;
    private int bitPosition;

    public BitWriterV2() {
      this.buffer = new ByteArrayOutputStream();
      this.currentByte = 0;
      this.bitPosition = 7;
    }

    public void writeBits(int value, int numBits) {
      writeBits((long) value, numBits);
    }

    public void writeBits(long value, int numBits) {
      if (numBits <= 0) return;

      for (int i = numBits - 1; i >= 0; i--) {
        int bit = (int) ((value >>> i) & 1L);

        if (bit == 1) {
          currentByte |= (1 << bitPosition);
        }

        bitPosition--;
        if (bitPosition < 0) {

          buffer.write(currentByte);
          currentByte = 0;
          bitPosition = 7;
        }
      }
    }

    public byte[] toByteArray() {

      if (bitPosition != 7) {
        buffer.write(currentByte);
      }
      return buffer.toByteArray();
    }

    public int getBitsWritten() {
      int bytesWritten = buffer.size();
      if (bitPosition != 7) {
        bytesWritten++;
      }
      return bytesWritten * 8 - (bitPosition + 1);
    }
  }

  static class BitReaderV2 {
    private byte[] buffer;
    private int currentByteIndex;
    private int currentByte;
    private int bitPosition;

    public BitReaderV2(byte[] buffer) {
      this.buffer = buffer;
      this.currentByteIndex = 0;
      if (buffer.length > 0) {
        this.currentByte = buffer[0] & 0xFF;
      } else {
        this.currentByte = 0;
      }
      this.bitPosition = 7;
    }

    public int readBits(int numBits) {
      if (numBits <= 0) return 0;

      int result = 0;
      for (int i = 0; i < numBits; i++) {

        int bit = (currentByte >> bitPosition) & 1;
        result = (result << 1) | bit;

        bitPosition--;
        if (bitPosition < 0) {

          currentByteIndex++;
          if (currentByteIndex < buffer.length) {
            currentByte = buffer[currentByteIndex] & 0xFF;
          } else {
            currentByte = 0;
          }
          bitPosition = 7;
        }
      }

      return result;
    }

    public long readBitsLong(int numBits) {
      if (numBits <= 0) return 0;

      long result = 0;
      for (int i = 0; i < numBits; i++) {
        int bit = (currentByte >> bitPosition) & 1;
        result = (result << 1) | bit;

        bitPosition--;
        if (bitPosition < 0) {
          currentByteIndex++;
          if (currentByteIndex < buffer.length) {
            currentByte = buffer[currentByteIndex] & 0xFF;
          } else {
            currentByte = 0;
          }
          bitPosition = 7;
        }
      }

      return result;
    }

    public int getPosition() {
      return currentByteIndex * 8 + (7 - bitPosition);
    }
  }
}
