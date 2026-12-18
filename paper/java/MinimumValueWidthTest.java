package encoding.packsize;

import static encoding.packsize.PackSelectionCodecBenchmark.*;
import java.util.Arrays;
import java.util.Random;

/** Independent cost and wire-format checks, including empty pack payloads. */
public final class MinimumValueWidthTest {
  static long independentCost(long[] values, int size) {
    int maximum = 0;
    for (long x : values) maximum = Math.max(maximum, 64 - Long.numberOfLeadingZeros(x));
    int z = 64 - Long.numberOfLeadingZeros(maximum);
    long cost = (long) ((values.length + size - 1) / size) * z;
    for (int l = 0; l < values.length; l += size) {
      int end = Math.min(l + size, values.length), bits = 0;
      for (int i = l; i < end; i++) bits = Math.max(bits, 64 - Long.numberOfLeadingZeros(values[i]));
      cost += (long) (end - l) * bits;
    }
    return cost;
  }

  static void check(long[] raw, boolean sprintz, int capacity, boolean constant) {
    Transformed v = new Transformed(raw, sprintz);
    long optimum = constant ? 0 : Long.MAX_VALUE;
    if (!constant) for (int s = 1; s <= raw.length; s++)
      optimum = Math.min(optimum, independentCost(v.values, s));
    long powerOptimum = Long.MAX_VALUE;
    for (int s = 1; s <= raw.length; s *= 2)
      powerOptimum = Math.min(powerOptimum, independentCost(v.values, s));
    Selection direct = selectPowers2Direct(v.values);
    Selection cached = new SelectedPageSuite.Search(v.values, Method.ALL, false).run(Method.POWERS2);
    if (direct.s != cached.s || direct.cost != cached.cost || direct.cost != powerOptimum)
      throw new AssertionError("direct/cached Pow2 mismatch");
    if (!Arrays.equals(SelectedPageSuite.packPage(v, sprintz, direct.s, capacity),
                      SelectedPageSuite.packPage(v, sprintz, cached.s, capacity)))
      throw new AssertionError("direct/cached Pow2 wire mismatch");
    for (int method = 0; method < 5; method++) {
      Selection selected = FullColumnPaperBenchmark.selectPage(v.values, method, 8, capacity);
      long cost = independentCost(v.values, selected.s);
      if (method > 0 && cost != (method == 4 ? powerOptimum : optimum))
        throw new AssertionError("nonoptimal selector " + method);
      byte[] packed = SelectedPageSuite.packPage(v, sprintz, selected.s, capacity);
      int header = 71 + 2 * Integer.numberOfTrailingZeros(capacity);
      if (packed.length != (header + cost + 7) / 8) throw new AssertionError("wire bytes");
      if (constant && (cost != 0 || packed.length != (header + 7) / 8))
        throw new AssertionError("constant page must contain only the padded header");
      if (!Arrays.equals(raw, SelectedPageSuite.decodePage(packed, capacity)))
        throw new AssertionError("roundtrip");
    }
  }

  public static void main(String[] args) {
    if (width(0) != 0 || width(1) != 1 || width(2) != 2 || width(Long.MAX_VALUE) != 63)
      throw new AssertionError("width convention");
    int cases = 0;
    for (int cap : SelectedPageSuite.CAPACITIES) {
      for (int n : new int[]{1, 7, cap - 1, cap}) {
        for (boolean sp : new boolean[]{false, true}) {
          check(new long[n], sp, cap, true); cases++;
          long[] flat = new long[n];
          Arrays.fill(flat, -9L);
          check(flat, sp, cap, true); cases++;
        }
      }
    }
    Random rng = new Random(20261001);
    for (int k = 0; k < 250; k++) {
      long[] raw = new long[1 + rng.nextInt(96)];
      for (int i = 0; i < raw.length; i++) raw[i] = rng.nextInt(4) == 0 ? 0 : 1L << rng.nextInt(32);
      for (boolean sp : new boolean[]{false, true}) { check(raw, sp, 128, false); cases++; }
    }
    for (boolean sp : new boolean[]{false, true}) {
      check(new long[]{0, 0, 0, 0, 7, 7, 1, 0, 0}, sp, 128, false); cases++;
    }
    System.out.println("PASS minimum_value_bits=0 cases=" + cases + " methods_per_case=5");
  }
}
