package encoding.packsize;

/** Shared transformations and direct cost oracle for the page benchmarks. */
public final class PackSelectionCodecBenchmark {
  enum Method { FIXED, ALL, PRUNE, PRUNE_RMQ, POWERS2 }
  static final boolean CACHE_POW2_WIDTHS = Boolean.getBoolean("packsize.pow2.cachedWidths");
  static volatile Object escaped;
  static volatile long sink;

  static int width(long x) {
    if (x < 0) throw new IllegalArgumentException("unsigned transformed value overflow");
    return 64 - Long.numberOfLeadingZeros(x);
  }

  static final class Transformed {
    final long min;
    final long[] values;
    Transformed(long[] raw, boolean sprintz) {
      long m = raw[0];
      for (long x : raw) m = Math.min(m, x);
      min = m;
      values = new long[raw.length];
      for (int i = 0; i < raw.length; i++) values[i] = Math.subtractExact(raw[i], m);
      if (sprintz) {
        long previous = values[0];
        for (int i = 1; i < values.length; i++) {
          long next = values[i], delta = Math.subtractExact(next, previous);
          values[i] = (delta << 1) ^ (delta >> 63);
          if (values[i] < 0) throw new IllegalArgumentException("ZigZag overflow");
          previous = next;
        }
      }
    }
  }

  static final class Selection {
    final int s;
    final long cost;
    Selection(int s, long cost) { this.s = s; this.cost = cost; }
  }

  static Selection selectPowers2Direct(long[] values) {
    int best = 1;
    long minimum = Long.MAX_VALUE;
    // Each candidate is evaluated from values, without cached widths or RMQ.
    for (int s = 1; s <= values.length; s *= 2) {
      long candidate = cost(values, s);
      if (candidate < minimum) { minimum = candidate; best = s; }
    }
    return new Selection(best, minimum);
  }

  // Deliberately independent cost oracle: no prefix array, cached widths or RMQ.
  static long cost(long[] v, int s) {
    int maximum = 0;
    for (long x : v) maximum = Math.max(maximum, width(x));
    long result = (long) ((v.length + s - 1) / s) * width(maximum);
    for (int l = 0; l < v.length; l += s) {
      int r = Math.min(v.length, l + s), q = 0;
      for (int i = l; i < r; i++) q = Math.max(q, width(v[i]));
      result += (long) (r - l) * q;
    }
    return result;
  }
}
