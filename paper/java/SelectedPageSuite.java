package encoding.packsize;

import static encoding.packsize.PackSelectionCodecBenchmark.*;
import java.util.*;

/** Page-capacity sweep using the frozen codec kernel and the current safe bounds. */
public final class SelectedPageSuite {
  static final int[] CAPACITIES = {128, 256, 512, 1024, 2048, 4096, 8192};
  static final int[] FORWARD = extendedPredecessors();
  static int[] extendedPredecessors() {
    int[] p = Arrays.copyOf(PageBits.FORWARD, 8193);
    for (int s = 1025; s < p.length; s++) {
      for (int factor = 2; factor * factor <= s; factor++)
        if (s % factor == 0) { p[s] = s / factor; break; }
    }
    return p;
  }

  static final class Search {
    final int[] reasons;
    final boolean[] evaluated;
    final int n, z;
    final int[] y, prefix, suffix;
    final long[] sum;
    final boolean[] increase;
    final int[][] table;
    final long[] directValues;
    final boolean useProp5;
    int prop5Start;
    long endpointCost = -1;
    long bestCost;
    int bestSize;

    Search(long[] values, Method method, boolean profile) {
      this(values, method, profile, true);
    }

    Search(long[] values, Method method, boolean profile, boolean useProp5) {
      this(values, method, profile, useProp5, method == Method.PRUNE_RMQ);
    }

    Search(long[] values, Method method, boolean profile, boolean useProp5, boolean buildTable) {
      this.useProp5 = useProp5;
      reasons = profile ? new int[values.length + 1] : null;
      evaluated = profile ? new boolean[values.length + 1] : null;
      if (profile) evaluated[values.length] = true;
      n = values.length;
      directValues = method == Method.POWERS2 && !CACHE_POW2_WIDTHS ? values : null;
      if (directValues != null) {
        y = prefix = suffix = null; sum = null; increase = null; table = null;
        z = 0; bestSize = 1; bestCost = Long.MAX_VALUE;
        return;
      }
      y = new int[n];
      int max = 0;
      for (int i = 0; i < n; i++) { y[i] = width(values[i]); max = Math.max(max, y[i]); }
      z = width(max);
      bestSize = n;
      bestCost = (long) n * max + z;
      if (method == Method.PRUNE || method == Method.PRUNE_RMQ) {
        prefix = new int[n + 1]; suffix = new int[n + 1]; sum = new long[n + 1];
        increase = new boolean[n + 1];
        for (int i = 0; i < n; i++) {
          prefix[i + 1] = Math.max(prefix[i], y[i]); sum[i + 1] = sum[i] + y[i];
        }
        for (int i = n - 2; i >= 0; i--) suffix[i] = Math.max(suffix[i + 1], y[i]);
      } else { prefix = null; suffix = null; sum = null; increase = null; }
      if (buildTable) {
        table = new int[32 - Integer.numberOfLeadingZeros(n)][];
        table[0] = y;
        for (int k = 1; k < table.length; k++) {
          int length = 1 << k, half = length >> 1;
          table[k] = new int[n - length + 1];
          for (int l = 0; l + length <= n; l++)
            table[k][l] = Math.max(table[k - 1][l], table[k - 1][l + half]);
        }
      } else table = null;
    }

    long lower(int s) { return (long) s * prefix[s] + sum[n] - sum[s] + z; }
    long lowerPrime(int s) { return sum[n] + (long) ((n + s - 1) / s) * z; }

    long computeCost(int s) {
      if (evaluated != null) evaluated[s] = true;
      long cost = (long) ((n + s - 1) / s) * z;
      for (int l = 0; l < n; l += s) {
        int r = Math.min(l + s, n), q = 0;
        if (table == null) {
          for (int i = l; i < r; i++) q = Math.max(q, y[i]);
        } else {
          int k = 31 - Integer.numberOfLeadingZeros(r - l);
          q = Math.max(table[k][l], table[k][r - (1 << k)]);
        }
        cost += (long) (r - l) * q;
      }
      return cost;
    }

    long evaluate(int s) {
      long cost = s == n - 1 && endpointCost >= 0 ? endpointCost : computeCost(s);
      // A prefetched endpoint updates the incumbent only in the original visit order.
      if (cost < bestCost) { bestCost = cost; bestSize = s; }
      return cost;
    }

    boolean pruneProp5(int s) {
      if (prop5Start == 0 || s < prop5Start || s >= n - 1) return false;
      // C(s)-C(n-1)=(n-1-s)*(y[n-1]-prefix[prop5Start]) > 0.
      mark(s, s, 5);
      return true;
    }

    void certify(int s, long cost) {
      if (cost - (long) ((n + s - 1) / s - 1) * z > bestCost) increase[s] = true;
    }

    Selection run(Method method) {
      if (directValues != null) {
        if (evaluated != null) for (int s = 1; s <= n; s *= 2) evaluated[s] = true;
        return selectPowers2Direct(directValues);
      }
      if (method == Method.ALL || method == Method.POWERS2) {
        // POWERS2 must not seed its answer with n when n is not a power of two.
        bestCost = Long.MAX_VALUE;
        for (int s = 1; s <= n; s = method == Method.ALL ? s + 1 : s * 2) evaluate(s);
        return result();
      }
      int crossing = 0, endpoint = n;
      boolean eta = false, theta = false;
      for (int s = 1; s < n; s++) {
        if (lower(s) <= lowerPrime(s) && lower(s + 1) >= lowerPrime(s + 1)) {
          crossing = s; break;
        }
      }
      for (int s = n - 1; s >= (n + 1) / 2; s--) {
        if (suffix[s] <= y[n - 1] && y[n - 1] <= prefix[s]) { eta = true; endpoint = s; }
        if (suffix[s] <= prefix[s] && prefix[s] <= y[n - 1]) theta = true;
        if (useProp5 && s < n - 1 && suffix[s] <= prefix[s] && prefix[s] < y[n - 1])
          prop5Start = s;
      }
      if (crossing == 0) {
        for (int s = 1; s <= n; s++) evaluate(s);
        return result();
      }
      if (prop5Start != 0) endpointCost = computeCost(n - 1);
      for (int s = crossing; s >= 1; s--) {
        if (bestCost < lowerPrime(s)) { mark(1, s, 2); break; }
        if (pruneProp5(s)) continue;
        certify(s, evaluate(s));
      }
      for (int s = crossing + 1; s <= endpoint; s++) {
        if (bestCost < lower(s)) { mark(s, n, 3); return result(); }
        if (pruneProp5(s)) continue;
        int p = FORWARD[s];
        if (p != 0 && increase[p]) { increase[s] = true; mark(s, s, 1); continue; }
        certify(s, evaluate(s));
      }
      if (eta) { mark(endpoint + 1, n - 1, 4); evaluate(endpoint); }
      if (theta) evaluate(n - 1);
      return result();
    }

    void mark(int l, int r, int reason) {
      if (reasons != null) for (int s = l; s <= r; s++) if (!evaluated[s] && reasons[s] == 0) reasons[s] = reason;
    }

    Selection result() { return new Selection(bestSize, bestCost); }
  }

  static byte[] packPage(Transformed t, boolean sprintz, int s, int capacity) {
    int n = t.values.length, max = 0, field = Integer.numberOfTrailingZeros(capacity);
    int[] widths = new int[(n + s - 1) / s];
    for (int l = 0, j = 0; l < n; l += s, j++) {
      for (int i = l; i < Math.min(n, l + s); i++) widths[j] = Math.max(widths[j], width(t.values[i]));
      max = Math.max(max, widths[j]);
    }
    int z = width(max);
    PageBits.BitWriterV2 w = new PageBits.BitWriterV2();
    w.writeBits(n - 1, field); w.writeBits(s - 1, field);
    w.writeBits(sprintz ? 1 : 0, 1); w.writeBits(t.min, 64); w.writeBits(z, 6);
    for (int q : widths) w.writeBits(q, z);
    for (int l = 0, j = 0; l < n; l += s, j++)
      for (int i = l; i < Math.min(n, l + s); i++) w.writeBits(t.values[i], widths[j]);
    return w.toByteArray();
  }

  static long[] decodePage(byte[] bytes, int capacity) {
    int field = Integer.numberOfTrailingZeros(capacity);
    PageBits.BitReaderV2 r = new PageBits.BitReaderV2(bytes);
    int n = r.readBits(field) + 1, s = r.readBits(field) + 1;
    boolean sprintz = r.readBits(1) != 0;
    long min = r.readBitsLong(64);
    int z = r.readBits(6);
    int[] widths = new int[(n + s - 1) / s];
    for (int j = 0; j < widths.length; j++) widths[j] = r.readBits(z);
    long[] result = new long[n];
    for (int l = 0, j = 0; l < n; l += s, j++)
      for (int i = l; i < Math.min(n, l + s); i++) result[i] = r.readBitsLong(widths[j]);
    if (sprintz) for (int i = 1; i < n; i++) result[i] = result[i - 1] + ((result[i] >>> 1) ^ -(result[i] & 1));
    for (int i = 0; i < n; i++) result[i] += min;
    return result;
  }
}
