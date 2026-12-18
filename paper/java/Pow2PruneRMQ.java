package encoding.packsize;

import static encoding.packsize.PackSelectionCodecBenchmark.*;
import java.util.*;

/** Propositions 1-3 over powers of two, with matched direct and RMQ evaluators. */
final class Pow2PruneRMQ {
  final SelectedPageSuite.Search rmq;
  final int largest, candidates;
  final boolean profile;
  final int[] pruned;
  int evaluated;

  Pow2PruneRMQ(long[] values, boolean profile) {
    this(values, profile, true);
  }

  Pow2PruneRMQ(long[] values, boolean profile, boolean useRmq) {
    if (values.length < 1 || values.length > 8192) throw new IllegalArgumentException("page length");
    this.profile = profile;
    pruned = profile ? new int[4] : null;
    rmq = new SelectedPageSuite.Search(values, useRmq ? Method.PRUNE_RMQ : Method.PRUNE, false);
    largest = Integer.highestOneBit(values.length);
    candidates = 32 - Integer.numberOfLeadingZeros(values.length);
  }

  long evaluate(int size) {
    if (profile) evaluated |= 1 << Integer.numberOfTrailingZeros(size);
    return rmq.computeCost(size);
  }

  void mark(int first, int last, int proposition) {
    if (!profile) return;
    for (int size = first; size <= last; size <<= 1) {
      int bit = 1 << Integer.numberOfTrailingZeros(size);
      if ((evaluated & bit) == 0) pruned[proposition] |= bit;
    }
  }

  Selection run() {
    int best = largest;
    long minimum = evaluate(largest);
    long largestCost = minimum;
    for (int size = 1; size <= largest; size <<= 1) {
      if (rmq.lower(size) > minimum) {
        mark(size, largest, 2);
        break;
      }
      if (rmq.lowerPrime(size) > minimum) {
        mark(size, size, 3);
        continue;
      }
      long candidate = size == largest ? largestCost : evaluate(size);
      if (candidate < minimum || candidate == minimum && size < best) {
        minimum = candidate;
        best = size;
      }
      if (candidate - (long) ((rmq.n + size - 1) / size - 1) * rmq.z > minimum) {
        mark(size << 1, largest, 1);
        break;
      }
    }
    return new Selection(best, minimum);
  }

  static Selection select(long[] values) {
    return select(values, true);
  }

  static Selection select(long[] values, boolean useRmq) {
    return new Pow2PruneRMQ(values, false, useRmq).run();
  }

  static int[] check(long[] values) {
    Selection expected = FullColumnPaperBenchmark.selectPage(values, 4, 1024, 8192);
    Pow2PruneRMQ search = new Pow2PruneRMQ(values, true);
    Selection actual = search.run();
    Pow2PruneRMQ direct = new Pow2PruneRMQ(values, true, false);
    Selection directResult = direct.run();
    if (actual.s != expected.s || actual.cost != expected.cost)
      throw new AssertionError("Pow2 optimum/tie mismatch " + Arrays.toString(values));
    if (directResult.s != actual.s || directResult.cost != actual.cost
        || direct.evaluated != search.evaluated || !Arrays.equals(direct.pruned, search.pruned))
      throw new AssertionError("RMQ changed selection or pruning decisions");
    int covered = search.evaluated;
    int[] counts = new int[4];
    counts[0] = Integer.bitCount(covered);
    for (int reason = 1; reason <= 3; reason++) {
      if ((covered & search.pruned[reason]) != 0) throw new AssertionError("overlapping accounting");
      covered |= search.pruned[reason];
      counts[reason] = Integer.bitCount(search.pruned[reason]);
      for (int k = 0; k < search.candidates; k++)
        if ((search.pruned[reason] & (1 << k)) != 0 && cost(values, 1 << k) <= expected.cost)
          throw new AssertionError("pruned an optimal candidate");
    }
    if (covered != (1 << search.candidates) - 1) throw new AssertionError("unaccounted candidate");
    return counts;
  }

  public static void main(String[] args) {
    int checked = 0;
    long[] counts = new long[4];
    for (int n = 1; n <= 8; n++) {
      int combinations = (int) Math.pow(3, n);
      for (int code = 0; code < combinations; code++) {
        long[] values = new long[n];
        int remaining = code;
        for (int i = 0; i < n; i++, remaining /= 3) values[i] = (1L << (remaining % 3 + 1)) - 1;
        int[] observed = check(values);
        for (int i = 0; i < 4; i++) counts[i] += observed[i];
        checked++;
      }
    }
    Random random = new Random(61920261209L);
    for (int trial = 0; trial < 2000; trial++) {
      int n = trial == 0 ? 1024 : 1 + random.nextInt(1024);
      long[] values = new long[n];
      for (int i = 0; i < n; i++) {
        int bits = trial % 4 == 0 ? 1 : 1 + random.nextInt(63);
        values[i] = trial % 4 == 1 && i % 2 == 0 ? 0 : (1L << (bits - 1));
      }
      int[] observed = check(values);
      for (int i = 0; i < 4; i++) counts[i] += observed[i];
      checked++;
    }
    for (long[] values : new long[][] {
        {0}, {0, 0, 0, 0, 0, 0}, {128, 1, 128, 1},
        {1, 1, 1, 1, 1, 128}, {Long.MAX_VALUE, 0, 1, Long.MAX_VALUE, 0}}) {
      int[] observed = check(values);
      for (int i = 0; i < 4; i++) counts[i] += observed[i];
      checked++;
    }
    for (int n : new int[] {1023, 1024, 1025, 2048, 4096, 8191, 8192}) {
      for (int pattern = 0; pattern < 4; pattern++) {
        long[] values = new long[n];
        for (int i = 0; i < n; i++) values[i] = pattern == 0 ? 0
            : pattern == 1 ? 7 : pattern == 2 ? (i % 2 == 0 ? 1 : 65535)
            : 1L << random.nextInt(63);
        check(values);
        checked++;
      }
    }
    System.out.println("PASS direct/RMQ cases=" + checked + " evaluated/prop1/prop2/prop3=" + Arrays.toString(counts));
  }
}
