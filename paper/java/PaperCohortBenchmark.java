package encoding.packsize;

import static encoding.packsize.PackSelectionCodecBenchmark.*;
import java.io.BufferedWriter;
import java.nio.file.*;
import java.util.*;

/** Matched full-column measurements for the selected paper cohort. */
public final class PaperCohortBenchmark {
  // Keep the original timing order. Fixed(8) is measured separately by FixedModeBenchmark.
  static final int[] METHODS = {0, 1, 3, 4, 5};
  static final String[] NAMES = {"CONTROL_CAP", "ALL", "PRUNE_RMQ", "POWERS2", "POWERS2_PRUNE"};
  static final int REPEATS = 5;

  static Selection select(long[] values, int method, int cap) {
    return method == 5 ? Pow2PruneRMQ.select(values, false)
        : FullColumnPaperBenchmark.selectPage(values, method, 1024, cap);
  }

  static byte[] encode(long[] raw, boolean sp, int method, int cap) {
    Transformed t = new Transformed(raw, sp);
    return SelectedPageSuite.packPage(t, sp, select(t.values, method, cap).s, cap);
  }

  static long timed(List<long[]> pages, List<byte[]> streams, boolean sp,
      int method, int cap, int batches, boolean decode) {
    long start = System.nanoTime(), hash = 7;
    for (int batch = 0; batch < batches; batch++) {
      if (decode) {
        for (byte[] stream : streams) {
          long[] values = SelectedPageSuite.decodePage(stream, cap);
          escaped = values;
          hash = 31 * hash + values[values.length - 1];
        }
      } else {
        for (long[] raw : pages) {
          byte[] stream = encode(raw, sp, method, cap);
          escaped = stream;
          hash = 31 * hash + stream.length;
        }
      }
    }
    long elapsed = System.nanoTime() - start;
    sink = hash;
    return elapsed;
  }

  public static void main(String[] args) throws Exception {
    Path input = Path.of(args[0]), out = Path.of(args[5]);
    int n = Integer.parseInt(args[1]), cap = Integer.parseInt(args[3]);
    String label = args[2], transform = Boolean.parseBoolean(args[4]) ? "Sprintz" : "BP";
    boolean sp = transform.equals("Sprintz");
    List<long[]> pages = FullColumnPaperBenchmark.load(input, 0, n, cap);
    List<List<byte[]>> streams = new ArrayList<>();
    for (int i = 0; i < METHODS.length; i++) streams.add(new ArrayList<>());
    long[] bytes = new long[METHODS.length], candidateCounts = new long[METHODS.length];
    long[][] counts = new long[METHODS.length][6];
    long tiedPages = 0;
    int header = 71 + 2 * Integer.numberOfTrailingZeros(cap);
    for (long[] raw : pages) {
      Transformed t = new Transformed(raw, sp);
      SelectedPageSuite.Search oracle = new SelectedPageSuite.Search(t.values, Method.PRUNE_RMQ, false);
      long best = Long.MAX_VALUE;
      int ties = 0;
      for (int s = 1; s <= raw.length; s++) {
        long cost = oracle.computeCost(s);
        if (cost < best) { best = cost; ties = 1; }
        else if (cost == best) ties++;
      }
      if (ties > 1) tiedPages++;
      Selection power = select(t.values, 4, cap);
      for (int i = 0; i < METHODS.length; i++) {
        Selection selected;
        if (METHODS[i] == 3) {
          SelectedPageSuite.Search search = new SelectedPageSuite.Search(t.values, Method.PRUNE_RMQ, true);
          selected = search.run(Method.PRUNE_RMQ);
          candidateCounts[i] += raw.length;
          for (int s = 1; s <= raw.length; s++) {
            if (search.evaluated[s]) counts[i][0]++;
            else {
              int reason = search.reasons[s];
              if (reason == 0) throw new AssertionError("unexplained prune");
              // Downward search uses Proposition 3, upward search uses Proposition 2.
              counts[i][reason == 2 ? 3 : reason == 3 ? 2 : reason]++;
            }
          }
        } else if (METHODS[i] == 5) {
          Pow2PruneRMQ search = new Pow2PruneRMQ(t.values, true, false);
          selected = search.run();
          candidateCounts[i] += 32 - Integer.numberOfLeadingZeros(raw.length);
          counts[i][0] += Integer.bitCount(search.evaluated);
          for (int reason = 1; reason <= 3; reason++) counts[i][reason] += Integer.bitCount(search.pruned[reason]);
          if (selected.s != power.s || selected.cost != power.cost) throw new AssertionError("Pow2 optimum/tie");
        } else selected = select(t.values, METHODS[i], cap);
        long selectedCost = cost(t.values, selected.s);
        if ((METHODS[i] == 1 || METHODS[i] == 3) && selectedCost != best)
          throw new AssertionError("exhaustive cost mismatch");
        byte[] stream = SelectedPageSuite.packPage(t, sp, selected.s, cap);
        if (stream.length != (header + selectedCost + 7) / 8) throw new AssertionError("wire size");
        if (!Arrays.equals(raw, SelectedPageSuite.decodePage(stream, cap))) throw new AssertionError("roundtrip");
        if (METHODS[i] == 5 && !Arrays.equals(streams.get(3).get(streams.get(i).size()), stream))
          throw new AssertionError("Pow2 wire identity");
        streams.get(i).add(stream);
        bytes[i] += stream.length;
      }
    }
    if (bytes[1] != bytes[2] || bytes[3] != bytes[4]) throw new AssertionError("paired bytes");
    for (int i : new int[] {2, 4})
      if (Arrays.stream(counts[i]).sum() != candidateCounts[i]) throw new AssertionError("pruning accounting");

    int[][] batches = new int[2][METHODS.length];
    for (int phase = 0; phase < 2; phase++) for (int i = 0; i < METHODS.length; i++) {
      long warm = 0;
      int passes = 0;
      while (warm < 200_000_000L || passes < 3) {
        warm += timed(pages, streams.get(i), sp, METHODS[i], cap, 1, phase == 1);
        passes++;
      }
      long elapsed = timed(pages, streams.get(i), sp, METHODS[i], cap, 1, phase == 1);
      batches[phase][i] = (int) Math.max(1, Math.min(10000, (20_000_000L + elapsed - 1) / elapsed));
    }
    String id = label + "_" + cap + "_" + transform;
    Random random = new Random(619L + cap + n + (sp ? 1 : 0));
    List<Integer> order = new ArrayList<>(Arrays.asList(0, 1, 2, 3, 4));
    try (BufferedWriter w = Files.newBufferedWriter(out.resolve(id + ".csv"))) {
      w.write("dataset,capacity,transform,method,n,pages,repeat,compressed_bytes,encode_batches,encode_ns,decode_batches,decode_ns,evaluated,prop1,prop2,prop3,prop4,prop5,candidates,tied_pages\n");
      for (int repeat = 0; repeat < REPEATS; repeat++) {
        Collections.shuffle(order, random);
        for (int i : order) {
          long enc = timed(pages, streams.get(i), sp, METHODS[i], cap, batches[0][i], false);
          long dec = timed(pages, streams.get(i), sp, METHODS[i], cap, batches[1][i], true);
          w.write(String.format(Locale.ROOT,
              "%s,%d,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",
              label, cap, transform, NAMES[i], n, pages.size(), repeat, bytes[i], batches[0][i], enc,
              batches[1][i], dec, counts[i][0], counts[i][1], counts[i][2], counts[i][3],
              counts[i][4], counts[i][5], candidateCounts[i], tiedPages));
          w.flush();
        }
      }
    }
    System.out.println("PASS " + id + " n=" + n + " pages=" + pages.size() + " tied=" + tiedPages);
  }
}
