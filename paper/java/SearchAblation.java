package encoding.packsize;

import static encoding.packsize.PackSelectionCodecBenchmark.*;
import java.io.BufferedWriter;
import java.nio.file.*;
import java.util.*;

/** Search only: start from page-minimum-shifted BP values, stop before serialization. */
public final class SearchAblation {
  enum Variant { ALL, PRUNE, RMQ, PRUNE_RMQ, POW2, PRUNE_POW2 }

  // Keep the paper's warmup and timed permutations independent of display names.
  private static final Map<String, Long> ORDER_SEEDS = Map.of(
      "UK", 22813500L, "ON", 22813371L, "NY", 20263722L, "EP", 22692377L, "MT", 22304943L,
      "CV", 22841118L, "QQ", 22813493L, "CS", 22692159L, "RF", 22813405L, "FS", 22692442L);

  static long orderSeed(String part) {
    // Each NY shard has its own shuffle, keyed by N and the zero-padded shard index.
    if (part.startsWith("NY_")) return 20261215L + ("N" + part.substring(3)).hashCode();
    return ORDER_SEEDS.getOrDefault(part, 20261215L + part.hashCode());
  }

  static Selection choose(long[] data, Variant v) {
    switch (v) {
      case PRUNE_POW2: return Pow2PruneRMQ.select(data, false);
      case RMQ:
        return new SelectedPageSuite.Search(data, Method.ALL, false, true, true).run(Method.ALL);
      case ALL: return FullColumnPaperBenchmark.selectPage(data, 1, 0, 1024);
      case PRUNE: return FullColumnPaperBenchmark.selectPage(data, 2, 0, 1024);
      case PRUNE_RMQ: return FullColumnPaperBenchmark.selectPage(data, 3, 0, 1024);
      case POW2: return FullColumnPaperBenchmark.selectPage(data, 4, 0, 1024);
      default: throw new AssertionError();
    }
  }

  static long timed(List<long[]> pages, Variant v, int batches) {
    long hash = 7, start = System.nanoTime();
    for (int b = 0; b < batches; b++) {
      for (long[] page : pages) {
        Selection choice = choose(page, v);
        hash = hash * 31 + choice.cost * 1025 + choice.s;
      }
    }
    long elapsed = System.nanoTime() - start;
    sink = hash;
    return elapsed;
  }

  public static void main(String[] args) throws Exception {
    if (!CACHE_POW2_WIDTHS || width(0) != 0) throw new AssertionError("check flags");
    Path file = Path.of(args[0]);
    int n = Math.toIntExact(Files.size(file) / 8);
    List<long[]> pages = FullColumnPaperBenchmark.load(file, 0, n, 1024);
    long bytes = 0, powerBytes = 0;
    List<Variant> order = Arrays.asList(Variant.values());
    for (int i = 0; i < pages.size(); i++) {
      long[] a = new Transformed(pages.get(i), false).values;
      pages.set(i, a);
      Selection all = choose(a, Variant.ALL), powers = choose(a, Variant.POW2);
      Selection pruned = choose(a, Variant.PRUNE), fast = choose(a, Variant.PRUNE_RMQ);
      Selection rmq = choose(a, Variant.RMQ), p = choose(a, Variant.PRUNE_POW2);
      if (all.cost != pruned.cost || all.cost != fast.cost || pruned.s != fast.s ||
          all.cost != rmq.cost || all.s != rmq.s || powers.cost != p.cost || p.s != powers.s ||
          all.cost > p.cost || cost(a, fast.s) != all.cost || cost(a, p.s) != powers.cost)
        throw new AssertionError("incorrect optimum on page " + i);
      bytes += (91 + all.cost + 7) / 8;
      powerBytes += (91 + powers.cost + 7) / 8;
    }
    Random rng = new Random(orderSeed(args[1]));
    Collections.shuffle(order, rng);
    int[] batches = new int[order.size()];
    for (Variant v : order) {
      long warm = 0;
      int passes = 0;
      while (warm < 200_000_000L || passes < 3) {
        warm += timed(pages, v, 1);
        passes++;
      }
      long ns = timed(pages, v, 1);
      batches[v.ordinal()] = (int) Math.max(1, Math.min(10000, (20_000_000L+ns-1)/ns));
    }
    try (BufferedWriter out = Files.newBufferedWriter(Path.of(args[2]), StandardOpenOption.CREATE_NEW)) {
      out.write("part,n,pages,round,method,batches,ns,full_bytes,pow2_bytes\n");
      for (int r = 0; r < 5; r++) {
        Collections.shuffle(order, rng);
        for (Variant v : order) {
          int k = batches[v.ordinal()];
          long elapsed = timed(pages, v, k);
          out.write(args[1]+","+n+","+pages.size()+","+r+","+v+","+k+","+elapsed+","+bytes+","+powerBytes+"\n");
        }
      }
    }
    System.out.println("PASS "+args[1]+" n="+n+" checked="+pages.size());
  }
}
