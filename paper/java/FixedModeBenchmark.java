package encoding.packsize;

import static encoding.packsize.PackSelectionCodecBenchmark.*;
import java.io.BufferedWriter;
import java.nio.file.*;
import java.util.*;

/** Measure a fixed pack size separately, with the frozen paper encoder and decoder. */
public final class FixedModeBenchmark {
  static long timed(List<long[]> pages, List<byte[]> streams, boolean sp,
                    int fixed, int cap, int batches, boolean decode) {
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
          byte[] stream = FullColumnPaperBenchmark.encode(raw, sp, 0, fixed, cap);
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
    Path input = Path.of(args[0]), output = Path.of(args[5]);
    int n = Math.toIntExact(Files.size(input) / 8);
    int cap = Integer.parseInt(args[2]), fixed = Integer.parseInt(args[4]);
    boolean sp = args[3].equals("Sprintz");
    if (fixed < 1 || fixed > cap) throw new IllegalArgumentException("invalid mode");
    List<long[]> pages = FullColumnPaperBenchmark.load(input, 0, n, cap);
    List<byte[]> streams = new ArrayList<>();
    int header = 71 + 2 * Integer.numberOfTrailingZeros(cap);
    long bytes = 0;
    for (long[] raw : pages) {
      byte[] stream = FullColumnPaperBenchmark.encode(raw, sp, 0, fixed, cap);
      long bits = cost(new Transformed(raw, sp).values, fixed);
      if (stream.length != (header + bits + 7) / 8) throw new AssertionError("size");
      if (!Arrays.equals(raw, SelectedPageSuite.decodePage(stream, cap)))
        throw new AssertionError("roundtrip");
      streams.add(stream);
      bytes += stream.length;
    }

    int[] batches = new int[2];
    for (int phase = 0; phase < 2; phase++) {
      long warm = 0;
      int passes = 0;
      while (warm < 200_000_000L || passes < 3) {
        warm += timed(pages, streams, sp, fixed, cap, 1, phase == 1);
        passes++;
      }
      long elapsed = timed(pages, streams, sp, fixed, cap, 1, phase == 1);
      batches[phase] = (int) Math.max(1, Math.min(10000, (20_000_000L + elapsed - 1) / elapsed));
    }
    try (BufferedWriter w = Files.newBufferedWriter(output, StandardOpenOption.CREATE_NEW)) {
      w.write("dataset,capacity,transform,fixed_size,n,pages,repeat,compressed_bytes,encode_batches,encode_ns,decode_batches,decode_ns\n");
      for (int round = 0; round < PaperCohortBenchmark.REPEATS; round++) {
        long enc = timed(pages, streams, sp, fixed, cap, batches[0], false);
        long dec = timed(pages, streams, sp, fixed, cap, batches[1], true);
        w.write(String.format(Locale.ROOT, "%s,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",
            args[1], cap, args[3], fixed, n, pages.size(), round, bytes,
            batches[0], enc, batches[1], dec));
      }
    }
    System.out.println("PASS " + output.getFileName() + " pages=" + pages.size());
  }
}
