package encoding.packsize;

import static encoding.packsize.PackSelectionCodecBenchmark.*;
import java.io.BufferedWriter;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
import java.util.*;

/** Complete-column measurements, split only at natural page boundaries. */
public final class FullColumnPaperBenchmark {
  static final int SHARD_VALUES = 4 * 1024 * 1024;
  static final Method[] METHODS = {Method.FIXED, Method.ALL, Method.PRUNE, Method.PRUNE_RMQ, Method.POWERS2};

  static List<long[]> load(Path path, long start, int count, int capacity) throws Exception {
    ByteBuffer buffer = ByteBuffer.allocate(count * 8).order(ByteOrder.LITTLE_ENDIAN);
    try (FileChannel file = FileChannel.open(path, StandardOpenOption.READ)) {
      file.position(start * 8);
      while (buffer.hasRemaining()) if (file.read(buffer) < 0) throw new AssertionError("short input");
    }
    buffer.flip();
    List<long[]> result = new ArrayList<>();
    for (int offset = 0; offset < count; offset += capacity) {
      long[] page = new long[Math.min(capacity, count - offset)];
      for (int i = 0; i < page.length; i++) page[i] = buffer.getLong();
      result.add(page);
    }
    return result;
  }

  static Selection selectPage(long[] values, int method, int fixed, int capacity) {
    return method == 0 ? new Selection(Math.min(fixed, capacity), -1)
        : new SelectedPageSuite.Search(values, METHODS[method], false).run(METHODS[method]);
  }

  static byte[] encode(long[] raw, boolean sprintz, int method, int fixed, int capacity) {
    Transformed t = new Transformed(raw, sprintz);
    return SelectedPageSuite.packPage(t, sprintz, selectPage(t.values, method, fixed, capacity).s, capacity);
  }

  static void prepare(Path input, long n, String label, Path out) throws Exception {
    long[][] histogram = new long[2][1025];
    long[] sum = new long[2], square = new long[2], compressed = new long[2], count = new long[2];
    int[] max = new int[2];
    for (long start = 0; start < n; start += SHARD_VALUES) {
      List<long[]> pages = load(input, start, (int) Math.min(SHARD_VALUES, n - start), 1024);
      for (int t = 0; t < 2; t++) for (long[] raw : pages) {
        Transformed v = new Transformed(raw, t == 1);
        for (long x : v.values) { int w = width(x); sum[t] += w; square[t] += w * w; max[t] = Math.max(max[t], w); }
        Selection s = selectPage(v.values, 3, 1024, 1024);
        histogram[t][s.s]++; count[t]++;
        byte[] encoded = SelectedPageSuite.packPage(v, t == 1, s.s, 1024);
        if (!Arrays.equals(raw, SelectedPageSuite.decodePage(encoded, 1024))) throw new AssertionError("prepare roundtrip");
        compressed[t] += encoded.length;
      }
    }
    try (BufferedWriter w = Files.newBufferedWriter(out.resolve("prepare_" + label + ".csv"))) {
      w.write("dataset,transform,n,pages,max_width,width_sum,width_square_sum,std_width,optimal_bytes\n");
      for (int t = 0; t < 2; t++) {
        double mean = (double) sum[t] / n;
        double sd = Math.sqrt(Math.max(0, (double) square[t] / n - mean * mean));
        w.write(String.format(Locale.ROOT, "%s,%s,%d,%d,%d,%d,%d,%.12f,%d%n", label, t == 0 ? "BP" : "Sprintz", n,
            count[t], max[t], sum[t], square[t], sd, compressed[t]));
      }
    }
    try (BufferedWriter w = Files.newBufferedWriter(out.resolve("histogram_" + label + ".csv"))) {
      w.write("dataset,transform,s,pages\n");
      for (int t = 0; t < 2; t++) for (int s = 1; s <= 1024; s++)
        if (histogram[t][s] != 0) w.write(label + "," + (t == 0 ? "BP" : "Sprintz") + "," + s + "," + histogram[t][s] + "\n");
    }
    System.out.println("prepared " + label + " n=" + n);
  }

  public static void main(String[] args) throws Exception {
    Path input = Path.of(args[0]);
    prepare(input, Files.size(input) / 8, args[1], Path.of(args[2]));
  }
}
