package feedranking;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Parses scripts/export_for_java_cached_user.py's export: user_embeddings.txt (one
 * precomputed user embedding per line), benchmark_requests.tsv (request index, user id,
 * candidate item ids), and candidate_embeddings.tsv (shared format with DataLoader). */
public final class CachedDataLoader {
    private CachedDataLoader() {}

    public static List<CachedBenchmarkRequest> loadBenchmarkRequests(Path exportDir) throws IOException {
        Map<Integer, float[]> embeddingByUser = new HashMap<>();
        try (BufferedReader reader = Files.newBufferedReader(exportDir.resolve("user_embeddings.txt"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] cols = line.split("\t");
                embeddingByUser.put(Integer.parseInt(cols[0]), parseFloats(cols[1]));
            }
        }

        Map<Integer, Integer> userIdByRequest = new HashMap<>();
        Map<Integer, int[]> itemIdsByRequest = new HashMap<>();
        try (BufferedReader reader = Files.newBufferedReader(exportDir.resolve("benchmark_requests.tsv"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] cols = line.split("\t");
                int requestIndex = Integer.parseInt(cols[0]);
                userIdByRequest.put(requestIndex, Integer.parseInt(cols[1]));
                itemIdsByRequest.put(requestIndex, parseInts(cols[2]));
            }
        }

        Map<Integer, Map<Integer, Integer>> positionOfItem = new HashMap<>();
        Map<Integer, float[][]> embeddingsByRequest = new HashMap<>();
        Map<Integer, float[]> qualityByRequest = new HashMap<>();
        for (Map.Entry<Integer, int[]> e : itemIdsByRequest.entrySet()) {
            int n = e.getValue().length;
            embeddingsByRequest.put(e.getKey(), new float[n][]);
            qualityByRequest.put(e.getKey(), new float[n]);
            Map<Integer, Integer> pos = new HashMap<>();
            for (int i = 0; i < n; i++) pos.put(e.getValue()[i], i);
            positionOfItem.put(e.getKey(), pos);
        }

        try (BufferedReader reader = Files.newBufferedReader(exportDir.resolve("candidate_embeddings.tsv"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] cols = line.split("\t");
                int requestIndex = Integer.parseInt(cols[0]);
                int itemId = Integer.parseInt(cols[1]);
                float quality = Float.parseFloat(cols[2]);
                float[] emb = parseFloats(cols[3]);
                int position = positionOfItem.get(requestIndex).get(itemId);
                embeddingsByRequest.get(requestIndex)[position] = emb;
                qualityByRequest.get(requestIndex)[position] = quality;
            }
        }

        List<CachedBenchmarkRequest> requests = new ArrayList<>();
        for (Integer requestIndex : userIdByRequest.keySet()) {
            int userId = userIdByRequest.get(requestIndex);
            requests.add(
                    new CachedBenchmarkRequest(
                            userId,
                            embeddingByUser.get(userId),
                            itemIdsByRequest.get(requestIndex),
                            embeddingsByRequest.get(requestIndex),
                            qualityByRequest.get(requestIndex)));
        }
        return requests;
    }

    private static int[] parseInts(String s) {
        String[] parts = s.trim().split("\\s+");
        int[] out = new int[parts.length];
        for (int i = 0; i < parts.length; i++) out[i] = Integer.parseInt(parts[i]);
        return out;
    }

    private static float[] parseFloats(String s) {
        String[] parts = s.trim().split("\\s+");
        float[] out = new float[parts.length];
        for (int i = 0; i < parts.length; i++) out[i] = Float.parseFloat(parts[i]);
        return out;
    }
}
