package feedranking;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Checks for the cached-user-embedding variant. The one check that actually proves the
 * cache is correct, not just present, is testCachedRankingMatchesPlainRankingGivenSameEmbedding:
 * feeding RankingService's own on-the-fly UserTower output into CachedRankingService as
 * a precomputed embedding must produce the identical ranking, since the only difference
 * between the two services is where that embedding came from.
 */
public final class CachedAllTests {
    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws Exception {
        Path exportDir = Path.of(args.length > 0 ? args[0] : "../export_cached_user");

        Reranker reranker = Reranker.load(exportDir);
        CachedRankingService service = new CachedRankingService(reranker);
        List<CachedBenchmarkRequest> requests = CachedDataLoader.loadBenchmarkRequests(exportDir);

        testLoadedRequestCount(requests);
        testEveryRequestHasAnEmbedding(requests);
        testRankingReturnsTopKFromCandidates(service, requests);
        testRankingHasNoDuplicates(service, requests);
        testRankingIsDeterministic(service, requests);
        testCachedRankingMatchesPlainRankingGivenSameEmbedding();

        System.out.println(passed + " passed, " + failed + " failed");
        if (failed > 0) System.exit(1);
    }

    private static void check(String name, boolean condition) {
        if (condition) {
            passed++;
        } else {
            failed++;
            System.out.println("FAIL: " + name);
        }
    }

    private static void testLoadedRequestCount(List<CachedBenchmarkRequest> requests) {
        check("loaded at least one cached benchmark request", requests.size() > 0);
    }

    private static void testEveryRequestHasAnEmbedding(List<CachedBenchmarkRequest> requests) {
        boolean all = requests.stream().allMatch(r -> r.userEmbedding != null && r.userEmbedding.length > 0);
        check("every cached request has a precomputed user embedding", all);
    }

    private static void testRankingReturnsTopKFromCandidates(CachedRankingService service, List<CachedBenchmarkRequest> requests) {
        CachedBenchmarkRequest req = requests.get(0);
        int[] result = service.rank(req);
        check("rank() returns exactly TOP_K results", result.length == CachedRankingService.TOP_K);
        Set<Integer> candidateSet = new HashSet<>();
        for (int id : req.candidateItemIds) candidateSet.add(id);
        boolean allFromCandidates = Arrays.stream(result).allMatch(candidateSet::contains);
        check("every ranked item id came from this request's own candidates", allFromCandidates);
    }

    private static void testRankingHasNoDuplicates(CachedRankingService service, List<CachedBenchmarkRequest> requests) {
        int[] result = service.rank(requests.get(Math.min(1, requests.size() - 1)));
        Set<Integer> seen = new HashSet<>();
        for (int id : result) seen.add(id);
        check("rank() output has no duplicate item ids", seen.size() == result.length);
    }

    private static void testRankingIsDeterministic(CachedRankingService service, List<CachedBenchmarkRequest> requests) {
        CachedBenchmarkRequest req = requests.get(Math.min(2, requests.size() - 1));
        int[] first = service.rank(req);
        int[] second = service.rank(req);
        check("rank() is deterministic for the same request", Arrays.equals(first, second));
    }

    private static void testCachedRankingMatchesPlainRankingGivenSameEmbedding() throws Exception {
        // A tiny synthetic user tower that always outputs a fixed embedding, so
        // RankingService's "compute it live" path and CachedRankingService's "read it
        // from the request" path are given the exact same number by construction.
        Path dir = java.nio.file.Files.createTempDirectory("cachedparity");
        java.nio.file.Files.writeString(
                dir.resolve("user_tower_category_embedding.txt"), "1 2\n0.3 0.7\n");
        java.nio.file.Files.writeString(
                dir.resolve("user_tower_mlp.txt"), "1\n2 2\n1 0\n0 1\n0 0\n");
        String rerankerLayer1Rows = "0.1 0.1 0.1 0.1 0.1 0.1 0.1\n".repeat(4);
        String rerankerLayer2Rows = "0.1 0.1 0.1 0.1\n".repeat(4);
        java.nio.file.Files.writeString(
                dir.resolve("reranker_mlp.txt"),
                "3\n"
                        + "4 7\n" + rerankerLayer1Rows + "0 0 0 0\n"
                        + "4 4\n" + rerankerLayer2Rows + "0 0 0 0\n"
                        + "1 4\n0.2 0.2 0.2 0.2\n0\n");

        UserTower userTower = UserTower.load(dir);
        Reranker reranker = Reranker.load(dir);
        float[] userEmb = userTower.forward(new int[] {0}, new float[] {1.0f});

        int[] itemIds = {10, 11, 12, 13};
        float[][] embs = {{1f, 0f}, {0f, 1f}, {0.5f, 0.5f}, {-1f, -1f}};
        float[] quality = {0.2f, 0.8f, 0.5f, 0.1f};

        BenchmarkRequest plainReq = new BenchmarkRequest(0, new int[] {0}, new float[] {1.0f}, itemIds, embs, quality);
        CachedBenchmarkRequest cachedReq = new CachedBenchmarkRequest(0, userEmb, itemIds, embs, quality);

        RankingService plainService = new RankingService(userTower, reranker);
        CachedRankingService cachedService = new CachedRankingService(reranker);

        int[] plainResult = plainService.rank(plainReq);
        int[] cachedResult = cachedService.rank(cachedReq);
        check("cached ranking matches plain ranking given the identical embedding", Arrays.equals(plainResult, cachedResult));

        java.nio.file.Files.deleteIfExists(dir.resolve("user_tower_category_embedding.txt"));
        java.nio.file.Files.deleteIfExists(dir.resolve("user_tower_mlp.txt"));
        java.nio.file.Files.deleteIfExists(dir.resolve("reranker_mlp.txt"));
        java.nio.file.Files.deleteIfExists(dir);
    }
}
