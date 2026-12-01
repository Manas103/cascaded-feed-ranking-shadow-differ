package feedranking;

/**
 * The same cascade as RankingService, minus one step: the user embedding is read
 * directly off the request (a cache lookup already done before this method is called),
 * never computed by a tower here. Reuses RankingService.topKIndicesDescending so the
 * top-k selection logic is identical, not a second implementation that could disagree.
 */
public final class CachedRankingService {
    public static final int PRE_RANKER_CUT = RankingService.PRE_RANKER_CUT;
    public static final int TOP_K = RankingService.TOP_K;

    private final Reranker reranker;

    public CachedRankingService(Reranker reranker) {
        this.reranker = reranker;
    }

    public int[] rank(CachedBenchmarkRequest request) {
        float[] userEmb = request.userEmbedding;
        int n = request.candidateItemIds.length;

        float[] preScores = new float[n];
        for (int i = 0; i < n; i++) preScores[i] = dot(userEmb, request.candidateEmbeddings[i]);

        int[] survivorIndices = RankingService.topKIndicesDescending(preScores, Math.min(PRE_RANKER_CUT, n));
        int survivorCount = survivorIndices.length;
        int[] survivorItemIds = new int[survivorCount];
        float[][] survivorEmbeddings = new float[survivorCount][];
        float[] survivorQuality = new float[survivorCount];
        for (int i = 0; i < survivorCount; i++) {
            int idx = survivorIndices[i];
            survivorItemIds[i] = request.candidateItemIds[idx];
            survivorEmbeddings[i] = request.candidateEmbeddings[idx];
            survivorQuality[i] = request.candidateQuality[idx];
        }
        float[] rerankScores = reranker.scoreBatch(userEmb, survivorEmbeddings, survivorQuality);

        int[] rerankOrder = RankingService.topKIndicesDescending(rerankScores, Math.min(TOP_K, survivorCount));
        int[] result = new int[rerankOrder.length];
        for (int i = 0; i < result.length; i++) result[i] = survivorItemIds[rerankOrder[i]];
        return result;
    }

    private static float dot(float[] a, float[] b) {
        float sum = 0f;
        for (int i = 0; i < a.length; i++) sum += a[i] * b[i];
        return sum;
    }
}
