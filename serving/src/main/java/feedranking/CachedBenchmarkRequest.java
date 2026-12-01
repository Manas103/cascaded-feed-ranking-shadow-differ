package feedranking;

/**
 * One precomputed query for the cached-user-embedding variant: the user's embedding is
 * already here as a plain float array (computed offline from sampled history, see
 * scripts/export_for_java_cached_user.py), not topCategories/categoryWeights a tower
 * would need to run on. That is the one structural difference from BenchmarkRequest.
 */
public final class CachedBenchmarkRequest {
    public final int userId;
    public final float[] userEmbedding;
    public final int[] candidateItemIds;
    public final float[][] candidateEmbeddings;
    public final float[] candidateQuality;

    public CachedBenchmarkRequest(
            int userId,
            float[] userEmbedding,
            int[] candidateItemIds,
            float[][] candidateEmbeddings,
            float[] candidateQuality) {
        this.userId = userId;
        this.userEmbedding = userEmbedding;
        this.candidateItemIds = candidateItemIds;
        this.candidateEmbeddings = candidateEmbeddings;
        this.candidateQuality = candidateQuality;
    }
}
