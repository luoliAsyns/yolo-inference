using InterviewVision.FeatureSearch.Domain.Entities;
using InterviewVision.FeatureSearch.Domain.Interfaces;
using InterviewVision.FeatureSearch.Domain.ValueObjects;
using InterviewVision.Common.Interfaces;

namespace InterviewVision.FeatureSearch.Application.Services;

public class FeatureSearchAppService
{
    private readonly IFeatureExtractionService _extractionService;
    private readonly IVectorSearchRepository _searchRepository;
    private readonly IImageStorage? _imageStorage;

    public FeatureSearchAppService(
        IFeatureExtractionService extractionService,
        IVectorSearchRepository searchRepository,
        IImageStorage? imageStorage = null)
    {
        _extractionService = extractionService;
        _searchRepository = searchRepository;
        _imageStorage = imageStorage;
    }

    public async Task<IReadOnlyList<SearchResult>> SearchFromS3Async(
        string s3Path, string tableName, int topN, bool includeSelf, CancellationToken ct = default)
    {
        if (_imageStorage == null) throw new InvalidOperationException("S3 storage is not configured");
        var bytes = await _imageStorage.DownloadAsync(s3Path, ct);
        return await SearchAsync(bytes, tableName, topN, includeSelf, ct);
    }

    public async Task<IReadOnlyList<SearchResult>> SearchFromBase64Async(
        string base64, string tableName, int topN, bool includeSelf, CancellationToken ct = default)
    {
        var bytes = Convert.FromBase64String(base64);
        return await SearchAsync(bytes, tableName, topN, includeSelf, ct);
    }

    public async Task<IReadOnlyList<SearchResult>> SearchFromBytesAsync(
        byte[] bytes, string tableName, int topN, bool includeSelf, CancellationToken ct = default)
    {
        return await SearchAsync(bytes, tableName, topN, includeSelf, ct);
    }

    private async Task<IReadOnlyList<SearchResult>> SearchAsync(
        byte[] bytes, string tableName, int topN, bool includeSelf, CancellationToken ct)
    {
        var imageData = new ImageData(bytes);
        var vector = await _extractionService.ExtractAsync(imageData, ct);
        var query = new FeatureSearchQuery(tableName, topN, includeSelf);
        return await _searchRepository.SearchAsync(vector, query, ct);
    }
}
