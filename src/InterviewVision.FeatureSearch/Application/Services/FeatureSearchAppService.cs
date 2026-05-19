using InterviewVision.FeatureSearch.Domain.Entities;
using InterviewVision.FeatureSearch.Domain.Interfaces;
using InterviewVision.FeatureSearch.Domain.ValueObjects;
using SAS.Common.Interfaces;
using Microsoft.Extensions.Logging;

namespace InterviewVision.FeatureSearch.Application.Services;

public class FeatureSearchAppService
{
    private readonly IFeatureExtractionService _extractionService;
    private readonly IVectorSearchRepository _searchRepository;
    private readonly IImageStorage? _imageStorage;
    private readonly ILogger<FeatureSearchAppService>? _logger;

    private static readonly HashSet<string> ImageExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff", ".tif"
    };

    public FeatureSearchAppService(
        IFeatureExtractionService extractionService,
        IVectorSearchRepository searchRepository,
        IImageStorage? imageStorage = null,
        ILogger<FeatureSearchAppService>? logger = null)
    {
        _extractionService = extractionService;
        _searchRepository = searchRepository;
        _imageStorage = imageStorage;
        _logger = logger;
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

    public async Task<int> IndexFromFolderAsync(string folderPath, string tableName, CancellationToken ct = default)
    {
        if (!Directory.Exists(folderPath))
            throw new DirectoryNotFoundException($"Folder not found: {folderPath}");

        var files = Directory.GetFiles(folderPath)
            .Where(f => ImageExtensions.Contains(Path.GetExtension(f)))
            .ToArray();

        if (files.Length == 0)
            throw new InvalidOperationException($"No image files found in: {folderPath}");

        _logger?.LogInformation("Indexing {Count} images from {Folder} into table {Table}",
            files.Length, folderPath, tableName);

        var indexed = 0;
        foreach (var file in files)
        {
            try
            {
                var bytes = await File.ReadAllBytesAsync(file, ct);
                var imageData = new ImageData(bytes);
                var vector = await _extractionService.ExtractAsync(imageData, ct);
                var metadata = System.Text.Json.JsonSerializer.Serialize(new
                {
                    file_name = Path.GetFileName(file),
                    folder = folderPath
                });
                await _searchRepository.InsertAsync(tableName, vector.Values, file, metadata, ct);
                indexed++;
                _logger?.LogInformation("Indexed [{Index}/{Total}]: {File}", indexed, files.Length, file);
            }
            catch (Exception ex)
            {
                _logger?.LogWarning(ex, "Failed to index image: {File}", file);
            }
        }

        _logger?.LogInformation("Indexing complete: {Indexed}/{Total} images", indexed, files.Length);
        return indexed;
    }
}
