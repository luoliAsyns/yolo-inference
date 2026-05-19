using SAS.Engines.Inference.Domain.Exceptions;
using SAS.Engines.Inference.Domain.Interfaces;
using SAS.Engines.Imaging.Domain.ValueObjects;
using SAS.Engines.Inference.Application.DTOs;
using SAS.Engines.Inference.Domain.Models;
using SAS.Common.Interfaces;

namespace SAS.Engines.Inference.Application.Services;

public class ClassificationAppService
{
    private readonly IClassificationService _classificationService;
    private readonly IImageStorage? _imageStorage;

    public ClassificationAppService(IClassificationService classificationService, IImageStorage? imageStorage = null)
    {
        _classificationService = classificationService;
        _imageStorage = imageStorage;
    }

    public async Task<InferenceResult> ClassifyFromS3Async(string s3Path, CancellationToken ct = default)
    {
        if (_imageStorage == null)
            throw new InferenceException("S3 storage is not configured");

        var bytes = await _imageStorage.DownloadAsync(s3Path, ct);
        var imageData = new ImageData(bytes);
        return await _classificationService.ClassifyAsync(imageData, ct);
    }

    public async Task<InferenceResult> ClassifyFromBase64Async(string base64, CancellationToken ct = default)
    {
        var base64Image = new Base64Image(base64);
        var imageData = new ImageData(base64Image.Bytes);
        return await _classificationService.ClassifyAsync(imageData, ct);
    }

    public async Task<InferenceResult> ClassifyFromBytesAsync(byte[] bytes, CancellationToken ct = default)
    {
        var imageData = new ImageData(bytes);
        return await _classificationService.ClassifyAsync(imageData, ct);
    }
}
