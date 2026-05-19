using InterviewVision.FeatureSearch.Domain.Entities;
using InterviewVision.FeatureSearch.Domain.Interfaces;
using InterviewVision.FeatureSearch.Domain.ValueObjects;
using SAS.Engines.Inference.Domain.Interfaces;

namespace InterviewVision.FeatureSearch.Domain.Services;

public class FeatureExtractionDomainService : IFeatureExtractionService
{
    private readonly IInferenceBackend _backend;

    public FeatureExtractionDomainService(IInferenceBackend backend)
    {
        _backend = backend;
    }

    public async Task<FeatureVector> ExtractAsync(ImageData imageData, CancellationToken ct = default)
    {
        var features = await _backend.RunAsync(imageData.Bytes, ct);
        return new FeatureVector(features);
    }
}
