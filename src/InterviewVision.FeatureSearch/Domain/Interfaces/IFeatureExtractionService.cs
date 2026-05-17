using InterviewVision.FeatureSearch.Domain.Entities;
using InterviewVision.FeatureSearch.Domain.ValueObjects;

namespace InterviewVision.FeatureSearch.Domain.Interfaces;

public interface IFeatureExtractionService
{
    Task<FeatureVector> ExtractAsync(ImageData imageData, CancellationToken ct = default);
}
