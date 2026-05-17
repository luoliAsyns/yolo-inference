using InterviewVision.Classification.Domain.ValueObjects;
using InterviewVision.Common.Models;

namespace InterviewVision.Classification.Domain.Interfaces;

public interface IClassificationService
{
    Task<InferenceResult> ClassifyAsync(ImageData imageData, CancellationToken ct = default);
}
