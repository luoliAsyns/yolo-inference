using InterviewVision.Classification.Domain.Interfaces;
using InterviewVision.Classification.Domain.ValueObjects;
using InterviewVision.Common.Interfaces;
using InterviewVision.Common.Models;

namespace InterviewVision.Classification.Domain.Services;

public class ClassificationDomainService : IClassificationService
{
    private readonly IInferenceBackend _backend;

    public ClassificationDomainService(IInferenceBackend backend)
    {
        _backend = backend;
    }

    public async Task<InferenceResult> ClassifyAsync(ImageData imageData, CancellationToken ct = default)
    {
        var scores = await _backend.RunAsync(imageData.Bytes, ct);

        int bestIdx = 0;
        float bestVal = scores[0];
        for (int i = 1; i < scores.Length; i++)
        {
            if (scores[i] > bestVal)
            {
                bestVal = scores[i];
                bestIdx = i;
            }
        }

        return new InferenceResult
        {
            ClassIndex = bestIdx,
            Probability = bestVal,
            RawScores = scores
        };
    }
}
