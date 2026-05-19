using SAS.Engines.Imaging.Domain.ValueObjects;
using SAS.Engines.Inference.Domain.Models;

namespace SAS.Engines.Inference.Domain.Interfaces;

public interface IClassificationService
{
    Task<InferenceResult> ClassifyAsync(ImageData imageData, CancellationToken ct = default);
}
