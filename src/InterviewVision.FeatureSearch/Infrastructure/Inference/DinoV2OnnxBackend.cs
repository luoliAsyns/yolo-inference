using SAS.Engines.Inference.Domain.Models;
using SAS.Engines.Inference.Infrastructure.Inference;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace InterviewVision.FeatureSearch.Infrastructure.Inference;

public class DinoV2OnnxBackend : OnnxInferenceBackend
{
    private static readonly float[] DinoV2Mean = { 0.485f, 0.456f, 0.406f };
    private static readonly float[] DinoV2Std = { 0.229f, 0.224f, 0.225f };

    public DinoV2OnnxBackend(
        IOptions<InferenceBackendOptions> options,
        ILogger<OnnxInferenceBackend> logger)
        : base(options, logger, DinoV2Mean, DinoV2Std) { }
}
