using FastEndpoints;
using SAS.Engines.Inference.Application.DTOs;
using SAS.Engines.Inference.Application.Services;
using SAS.Common.Models;
using SAS.Engines.Inference.Domain.Models;

namespace ClassificationWebApi.Endpoints;

public class ClassifyS3Request
{
    public string S3Path { get; set; } = string.Empty;
}

public class ClassifyFromS3Endpoint : Endpoint<ClassifyS3Request, ApiResponse<ClassifyResponse>>
{
    private readonly ClassificationAppService _appService;

    public ClassifyFromS3Endpoint(ClassificationAppService appService)
    {
        _appService = appService;
    }

    public override void Configure()
    {
        Post("api/inference/s3");
        AllowAnonymous();
    }

    public override async Task HandleAsync(ClassifyS3Request req, CancellationToken ct)
    {
        var result = await _appService.ClassifyFromS3Async(req.S3Path, ct);
        await SendOkAsync(ApiResponse.Ok(MapToResponse(result)), ct);
    }

    private static ClassifyResponse MapToResponse(InferenceResult result)
    {
        return new ClassifyResponse
        {
            Index = result.ClassIndex,
            Prob = result.Probability,
            Scores = result.RawScores.Select((p, i) => new ClassScore { Index = i, Probability = p }).ToList()
        };
    }
}
