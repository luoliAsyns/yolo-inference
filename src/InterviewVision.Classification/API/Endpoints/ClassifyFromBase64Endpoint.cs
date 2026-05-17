using FastEndpoints;
using InterviewVision.Classification.Application.DTOs;
using InterviewVision.Classification.Application.Services;
using InterviewVision.Common.Models;

namespace InterviewVision.Classification.API.Endpoints;

public class ClassifyBase64Request
{
    public string ImageBase64 { get; set; } = string.Empty;
}

public class ClassifyFromBase64Endpoint : Endpoint<ClassifyBase64Request, ApiResponse<ClassifyResponse>>
{
    private readonly ClassificationAppService _appService;

    public ClassifyFromBase64Endpoint(ClassificationAppService appService)
    {
        _appService = appService;
    }

    public override void Configure()
    {
        Post("api/inference/base64");
        AllowAnonymous();
    }

    public override async Task HandleAsync(ClassifyBase64Request req, CancellationToken ct)
    {
        var result = await _appService.ClassifyFromBase64Async(req.ImageBase64, ct);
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
