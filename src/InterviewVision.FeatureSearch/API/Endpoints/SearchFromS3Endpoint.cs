using FastEndpoints;
using InterviewVision.FeatureSearch.Application.DTOs;
using InterviewVision.FeatureSearch.Application.Services;
using SAS.Common.Models;

namespace InterviewVision.FeatureSearch.API.Endpoints;

public class FeatureSearchS3Request
{
    public string S3Path { get; set; } = string.Empty;
    public string TableName { get; set; } = "image_features";
    public int TopN { get; set; } = 10;
    public bool IncludeSelf { get; set; }
}

public class SearchFromS3Endpoint : Endpoint<FeatureSearchS3Request, ApiResponse<FeatureSearchResponse>>
{
    private readonly FeatureSearchAppService _appService;

    public SearchFromS3Endpoint(FeatureSearchAppService appService)
    {
        _appService = appService;
    }

    public override void Configure()
    {
        Post("api/feature/s3");
        AllowAnonymous();
    }

    public override async Task HandleAsync(FeatureSearchS3Request req, CancellationToken ct)
    {
        var results = await _appService.SearchFromS3Async(
            req.S3Path, req.TableName, req.TopN, req.IncludeSelf, ct);

        await SendOkAsync(ApiResponse.Ok(MapToResponse(results)), ct);
    }

    private static FeatureSearchResponse MapToResponse(IReadOnlyList<Domain.Entities.SearchResult> results)
    {
        return new FeatureSearchResponse
        {
            Results = results.Select(r => new SearchResultDto
            {
                Id = r.Id,
                Distance = r.Distance,
                ImagePath = r.ImagePath,
                MetadataJson = r.MetadataJson
            }).ToList(),
            TotalResults = results.Count
        };
    }
}
