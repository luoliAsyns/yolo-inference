using FastEndpoints;
using InterviewVision.FeatureSearch.Application.DTOs;
using InterviewVision.FeatureSearch.Application.Services;
using SAS.Common.Models;

namespace InterviewVision.FeatureSearch.API.Endpoints;

public class FeatureSearchBase64Request
{
    public string ImageBase64 { get; set; } = string.Empty;
    public string TableName { get; set; } = "image_features";
    public int TopN { get; set; } = 10;
    public bool IncludeSelf { get; set; }
}

public class SearchFromBase64Endpoint : Endpoint<FeatureSearchBase64Request, ApiResponse<FeatureSearchResponse>>
{
    private readonly FeatureSearchAppService _appService;

    public SearchFromBase64Endpoint(FeatureSearchAppService appService)
    {
        _appService = appService;
    }

    public override void Configure()
    {
        Post("api/feature/base64");
        AllowAnonymous();
    }

    public override async Task HandleAsync(FeatureSearchBase64Request req, CancellationToken ct)
    {
        var results = await _appService.SearchFromBase64Async(
            req.ImageBase64, req.TableName, req.TopN, req.IncludeSelf, ct);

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
