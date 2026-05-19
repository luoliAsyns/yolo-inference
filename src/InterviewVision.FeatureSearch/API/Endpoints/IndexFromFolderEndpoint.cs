using FastEndpoints;
using InterviewVision.FeatureSearch.Application.Services;
using SAS.Common.Models;

namespace InterviewVision.FeatureSearch.API.Endpoints;

public class IndexFromFolderRequest
{
    public string FolderPath { get; set; } = string.Empty;
    public string TableName { get; set; } = "image_features";
}

public class IndexFromFolderResponse
{
    public int IndexedCount { get; set; }
    public string FolderPath { get; set; } = string.Empty;
}

public class IndexFromFolderEndpoint : Endpoint<IndexFromFolderRequest, ApiResponse<IndexFromFolderResponse>>
{
    private readonly FeatureSearchAppService _appService;

    public IndexFromFolderEndpoint(FeatureSearchAppService appService)
    {
        _appService = appService;
    }

    public override void Configure()
    {
        Post("api/feature/index-folder");
        AllowAnonymous();
    }

    public override async Task HandleAsync(IndexFromFolderRequest req, CancellationToken ct)
    {
        var count = await _appService.IndexFromFolderAsync(req.FolderPath, req.TableName, ct);

        await SendOkAsync(ApiResponse.Ok(new IndexFromFolderResponse
        {
            IndexedCount = count,
            FolderPath = req.FolderPath
        }), ct);
    }
}
