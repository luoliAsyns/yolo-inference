using Grpc.Core;
using InterviewVision.FeatureSearch.Application.Services;
using InterviewVision.FeatureSearch.Grpc;

namespace InterviewVision.FeatureSearch.API.Grpc;

public class FeatureSearchGrpcService : FeatureSearchService.FeatureSearchServiceBase
{
    private readonly FeatureSearchAppService _appService;

    public FeatureSearchGrpcService(FeatureSearchAppService appService)
    {
        _appService = appService;
    }

    public override async Task<FeatureSearchResponse> Search(FeatureSearchRequest request, ServerCallContext context)
    {
        try
        {
            var results = await _appService.SearchFromBytesAsync(
                request.ImageData.ToByteArray(),
                string.IsNullOrWhiteSpace(request.TableName) ? "image_features" : request.TableName,
                request.TopN > 0 ? request.TopN : 10,
                request.IncludeSelf,
                context.CancellationToken);

            var response = new FeatureSearchResponse
            {
                Ok = true,
                Msg = "success",
                Code = 0,
                TotalResults = results.Count
            };
            foreach (var r in results)
            {
                response.Results.Add(new SearchResultItem
                {
                    Id = r.Id,
                    Distance = r.Distance,
                    ImagePath = r.ImagePath,
                    MetadataJson = r.MetadataJson
                });
            }
            return response;
        }
        catch (Exception ex)
        {
            return new FeatureSearchResponse
            {
                Ok = false,
                Msg = ex.Message,
                Code = -1
            };
        }
    }
}
