using FastEndpoints;

namespace InterviewVision.FeatureSearch.API.Endpoints;

public class ServeImageEndpoint : EndpointWithoutRequest
{
    public override void Configure()
    {
        Get("api/feature/image");
        AllowAnonymous();
    }

    public override async Task HandleAsync(CancellationToken ct)
    {
        var path = Query<string>("path");
        if (string.IsNullOrWhiteSpace(path))
        {
            await SendErrorsAsync(400, ct);
            return;
        }

        if (!File.Exists(path))
        {
            await SendNotFoundAsync(ct);
            return;
        }

        var ext = Path.GetExtension(path).ToLowerInvariant();
        var contentType = ext switch
        {
            ".jpg" or ".jpeg" => "image/jpeg",
            ".png" => "image/png",
            ".bmp" => "image/bmp",
            ".gif" => "image/gif",
            ".webp" => "image/webp",
            ".tiff" or ".tif" => "image/tiff",
            _ => "application/octet-stream"
        };

        await SendBytesAsync(await File.ReadAllBytesAsync(path, ct), contentType, cancellation: ct);
    }
}
