using Amazon.S3;
using Amazon.S3.Model;
using InterviewVision.Common.Interfaces;
using InterviewVision.Common.Models;
using Microsoft.Extensions.Options;

namespace InterviewVision.Common.Services;

public class S3ImageStorage : IImageStorage
{
    private readonly IAmazonS3 _client;

    public S3ImageStorage(IOptions<S3Options> options)
    {
        var serviceUrl = options.Value.ServiceUrl;
        var config = new AmazonS3Config
        {
            RegionEndpoint = Amazon.RegionEndpoint.GetBySystemName(options.Value.Region),
            UseHttp = serviceUrl?.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ?? false,
        };

        if (!string.IsNullOrWhiteSpace(serviceUrl))
        {
            config.ServiceURL = serviceUrl;
            config.ForcePathStyle = options.Value.UsePathStyle;
        }

        _client = new AmazonS3Client(
            options.Value.AccessKey,
            options.Value.SecretKey,
            config);
    }

    public async Task<byte[]> DownloadAsync(string s3Path, CancellationToken ct = default)
    {
        var (bucket, key) = ParseS3Path(s3Path);

        using var response = await _client.GetObjectAsync(new GetObjectRequest
        {
            BucketName = bucket,
            Key = key
        }, ct);

        using var ms = new MemoryStream();
        await response.ResponseStream.CopyToAsync(ms, ct);
        return ms.ToArray();
    }

    private static (string bucket, string key) ParseS3Path(string s3Path)
    {
        if (s3Path.StartsWith("s3://", StringComparison.OrdinalIgnoreCase))
            s3Path = s3Path[5..];

        var idx = s3Path.IndexOf('/');
        if (idx <= 0)
            throw new ArgumentException($"Invalid S3 path: {s3Path}");

        return (s3Path[..idx], s3Path[(idx + 1)..]);
    }
}
