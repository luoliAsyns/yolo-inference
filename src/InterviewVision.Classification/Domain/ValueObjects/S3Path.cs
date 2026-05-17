namespace InterviewVision.Classification.Domain.ValueObjects;

public sealed class S3Path
{
    public string Bucket { get; }
    public string Key { get; }
    public string FullPath { get; }

    public S3Path(string s3Path)
    {
        if (string.IsNullOrWhiteSpace(s3Path))
            throw new ArgumentException("S3 path must not be empty");

        FullPath = s3Path;
        var path = s3Path;
        if (path.StartsWith("s3://", StringComparison.OrdinalIgnoreCase))
            path = path[5..];

        var idx = path.IndexOf('/');
        if (idx <= 0)
            throw new ArgumentException($"Invalid S3 path: {s3Path}");

        Bucket = path[..idx];
        Key = path[(idx + 1)..];
    }
}
