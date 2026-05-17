namespace InterviewVision.Common.Interfaces;

public interface IImageStorage
{
    Task<byte[]> DownloadAsync(string s3Path, CancellationToken ct = default);
}
