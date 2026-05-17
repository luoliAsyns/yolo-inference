namespace InterviewVision.Common.Interfaces;

public interface IInferenceBackend
{
    Task<float[]> RunAsync(byte[] imageBytes, CancellationToken ct = default);
    Task WarmupAsync(CancellationToken ct = default);
    int OutputDimension { get; }
}
