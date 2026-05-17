namespace InterviewVision.FeatureSearch.Domain.ValueObjects;

public sealed class ImageData
{
    public byte[] Bytes { get; }

    public ImageData(byte[] bytes)
    {
        Bytes = bytes ?? throw new ArgumentException("Image bytes must not be empty");
    }
}
