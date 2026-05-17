namespace InterviewVision.Classification.Domain.ValueObjects;

public sealed class ImageData
{
    public byte[] Bytes { get; }
    public string Format { get; }

    public ImageData(byte[] bytes, string format = "jpg")
    {
        if (bytes == null || bytes.Length == 0)
            throw new ArgumentException("Image bytes must not be empty");
        Bytes = bytes;
        Format = format.ToLowerInvariant();
    }
}
