namespace InterviewVision.Classification.Domain.ValueObjects;

public sealed class Base64Image
{
    public byte[] Bytes { get; }
    public string Format { get; }

    public Base64Image(string base64String, string format = "jpg")
    {
        if (string.IsNullOrWhiteSpace(base64String))
            throw new ArgumentException("Base64 string must not be empty");

        try
        {
            Bytes = Convert.FromBase64String(base64String);
        }
        catch (FormatException ex)
        {
            throw new ArgumentException("Invalid base64 string", ex);
        }

        if (Bytes.Length == 0)
            throw new ArgumentException("Decoded image must not be empty");

        Format = format.ToLowerInvariant();
    }
}
