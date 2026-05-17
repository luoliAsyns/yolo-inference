using InterviewVision.Classification.Domain.ValueObjects;
using Xunit;

namespace InterviewVision.Classification.Tests.Domain.ValueObjects;

public class Base64ImageTests
{
    [Fact]
    public void Constructor_WithValidBase64_DecodesCorrectly()
    {
        var original = new byte[] { 0x89, 0x50, 0x4E, 0x47 }; // PNG header
        var base64 = Convert.ToBase64String(original);

        var image = new Base64Image(base64);

        Assert.Equal(original, image.Bytes);
        Assert.Equal("jpg", image.Format);
    }

    [Fact]
    public void Constructor_WithCustomFormat_LowercasesFormat()
    {
        var base64 = Convert.ToBase64String(new byte[] { 1, 2, 3 });

        var image = new Base64Image(base64, "PNG");

        Assert.Equal("png", image.Format);
    }

    [Fact]
    public void Constructor_WithNullString_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new Base64Image(null!));
        Assert.Contains("empty", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Constructor_WithEmptyString_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new Base64Image(""));
        Assert.Contains("empty", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Constructor_WithInvalidBase64_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => new Base64Image("!@#$%invalid"));
    }

    [Fact]
    public void Constructor_WithEmptyDecodedBytes_ThrowsArgumentException()
    {
        // empty string decodes to empty byte array
        var base64 = Convert.ToBase64String(Array.Empty<byte>());

        var ex = Assert.Throws<ArgumentException>(() => new Base64Image(base64));
        Assert.Contains("empty", ex.Message, StringComparison.OrdinalIgnoreCase);
    }
}
