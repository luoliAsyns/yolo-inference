using InterviewVision.Classification.Domain.ValueObjects;
using Xunit;

namespace InterviewVision.Classification.Tests.Domain.ValueObjects;

public class ImageDataTests
{
    [Fact]
    public void Constructor_WithValidBytes_CreatesInstance()
    {
        var bytes = new byte[] { 1, 2, 3 };

        var imageData = new ImageData(bytes);

        Assert.Equal(bytes, imageData.Bytes);
        Assert.Equal("jpg", imageData.Format);
    }

    [Fact]
    public void Constructor_WithCustomFormat_LowercasesFormat()
    {
        var bytes = new byte[] { 1, 2, 3 };

        var imageData = new ImageData(bytes, "PNG");

        Assert.Equal("png", imageData.Format);
    }

    [Fact]
    public void Constructor_WithNullBytes_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new ImageData(null!));
        Assert.Contains("empty", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Constructor_WithEmptyBytes_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new ImageData(Array.Empty<byte>()));
        Assert.Contains("empty", ex.Message, StringComparison.OrdinalIgnoreCase);
    }
}
