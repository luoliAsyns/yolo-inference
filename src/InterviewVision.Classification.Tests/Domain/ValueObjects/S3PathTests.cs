using InterviewVision.Classification.Domain.ValueObjects;
using Xunit;

namespace InterviewVision.Classification.Tests.Domain.ValueObjects;

public class S3PathTests
{
    [Fact]
    public void Constructor_WithValidS3Path_ParsesBucketAndKey()
    {
        var s3Path = new S3Path("s3://my-bucket/path/to/image.jpg");

        Assert.Equal("my-bucket", s3Path.Bucket);
        Assert.Equal("path/to/image.jpg", s3Path.Key);
        Assert.Equal("s3://my-bucket/path/to/image.jpg", s3Path.FullPath);
    }

    [Fact]
    public void Constructor_WithoutS3Prefix_ParsesCorrectly()
    {
        var s3Path = new S3Path("my-bucket/path/to/image.jpg");

        Assert.Equal("my-bucket", s3Path.Bucket);
        Assert.Equal("path/to/image.jpg", s3Path.Key);
    }

    [Fact]
    public void Constructor_WithLowerCaseS3Prefix_ParsesCorrectly()
    {
        var s3Path = new S3Path("s3://Bucket/Key");

        Assert.Equal("Bucket", s3Path.Bucket);
        Assert.Equal("Key", s3Path.Key);
    }

    [Fact]
    public void Constructor_WithEmptyString_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new S3Path(""));
        Assert.Contains("empty", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Constructor_WithNullString_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new S3Path(null!));
        Assert.Contains("empty", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Constructor_WithoutKey_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new S3Path("s3://bucket-only"));
        Assert.Contains("Invalid S3 path", ex.Message);
    }

    [Fact]
    public void Constructor_WithOnlyBucket_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => new S3Path("bucket"));
        Assert.Contains("Invalid S3 path", ex.Message);
    }
}
