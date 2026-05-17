using InterviewVision.Classification.Application.Services;
using InterviewVision.Classification.Domain.Interfaces;
using InterviewVision.Classification.Domain.ValueObjects;
using InterviewVision.Common.Interfaces;
using InterviewVision.Common.Models;
using Moq;
using Xunit;

namespace InterviewVision.Classification.Tests.Application.Services;

public class ClassificationAppServiceTests
{
    private readonly Mock<IClassificationService> _classificationServiceMock;
    private readonly Mock<IImageStorage> _storageMock;
    private readonly ClassificationAppService _appService;

    public ClassificationAppServiceTests()
    {
        _classificationServiceMock = new Mock<IClassificationService>();
        _storageMock = new Mock<IImageStorage>();
        _appService = new ClassificationAppService(_classificationServiceMock.Object, _storageMock.Object);
    }

    [Fact]
    public async Task ClassifyFromBytesAsync_WrapsBytesAndClassifies()
    {
        var bytes = new byte[] { 0xFF, 0xD8 };
        var expected = new InferenceResult { ClassIndex = 3, Probability = 0.95f };
        _classificationServiceMock
            .Setup(s => s.ClassifyAsync(It.IsAny<ImageData>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(expected);

        var result = await _appService.ClassifyFromBytesAsync(bytes);

        Assert.Equal(expected, result);
        _classificationServiceMock.Verify(
            s => s.ClassifyAsync(It.Is<ImageData>(i => i.Bytes == bytes), It.IsAny<CancellationToken>()),
            Times.Once);
    }

    [Fact]
    public async Task ClassifyFromBase64Async_DecodesBase64AndClassifies()
    {
        var originalBytes = new byte[] { 0x01, 0x02, 0x03 };
        var base64 = Convert.ToBase64String(originalBytes);
        var expected = new InferenceResult { ClassIndex = 1, Probability = 0.8f };
        _classificationServiceMock
            .Setup(s => s.ClassifyAsync(It.IsAny<ImageData>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(expected);

        var result = await _appService.ClassifyFromBase64Async(base64);

        Assert.Equal(expected, result);
        _classificationServiceMock.Verify(
            s => s.ClassifyAsync(It.Is<ImageData>(i => i.Bytes.SequenceEqual(originalBytes)), It.IsAny<CancellationToken>()),
            Times.Once);
    }

    [Fact]
    public async Task ClassifyFromS3Async_DownloadsAndClassifies()
    {
        var s3Path = "s3://bucket/key";
        var downloadedBytes = new byte[] { 0xAB, 0xCD };
        var expected = new InferenceResult { ClassIndex = 5, Probability = 0.6f };
        _storageMock.Setup(s => s.DownloadAsync(s3Path, It.IsAny<CancellationToken>()))
            .ReturnsAsync(downloadedBytes);
        _classificationServiceMock
            .Setup(s => s.ClassifyAsync(It.IsAny<ImageData>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(expected);

        var result = await _appService.ClassifyFromS3Async(s3Path);

        Assert.Equal(expected, result);
        _storageMock.Verify(s => s.DownloadAsync(s3Path, It.IsAny<CancellationToken>()), Times.Once);
    }

    [Fact]
    public async Task ClassifyFromS3Async_WithoutStorage_ThrowsException()
    {
        var service = new ClassificationAppService(_classificationServiceMock.Object, imageStorage: null);

        var ex = await Assert.ThrowsAsync<InterviewVision.Classification.Domain.Exceptions.InferenceException>(
            () => service.ClassifyFromS3Async("s3://bucket/key"));
        Assert.Contains("S3 storage", ex.Message);
    }

    [Fact]
    public async Task ClassifyFromS3Async_PassesCancellationTokenToDownload()
    {
        using var cts = new CancellationTokenSource();
        _storageMock.Setup(s => s.DownloadAsync("s3://b/k", cts.Token))
            .ReturnsAsync(new byte[] { 1 });
        _classificationServiceMock
            .Setup(s => s.ClassifyAsync(It.IsAny<ImageData>(), cts.Token))
            .ReturnsAsync(new InferenceResult());

        await _appService.ClassifyFromS3Async("s3://b/k", cts.Token);

        _storageMock.Verify(s => s.DownloadAsync("s3://b/k", cts.Token), Times.Once);
    }
}
