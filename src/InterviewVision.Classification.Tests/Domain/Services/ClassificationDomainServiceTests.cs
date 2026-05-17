using InterviewVision.Classification.Domain.Interfaces;
using InterviewVision.Classification.Domain.Services;
using InterviewVision.Classification.Domain.ValueObjects;
using InterviewVision.Common.Interfaces;
using InterviewVision.Common.Models;
using Moq;
using Xunit;

namespace InterviewVision.Classification.Tests.Domain.Services;

public class ClassificationDomainServiceTests
{
    private readonly Mock<IInferenceBackend> _backendMock;
    private readonly ClassificationDomainService _service;

    public ClassificationDomainServiceTests()
    {
        _backendMock = new Mock<IInferenceBackend>();
        _service = new ClassificationDomainService(_backendMock.Object);
    }

    [Fact]
    public async Task ClassifyAsync_ReturnsHighestScoreIndex()
    {
        float[] scores = { 0.1f, 0.2f, 0.9f, 0.05f, 0.3f, 0.1f, 0.15f, 0.08f, 0.4f, 0.6f };
        _backendMock.Setup(b => b.RunAsync(It.IsAny<byte[]>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(scores);

        var result = await _service.ClassifyAsync(new ImageData(new byte[] { 1, 2, 3 }));

        Assert.Equal(2, result.ClassIndex);
        Assert.Equal(0.9f, result.Probability);
        Assert.Equal(scores, result.RawScores);
    }

    [Fact]
    public async Task ClassifyAsync_WithSingleClass_ReturnsIndexZero()
    {
        float[] scores = { 0.5f };
        _backendMock.Setup(b => b.RunAsync(It.IsAny<byte[]>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(scores);

        var result = await _service.ClassifyAsync(new ImageData(new byte[] { 1 }));

        Assert.Equal(0, result.ClassIndex);
        Assert.Equal(0.5f, result.Probability);
    }

    [Fact]
    public async Task ClassifyAsync_PassesCancellationToken()
    {
        using var cts = new CancellationTokenSource();
        _backendMock.Setup(b => b.RunAsync(It.IsAny<byte[]>(), cts.Token))
            .ReturnsAsync(new float[] { 0.5f, 0.5f });

        await _service.ClassifyAsync(new ImageData(new byte[] { 1 }), cts.Token);

        _backendMock.Verify(b => b.RunAsync(It.IsAny<byte[]>(), cts.Token), Times.Once);
    }

    [Fact]
    public async Task ClassifyAsync_PassesCorrectImageBytes()
    {
        var bytes = new byte[] { 0xFF, 0xD8, 0xFF };
        byte[]? capturedBytes = null;
        _backendMock.Setup(b => b.RunAsync(It.IsAny<byte[]>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new float[] { 0.3f, 0.7f })
            .Callback<byte[], CancellationToken>((b, _) => capturedBytes = b);

        await _service.ClassifyAsync(new ImageData(bytes));

        Assert.Equal(bytes, capturedBytes);
    }
}
