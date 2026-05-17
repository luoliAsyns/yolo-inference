using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Xunit;

namespace InterviewVision.Classification.Tests;

public class OnnxIntegrationTests
{
    private static readonly string ModelPath = Path.Combine(
        AppContext.BaseDirectory,
        "..", "..", "..", "..", "..", "models", "resnet50_binary.onnx");

    [Fact]
    public void LoadModel_NoCrash()
    {
        var fullPath = Path.GetFullPath(ModelPath);
        Assert.True(File.Exists(fullPath), $"Model not found: {fullPath}");

        using var opts = new SessionOptions();
        opts.AppendExecutionProvider_CPU();

        using var session = new InferenceSession(fullPath, opts);

        Assert.Contains("input", session.InputMetadata.Keys);
        Assert.Contains("output", session.OutputMetadata.Keys);
    }

    [Fact]
    public void RunInference_ReturnsValidScores()
    {
        var fullPath = Path.GetFullPath(ModelPath);
        using var opts = new SessionOptions();
        opts.AppendExecutionProvider_CPU();
        using var session = new InferenceSession(fullPath, opts);

        var data = new float[1 * 3 * 224 * 224];
        new Random(42).NextBytes(
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
        var tensor = new DenseTensor<float>(data, new[] { 1, 3, 224, 224 });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", tensor)
        };

        using var results = session.Run(inputs);
        var output = results.First(r => r.Name == "output").AsTensor<float>();

        Assert.Equal(10, output.Length);
    }
}
