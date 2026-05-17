using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using InterviewVision.Common.Interfaces;
using InterviewVision.Common.Models;
using Microsoft.Extensions.Options;
using Microsoft.Extensions.Logging;
using SkiaSharp;

namespace InterviewVision.Common.Onnx;

public class OnnxInferenceBackend : IInferenceBackend, IDisposable
{
    protected readonly InferenceBackendOptions Options;
    protected readonly ILogger<OnnxInferenceBackend> Logger;
    private InferenceSession? _session;
    private readonly SemaphoreSlim _lock = new(1, 1);
    private readonly float[] _mean;
    private readonly float[] _std;

    public int OutputDimension => Options.FeatureDimension;

    public OnnxInferenceBackend(
        IOptions<InferenceBackendOptions> options,
        ILogger<OnnxInferenceBackend> logger,
        float[]? mean = null,
        float[]? std = null)
    {
        Options = options.Value;
        Logger = logger;
        _mean = mean ?? new[] { 0.485f, 0.456f, 0.406f };
        _std = std ?? new[] { 0.229f, 0.224f, 0.225f };
    }

    public async Task<float[]> RunAsync(byte[] imageBytes, CancellationToken ct = default)
    {
        var session = await GetSessionAsync();
        var tensor = Preprocess(imageBytes);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(Options.InputName, tensor)
        };

        using var results = session.Run(inputs);
        var output = results.First(r => r.Name == Options.OutputName).AsTensor<float>();
        return output.ToArray();
    }

    protected virtual DenseTensor<float> Preprocess(byte[] imageBytes)
    {
        using var skBitmap = SKBitmap.Decode(imageBytes);
        if (skBitmap == null)
            throw new InvalidOperationException("Failed to decode image");

        using var resized = skBitmap.Resize(
            new SKSizeI(Options.InputWidth, Options.InputHeight),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));

        if (resized == null)
            throw new InvalidOperationException("Failed to resize image");

        int c = 3, h = Options.InputHeight, w = Options.InputWidth;
        var data = new float[1 * c * h * w];

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                var pixel = resized.GetPixel(x, y);
                int baseIdx = y * w + x;
                data[baseIdx] = (pixel.Red / 255f - _mean[0]) / _std[0];
                data[h * w + baseIdx] = (pixel.Green / 255f - _mean[1]) / _std[1];
                data[2 * h * w + baseIdx] = (pixel.Blue / 255f - _mean[2]) / _std[2];
            }
        }

        return new DenseTensor<float>(data, new[] { 1, c, h, w });
    }

    private async Task<InferenceSession> GetSessionAsync()
    {
        if (_session != null) return _session;

        await _lock.WaitAsync();
        try
        {
            if (_session != null) return _session;

            var modelPath = Path.GetFullPath(Options.OnnxModelPath);
            Logger.LogInformation("Creating ONNX session for {Model}", modelPath);
            var opts = new SessionOptions();
            ConfigureSessionOptions(opts);
            _session = new InferenceSession(modelPath, opts);
            Logger.LogInformation("ONNX session created: {Model}, Inputs: {Inputs}, Outputs: {Outputs}",
                Options.OnnxModelPath,
                string.Join(", ", _session.InputMetadata.Keys),
                string.Join(", ", _session.OutputMetadata.Keys));
            return _session;
        }
        finally
        {
            _lock.Release();
        }
    }

    protected virtual void ConfigureSessionOptions(SessionOptions opts)
    {
        var provider = Options.Provider.ToLowerInvariant();
        Logger.LogInformation("Configuring ONNX execution provider: {Provider}", provider);

        switch (provider)
        {
            case "tensorrt":
                TryTensorRt(opts);
                break;
            case "cuda":
                TryCuda(opts);
                break;
            default:
                opts.AppendExecutionProvider_CPU();
                Logger.LogInformation("Using CPU EP");
                break;
        }
    }

    private void TryTensorRt(SessionOptions opts)
    {
        try
        {
            var cachePath = Path.GetFullPath(Options.TensorRtEngineCache ?? "engines/");
            Directory.CreateDirectory(cachePath);

            // ONNX Runtime TensorRT EP reads these env vars
            Environment.SetEnvironmentVariable("ORT_TENSORRT_FP16_ENABLE",
                Options.TensorRtFp16 ? "1" : "0");
            Environment.SetEnvironmentVariable("ORT_TENSORRT_ENGINE_CACHE_ENABLE", "1");
            Environment.SetEnvironmentVariable("ORT_TENSORRT_ENGINE_CACHE_PATH", cachePath);

            Logger.LogInformation("TensorRT: FP16={Fp16}, cache={Cache}",
                Options.TensorRtFp16, cachePath);

            opts.AppendExecutionProvider_Tensorrt(Options.DeviceId);
            Logger.LogInformation("Using TensorRT EP on device {Device}", Options.DeviceId);
        }
        catch (Exception ex)
        {
            Logger.LogWarning(ex,
                "TensorRT EP unavailable, falling back to CUDA.");
            TryCuda(opts);
        }
    }

    private void TryCuda(SessionOptions opts)
    {
        try
        {
            opts.AppendExecutionProvider_CUDA(Options.DeviceId);
            Logger.LogInformation("Using CUDA EP on device {Device}", Options.DeviceId);
        }
        catch (Exception ex)
        {
            Logger.LogWarning(ex,
                "CUDA EP unavailable. To use GPU: install CUDA Toolkit 12.x + cuDNN 9.x, " +
                "and use NuGet package Microsoft.ML.OnnxRuntime.Gpu. Falling back to CPU.");
            opts.AppendExecutionProvider_CPU();
        }
    }

    public async Task WarmupAsync(CancellationToken ct = default)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(Options.MetaImagePath))
            {
                Logger.LogWarning("MetaImagePath not configured, skipping ONNX warmup");
                return;
            }

            var metaPath = Path.GetFullPath(Options.MetaImagePath);
            if (!File.Exists(metaPath))
            {
                Logger.LogWarning("Meta image not found at {Path}, skipping ONNX warmup", metaPath);
                return;
            }

            Logger.LogInformation("Starting ONNX warmup with meta image: {Path}", metaPath);
            var imageBytes = await File.ReadAllBytesAsync(metaPath, ct);
            await RunAsync(imageBytes, ct);
            Logger.LogInformation("ONNX warmup completed successfully");
        }
        catch (Exception ex)
        {
            Logger.LogWarning(ex, "ONNX warmup failed (non-fatal): {Message}", ex.Message);
        }
    }

    public void Dispose()
    {
        _session?.Dispose();
        _lock.Dispose();
    }
}
