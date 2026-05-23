using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System.IO;

namespace InterviewVision.Segmentation.Services;

/// <summary>
/// Manages an ONNX Runtime InferenceSession for YOLOv8-seg.
/// Follows the same CUDA / TensorRT / CPU provider pattern as
/// SAS.Engines.Inference.Infrastructure.Inference.OnnxInferenceBackend.
/// </summary>
public sealed class YoloSegmentSession : IDisposable
{
    private readonly string _modelPath;
    private readonly string _provider;
    private readonly int _deviceId;
    private readonly int _imgsz;
    private readonly ILogger<YoloSegmentSession>? _logger;
    private InferenceSession? _session;
    private readonly SemaphoreSlim _lock = new(1, 1);

    public int ImgSz => _imgsz;
    public string UsedProvider { get; private set; } = "unknown";

    public YoloSegmentSession(string modelPath,
                              string provider = "cuda",
                              int deviceId = 0,
                              int imgsz = 640,
                              ILogger<YoloSegmentSession>? logger = null)
    {
        _modelPath = modelPath;
        _provider = provider;
        _deviceId = deviceId;
        _imgsz = imgsz;
        _logger = logger;
    }

    // ---------------------------------------------------------- PUBLIC API

    /// <summary>
    /// Preprocess a BGR frame → letterbox-resized CHW tensor (1, 3, H, W),
    /// also returning the scale ratio and padding so bboxes can be mapped
    /// back to original image coords.
    /// </summary>
    public (DenseTensor<float> Tensor, float Ratio, int PadX, int PadY)
        Preprocess(Mat frame)
    {
        float r = Math.Min((float)_imgsz / frame.Width, (float)_imgsz / frame.Height);
        int newW = (int)(frame.Width * r);
        int newH = (int)(frame.Height * r);
        int padX = (_imgsz - newW) / 2;
        int padY = (_imgsz - newH) / 2;

        using var resized = new Mat();
        Cv2.Resize(frame, resized, new Size(newW, newH));

        int h = _imgsz;
        var data = new float[3 * h * h];
        const float padVal = 114f / 255f;
        const float inv255 = 1f / 255f;
        Array.Fill(data, padVal);

        unsafe
        {
            byte* src = (byte*)resized.DataPointer;
            int srcStep = (int)resized.Step();

            for (int y = 0; y < newH; y++)
            {
                int sIdx = y * srcStep;
                int rOff = (0 * h + padY + y) * h + padX;
                int gOff = (1 * h + padY + y) * h + padX;
                int bOff = (2 * h + padY + y) * h + padX;

                for (int x = 0; x < newW; x++)
                {
                    int s = sIdx + x * 3;
                    data[rOff + x] = src[s + 2] * inv255;
                    data[gOff + x] = src[s + 1] * inv255;
                    data[bOff + x] = src[s + 0] * inv255;
                }
            }
        }

        var tensor = new DenseTensor<float>(data, new[] { 1, 3, h, h });
        return (tensor, r, padX, padY);
    }

    /// <summary>
    /// Run the ONNX model. Returns managed copies of the detection-head and prototype tensors.
    /// output0: [1, 116, 8400]  — boxes + class scores + mask coeffs (anchors = 8400)
    /// output1: [1, 32, 160, 160] — mask prototypes (protoH=160, protoW=160)
    /// </summary>
    public async Task<(float[] DetData, int NumAnchors, float[] ProtoData, int ProtoH, int ProtoW)>
        RunAsync(DenseTensor<float> input, CancellationToken ct = default)
    {
        var session = await GetSessionAsync(ct);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("images", input)
        };

        using var results = session.Run(inputs);
        var detOut = results[0].AsTensor<float>();
        var proto = results[1].AsTensor<float>();
        // Copy to managed arrays before native memory is freed by 'using' disposal
        return (
            detOut.ToArray(),
            (int)detOut.Dimensions[2],
            proto.ToArray(),
            (int)proto.Dimensions[2],
            (int)proto.Dimensions[3]
        );
    }

    // ---------------------------------------------------------- SESSION

    private async Task<InferenceSession> GetSessionAsync(CancellationToken ct)
    {
        if (_session is not null) return _session;

        await _lock.WaitAsync(ct);
        try
        {
            if (_session is not null) return _session;

            var path = Path.GetFullPath(_modelPath);
            _logger?.LogInformation("Loading ONNX model: {Path}", path);
            var opts = new SessionOptions();
            ConfigureProvider(opts);
            _session = new InferenceSession(path, opts);
            _logger?.LogInformation("ONNX session ready. Inputs: {In}, Outputs: {Out}",
                string.Join(",", _session.InputMetadata.Keys),
                string.Join(",", _session.OutputMetadata.Keys));
            return _session;
        }
        finally
        {
            _lock.Release();
        }
    }

    private void ConfigureProvider(SessionOptions opts)
    {
        var p = _provider.ToLowerInvariant();
        _logger?.LogInformation("Configuring execution provider: {Provider}", p);

        switch (p)
        {
            case "tensorrt":
                TryTensorRt(opts);
                break;
            case "cuda":
                TryCuda(opts);
                break;
            default:
                TryCuda(opts);
                break;
        }
    }

    private void TryTensorRt(SessionOptions opts)
    {
        try
        {
            var cachePath = Path.GetFullPath("engines/");
            Directory.CreateDirectory(cachePath);
            Environment.SetEnvironmentVariable("ORT_TENSORRT_FP16_ENABLE", "1");
            Environment.SetEnvironmentVariable("ORT_TENSORRT_ENGINE_CACHE_ENABLE", "1");
            Environment.SetEnvironmentVariable("ORT_TENSORRT_ENGINE_CACHE_PATH", cachePath);
            opts.AppendExecutionProvider_Tensorrt(_deviceId);
            UsedProvider = "TensorRT";
            _logger?.LogInformation("Using TensorRT EP (device {Device})", _deviceId);
        }
        catch (Exception ex)
        {
            _logger?.LogWarning(ex, "TensorRT unavailable, falling back to CUDA");
            TryCuda(opts);
        }
    }

    private void TryCuda(SessionOptions opts)
    {
        try
        {
            opts.AppendExecutionProvider_CUDA(_deviceId);
            UsedProvider = "CUDA";
            _logger?.LogInformation("Using CUDA EP (device {Device})", _deviceId);
        }
        catch (Exception ex)
        {
            _logger?.LogWarning(ex, "CUDA unavailable, falling back to CPU");
            opts.AppendExecutionProvider_CPU();
            UsedProvider = "CPU (CUDA failed)";
        }
    }

    /// <summary>
    /// Run a dummy inference to warm up the GPU / build TensorRT engines.
    /// </summary>
    public async Task WarmupAsync(CancellationToken ct = default)
    {
        var data = new float[3 * _imgsz * _imgsz];
        Array.Fill(data, 114f / 255f);
        var dummy = new DenseTensor<float>(data, [1, 3, _imgsz, _imgsz]);
        await RunAsync(dummy, ct);
        _logger?.LogInformation("YOLO warmup complete");
    }

    public void Dispose()
    {
        _session?.Dispose();
        _lock.Dispose();
    }
}
