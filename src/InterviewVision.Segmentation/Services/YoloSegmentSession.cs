using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System.Buffers;
using System.Collections.Generic;
using System.IO;

namespace InterviewVision.Segmentation.Services;

/// <summary>
/// YOLOv8-seg ONNX inference session.
/// Preprocessing: CPU Cv2.Resize (fast native) + single-pass BGR→RGB CHW + /255.
/// Inference: CUDA.
/// </summary>
public sealed class YoloSegmentSession : IDisposable
{
    private readonly string _modelPath;
    private readonly string _provider;
    private readonly int _deviceId;
    private readonly int _imgsz;
    private readonly ILogger<YoloSegmentSession>? _logger;

    private InferenceSession? _yoloSession;
    private readonly SemaphoreSlim _lock = new(1, 1);

    // Reusable tensor buffer
    private readonly float[] _tensorBuf = new float[3 * 640 * 640];
    private readonly float[] _detBuf = new float[116 * 8400];
    private readonly float[] _protoBuf = new float[32 * 160 * 160];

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

    // ===================================================================
    // Preprocess (CPU: Cv2.Resize + single-pass BGR→RGB CHW + /255)
    // ===================================================================

    public (DenseTensor<float> Tensor, float Ratio, int PadX, int PadY)
        Preprocess(Mat frame)
    {
        float ratio = Math.Min((float)_imgsz / frame.Width, (float)_imgsz / frame.Height);
        int newW = (int)(frame.Width * ratio);
        int newH = (int)(frame.Height * ratio);
        int padY = (_imgsz - newH) / 2;
        int padX = (_imgsz - newW) / 2;
        int sz = _imgsz;

        // Fast native CPU resize to letterbox dimensions
        using var resized = new Mat();
        Cv2.Resize(frame, resized, new Size(newW, newH));

        // Fill entire buffer with pad value (114/255 = gray)
        const float padVal = 114f / 255f;
        const float inv255 = 1f / 255f;
        new Span<float>(_tensorBuf).Fill(padVal);

        // Single pass: BGR→RGB CHW + /255 (only the resized region)
        unsafe
        {
            byte* src = (byte*)resized.DataPointer;
            int srcStep = (int)resized.Step();
            int planeSize = sz * sz;

            for (int y = 0; y < newH; y++)
            {
                int sIdx = y * srcStep;
                int dRow = padY + y;
                int rOff = dRow * sz + padX;            // ch 0 (R)
                int gOff = planeSize + rOff;             // ch 1 (G)
                int bOff = 2 * planeSize + rOff;         // ch 2 (B)

                for (int x = 0; x < newW; x++)
                {
                    int s = sIdx + x * 3;
                    _tensorBuf[rOff + x] = src[s + 2] * inv255;  // BGR[2] → R
                    _tensorBuf[gOff + x] = src[s + 1] * inv255;  // BGR[1] → G
                    _tensorBuf[bOff + x] = src[s + 0] * inv255;  // BGR[0] → B
                }
            }
        }

        var tensor = new DenseTensor<float>(new Memory<float>(_tensorBuf), new[] { 1, 3, sz, sz });
        return (tensor, ratio, padX, padY);
    }

    // ===================================================================
    // YOLO inference (CUDA)
    // ===================================================================

    public (float[] DetData, int NumAnchors, float[] ProtoData, int ProtoW)
        RunYolo(DenseTensor<float> input)
    {
        var session = GetYoloSession();
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("images", input),
        };
        using var results = session.Run(inputs);
        var detOut = results[0].AsTensor<float>();
        var protoOut = results[1].AsTensor<float>();
        return (detOut.ToArray(), (int)detOut.Dimensions[2],
                protoOut.ToArray(), (int)protoOut.Dimensions[3]);
    }

    // ===================================================================
    // Warmup
    // ===================================================================

    public async Task WarmupAsync(CancellationToken ct = default)
    {
        var session = await GetYoloSessionAsync(ct);
        var dummy = new DenseTensor<float>(
            new float[3 * _imgsz * _imgsz], new[] { 1, 3, _imgsz, _imgsz });
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("images", dummy),
        };
        session.Run(inputs);
        _logger?.LogInformation("YOLO warmup complete");
    }

    // ===================================================================
    // Session
    // ===================================================================

    private InferenceSession GetYoloSession()
    {
        if (_yoloSession is not null) return _yoloSession;
        var path = Path.GetFullPath(_modelPath);
        _yoloSession = CreateSession(path);
        _logger?.LogInformation("YOLO ONNX session ready: {Path}", path);
        return _yoloSession;
    }

    private async Task<InferenceSession> GetYoloSessionAsync(CancellationToken ct)
    {
        if (_yoloSession is not null) return _yoloSession;
        await _lock.WaitAsync(ct);
        try
        {
            if (_yoloSession is not null) return _yoloSession;
            var path = Path.GetFullPath(_modelPath);
            _yoloSession = CreateSession(path);
            _logger?.LogInformation("YOLO ONNX session ready: {Path}", path);
            return _yoloSession;
        }
        finally { _lock.Release(); }
    }

    private InferenceSession CreateSession(string modelPath)
    {
        var opts = new SessionOptions();
        ConfigureProvider(opts);
        return new InferenceSession(modelPath, opts);
    }

    private void ConfigureProvider(SessionOptions opts)
    {
        switch (_provider.ToLowerInvariant())
        {
            case "tensorrt":
                TryTensorRt(opts);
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

            var trtOpts = new OrtTensorRTProviderOptions();
            trtOpts.UpdateOptions(new Dictionary<string, string>
            {
                { "trt_fp16_enable", "1" },
                { "trt_engine_cache_enable", "1" },
                { "trt_engine_cache_path", cachePath },
            });
            opts.AppendExecutionProvider_Tensorrt(trtOpts);
            UsedProvider = "TensorRT";
            _logger?.LogInformation("Using TensorRT EP (device {Device}), cache={Path}", _deviceId, cachePath);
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

    public void Dispose()
    {
        _yoloSession?.Dispose();
        _lock.Dispose();
    }
}
