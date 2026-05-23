using InterviewVision.Segmentation.Services;
using InterviewVision.Segmentation.Models;
using Microsoft.Extensions.Configuration;
using OpenCvSharp;
using SAS.Engines.Inference.Domain.Models;
using System.Buffers;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Window = System.Windows.Window;

namespace InterviewVision.Segmentation;

public partial class MainWindow : Window
{
    private const int CameraIndex = 0;
    private readonly int ImgSz;
    private readonly float Confidence;
    private readonly float IouThreshold;
    private readonly float MaskAlpha;
    private readonly string Provider;

    private readonly YoloSegmentSession _session;
    private readonly string[] _classNames = CocoNames;
    private VideoCapture? _cap;
    private D3DImage? _d3dImage;
    private D3DRenderer? _d3dRenderer;
    private bool _running;
    private Mat? _latestFrame;
    private readonly object _frameLock = new();
    private static readonly (byte R, byte G, byte B)[] Palette = GeneratePalette(40);

    public MainWindow()
    {
        InitializeComponent();

        var config = new ConfigurationBuilder()
            .SetBasePath(AppDomain.CurrentDomain.BaseDirectory)
            .AddJsonFile("appsettings.json", optional: true, reloadOnChange: false)
            .Build();

        // Bind Inference section to existing options class from SAS.Engines.Inference
        var infOpts = new InferenceBackendOptions();
        config.GetSection(InferenceBackendOptions.SectionName).Bind(infOpts);
        Provider = infOpts.Provider;
        ImgSz = infOpts.InputWidth; // reuse field for imgsz

        // Read Segmentation-specific settings
        var segSection = config.GetSection("Segmentation");
        if (segSection.Exists())
        {
            Confidence = segSection.GetValue<float>("Confidence", 0.25f);
            IouThreshold = segSection.GetValue<float>("IouThreshold", 0.45f);
            MaskAlpha = segSection.GetValue<float>("MaskAlpha", 0.4f);
        }
        else
        {
            Confidence = 0.25f;
            IouThreshold = 0.45f;
            MaskAlpha = 0.4f;
        }

        var modelPath = FindModel(infOpts.OnnxModelPath.Length > 0 ? infOpts.OnnxModelPath : "yolov8s-seg.onnx");
        if (modelPath is null)
        {
            MessageBox.Show("Cannot find yolov8s-seg.onnx.\n\n" +
                "1. Run:  cd python && python export_yolo_onnx.py\n" +
                "2. Copy yolov8s-seg.onnx next to the .exe or into the project folder.",
                "Model Missing", MessageBoxButton.OK, MessageBoxImage.Error);
            Loaded += (_, _) => Close();
            _session = null!;
            return;
        }
        _session = new YoloSegmentSession(modelPath, Provider, deviceId: infOpts.DeviceId, imgsz: ImgSz);
        StatusLabel.Text = $"Model: {Path.GetFileName(modelPath)} | Provider: {Provider}";
    }

    protected override async void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        if (_session is null) return;

        _cap = new VideoCapture(CameraIndex);
        if (!_cap.IsOpened())
        {
            MessageBox.Show($"Cannot open camera {CameraIndex}", "Error");
            Close();
            return;
        }
        _cap.Set(VideoCaptureProperties.FourCC,
                  VideoWriter.FourCC('M', 'J', 'P', 'G'));
        _cap.Set(VideoCaptureProperties.Fps, 240);
        _cap.Set(VideoCaptureProperties.BufferSize, 1);

        StatusLabel.Text += " | Warming up...";
        await _session.WarmupAsync();
        StatusLabel.Text = $"Provider: {_session.UsedProvider} | Ready";

        _running = true;
        new Thread(CameraLoop) { IsBackground = true }.Start();
        new Thread(InferenceLoop) { IsBackground = true }.Start();
    }

    // ============================================================== CAMERA

    private void CameraLoop()
    {
        while (_running)
        {
            using var frame = new Mat();
            if (!_cap!.Read(frame) || frame.Empty()) continue;
            lock (_frameLock)
            {
                _latestFrame?.Dispose();
                _latestFrame = frame.Clone();
            }
        }
    }

    // ============================================================== INFERENCE (background)

    private void InferenceLoop()
    {
        var fpsQueue = new Queue<double>(30);
        var sw = new Stopwatch();
        var swPre = new Stopwatch();
        var swYolo = new Stopwatch();
        var swPost = new Stopwatch();
        var swRender = new Stopwatch();
        var ringPre = new RingBuffer(30);
        var ringYolo = new RingBuffer(30);
        var ringPost = new RingBuffer(30);
        var ringRender = new RingBuffer(30);

        while (_running)
        {
            Mat frame;
            lock (_frameLock)
            {
                if (_latestFrame is null) { Thread.Sleep(1); continue; }
                frame = _latestFrame;
                _latestFrame = null;
            }

            sw.Restart();

            // [1] Preprocess (ONNX GPU: Resize+Pad+BGR→RGB+Norm + CPU: byte→float copy)
            swPre.Restart();
            var (tensor, ratio, padX, padY) = _session.Preprocess(frame);
            swPre.Stop();

            // [2] YOLO inference (CUDA)
            swYolo.Restart();
            var (detData, numAnchors, protoData, protoW) = _session.RunYolo(tensor);
            swYolo.Stop();

            int protoH = protoW; // 160

            // [3] Postprocess (CPU: Decode + NMS + DecodeMask)
            swPost.Restart();
            var detections = YoloPostProcessor.Decode(detData, numAnchors, ratio, padX, padY, Confidence, IouThreshold);

            int w = frame.Width, h = frame.Height;
            var masks = new List<(byte[] Mask, int Bx, int By, int Bw, int Bh, int ClassId)>(detections.Count);
            foreach (var d in detections)
            {
                int bx = Math.Max(0, (int)d.X1), by = Math.Max(0, (int)d.Y1);
                int bw = Math.Min((int)(d.X2 - d.X1), w - bx);
                int bh = Math.Min((int)(d.Y2 - d.Y1), h - by);
                if (bw <= 0 || bh <= 0) continue;
                var m = YoloPostProcessor.DecodeMask(d, protoData, protoH, protoW, bw, bh, ratio, padX, padY, ImgSz);
                masks.Add((m, bx, by, bw, bh, d.ClassId));
            }
            swPost.Stop();

            double msTotal = sw.Elapsed.TotalMilliseconds;
            double msPre = swPre.Elapsed.TotalMilliseconds;
            double msYolo = swYolo.Elapsed.TotalMilliseconds;
            double msPost = swPost.Elapsed.TotalMilliseconds;
            ringPre.Add(msPre);
            ringYolo.Add(msYolo);
            ringPost.Add(msPost);

            fpsQueue.Enqueue(1000.0 / (msTotal > 0 ? msTotal : 1));
            while (fpsQueue.Count > 30) fpsQueue.Dequeue();
            double fps = fpsQueue.Average();

            // UI thread: render (synchronous Invoke)
            swRender.Restart();
            Dispatcher.Invoke(() =>
            {
                RenderFrame(frame, detections, masks);
                swRender.Stop();
                ringRender.Add(swRender.Elapsed.TotalMilliseconds);
                FpsLabel.Text = $"{fps,5:0.0} FPS | total {ringPre.Avg+ringYolo.Avg+ringPost.Avg+ringRender.Avg:0.0}ms";
                StatusLabel.Text = $"pre:{ringPre.Avg,4:0.0} yolo:{ringYolo.Avg,4:0.0} post:{ringPost.Avg,4:0.0} rndr:{ringRender.Avg,4:0.0} ms | {detections.Count} det";
            });

            // Return rented mask arrays to pool (safe — Invoke is synchronous)
            foreach (var (mask, _, _, _, _, _) in masks)
                ArrayPool<byte>.Shared.Return(mask);

            frame.Dispose();
        }
    }

    // ============================================================== RENDER (UI thread only)

    private unsafe void RenderFrame(Mat frame,
                                     List<Detection> detections,
                                     List<(byte[] Mask, int Bx, int By, int Bw, int Bh, int ClassId)> masks)
    {
        int w = frame.Width, h = frame.Height;

        // Lazily initialize D3DImage + D3DRenderer (must be on UI thread)
        if (_d3dImage is null)
        {
            _d3dImage = new D3DImage();
            Display.Source = _d3dImage;
            _d3dRenderer = new D3DRenderer();
            _d3dRenderer.Initialize(w, h);
            _d3dRenderer.SetD3DImage(_d3dImage);
        }
        else if (_d3dRenderer is not null && (_d3dRenderer.Width != w || _d3dRenderer.Height != h))
        {
            _d3dRenderer.Initialize(w, h);
            _d3dRenderer.SetD3DImage(_d3dImage);
        }

        int bufSize = w * h * 4;
        byte[] bgra = ArrayPool<byte>.Shared.Rent(bufSize);
        try
        {
            fixed (byte* dst = bgra)
            {
                byte* src = (byte*)frame.DataPointer;
                int srcStep = (int)frame.Step();
                int stride = w * 4;

                // 1. BGR→BGRA
                for (int y = 0; y < h; y++)
                {
                    byte* s = src + y * srcStep;
                    byte* d = dst + y * stride;
                    for (int x = 0; x < w; x++)
                    {
                        int sx = x * 3;
                        int dx = x * 4;
                        d[dx + 0] = s[sx + 0];
                        d[dx + 1] = s[sx + 1];
                        d[dx + 2] = s[sx + 2];
                        d[dx + 3] = 255;
                    }
                }

                // 2. Draw masks + boxes
                foreach (var (mask, bx, by, bw, bh, classId) in masks)
                {
                    var (cr, cg, cb) = Palette[classId % Palette.Length];

                    for (int my = 0; my < bh; my++)
                    {
                        int imgY = by + my;
                        if ((uint)imgY >= (uint)h) continue;
                        byte* row = dst + imgY * stride;
                        int pxBase = bx * 4;
                        for (int mx = 0; mx < bw; mx++)
                        {
                            byte m = mask[my * bw + mx];
                            if (m < 128) continue;
                            float a = MaskAlpha * (m / 255f);
                            float ia = 1f - a;
                            int px = pxBase + mx * 4;
                            row[px + 0] = (byte)(cb * a + row[px + 0] * ia);
                            row[px + 1] = (byte)(cg * a + row[px + 1] * ia);
                            row[px + 2] = (byte)(cr * a + row[px + 2] * ia);
                        }
                    }

                    DrawRect((IntPtr)dst, stride, bx, by, bw, bh, cr, cg, cb, w, h);
                    DrawLabel((IntPtr)dst, stride, bx, Math.Max(0, by - 20),
                               $"{_classNames[classId]}", cr, cg, cb, w, h);
                }
            }

            // 3. Upload to GPU via D3D9 and present via D3DImage
            fixed (byte* bgraPtr = bgra)
            {
                _d3dRenderer?.UploadAndPresent((IntPtr)bgraPtr, w * 4);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(bgra);
        }
    }

    // ============================================================== DRAW (static)

    private static unsafe void DrawRect(IntPtr buf, int stride,
                                         int x, int y, int w, int h,
                                         byte r, byte g, byte b, int iw, int ih)
    {
        int t = Math.Max(2, iw / 400);
        byte* dst = (byte*)buf;
        for (int ti = 0; ti < t; ti++)
        {
            int x0 = Math.Clamp(x + ti, 0, iw - 1);
            int y0 = Math.Clamp(y + ti, 0, ih - 1);
            int x1 = Math.Clamp(x + w - ti - 1, 0, iw - 1);
            int y1 = Math.Clamp(y + h - ti - 1, 0, ih - 1);
            for (int dx = x0; dx <= x1; dx++)
            {
                if ((uint)y0 < (uint)ih) { byte* p = dst + y0 * stride + dx * 4; p[0] = b; p[1] = g; p[2] = r; }
                if ((uint)y1 < (uint)ih) { byte* p = dst + y1 * stride + dx * 4; p[0] = b; p[1] = g; p[2] = r; }
            }
            for (int dy = y0; dy <= y1; dy++)
            {
                if ((uint)dy < (uint)ih)
                {
                    byte* pL = dst + dy * stride + x0 * 4; pL[0] = b; pL[1] = g; pL[2] = r;
                    byte* pR = dst + dy * stride + x1 * 4; pR[0] = b; pR[1] = g; pR[2] = r;
                }
            }
        }
    }

    private static unsafe void DrawLabel(IntPtr buf, int stride,
                                          int x, int y, string text,
                                          byte r, byte g, byte b, int iw, int ih)
    {
        int lw = text.Length * 9 + 4, lh = 18;
        int lx = Math.Clamp(x, 0, iw - lw);
        int ly = Math.Clamp(y, 0, ih - lh);
        byte* dst = (byte*)buf;
        for (int dy = 0; dy < lh; dy++)
        {
            byte* row = dst + (ly + dy) * stride + lx * 4;
            for (int dx = 0; dx < lw; dx++, row += 4)
            {
                row[0] = b; row[1] = g; row[2] = r;
            }
        }
    }

    // ============================================================== LIFECYCLE

    protected override void OnClosing(System.ComponentModel.CancelEventArgs e)
    {
        _running = false;
        _session?.Dispose();
        _d3dRenderer?.Dispose();
        _cap?.Release();
        _cap?.Dispose();
        lock (_frameLock) { _latestFrame?.Dispose(); _latestFrame = null; }
        base.OnClosing(e);
    }

    // ============================================================== HELPERS

    private static string? FindModel(string name)
    {
        var dirs = new[] {
            AppDomain.CurrentDomain.BaseDirectory,
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", ".."),
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "..", "..", "models"),
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "..", "..", "python"),
        };
        foreach (var d in dirs)
        {
            try
            {
                var full = Path.GetFullPath(Path.Combine(d, name));
                if (File.Exists(full)) return full;
            }
            catch { }
        }
        return null;
    }

    private static readonly string[] CocoNames =
    [
        "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
        "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
        "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
        "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
        "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
        "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
        "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
        "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
        "remote","keyboard","cell phone","microwave","oven","toaster","sink",
        "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
    ];

    private static (byte R, byte G, byte B)[] GeneratePalette(int n)
    {
        var pal = new (byte R, byte G, byte B)[n];
        for (int i = 0; i < n; i++)
        {
            float hue = i * 360f / n;
            float c = 0.7f, x = c * (1 - Math.Abs((hue / 60f) % 2 - 1)), m = 0.2f;
            float rf, gf, bf;
            if (hue < 60) (rf, gf, bf) = (c, x, 0);
            else if (hue < 120) (rf, gf, bf) = (x, c, 0);
            else if (hue < 180) (rf, gf, bf) = (0, c, x);
            else if (hue < 240) (rf, gf, bf) = (0, x, c);
            else if (hue < 300) (rf, gf, bf) = (x, 0, c);
            else (rf, gf, bf) = (c, 0, x);
            pal[i] = ((byte)((rf + m) * 255), (byte)((gf + m) * 255), (byte)((bf + m) * 255));
        }
        return pal;
    }
}
