using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using SharpDX.Direct3D9;

namespace InterviewVision.Segmentation.Services;

/// <summary>
/// D3D9-based renderer for GPU presentation via D3DImage.
/// </summary>
public sealed class D3DRenderer : IDisposable
{
    private Direct3DEx? _d3d9;
    private DeviceEx? _device;
    private Surface? _renderTarget;
    private Surface? _staging;
    private D3DImage? _d3dImage;
    private int _width;
    private int _height;
    private bool _disposed;
    private bool _initFailed; // prevent retry loops that leak memory

    public int Width => _width;
    public int Height => _height;
    public bool IsInitialized => _device is not null && _staging is not null && _renderTarget is not null;
    public bool HasFailed => _initFailed;

    public void Initialize(int width, int height)
    {
        if (IsInitialized && _width == width && _height == height)
            return;

        if (_initFailed)
            return; // never retry — prevents 20GB leak from repeated failures

        CleanupDeviceResources();
        _width = width;
        _height = height;

        try
        {
            _d3d9 = new Direct3DEx();

            var pp = new PresentParameters
            {
                Windowed = true,
                SwapEffect = SwapEffect.Discard,
                BackBufferFormat = Format.A8R8G8B8,
                BackBufferWidth = width,
                BackBufferHeight = height,
                PresentationInterval = PresentInterval.Immediate,
            };

            _device = new DeviceEx(_d3d9, 0, DeviceType.Hardware, IntPtr.Zero,
                CreateFlags.HardwareVertexProcessing | CreateFlags.FpuPreserve, pp);

            _renderTarget = Surface.CreateRenderTarget(_device, width, height,
                Format.A8R8G8B8, MultisampleType.None, 0, true);

            _staging = Surface.CreateOffscreenPlain(_device, width, height,
                Format.A8R8G8B8, Pool.SystemMemory);

            Debug.WriteLine($"D3DRenderer initialized: {width}x{height}");
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"D3DRenderer init failed: {ex.Message}");
            _initFailed = true;
            CleanupDeviceResources();
            _d3d9?.Dispose();
            _d3d9 = null;
        }
    }

    public void SetD3DImage(D3DImage d3dImage)
    {
        _d3dImage = d3dImage;
        if (_renderTarget is null) return;

        try
        {
            _d3dImage.Lock();
            _d3dImage.SetBackBuffer(D3DResourceType.IDirect3DSurface9,
                _renderTarget.NativePointer);
            _d3dImage.Unlock();
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"D3DRenderer SetBackBuffer failed: {ex.Message}");
            _initFailed = true;
            CleanupDeviceResources();
        }
    }

    public unsafe void UploadAndPresent(IntPtr bgraData, int stride)
    {
        if (!IsInitialized) return;

        try
        {
            var lockedRect = _staging!.LockRectangle(LockFlags.None);
            byte* src = (byte*)bgraData;
            byte* dst = (byte*)lockedRect.DataPointer;
            int rowBytes = _width * 4;

            if (stride == lockedRect.Pitch && stride == rowBytes)
            {
                Buffer.MemoryCopy(src, dst, rowBytes * _height, rowBytes * _height);
            }
            else
            {
                for (int y = 0; y < _height; y++)
                {
                    Buffer.MemoryCopy(
                        src + y * stride,
                        dst + y * lockedRect.Pitch,
                        rowBytes, rowBytes);
                }
            }
            _staging.UnlockRectangle();

            _device!.UpdateSurface(_staging, _renderTarget);

            _d3dImage?.Lock();
            _d3dImage?.AddDirtyRect(new Int32Rect(0, 0, _width, _height));
            _d3dImage?.Unlock();
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"D3DRenderer upload failed: {ex.Message}");
            _initFailed = true;
            CleanupDeviceResources();
        }
    }

    private void CleanupDeviceResources()
    {
        _staging?.Dispose();
        _staging = null;
        _renderTarget?.Dispose();
        _renderTarget = null;
        _device?.Dispose();
        _device = null;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        CleanupDeviceResources();
        _d3d9?.Dispose();
        _d3d9 = null;
    }
}
