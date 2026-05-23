namespace InterviewVision.Segmentation.Models;

public sealed class RingBuffer
{
    private readonly double[] _buf;
    private int _pos;
    private int _count;

    public RingBuffer(int capacity) => _buf = new double[capacity];

    public void Add(double value)
    {
        _buf[_pos] = value;
        _pos = (_pos + 1) % _buf.Length;
        if (_count < _buf.Length) _count++;
    }

    public double Avg
    {
        get
        {
            if (_count == 0) return 0;
            double sum = 0;
            for (int i = 0; i < _count; i++) sum += _buf[i];
            return sum / _count;
        }
    }
}
