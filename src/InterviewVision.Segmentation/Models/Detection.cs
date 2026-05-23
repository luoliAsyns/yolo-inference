namespace InterviewVision.Segmentation.Models;

public sealed class Detection
{
    public float X1, Y1, X2, Y2;
    public int ClassId;
    public float Confidence;
    public float[] MaskCoeffs = []; // 32 raw coefficients from detection head
}
