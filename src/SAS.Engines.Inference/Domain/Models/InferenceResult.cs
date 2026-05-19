namespace SAS.Engines.Inference.Domain.Models;

public class InferenceResult
{
    public int ClassIndex { get; set; }
    public float Probability { get; set; }
    public float[] RawScores { get; set; } = Array.Empty<float>();
}
