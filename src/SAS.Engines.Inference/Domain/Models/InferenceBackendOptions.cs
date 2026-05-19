namespace SAS.Engines.Inference.Domain.Models;

public class InferenceBackendOptions
{
    public const string SectionName = "Inference";

    public string Provider { get; set; } = "cpu";
    public string OnnxModelPath { get; set; } = string.Empty;
    public int InputWidth { get; set; } = 224;
    public int InputHeight { get; set; } = 224;
    public string InputName { get; set; } = "input";
    public string OutputName { get; set; } = "output";
    public int FeatureDimension { get; set; } = 768;
    public int DeviceId { get; set; } = 0;
    public string? TensorRtEngineCache { get; set; }
    public bool TensorRtFp16 { get; set; } = true;
    public string? MetaImagePath { get; set; }
}
