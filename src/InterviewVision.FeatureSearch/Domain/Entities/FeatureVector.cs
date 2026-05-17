namespace InterviewVision.FeatureSearch.Domain.Entities;

public class FeatureVector
{
    public float[] Values { get; }

    public FeatureVector(float[] values)
    {
        if (values == null || values.Length == 0)
            throw new ArgumentException("Feature vector must not be empty");
        Values = values;
    }
}
