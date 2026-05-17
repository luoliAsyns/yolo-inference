namespace InterviewVision.Classification.Application.DTOs;

public class ClassifyResponse
{
    public int Index { get; set; }
    public float Prob { get; set; }
    public IReadOnlyList<ClassScore> Scores { get; set; } = Array.Empty<ClassScore>();
}

public class ClassScore
{
    public int Index { get; set; }
    public float Probability { get; set; }
}
