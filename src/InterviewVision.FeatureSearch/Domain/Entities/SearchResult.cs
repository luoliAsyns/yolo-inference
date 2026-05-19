namespace InterviewVision.FeatureSearch.Domain.Entities;

public class SearchResult
{
    public int Id { get; set; }
    public float Distance { get; set; }
    public string ImagePath { get; set; } = string.Empty;
    public string MetadataJson { get; set; } = "{}";
}
