namespace InterviewVision.FeatureSearch.Application.DTOs;

public class FeatureSearchResponse
{
    public IReadOnlyList<SearchResultDto> Results { get; set; } = Array.Empty<SearchResultDto>();
    public int TotalResults { get; set; }
}

public class SearchResultDto
{
    public int Id { get; set; }
    public float Distance { get; set; }
    public string MetadataJson { get; set; } = "{}";
}
