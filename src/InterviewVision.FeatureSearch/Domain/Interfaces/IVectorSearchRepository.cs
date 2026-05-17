using InterviewVision.FeatureSearch.Domain.Entities;
using InterviewVision.FeatureSearch.Domain.ValueObjects;

namespace InterviewVision.FeatureSearch.Domain.Interfaces;

public interface IVectorSearchRepository
{
    Task<IReadOnlyList<SearchResult>> SearchAsync(FeatureVector vector, FeatureSearchQuery query, CancellationToken ct = default);
}
