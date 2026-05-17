using System.Text.Json;
using InterviewVision.FeatureSearch.Domain.Entities;
using InterviewVision.FeatureSearch.Domain.Interfaces;
using InterviewVision.FeatureSearch.Domain.ValueObjects;
using Microsoft.Extensions.Logging;
using Npgsql;

namespace InterviewVision.FeatureSearch.Infrastructure.Persistence;

public class PgVectorRepository : IVectorSearchRepository
{
    private readonly string _connectionString;
    private readonly ILogger<PgVectorRepository> _logger;

    public PgVectorRepository(string connectionString, ILogger<PgVectorRepository> logger)
    {
        _connectionString = connectionString;
        _logger = logger;
    }

    public async Task<IReadOnlyList<SearchResult>> SearchAsync(
        FeatureVector vector, FeatureSearchQuery query, CancellationToken ct = default)
    {
        await using var conn = new NpgsqlConnection(_connectionString);
        await conn.OpenAsync(ct);

        var sql = $@"
            SELECT id, metadata, embedding <=> @queryVec AS distance
            FROM {query.TableName}
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> @queryVec
            LIMIT @topN";

        await using var cmd = new NpgsqlCommand(sql, conn);
        cmd.Parameters.AddWithValue("queryVec", vector.Values);
        cmd.Parameters.AddWithValue("topN", query.TopN);

        var results = new List<SearchResult>();
        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct))
        {
            results.Add(new SearchResult
            {
                Id = reader.GetInt32(0),
                MetadataJson = reader.IsDBNull(1) ? "{}" : reader.GetString(1),
                Distance = (float)reader.GetDouble(2)
            });
        }

        _logger.LogInformation("pgvector search: table={Table}, topN={TopN}, found={Count}",
            query.TableName, query.TopN, results.Count);

        return results;
    }
}
