using System.Globalization;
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
            SELECT id, image_path, metadata, embedding <=> @queryVec::vector AS distance
            FROM {query.TableName}
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> @queryVec::vector
            LIMIT @topN";

        await using var cmd = new NpgsqlCommand(sql, conn);
        cmd.Parameters.AddWithValue("queryVec", ToVectorLiteral(vector.Values));
        cmd.Parameters.AddWithValue("topN", query.TopN);

        var results = new List<SearchResult>();
        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct))
        {
            results.Add(new SearchResult
            {
                Id = reader.GetInt32(0),
                ImagePath = reader.IsDBNull(1) ? string.Empty : reader.GetString(1),
                MetadataJson = reader.IsDBNull(2) ? "{}" : reader.GetString(2),
                Distance = (float)reader.GetDouble(3)
            });
        }

        _logger.LogInformation("pgvector search: table={Table}, topN={TopN}, found={Count}",
            query.TableName, query.TopN, results.Count);

        return results;
    }

    public async Task InsertAsync(
        string tableName, float[] embedding, string imagePath, string? metadataJson = null, CancellationToken ct = default)
    {
        await using var conn = new NpgsqlConnection(_connectionString);
        await conn.OpenAsync(ct);

        var sql = $@"
            INSERT INTO {tableName} (image_path, embedding, metadata)
            VALUES (@imagePath, @embedding::vector, @metadata::jsonb)";

        await using var cmd = new NpgsqlCommand(sql, conn);
        cmd.Parameters.AddWithValue("imagePath", imagePath);
        cmd.Parameters.AddWithValue("embedding", ToVectorLiteral(embedding));
        cmd.Parameters.AddWithValue("metadata", metadataJson ?? "{}");
        await cmd.ExecuteNonQueryAsync(ct);

        _logger.LogInformation("pgvector insert: table={Table}, path={Path}",
            tableName, imagePath);
    }

    private static string ToVectorLiteral(float[] values)
    {
        return "[" + string.Join(",", values.Select(v => v.ToString(CultureInfo.InvariantCulture))) + "]";
    }
}
