using System.Text.RegularExpressions;

namespace InterviewVision.FeatureSearch.Domain.ValueObjects;

public sealed class FeatureSearchQuery
{
    private static readonly Regex TableNamePattern = new(@"^[a-zA-Z_][a-zA-Z0-9_]*$", RegexOptions.Compiled);

    public string TableName { get; }
    public int TopN { get; }
    public bool IncludeSelf { get; }

    public FeatureSearchQuery(string tableName, int topN = 10, bool includeSelf = false)
    {
        if (string.IsNullOrWhiteSpace(tableName))
            throw new ArgumentException("Table name must not be empty");
        if (!TableNamePattern.IsMatch(tableName))
            throw new ArgumentException($"Invalid table name: {tableName}");
        if (topN < 1 || topN > 1000)
            throw new ArgumentException("top_n must be between 1 and 1000");

        TableName = tableName;
        TopN = topN;
        IncludeSelf = includeSelf;
    }
}
