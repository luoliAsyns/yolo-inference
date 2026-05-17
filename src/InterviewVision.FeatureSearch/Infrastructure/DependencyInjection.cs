using InterviewVision.Common.Extensions;
using InterviewVision.Common.Interfaces;
using InterviewVision.Common.Onnx;
using InterviewVision.FeatureSearch.Domain.Interfaces;
using InterviewVision.FeatureSearch.Domain.Services;
using InterviewVision.FeatureSearch.Application.Services;
using InterviewVision.FeatureSearch.Infrastructure.Inference;
using InterviewVision.FeatureSearch.Infrastructure.Persistence;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace InterviewVision.FeatureSearch.Infrastructure;

public static class DependencyInjection
{
    public static IServiceCollection AddFeatureSearchServices(this IServiceCollection services, IConfiguration configuration)
    {
        // Inference
        services.Configure<Common.Models.InferenceBackendOptions>(
            configuration.GetSection(Common.Models.InferenceBackendOptions.SectionName));
        services.AddSingleton<IInferenceBackend, DinoV2OnnxBackend>();

        // S3 Storage
        services.AddS3Storage(configuration);

        // pgvector
        var connStr = configuration.GetConnectionString("PgVector")
                      ?? configuration["PgVector:ConnectionString"]
                      ?? "Host=localhost;Port=5432;Database=interview_vision;Username=postgres;Password=postgres";
        services.AddSingleton<IVectorSearchRepository>(sp =>
            new PgVectorRepository(connStr, sp.GetRequiredService<Microsoft.Extensions.Logging.ILogger<PgVectorRepository>>()));

        // Domain services
        services.AddSingleton<IFeatureExtractionService, FeatureExtractionDomainService>();

        // Application services
        services.AddSingleton<FeatureSearchAppService>();

        return services;
    }
}
