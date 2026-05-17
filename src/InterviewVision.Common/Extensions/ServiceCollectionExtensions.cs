using InterviewVision.Common.Interfaces;
using InterviewVision.Common.Models;
using InterviewVision.Common.Onnx;
using InterviewVision.Common.Services;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace InterviewVision.Common.Extensions;

public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddS3Storage(this IServiceCollection services, IConfiguration configuration)
    {
        services.Configure<S3Options>(configuration.GetSection(S3Options.SectionName));
        services.AddSingleton<IImageStorage, S3ImageStorage>();
        return services;
    }

    public static IServiceCollection AddOnnxInference(this IServiceCollection services, IConfiguration configuration)
    {
        services.Configure<InferenceBackendOptions>(configuration.GetSection(InferenceBackendOptions.SectionName));
        services.AddSingleton<IInferenceBackend, OnnxInferenceBackend>();
        return services;
    }
}
