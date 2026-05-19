using SAS.Engines.Inference.Domain.Interfaces;
using SAS.Engines.Inference.Domain.Models;
using SAS.Engines.Inference.Infrastructure.Inference;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace SAS.Engines.Inference.Infrastructure.Extensions;

public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddOnnxInference(this IServiceCollection services, IConfiguration configuration)
    {
        services.Configure<InferenceBackendOptions>(configuration.GetSection(InferenceBackendOptions.SectionName));
        services.AddSingleton<IInferenceBackend, OnnxInferenceBackend>();
        return services;
    }
}
