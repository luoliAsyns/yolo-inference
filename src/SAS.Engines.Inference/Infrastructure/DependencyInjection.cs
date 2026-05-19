using SAS.Engines.Inference.Domain.Interfaces;
using SAS.Engines.Inference.Domain.Services;
using SAS.Engines.Inference.Application.Services;
using SAS.Engines.Inference.Infrastructure.Extensions;
using SAS.Common.Extensions;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace SAS.Engines.Inference.Infrastructure;

public static class DependencyInjection
{
    public static IServiceCollection AddClassificationServices(this IServiceCollection services, IConfiguration configuration)
    {
        services.AddOnnxInference(configuration);
        services.AddS3Storage(configuration);

        services.AddSingleton<IClassificationService, ClassificationDomainService>();
        services.AddSingleton<ClassificationAppService>();

        return services;
    }
}
