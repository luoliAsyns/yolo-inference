using InterviewVision.Classification.Domain.Interfaces;
using InterviewVision.Classification.Domain.Services;
using InterviewVision.Classification.Application.Services;
using InterviewVision.Common.Extensions;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace InterviewVision.Classification.Infrastructure;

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
