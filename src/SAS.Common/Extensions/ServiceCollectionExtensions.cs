using SAS.Common.Interfaces;
using SAS.Common.Models;
using SAS.Common.Services;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace SAS.Common.Extensions;

public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddS3Storage(this IServiceCollection services, IConfiguration configuration)
    {
        services.Configure<S3Options>(configuration.GetSection(S3Options.SectionName));
        services.AddSingleton<IImageStorage, S3ImageStorage>();
        return services;
    }
}
