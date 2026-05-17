using Grpc.Core;
using InterviewVision.Classification.Application.Services;
using InterviewVision.Classification.Grpc;

namespace InterviewVision.Classification.API.Grpc;

public class ClassificationGrpcService : ClassificationService.ClassificationServiceBase
{
    private readonly ClassificationAppService _appService;

    public ClassificationGrpcService(ClassificationAppService appService)
    {
        _appService = appService;
    }

    public override async Task<ClassificationResponse> Classify(ClassificationRequest request, ServerCallContext context)
    {
        try
        {
            var result = await _appService.ClassifyFromBytesAsync(
                request.ImageData.ToByteArray(), context.CancellationToken);

            return new ClassificationResponse
            {
                ClassIndex = result.ClassIndex,
                Probability = result.Probability,
                Ok = true,
                Msg = "success",
                Code = 0
            };
        }
        catch (Exception ex)
        {
            return new ClassificationResponse
            {
                Ok = false,
                Msg = ex.Message,
                Code = -1
            };
        }
    }
}
