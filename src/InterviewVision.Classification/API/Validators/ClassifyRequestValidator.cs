using FastEndpoints;
using FluentValidation;
using InterviewVision.Classification.API.Endpoints;

namespace InterviewVision.Classification.API.Validators;

public class ClassifyS3RequestValidator : Validator<ClassifyS3Request>
{
    public ClassifyS3RequestValidator()
    {
        RuleFor(x => x.S3Path)
            .NotEmpty().WithMessage("s3_path is required");
    }
}

public class ClassifyBase64RequestValidator : Validator<ClassifyBase64Request>
{
    public ClassifyBase64RequestValidator()
    {
        RuleFor(x => x.ImageBase64)
            .NotEmpty().WithMessage("image_base64 is required");
    }
}
