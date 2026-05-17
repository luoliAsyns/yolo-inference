using FastEndpoints;
using FluentValidation;
using InterviewVision.FeatureSearch.API.Endpoints;

namespace InterviewVision.FeatureSearch.API.Validators;

public class FeatureSearchS3RequestValidator : Validator<FeatureSearchS3Request>
{
    public FeatureSearchS3RequestValidator()
    {
        RuleFor(x => x.S3Path)
            .NotEmpty().WithMessage("s3_path is required");
        RuleFor(x => x.TableName)
            .NotEmpty().WithMessage("table_name is required")
            .Matches(@"^[a-zA-Z_][a-zA-Z0-9_]*$").WithMessage("table_name contains invalid characters");
        RuleFor(x => x.TopN)
            .InclusiveBetween(1, 1000).WithMessage("top_n must be between 1 and 1000");
    }
}

public class FeatureSearchBase64RequestValidator : Validator<FeatureSearchBase64Request>
{
    public FeatureSearchBase64RequestValidator()
    {
        RuleFor(x => x.ImageBase64)
            .NotEmpty().WithMessage("image_base64 is required");
        RuleFor(x => x.TableName)
            .NotEmpty().WithMessage("table_name is required")
            .Matches(@"^[a-zA-Z_][a-zA-Z0-9_]*$").WithMessage("table_name contains invalid characters");
        RuleFor(x => x.TopN)
            .InclusiveBetween(1, 1000).WithMessage("top_n must be between 1 and 1000");
    }
}
