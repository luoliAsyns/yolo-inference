using FluentValidation.TestHelper;
using InterviewVision.Classification.API.Endpoints;
using InterviewVision.Classification.API.Validators;
using Xunit;

namespace InterviewVision.Classification.Tests.API.Validators;

public class ClassifyRequestValidatorTests
{
    [Fact]
    public void ClassifyS3RequestValidator_WithEmptyS3Path_HasError()
    {
        var validator = new ClassifyS3RequestValidator();
        var model = new ClassifyS3Request { S3Path = "" };

        var result = validator.TestValidate(model);

        result.ShouldHaveValidationErrorFor(x => x.S3Path);
    }

    [Fact]
    public void ClassifyS3RequestValidator_WithNullS3Path_HasError()
    {
        var validator = new ClassifyS3RequestValidator();
        var model = new ClassifyS3Request { S3Path = null! };

        var result = validator.TestValidate(model);

        result.ShouldHaveValidationErrorFor(x => x.S3Path);
    }

    [Fact]
    public void ClassifyS3RequestValidator_WithValidS3Path_Passes()
    {
        var validator = new ClassifyS3RequestValidator();
        var model = new ClassifyS3Request { S3Path = "s3://bucket/key" };

        var result = validator.TestValidate(model);

        result.ShouldNotHaveValidationErrorFor(x => x.S3Path);
    }

    [Fact]
    public void ClassifyBase64RequestValidator_WithEmptyBase64_HasError()
    {
        var validator = new ClassifyBase64RequestValidator();
        var model = new ClassifyBase64Request { ImageBase64 = "" };

        var result = validator.TestValidate(model);

        result.ShouldHaveValidationErrorFor(x => x.ImageBase64);
    }

    [Fact]
    public void ClassifyBase64RequestValidator_WithValidBase64_Passes()
    {
        var validator = new ClassifyBase64RequestValidator();
        var model = new ClassifyBase64Request { ImageBase64 = "dGVzdA==" };

        var result = validator.TestValidate(model);

        result.ShouldNotHaveValidationErrorFor(x => x.ImageBase64);
    }
}
