using InterviewVision.Common.Base;

namespace InterviewVision.Classification.Domain.Exceptions;

public class InferenceException : DomainException
{
    public InferenceException(string message, int code = -1) : base(message, code) { }
}
