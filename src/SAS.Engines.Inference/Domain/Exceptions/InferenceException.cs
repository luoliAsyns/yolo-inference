using SAS.Common.Base;

namespace SAS.Engines.Inference.Domain.Exceptions;

public class InferenceException : DomainException
{
    public InferenceException(string message, int code = -1) : base(message, code) { }
}
