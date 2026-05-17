namespace InterviewVision.Common.Base;

public class DomainException : Exception
{
    public int Code { get; }

    public DomainException(string message, int code = -1) : base(message)
    {
        Code = code;
    }
}
