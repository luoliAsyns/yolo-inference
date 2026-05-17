namespace InterviewVision.Common.Models;

public class ApiResponse<T>
{
    public T? Data { get; set; }
    public string Msg { get; set; } = string.Empty;
    public int Code { get; set; }
    public bool Ok { get; set; }
}

public static class ApiResponse
{
    public static ApiResponse<T> Ok<T>(T data, string msg = "success")
        => new() { Data = data, Msg = msg, Code = 0, Ok = true };

    public static ApiResponse<T> Fail<T>(string msg, int code = -1)
        => new() { Data = default, Msg = msg, Code = code, Ok = false };
}
