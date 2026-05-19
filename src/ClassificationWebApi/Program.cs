using FastEndpoints;
using ClassificationWebApi.Grpc;
using SAS.Common.Middleware;
using SAS.Engines.Inference.Infrastructure;
using SAS.Engines.Inference.Domain.Interfaces;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddFastEndpoints();
builder.Services.AddGrpc();
builder.Services.AddClassificationServices(builder.Configuration);

var app = builder.Build();

// Warmup ONNX runtime with meta image before accepting requests
var backend = app.Services.GetRequiredService<IInferenceBackend>();
await backend.WarmupAsync();

app.UseMiddleware<ExceptionHandlingMiddleware>();
app.UseFastEndpoints();
app.MapGrpcService<ClassificationGrpcService>();

app.Run();
