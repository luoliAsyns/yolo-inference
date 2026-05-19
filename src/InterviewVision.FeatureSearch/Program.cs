using FastEndpoints;
using InterviewVision.FeatureSearch.API.Grpc;
using SAS.Common.Middleware;
using InterviewVision.FeatureSearch.Infrastructure;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddFastEndpoints();
builder.Services.AddGrpc();
builder.Services.AddFeatureSearchServices(builder.Configuration);

var app = builder.Build();

app.UseMiddleware<ExceptionHandlingMiddleware>();
app.UseFastEndpoints();
app.MapGrpcService<FeatureSearchGrpcService>();

app.Run();
