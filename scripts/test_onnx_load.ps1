<#
.SYNOPSIS
    Minimal test: loads the ONNX model directly to isolate crashes.
#>

$ErrorActionPreference = "Stop"
$bin = "E:\Code\repos\Interview-Vision\src\InterviewVision.Classification\bin\Debug\net8.0"
$model = "E:\Code\repos\Interview-Vision\models\resnet50_binary.onnx"

$code = @"
using System;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

try
{
    Console.WriteLine("ONNX Runtime version: " + Microsoft.ML.OnnxRuntime.NativeMethods.OrtVersion());

    Console.WriteLine("Loading model: $model");
    var opts = new SessionOptions();
    opts.AppendExecutionProvider_CPU();
    Console.WriteLine("SessionOptions created with CPU EP");

    Console.WriteLine("Creating InferenceSession...");
    using var session = new InferenceSession(@"$model", opts);
    Console.WriteLine("OK! Inputs: " + string.Join(", ", session.InputMetadata.Keys));
    Console.WriteLine("Outputs: " + string.Join(", ", session.OutputMetadata.Keys));

    // Run a dummy inference
    var data = new float[1 * 3 * 224 * 224];
    new Random(42).NextBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
    var tensor = new DenseTensor<float>(data, new[] { 1, 3, 224, 224 });
    var inputs = new System.Collections.Generic.List<NamedOnnxValue>
    {
        NamedOnnxValue.CreateFromTensor("input", tensor)
    };
    using var results = session.Run(inputs);
    var output = results.First().AsTensor<float>();
    Console.WriteLine("Inference OK! Output shape: [" + string.Join(", ", output.Dimensions) + "]");
    Console.WriteLine("First 5 scores: " + string.Join(", ", output.ToArray().Take(5)));
}
catch (Exception ex)
{
    Console.WriteLine("FAILED: " + ex.ToString());
    Environment.Exit(1);
}
"@

Add-Type -Path "$bin\Microsoft.ML.OnnxRuntime.dll"
$asm = [System.Reflection.Assembly]::LoadFile("$bin\Microsoft.ML.OnnxRuntime.dll")
# Use the DLLs from the build output
$env:PATH = "$bin;$env:PATH"

# Actually, let's use dotnet-script or just run it inline
# Since Add-Type doesn't work well with complex scenarios, let's use a different approach
Write-Host "Running ONNX load test..." -ForegroundColor Cyan
Set-Location $bin
$result = dotnet exec InterviewVision.Common.dll 2>&1
Write-Host "Result: $result"
