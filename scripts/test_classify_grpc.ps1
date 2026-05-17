<#
.SYNOPSIS
    Test classification via gRPC using grpcurl.
.NOTES
    Requires grpcurl: https://github.com/fullstorydev/grpcurl
    Install: scoop install grpcurl
.EXAMPLE
    .\test_classify_grpc.ps1
    .\test_classify_grpc.ps1 -ImagePath "C:\my_photo.jpg" -GrpcPort 25001
#>
param(
    [string]$ImagePath = (Join-Path $PSScriptRoot "..\models\meta_image.jpg"),
    [int]$GrpcPort = 25001,
    [string]$GrpcHost = "localhost"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ImagePath)) {
    Write-Error "Image not found: $ImagePath"
    exit 1
}

# Check for grpcurl (PS 5.1 compatible)
$grpcurl = $null
try {
    $cmd = Get-Command grpcurl -ErrorAction Stop
    $grpcurl = $cmd.Source
} catch {
    Write-Error "grpcurl not found. Install it:"
    Write-Error "  scoop install grpcurl"
    Write-Error "  OR: go install github.com/fullstorydev/grpcurl/cmd/grpcurl@latest"
    exit 1
}

$protoDir = Join-Path $PSScriptRoot "..\proto"
$protoFile = Join-Path $protoDir "classification.proto"

Write-Host "Encoding: $ImagePath" -ForegroundColor Cyan
$bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $ImagePath))
$base64 = [System.Convert]::ToBase64String($bytes)

$payload = "{ `"image_data`": `"$base64`" }"

$target = "${GrpcHost}:${GrpcPort}"
$service = "classification.ClassificationService/Classify"

Write-Host "gRPC $target/$service" -ForegroundColor Cyan
Write-Host "Image size: $($bytes.Length) bytes" -ForegroundColor Gray

& $grpcurl -plaintext `
    -import-path $protoDir `
    -proto $protoFile `
    -d $payload `
    $target $service
