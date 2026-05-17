<#
.SYNOPSIS
    Test classification via HTTP (S3 path).
    POSTs an S3 path to the REST endpoint. The server downloads
    the image from S3 and classifies it.
.PARAMETER S3Path
    S3 path in format s3://bucket/key. Defaults to a sample path.
.PARAMETER Port
    HTTP port. Defaults to 5000.
.EXAMPLE
    .\test_classify_s3.ps1
    .\test_classify_s3.ps1 -S3Path "s3://my-images/photo.jpg"
#>
param(
    [string]$S3Path = "s3://classification/meta_image.jpg",
    [int]$Port = 25000
)

$ErrorActionPreference = "Stop"

$body = @{ s3Path = $S3Path } | ConvertTo-Json
$uri = "http://localhost:$Port/api/inference/s3"

Write-Host "POST $uri" -ForegroundColor Cyan
Write-Host "S3 path: $S3Path" -ForegroundColor Gray

try {
    $result = Invoke-RestMethod -Uri $uri -Method Post -Body $body -ContentType "application/json"
    $result | ConvertTo-Json -Depth 3
} catch {
    Write-Host "Request failed: $_" -ForegroundColor Red
    Write-Host "(This is expected if S3 is not configured or the bucket is unreachable)" -ForegroundColor DarkYellow
}
