<#
.SYNOPSIS
    Test classification via HTTP (base64 image).
.EXAMPLE
    .\test_classify_base64.ps1
    .\test_classify_base64.ps1 -ImagePath "C:\my_photo.jpg"
#>
param(
    [string]$ImagePath = (Join-Path $PSScriptRoot "..\models\meta_image.jpg"),
    [string]$Server = "localhost:8080"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ImagePath)) {
    Write-Error "Image not found: $ImagePath"
    exit 1
}

Write-Host "Encoding: $ImagePath" -ForegroundColor Cyan
$bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $ImagePath))
$base64 = [System.Convert]::ToBase64String($bytes)

$body = "{ `"imageBase64`": `"$base64`" }"
$uri = "http://$Server/api/inference/base64"

Write-Host "POST $uri" -ForegroundColor Cyan
Write-Host "Image size: $($bytes.Length) bytes" -ForegroundColor Gray

$result = Invoke-RestMethod -Uri $uri -Method Post -Body $body -ContentType "application/json"
$result | ConvertTo-Json -Depth 3
