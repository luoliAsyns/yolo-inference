# Build stage — Debian SDK needed for Grpc.Tools protoc (glibc)
FROM mcr.microsoft.com/dotnet/sdk:8.0 AS build
WORKDIR /src

# Copy solution and project files
COPY InterviewVision.sln ./
COPY src/SAS.Common/SAS.Common.csproj src/SAS.Common/
COPY src/SAS.Engines.Imaging/SAS.Engines.Imaging.csproj src/SAS.Engines.Imaging/
COPY src/SAS.Engines.Inference/SAS.Engines.Inference.csproj src/SAS.Engines.Inference/
COPY src/ClassificationWebApi/ClassificationWebApi.csproj src/ClassificationWebApi/

# Copy all source code
COPY src/ ./src/
COPY proto/ ./proto/

# Publish (restore + build in one step for correct RID native asset resolution)
WORKDIR /src/src/ClassificationWebApi
RUN dotnet publish -c Release -o /app -r linux-x64 --self-contained true

# Replace CPU-only libonnxruntime.so with GPU version.
# NuGet Microsoft.ML.OnnxRuntime v1.19.2 ships CPU-only .so for linux-x64.
# The GPU release from GitHub includes CUDA + TensorRT EPs.
RUN curl -fsSL \
    https://github.com/microsoft/onnxruntime/releases/download/v1.19.2/onnxruntime-linux-x64-gpu-1.19.2.tgz \
    -o /tmp/ort-gpu.tgz && \
    tar xzf /tmp/ort-gpu.tgz -C /tmp && \
    cp /tmp/onnxruntime-linux-x64-gpu-1.19.2/lib/libonnxruntime.so* /app/ && \
    cp /tmp/onnxruntime-linux-x64-gpu-1.19.2/lib/libonnxruntime_providers_*.so /app/ && \
    rm -rf /tmp/ort-gpu.tgz /tmp/onnxruntime-linux-x64-gpu-1.19.2

# Runtime stage
FROM mcr.microsoft.com/dotnet/aspnet:8.0 AS runtime
WORKDIR /app

# Install SkiaSharp deps + NVIDIA CUDA 12 / cuDNN 9 / TensorRT 10 runtime libs
RUN apt-get update && \
    apt-get install -y --no-install-recommends wget ca-certificates && \
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb && \
    dpkg -i /tmp/cuda-keyring.deb && \
    rm /tmp/cuda-keyring.deb && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        cuda-libraries-12-6 \
        libcudnn9-cuda-12 \
        libnvinfer10 libnvinfer-plugin10 libnvonnxparsers10 \
        libfontconfig1 libfreetype6 && \
    rm -rf /var/lib/apt/lists/* /tmp/*

# Create non-root user and directories
RUN useradd -m appuser && \
    mkdir -p /app/models /app/engines && \
    chown -R appuser:appuser /app

VOLUME ["/app/models"]
VOLUME ["/app/engines"]

COPY --from=build /app ./

ENV Inference__Provider=cpu
ENV Inference__OnnxModelPath=/app/models/resnet50_binary.onnx
ENV Inference__MetaImagePath=/app/models/meta_image.jpg
ENV ASPNETCORE_URLS=http://+:8080

EXPOSE 8080

USER appuser
ENTRYPOINT ["./ClassificationWebApi"]
