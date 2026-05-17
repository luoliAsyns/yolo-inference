#!/bin/bash
# Test classification via gRPC (run in WSL Ubuntu)
#
# One-time grpcurl install:
#   curl -sSL "https://github.com/fullstorydev/grpcurl/releases/download/v1.9.1/grpcurl_1.9.1_linux_x86_64.tar.gz" | tar xz -C /tmp
#   sudo mv /tmp/grpcurl /usr/local/bin/
#
# Usage:
#   ./test_classify_grpc.sh
#   ./test_classify_grpc.sh -i /path/to/image.jpg -h 172.25.128.1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${SCRIPT_DIR}/../models/meta_image.jpg"
GRPC_PORT=25001
GRPC_HOST=""

# Parse args
while getopts "i:p:h:" opt; do
    case "$opt" in
        i) IMAGE="$OPTARG" ;;
        p) GRPC_PORT="$OPTARG" ;;
        h) GRPC_HOST="$OPTARG" ;;
    esac
done

# Auto-detect Windows host IP from WSL
if [ -z "$GRPC_HOST" ]; then
    # WSL2: host is reachable at the nameserver or via /etc/resolv.conf
    GRPC_HOST=$(grep nameserver /etc/resolv.conf 2>/dev/null | awk '{print $2}' | head -1)
    if [ -z "$GRPC_HOST" ]; then
        echo "ERROR: Cannot detect Windows host IP. Use -h <host_ip>"
        echo "  In Windows CMD, run: ipconfig | findstr /i 'vEthernet.*WSL'"
        exit 1
    fi
    echo "Auto-detected Windows host: $GRPC_HOST"
fi

if [ ! -f "$IMAGE" ]; then
    echo "ERROR: Image not found: $IMAGE"
    exit 1
fi

if ! command -v grpcurl &>/dev/null; then
    echo "Installing grpcurl..."
    TMP_DIR=$(mktemp -d)
    curl -sSL "https://github.com/fullstorydev/grpcurl/releases/download/v1.9.1/grpcurl_1.9.1_linux_x86_64.tar.gz" | tar xz -C "$TMP_DIR"
    sudo mv "$TMP_DIR/grpcurl" /usr/local/bin/
    rm -rf "$TMP_DIR"
    echo "grpcurl installed"
fi

PROTO_DIR="${SCRIPT_DIR}/../proto"
PROTO_FILE="${PROTO_DIR}/classification.proto"
TARGET="${GRPC_HOST}:${GRPC_PORT}"
SERVICE="classification.ClassificationService/Classify"

echo "Image: $IMAGE ($(stat -c%s "$IMAGE") bytes)"
echo "Target: $TARGET"

BASE64=$(base64 -w0 "$IMAGE")
PAYLOAD="{\"image_data\":\"${BASE64}\"}"

grpcurl -plaintext \
    -import-path "$PROTO_DIR" \
    -proto "$PROTO_FILE" \
    -d "$PAYLOAD" \
    "$TARGET" "$SERVICE"
