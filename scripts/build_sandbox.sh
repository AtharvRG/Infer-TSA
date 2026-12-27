#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${DOCKER_IMAGE:-infertsa-sandbox:latest}"
echo "Building Docker sandbox image: ${IMAGE_NAME}..."
docker build -t "${IMAGE_NAME}" -f Dockerfile .
echo "Sandbox image built successfully: ${IMAGE_NAME}"
