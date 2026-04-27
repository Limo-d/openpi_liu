#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-/new_world/cockatiel/miniconda3/envs/openpi_liu}"
STAGING_DIR="${ROOT_DIR}/.docker-build/openpi_liu"
IMAGE_NAME="${IMAGE_NAME:-openpi:openpi_liu}"
DOCKERFILE="${ROOT_DIR}/scripts/docker/openpi_full_env.Dockerfile"

if [[ ! -d "${ENV_PREFIX}" ]]; then
    echo "Conda env not found: ${ENV_PREFIX}" >&2
    exit 1
fi

mkdir -p "${ROOT_DIR}/.docker-build"
rm -rf "${STAGING_DIR}"
mkdir -p "${STAGING_DIR}"

echo "Staging conda env from ${ENV_PREFIX} to ${STAGING_DIR}"
rsync -a --delete "${ENV_PREFIX}/" "${STAGING_DIR}/"

echo "Building image ${IMAGE_NAME}"
docker build \
    -f "${DOCKERFILE}" \
    -t "${IMAGE_NAME}" \
    "${ROOT_DIR}"

echo "Image built: ${IMAGE_NAME}"
echo "Run with: docker run --rm -it --gpus all ${IMAGE_NAME}"
