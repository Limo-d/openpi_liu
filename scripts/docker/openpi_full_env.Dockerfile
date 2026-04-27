FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04@sha256:2d913b09e6be8387e1a10976933642c73c840c0b735f0bf3c28d97fc9bc422e0

SHELL ["/bin/bash", "-lc"]

ARG ENV_STAGING_DIR=.docker-build/openpi_liu

ENV OPENPI_ROOT=/new_world/cockatiel/openpi_liu/openpi
ENV OPENPI_ENV=/new_world/cockatiel/miniconda3/envs/openpi_liu
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    bash \
    ffmpeg \
    git \
    git-lfs \
    vim \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 && \
    rm -rf /var/lib/apt/lists/*

RUN mkdir -p /new_world/cockatiel/miniconda3/envs /new_world/cockatiel/openpi_liu

# Copy the prebuilt conda environment into the same absolute path it was created
# under on the host to avoid relocation issues from hard-coded prefixes.
COPY ${ENV_STAGING_DIR}/ ${OPENPI_ENV}/

# Copy the repository contents into the image rather than mounting them at runtime.
COPY . ${OPENPI_ROOT}/

WORKDIR ${OPENPI_ROOT}

ENV PATH=${OPENPI_ENV}/bin:${PATH}
ENV CONDA_DEFAULT_ENV=openpi_liu
ENV CONDA_PREFIX=${OPENPI_ENV}
ENV PYTHONNOUSERSITE=1

RUN git lfs install --system && \
    python -c "import sys; print(sys.executable)"
CMD ["/bin/bash"]
