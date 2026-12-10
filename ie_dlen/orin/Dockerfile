# train_big700 CPU-mode image for the Jetson AGX Orin (aarch64).
# The repo's own Jetson logs (logs/polish.log) show the Orin's CUDA torch
# works from the HOST python3.12 too — for the fast GPU route you do not
# need this image at all: run_orin.sh gpu uses systemd-run + --cuda-frac
# on the host instead. This Dockerfile is the belt-and-braces CPU path.
#
# No pretrained weights anywhere; raw torch only; no f-strings.
FROM python:3.12-slim

RUN pip install --no-cache-dir torch==2.6.0

WORKDIR /app
# The repo is bind-mounted at runtime (-v .../NovelModel:/app), so no COPY.
ENV PYTHONPATH=/app
