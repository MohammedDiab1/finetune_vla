# Runs the MuJoCo fine-tuning demo on CPU. No GPU needed.
#
#   docker build -t finetune-vla .
#   docker run --rm finetune-vla
#
# Keep the pretrained model between runs (skips the pretraining step next time):
#   docker run --rm -v "$(pwd)/minivla/checkpoints:/app/minivla/checkpoints" finetune-vla
FROM python:3.11-slim-bookworm

# MuJoCo renders the camera image off-screen. These are Mesa's software OpenGL/EGL libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libgles2 libgl1-mesa-dri libglx-mesa0 \
    && rm -rf /var/lib/apt/lists/*

ENV MUJOCO_GL=egl \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only PyTorch first (much smaller than the default build), then the rest.
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY . .

# Fetch the Franka Panda model (MuJoCo Menagerie, Apache-2.0) into the image, so runs need no network.
RUN python -m minivla.assets

CMD ["python", "-m", "minivla.finetune_demo"]
