import os
import sys

if sys.version_info < (3, 10):
    sys.exit(f"This demo needs Python 3.10 or newer, but it was started with Python {sys.version.split()[0]}.\n"
             "Run ./setup.sh, which finds a suitable Python and installs everything, then ./run.sh.")

# MuJoCo picks its rendering backend when it is first imported. On Linux, default to EGL so the
# camera can render without a display (this is also what the Docker image uses).
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
