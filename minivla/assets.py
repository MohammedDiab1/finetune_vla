"""
Fetch the Franka Emika Panda model used by the demo.

The model (MJCF description and meshes) comes from Google DeepMind's MuJoCo Menagerie:
https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda  (Apache-2.0)

It is downloaded once into minivla/assets/franka_emika_panda/ and reused afterwards.

    python -m minivla.assets        # download now (the demo also does this on first run)
"""

import os
import re
import urllib.request

BASE = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda/"
ROOT = os.path.join(os.path.dirname(__file__), "assets", "franka_emika_panda")


def _get(rel):
    dst = os.path.join(ROOT, rel)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    with urllib.request.urlopen(BASE + rel, timeout=60) as r, open(tmp, "wb") as f:
        f.write(r.read())
    os.replace(tmp, dst)
    return dst


def ensure_panda(verbose=True):
    """Download panda.xml and every mesh it references, if not already present. Returns the path of panda.xml."""
    xml = _get("panda.xml")
    meshes = sorted(set(re.findall(r'file="([^"]+)"', open(xml).read())))
    missing = [m for m in meshes if not os.path.exists(os.path.join(ROOT, "assets", m))]
    if missing and verbose:
        print(f"Downloading the Franka Panda model from MuJoCo Menagerie ({len(missing)} mesh files)...")
    for m in missing:
        _get("assets/" + m)
    _get("LICENSE")
    return xml


if __name__ == "__main__":
    print(ensure_panda())
