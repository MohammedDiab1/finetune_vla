"""
Watch the policies drive the Franka Panda in MuJoCo as it tries to pick up the box.

    python -m minivla.watch                    # open MuJoCo's viewer window (needs a screen)
    python -m minivla.watch --record out.mp4   # no screen (Docker, a server): save a video instead

It plays the same test scenes three times:
    1. setup A, the pretrained policy               (the arm the model was trained on)
    2. setup B, the same pretrained policy          (the same arm, mounted on the other side)
    3. setup B, the policy after fine-tuning        (the recipe chosen with --strategy)

It uses the models saved by `python -m minivla.finetune_demo`, so run that first.

On macOS, MuJoCo's viewer must be started with mjpython (installed with MuJoCo):
    mjpython -m minivla.watch
"""

import argparse
import copy
import os
import sys
import time

from minivla import env as sim          # sets up rendering before MuJoCo is imported
from minivla import model as mv

import mujoco
import numpy as np
import torch

from recipes.strategies import apply_strategy

HERE = os.path.dirname(__file__)
CKPT_DIR = os.path.join(HERE, "checkpoints")
SCENES = [2000, 2001, 2002]
PHASES = [
    ("1 / 3   Setup A, pretrained policy", "the arm the model was trained on", "base", "A"),
    ("2 / 3   Setup B, same pretrained policy", "the same arm, mounted on the other side", "base", "B"),
    ("3 / 3   Setup B, after fine-tuning", "fine-tuned on 50 demos from setup B", "tuned", "B"),
]


def has_display():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def load_policies(strategy):
    path = os.path.join(CKPT_DIR, "pretrained_robot_A.pt")
    tuned_path = os.path.join(CKPT_DIR, f"finetuned_{strategy}.pt")
    if not (os.path.exists(path) and os.path.exists(tuned_path)):
        sys.exit(f"Saved models not found in {CKPT_DIR}. Run `python -m minivla.finetune_demo` first.")
    base = mv.MiniVLA()
    base.load_state_dict(torch.load(path)["model"])
    saved = torch.load(tuned_path)
    tuned = apply_strategy(copy.deepcopy(base), strategy, backbone_prefixes=mv.BACKBONE_PREFIXES,
                           head_prefixes=mv.HEAD_PREFIXES, lora_targets=mv.LORA_TARGETS, lora_rank=saved.get("lora_rank", 8))
    tuned.load_state_dict(saved["model"])
    return {"base": base.eval(), "tuned": tuned.eval()}


def set_camera(cam):
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.5, 0.0, 0.34]
    cam.distance, cam.azimuth, cam.elevation = 2.05, 90, -18


@torch.no_grad()
def play(policy, env, on_step, max_chunks=24):
    """Run one episode closed-loop, calling on_step() after every physics step. Returns True if the box was lifted."""
    for _ in range(max_chunks):
        chunk = policy(env.image().unsqueeze(0), torch.tensor([0]), env.state().unsqueeze(0))[0].numpy()
        if env.run_chunk(chunk, on_step) is False:
            return None
        if env.success():
            return True
    return False


def view(policies, slow):
    import mujoco.viewer
    print("Opening the MuJoCo viewer. Close the window to stop.")
    for title, sub, which, setup in PHASES:
        env = sim.ReachEnv(setup)
        try:
            handle = mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
        except RuntimeError as e:
            if sys.platform == "darwin":
                sys.exit("On macOS, start the viewer with mjpython:  mjpython -m minivla.watch")
            raise
        with handle as v:
            set_camera(v.cam)
            print(f"\n{title}  ({sub})")
            for k, seed in enumerate(SCENES):
                env.reset(np.random.default_rng(seed))
                dt = env.model.opt.timestep * slow
                def tick():
                    if not v.is_running():
                        return False
                    if hasattr(v, "set_texts"):
                        v.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, title, f"scene {k + 1} of 3   box lifted {env.lift() * 100:4.1f} cm"))
                    v.sync()
                    time.sleep(dt)
                result = play(policies[which], env, tick)
                if result is None:
                    return
                print(f"  scene {k + 1}: {'picked up the box' if result else 'failed'}")
                t_end = time.time() + 1.0
                while v.is_running() and time.time() < t_end:
                    v.sync(); time.sleep(0.02)
            if not v.is_running():
                return


def record(policies, path, width=960, height=540, fps=30, every=8):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont
    font = lambda s: ImageFont.load_default(size=s)
    writer = imageio_ffmpeg.write_frames(path, (width, height), fps=fps, codec="libx264", pix_fmt_out="yuv420p", quality=8, macro_block_size=2)
    writer.send(None)
    cam = mujoco.MjvCamera()
    set_camera(cam)
    print(f"Recording the policies to {path} ...")
    for title, sub, which, setup in PHASES:
        env = sim.ReachEnv(setup)                                  # exactly the simulation the tests use
        vis = sim.ReachEnv(setup, offscreen=max(width, height))    # a copy that only draws the video frames
        renderer = mujoco.Renderer(vis.model, height, width)
        table = mujoco.mj_name2id(vis.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        vis.model.geom_rgba[table] = [0.16, 0.16, 0.16, 1]           # lighter table for people; the policy's camera is unchanged
        for k, seed in enumerate(SCENES):
            env.reset(np.random.default_rng(seed))
            state = {"n": 0, "result": None}

            def frame():
                vis.data.qpos[:] = env.data.qpos
                mujoco.mj_forward(vis.model, vis.data)
                renderer.update_scene(vis.data, camera=cam)
                img = Image.fromarray(renderer.render())
                d = ImageDraw.Draw(img)
                d.rectangle([0, 0, width, 70], fill=(10, 10, 10))
                d.text((24, 10), title, font=font(26), fill=(255, 255, 255))
                d.text((24, 42), f"{sub}   |   scene {k + 1} of 3", font=font(18), fill=(185, 185, 185))
                d.text((24, height - 40), f"box lifted: {max(0.0, env.lift()) * 100:4.1f} cm", font=font(20), fill=(230, 230, 230))
                if state["result"] is not None:
                    d.text((width - 200, height - 44), "PICKED UP" if state["result"] else "FAILED", font=font(26), fill=(255, 255, 255))
                return np.asarray(img)

            def tick():
                state["n"] += 1
                if state["n"] % every == 0:
                    writer.send(frame())

            state["result"] = play(policies[which], env, tick, max_chunks=24 if which == "tuned" or setup == "A" else 10)
            for _ in range(fps):
                writer.send(frame())
            print(f"  {title.split('   ')[1]}, scene {k + 1}: {'picked up' if state['result'] else 'failed'}")
    writer.close()
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=("full", "lora", "frozen"), default="lora", help="which fine-tuned policy to show in part 3")
    ap.add_argument("--record", metavar="FILE.mp4", help="save a video instead of opening a window")
    ap.add_argument("--slow", type=float, default=2.0, help="viewer playback: 1 is real time, 2 is half speed")
    args = ap.parse_args()
    policies = load_policies(args.strategy)
    if args.record:
        record(policies, args.record)
    elif has_display():
        view(policies, args.slow)
    else:
        out = os.path.join(CKPT_DIR, "rollouts.mp4")
        print("No screen found (for example inside Docker), so recording a video instead.")
        record(policies, out)


if __name__ == "__main__":
    main()
