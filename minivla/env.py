"""
The MuJoCo world for the demo: a Franka Emika Panda at a table must pick up a red box and lift it.

    camera image + instruction + robot state  ->  policy  ->  chunk of actions  ->  MuJoCo physics

Each action moves the hand (x, y, z) and opens or closes the gripper. The box is a real object with
weight and friction: it only leaves the table if the fingers actually close around it and lift.

The arm is the Franka Panda model from MuJoCo Menagerie (downloaded on first use, see assets.py).
Two setups share the same table, box and camera:

    setup "A"  the Panda the model is pretrained on. Hand moves are given in the robot's base frame.
    setup "B"  "your" Panda: mounted on the opposite side of the table (so its base frame is turned
               by 180 degrees) and driven by a controller with a different motion scale.

The pictures show the same task, but the command that moves the hand toward the box is different.
That difference is the gap fine-tuning has to close.
"""

import math
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # off-screen rendering without a display (also what the Docker image uses)

import mujoco
import numpy as np
import torch

from minivla.assets import ensure_panda

IMG = 32             # image size fed to the policy (rendered at 64 and averaged down)
HORIZON = 4          # actions per chunk
ACT_DIM = 4          # (dx, dy, dz) of the hand in the robot's base frame, and the gripper (+1 close, -1 open)
STATE_DIM = 4        # hand position (x, y, z) in the robot's base frame, and how far the fingers are open
MAX_STEP = 0.08      # metres the hand may travel during one chunk at full speed
Z_HIGH = 0.30        # carrying height of the hand above the table
Z_GRASP = 0.13       # hand height at which the fingertips are level with the box
BOX = 0.02           # half the box's size (a 4 cm cube)
LIFT_Z = 0.08        # success: the box's centre is this high, i.e. lifted about 6 cm off the table
OPEN, CLOSED = 255.0, 0.0
CENTER = np.array([0.5, 0.0])        # middle of the workspace on the table, world frame
HALF = np.array([0.13, 0.18])        # the box and the hand start within this box around it

SETUPS = {
    #       where the base is, which way it faces, motion scale
    "A": dict(pos=(0.0, 0.0, 0.0), yaw=0.0,      scale=1.0),
    "B": dict(pos=(1.0, 0.0, 0.0), yaw=math.pi,  scale=0.8),
}


class ReachEnv:
    """A Panda picking up a box, simulated and rendered by MuJoCo."""

    def __init__(self, setup="A", substeps=25, offscreen=64):
        self.cfg = SETUPS[setup]
        self.setup = setup
        self.substeps = substeps
        yaw = self.cfg["yaw"]

        spec = mujoco.MjSpec.from_file(ensure_panda())
        base = spec.body("link0")
        base.pos = self.cfg["pos"]
        base.quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        spec.visual.global_.offwidth, spec.visual.global_.offheight = offscreen, offscreen
        spec.visual.headlight.ambient = [0.55, 0.55, 0.55]
        spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
        world = spec.worldbody
        world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01], rgba=[0.05, 0.05, 0.05, 1])
        # The camera stands beside the table and looks down at the workspace at about 37 degrees.
        cam_x, cam_y, cam_z = np.array([1.0, 0, 0]), np.array([0, 0.6, 0.8]), np.array([0, -0.8, 0.6])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([cam_x, cam_y, cam_z]).flatten())
        world.add_camera(name="top", pos=[CENTER[0], CENTER[1] - 1.0, 0.75], quat=quat, fovy=40)
        # A wider camera for people (pictures and videos); the policy never sees it.
        mujoco.mju_mat2Quat(quat, np.column_stack([[1.0, 0, 0], [0, 0.447, 0.894], [0, -0.894, 0.447]]).flatten())
        world.add_camera(name="wide", pos=[CENTER[0], CENTER[1] - 1.7, 1.05], quat=quat, fovy=45)
        box = world.add_body(name="box", pos=[0.5, 0, BOX])
        box.add_freejoint(name="box_free")
        box.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BOX] * 3, rgba=[1, 0.1, 0.1, 1],
                     mass=0.05, friction=[2.0, 0.01, 0.001], condim=4)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)          # used by the inverse kinematics only
        self.renderer = mujoco.Renderer(self.model, 64, 64)
        # The policy camera draws the arm's simple collision shapes instead of its detailed visual meshes.
        # On a CPU that renders about seven times faster, and at 32x32 pixels the two look alike.
        self.view = mujoco.MjvOption()
        self.view.geomgroup[2], self.view.geomgroup[3] = 0, 1
        self.hand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.box_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.box_q = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "box_free")]
        self.box_v = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "box_free")]
        self.home = self.model.key("home").qpos.copy()
        c, s = math.cos(yaw), math.sin(yaw)
        self.R = np.array([[c, -s], [s, c]])               # base frame -> world frame (in the table plane)
        self.base_xy = np.array(self.cfg["pos"][:2])
        # the orientation to keep: the hand pointing straight down, as in the home pose
        q = self.model.qpos0.copy()
        q[:len(self.home)] = self.home
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        self.down = self.data.xmat[self.hand].reshape(3, 3).copy()
        self.lo, self.hi = self.model.jnt_range[:7, 0], self.model.jnt_range[:7, 1]
        self.grip_cmd = OPEN

    # ---- inverse kinematics: joint angles that put the hand at (x, y, z), pointing down ----
    def _ik(self, xyz, q0, iters=12):
        d = self.scratch
        d.qpos[:] = q0
        goal = np.asarray(xyz, dtype=np.float64)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            Rm = d.xmat[self.hand].reshape(3, 3)
            e_rot = 0.5 * (np.cross(Rm[:, 0], self.down[:, 0]) + np.cross(Rm[:, 1], self.down[:, 1]) + np.cross(Rm[:, 2], self.down[:, 2]))
            err = np.concatenate([goal - d.xpos[self.hand], e_rot])
            mujoco.mj_jacBody(self.model, d, jp, jr, self.hand)
            J = np.vstack([jp, jr])[:, :7]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            d.qpos[:7] = np.clip(d.qpos[:7] + dq, self.lo, self.hi)
        return d.qpos[:7].copy()

    # ---- state -------------------------------------------------------------------------------
    def reset(self, rng):
        while True:
            hand = CENTER + rng.uniform(-1, 1, 2) * HALF
            box = CENTER + rng.uniform(-1, 1, 2) * HALF
            if np.linalg.norm(hand - box) > 0.08:
                break
        q0 = self.model.qpos0.copy()
        q0[:len(self.home)] = self.home
        q = self._ik([hand[0], hand[1], Z_HIGH], q0, iters=15)
        self.data.qpos[:] = q0
        self.data.qpos[:7] = q
        self.data.qpos[7:9] = 0.04
        self.data.qpos[self.box_q:self.box_q + 7] = [box[0], box[1], BOX, 1, 0, 0, 0]
        self.data.qvel[:] = 0
        self.data.ctrl[:7] = q
        self.grip_cmd = OPEN
        self.data.ctrl[7] = OPEN
        mujoco.mj_forward(self.model, self.data)

    def hand_xyz(self):
        return self.data.xpos[self.hand].copy()

    def hand_xy(self):
        return self.data.xpos[self.hand, :2].copy()

    def box_xyz(self):
        return self.data.xpos[self.box_id].copy()

    def block(self):
        return self.box_xyz()[:2]

    def finger_gap(self):
        return float(self.data.qpos[7] + self.data.qpos[8])         # 0.08 fully open, about 0.04 around the box

    def distance(self):
        """Horizontal distance from the hand to the box."""
        return float(np.linalg.norm(self.block() - self.hand_xy()))

    def lift(self):
        """How far the box is off the table, metres."""
        return float(self.box_xyz()[2] - BOX)

    def success(self):
        return self.box_xyz()[2] > LIFT_Z

    # ---- what the policy gets -----------------------------------------------------------------
    def image(self):
        self.renderer.update_scene(self.data, camera="top", scene_option=self.view)
        img = torch.from_numpy(self.renderer.render().copy()).float().div(255).permute(2, 0, 1)   # (3, 64, 64)
        return torch.nn.functional.avg_pool2d(img.unsqueeze(0), 2).squeeze(0)                    # (3, 32, 32)

    def state(self):
        """What the robot reports about itself: hand position in its own base frame, and finger opening (scaled)."""
        p = self.R.T @ (self.hand_xy() - self.base_xy)
        z = self.hand_xyz()[2]
        return torch.tensor([(p[0] - 0.5) / 0.3, p[1] / 0.3, (z - 0.2) / 0.1, self.finger_gap() / 0.04 - 1], dtype=torch.float32)

    # ---- the demonstrator -----------------------------------------------------------------------
    def expert_chunk(self, instruction):
        """
        The action chunk a demonstrator would record here, planned from the current state:
        move over the box, lower the hand, close the fingers, then lift.
        """
        speed = 1.0 if instruction == 0 else 0.5
        step = MAX_STEP / HORIZON * speed
        start = self.hand_xyz()
        p = start.copy()
        target = self.block()
        closing = self.grip_cmd == CLOSED
        closed = closing and self.finger_gap() < 2 * BOX + 0.006
        out = []
        for _ in range(HORIZON):
            grip = -1.0
            dxy = target - p[:2]
            if closing or closed:
                grip = 1.0
                if closed:
                    p[2] = min(Z_HIGH, p[2] + step)                   # lift
            elif np.linalg.norm(dxy) > 0.008:
                n = np.linalg.norm(dxy)
                p[:2] += dxy * min(1.0, step / n)                     # move over the box, at carrying height
                p[2] = min(Z_HIGH, p[2] + step)
            elif p[2] > Z_GRASP + 0.004:
                p[:2] = target
                p[2] = max(Z_GRASP, p[2] - step)                      # lower the hand
            else:
                grip = 1.0                                            # close the fingers
                closing = True
            off = p - start
            a_xy = (self.R.T @ off[:2]) / (MAX_STEP * self.cfg["scale"])
            out.append([a_xy[0], a_xy[1], off[2] / (MAX_STEP * self.cfg["scale"]), grip])
        return torch.tensor(out, dtype=torch.float32)

    # ---- the controller and the physics ---------------------------------------------------------
    def apply(self, a, start):
        """Set the controls for one action: a hand position offset from where the chunk started, and the gripper."""
        a = np.asarray(a, dtype=np.float64)
        s = MAX_STEP * self.cfg["scale"]
        goal = np.empty(3)
        goal[:2] = np.clip(start[:2] + self.R @ (a[:2] * s), CENTER - HALF - 0.1, CENTER + HALF + 0.1)
        goal[2] = np.clip(start[2] + a[2] * s, Z_GRASP - 0.01, Z_HIGH + 0.05)
        self.data.ctrl[:7] = self._ik(goal, self.data.qpos)
        self.grip_cmd = CLOSED if a[3] > 0 else OPEN
        self.data.ctrl[7] = self.grip_cmd

    def run_chunk(self, chunk, on_step=None):
        """Execute a chunk of actions. on_step, if given, is called after every physics step."""
        start = self.hand_xyz()
        for a in np.asarray(chunk, dtype=np.float64):
            self.apply(a, start)
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
                if on_step is not None and on_step() is False:
                    return False
        return True


def collect_demos(setup, episodes, seed=0, max_chunks=24):
    """Record demonstrations: roll the demonstrator out in MuJoCo and keep (image, instruction, robot state, action chunk)."""
    rng = np.random.default_rng(seed)
    env = ReachEnv(setup)
    imgs, ins, sts, acts = [], [], [], []
    for _ in range(episodes):
        env.reset(rng)
        instruction = int(rng.integers(0, 2))
        for _ in range(max_chunks):
            chunk = env.expert_chunk(instruction)
            imgs.append(env.image()); ins.append(instruction); sts.append(env.state()); acts.append(chunk)
            env.run_chunk(chunk.numpy())
            if env.success() and env.hand_xyz()[2] > Z_HIGH - 0.02:
                break
    return torch.stack(imgs), torch.tensor(ins), torch.stack(sts), torch.stack(acts)


@torch.no_grad()
def rollout_success(model, setup, episodes=100, seed=1000, max_chunks=24):
    """Closed-loop test in MuJoCo: the policy sees the camera, acts, and the physics decides. Returns success rate."""
    rng = np.random.default_rng(seed)
    env = ReachEnv(setup)
    model.eval()
    wins = 0
    for _ in range(episodes):
        env.reset(rng)
        for _ in range(max_chunks):
            chunk = model(env.image().unsqueeze(0), torch.tensor([0]), env.state().unsqueeze(0))[0]
            env.run_chunk(chunk.numpy())
            if env.success():
                wins += 1
                break
    return wins / episodes
