# finetune_vla

![A Franka Panda in MuJoCo: the pretrained policy picks up the box on its own setup, fails on a new one, and picks it up again after fine-tuning](docs/demo.gif)

*The pretrained policy picks up the box on the setup it was trained on (1), fails when the same arm is mounted differently (2), and picks it up again after fine-tuning on 200 demonstrations (3). Real MuJoCo simulation, real trained policies. [Watch the full video](docs/panda_finetune_mujoco.mp4).*


**How to fine-tune a robot foundation model (a vision-language-action model, or VLA) on your own robot and task.**

This repository goes with a video explainer on the same topic. It contains:

1. **A demo that fine-tunes a simulated Franka Panda arm in MuJoCo**, three different ways, on a laptop CPU or in Docker.
2. **One reusable function** that applies the three fine-tuning recipes to any PyTorch model.
3. **Ready-to-edit launch scripts** for fine-tuning five real robot models: GR00T N1.7, π0.5, MolmoAct 2, SmolVLA and OpenVLA-OFT.

---

## Which model is fine-tuned here?

There are two different answers, depending on which part of the repo you use.

| Part of the repo | Model that gets fine-tuned | Where the model comes from | What you need |
|---|---|---|---|
| **The demo** (`minivla/`) | **MiniVLA**, a miniature VLA with about 660,000 weights, controlling a simulated **Franka Panda** arm in **MuJoCo** | Defined in this repo (`minivla/model.py`) and pretrained on your machine the first time you run it | A laptop or Docker. No GPU |
| **The launch scripts** (`scripts/models/`) | **GR00T N1.7**, **π0.5**, **MolmoAct 2**, **SmolVLA** or **OpenVLA-OFT** | Each project's own repository and pretrained weights. This repo does not contain them | That project installed, a large GPU, and your own recorded demonstrations |

So the code that runs out of the box fine-tunes **MiniVLA**. It has the same parts as the real models (it sees a camera image, reads an instruction, takes the robot's state, and outputs a chunk of actions), which is why the same recipes apply to it. The scripts then show how to do the same thing on the real models.

---

## The demo: fine-tune a Franka Panda in MuJoCo

![Setup A and setup B](docs/setups.png)

A Franka Emika Panda arm stands at a table, watched by a camera beside it. It has to **pick up a red box and lift it**: move over the box, lower its hand, close the gripper around it, and lift. The box is a real simulated object with weight and friction, so it only leaves the table if the fingers really grasp it.

- **Setup A** (left) is the one the model is pretrained on.
- **Setup B** (right) is "your" robot: the same kind of arm, mounted on the opposite side of the table, with a controller that uses a different command scale. The task and the camera are the same, but the command that moves the hand toward the box is different.

The demo pretrains MiniVLA on setup A, shows it failing on setup B, then fine-tunes it on 200 demonstrations from setup B in three ways.

When the comparison finishes, **MuJoCo's viewer opens automatically** and plays three test scenes three times: setup A with the pretrained policy (it picks up the box), setup B with the same policy (it fails), and setup B after fine-tuning with LoRA (it picks up the box again). Inside Docker there is no screen, so the same episodes are recorded to a video file instead. Replay them any time with `python -m minivla.watch`.

Success is measured **closed-loop in MuJoCo**: the policy looks at the camera image, sends a chunk of commands, the physics runs, and an episode counts when the box has been lifted about 6 cm off the table.

The arm is the Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (Apache-2.0). It is downloaded automatically the first time you run the demo (about 33 MB) and is not stored in this repository.

### Run it with Docker (nothing to install but Docker)

```bash
git clone https://github.com/MohammedDiab1/finetune_vla.git
cd finetune_vla
docker build -t finetune-vla .
docker run --rm -v "$(pwd)/minivla/checkpoints:/app/minivla/checkpoints" finetune-vla
```

The `-v` part shares the `minivla/checkpoints` folder with the container. That is where you get the video of the robot afterwards (`minivla/checkpoints/rollouts.mp4`), and it keeps the recorded data and trained models, so the next run skips those steps. A container cannot open a window, which is why it records a video instead of launching the viewer.

Pass options after the image name, for example `docker run --rm finetune-vla python -m minivla.finetune_demo --strategy lora`.

Windows: use Docker (or WSL, which behaves like Linux).

Or skip the build and use the image GitHub builds automatically from `main` (Intel/AMD and Apple silicon):

```bash
docker run --rm ghcr.io/mohammeddiab1/finetune_vla:latest
```

While the repository is private, so is the image: log in first with `docker login ghcr.io` (your GitHub username and a token with the `read:packages` scope). Every push to `main` rebuilds the image, runs the full demo inside it, and checks the results before publishing (see `.github/workflows/docker.yml`).

### Or run it directly, on macOS or Linux

```bash
git clone https://github.com/MohammedDiab1/finetune_vla.git      # or: git clone git@github.com:MohammedDiab1/finetune_vla.git
cd finetune_vla
./setup.sh      # once: finds a suitable Python, creates .venv, installs everything
./run.sh        # runs the demo; MuJoCo's viewer opens at the end
```

That is the whole setup on both systems. The two scripts take care of the differences:

- **Python version.** MuJoCo needs Python 3.10 or newer, and a Mac's built-in `python3` is 3.9. `setup.sh` looks for Python 3.10 to 3.13 and tells you how to install one if none is found (on a Mac: `brew install python@3.12`).
- **The viewer on macOS** only works when started with `mjpython` instead of `python`. `run.sh` does that for you.
- **On Linux,** `setup.sh` installs PyTorch's smaller CPU-only build, and tells you if the EGL library MuJoCo uses for rendering is missing (`sudo apt-get install libegl1 libgl1-mesa-dri`). On a Linux machine with no screen, the demo records a video instead of opening a window.

Watch the policies again without retraining, or save a video:

```bash
./run.sh watch                       # replay in MuJoCo's viewer
./run.sh watch --strategy lora       # show the LoRA policy instead of the frozen-backbone one
./run.sh watch --record robot.mp4    # save a video instead of opening a window
```

Any of the demo's options work too, for example `./run.sh --strategy lora`.

The video at the top of this page (`docs/panda_finetune_mujoco.mp4`) shows the same three parts with the models from one full run, on scenes where each part shows its typical outcome, at about half speed, with the table drawn lighter than the policy sees it so the arm stands out. To make your own after running the demo: `./run.sh watch --record my_run.mp4`. If you prefer to manage Python yourself: `pip install -r requirements.txt`, then `python -m minivla.finetune_demo` (on macOS, `mjpython -m minivla.finetune_demo`).

The first run takes about 20 to 30 minutes on a laptop CPU: it downloads the Panda model, records 1,500 pick-up demonstrations on setup A (about 5 minutes), pretrains MiniVLA (about 3 minutes), then records 200 demonstrations on setup B and fine-tunes and tests the three recipes (about 10 minutes). The recorded data and the pretrained model are cached in `minivla/checkpoints/`, so later runs skip those steps.

### What you will see

This is the output of a full run on Linux with Python 3.11:

```
THE PROBLEM (closed-loop in MuJoCo, 100 test episodes each)
  pretrained model on setup A (where it was trained): success  86.0%
  pretrained model on setup B (YOUR robot):           success   0.0%

THE SOLUTION: fine-tune on 200 demos from setup B (3269 recorded steps, 2000 training steps each)

  [full] trainable 661,520 / 661,520 parameters (100.0%)
  [full] setup B success  73.0%   mse 0.00807   (110s)

  [lora] trainable 161,296 / 822,816 parameters (19.6%)
  [lora] setup B success  70.0%   mse 0.00692   (113s)

  [frozen] trainable 103,952 / 661,520 parameters (15.7%)
  [frozen] setup B success  41.0%   mse 0.01046   (58s)

SUMMARY (setup B, closed-loop in MuJoCo)
  recipe     trainable params   success
  none                      0      0.0%
  full         661,520 (100%)     73.0%
  lora          161,296 (20%)     70.0%
  frozen        103,952 (16%)     41.0%

Note: numbers vary with seeds and settings; the pattern is what matters.
```

### What it means

- **The problem.** The pretrained model picks up the box most of the time on the setup it was trained on, and never on the new one.
- **The solution.** 200 demonstrations from the new setup bring it back to about 70% with full fine-tuning or LoRA.
- **LoRA** (small adapters on the frozen backbone, plus the action head) matches **full fine-tuning** (every weight) while training a fifth of the weights. Which of the two comes out ahead changes from run to run.
- **The frozen backbone** (only the action head trains) does clearly worse on this task. Grasping needs the model to judge height, position and timing precisely, and the action head alone cannot learn enough of that from 200 demos. In an earlier, easier version of this demo where the arm only had to reach over the box, it did as well as the others. So how much of the model you need to adapt depends on how different the new skill is.
- **Fewer demonstrations** are not enough for grasping: with 50, the recipes recovered only about 20 to 45%.

Numbers also differ between machines and library versions, because small numerical differences change the recorded data and the training. Expect several points of variation; the pattern is what matters.

### Where the data comes from

No dataset is downloaded. Everything is recorded in the MuJoCo simulation in `minivla/env.py`:

| Part of a sample | What it is here | Real-robot equivalent |
|---|---|---|
| Image | A 32x32 camera picture rendered by MuJoCo: the Panda's hand and the red box | Camera frame |
| Instruction | "pick up the box" or "pick it up slowly" | The task sentence |
| Robot state | The hand position (x, y, z) in the robot's own base frame, and how far the fingers are open | Joint angles, end-effector pose and gripper state |
| Action chunk | Four actions, each a hand move (x, y, z) in the robot's base frame plus a gripper command (open or close) | A chunk of joint or end-effector commands and gripper commands |

![What the policy sees](docs/policy_view.png)

*What the policy's camera sees, at its real resolution (setup A left, setup B right).*

How the simulated robot is driven: each action is a small move of the hand plus a gripper command. A controller turns the hand position into joint angles for the Panda's seven joints with inverse kinematics, keeping the hand pointing down, and MuJoCo's position actuators track them. The gripper command opens or closes the Panda's two fingers.

The demonstrations come from a scripted demonstrator that moves over the box, lowers the hand, closes the fingers and lifts, standing in for a human teleoperator. It succeeds every time on both setups.

- Pretraining: 1,500 demonstrations on setup A (about 16,000 recorded steps)
- Fine-tuning: 200 demonstrations on setup B (about 3,300 recorded steps)
- Testing: 100 fresh episodes per evaluation, run closed-loop in the simulator

### Options

```bash
./run.sh --strategy lora      # one recipe only: full, lora or frozen
./run.sh --demos 200          # more demonstrations
./run.sh --lora-rank 4        # smaller adapters
./run.sh --episodes 300       # more test episodes, steadier numbers
./run.sh --no-show            # skip the viewer (or the video) at the end
```

### Caveats

- This is a simple simulated pick-up task with a scripted demonstrator, not a real robot. It shows the method and the pattern, not numbers to expect on hardware. The box always starts upright, and the gripper stays pointing down.
- Setup B is the same arm mounted and driven differently, which is a mild version of "a new robot". A different arm, gripper or camera would be a bigger gap.
- MiniVLA is tiny, so its action head is a large share of its weights. The trainable percentages (15 to 19%) are far higher than the 1 to 2% typical of real VLAs.
- To keep CPU rendering fast, the policy's camera draws the arm's simple collision shapes instead of its detailed meshes.

---

## The three recipes

All three start from the pretrained weights. They differ in what happens to the big vision-language backbone. **The action head always trains**, because it is the part that has to learn your robot.

| Recipe | What trains | Memory | Use it when |
|---|---|---|---|
| **Full** | everything | most | small model, or lots of data and GPUs |
| **LoRA** | small adapters in the backbone, plus the action head | medium | big model, limited GPU |
| **Frozen backbone** | the action head only | least | your scenes look like the pretraining data; the new part is the robot |

## Use the recipes on your own PyTorch model

`recipes/strategies.py` applies any recipe to any `nn.Module`:

```python
from recipes.strategies import apply_strategy, describe

model = apply_strategy(
    model, "lora",                              # "full" | "lora" | "frozen"
    backbone_prefixes=("vlm.",),                # where your backbone's parameters live
    head_prefixes=("action_head.",),            # always stays fully trainable
    lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_rank=32,
)
print(describe(model))                          # trainable ... / ... parameters (...%)
```

To find the right prefixes for your model: `print([n for n, _ in model.named_parameters()][:20])`.

---

## Fine-tune a real model

These scripts do not run on their own. Each one is meant to be run **inside that model's own repository**, after you install it and prepare your dataset. Every script lists its source, requirements and steps at the top.

| Model | Default recipe | GPU (from its docs) | Data format | Script | Run it inside |
|---|---|---|---|---|---|
| **GR00T N1.7** (NVIDIA, 3B) | language model frozen, action side trains | 40 GB+ recommended | LeRobot v2 + `modality.json` | `scripts/models/gr00t_n17.sh` | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) |
| **π0.5** (openpi) | LoRA on backbone and action expert, or full | over 22.5 GB LoRA, over 70 GB full | LeRobot + norm stats | `scripts/models/openpi_pi05.sh` | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) |
| **MolmoAct 2** (Ai2, 5B) | LoRA on backbone, action expert fully trained | about 24 GB with LoRA | LeRobot v3 | `scripts/models/lerobot_molmoact2.sh` | [LeRobot](https://huggingface.co/docs/lerobot/molmoact2) |
| **SmolVLA** (450M) | full fine-tune | one GPU | LeRobot v3 | `scripts/models/lerobot_smolvla.sh` | [LeRobot](https://huggingface.co/docs/lerobot/smolvla) |
| **OpenVLA-OFT** (7B) | LoRA rank 32 + new continuous head | about 25 GB at batch 1 | RLDS | `scripts/models/openvla_oft.sh` | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) |

Example, GR00T:

```bash
git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T
cd Isaac-GR00T && uv sync --python 3.12
DATASET=data/my_task OUT=checkpoints/my_task bash /path/to/finetune_vla/scripts/models/gr00t_n17.sh
```

Not sure what fits your machine? Run `python scripts/check_env.py`.

**What has been tested.** The MuJoCo demo was run end to end from a fresh clone on Linux with Python 3.11 (the version in the Docker image), including the model download, an interrupted and resumed pretraining, every recipe and the command-line options. The viewer was tested on a virtual Linux screen (all scenes played and the window closed cleanly) and the video recording was tested with no screen, as inside Docker. `setup.sh` and `run.sh` were tested on Linux and on an Apple-silicon Mac. The `native` check on GitHub repeats the Linux and macOS runs on every test push. `recipes/strategies.py` and `check_env.py` were run too. The Docker image itself has not been built yet: its Python version, packages and rendering setup match the tested environment, but please report any build problem. The five model scripts follow each project's documentation (as of November 2026) but were not executed, because they need those environments and large GPUs. The GR00T and openpi commands were checked line by line against their READMEs. Flags change between releases, so run each tool's `--help` before a long job.

### The five steps for a real robot

1. **Pick a model and recipe** from the table.
2. **Record demos:** about 50 per task, fixed cameras, no idle pauses, failed attempts removed.
3. **Convert** to the model's data format and compute normalization statistics.
4. **Train** with the model's script.
5. **Evaluate on the robot:** 20 or more trials per task, compared with the model before fine-tuning.

### Data checklist (most failed fine-tunes are data problems)

- [ ] Normalization statistics come from **your** data, and the same ones are used on the robot.
- [ ] Camera names and order match the model config.
- [ ] Gripper convention matches (which value means open, absolute or relative).
- [ ] Action space matches (joint or end-effector, absolute or relative) and the control rate is right.
- [ ] No idle frames at the start or end of episodes.
- [ ] The task sentence at test time matches the recorded one.

---

## Branches

| Branch | What is on it |
|---|---|
| [`main`](https://github.com/MohammedDiab1/finetune_vla/tree/main) | The current version: fine-tune a Franka Panda in MuJoCo, with a Docker image |
| [`simple-demo`](https://github.com/MohammedDiab1/finetune_vla/tree/simple-demo) | The first version of the demo: generated pictures, no simulator. Smaller and quicker, kept for reference |

## Repository layout

```
minivla/model.py            MiniVLA and its training loop
minivla/env.py              the MuJoCo world: the Panda, setups A and B, the controller, the demonstrator, closed-loop tests
minivla/assets.py           downloads the Panda model from MuJoCo Menagerie on first use
minivla/watch.py            plays the policies in MuJoCo's viewer, or records them to a video
minivla/finetune_demo.py    the demo: pretrain, show the problem, fine-tune three ways
recipes/strategies.py       apply_strategy(): full / lora / frozen for any PyTorch model
scripts/check_env.py        which model and recipe fit your GPU
scripts/models/             launch scripts for GR00T N1.7, pi0.5, MolmoAct 2, SmolVLA, OpenVLA-OFT
configs/                    example openpi training config for pi0.5 with LoRA
setup.sh, run.sh            one-time setup and one-command run, on macOS and Linux
docs/                       the pictures and videos used in this README
Dockerfile                  runs the demo on CPU with one command
.github/workflows/docker.yml  builds the image on GitHub, runs and checks the demo, publishes it
.github/workflows/native.yml  runs setup.sh and run.sh on a real Linux machine and a real Mac, and checks the results
requirements.txt            torch, peft, mujoco, numpy, imageio-ffmpeg, pillow (for the demo only)
```

## References

- GR00T N1.7: https://github.com/NVIDIA/Isaac-GR00T
- openpi (π0, π0-FAST, π0.5): https://github.com/Physical-Intelligence/openpi
- MolmoAct 2 in LeRobot: https://huggingface.co/docs/lerobot/molmoact2
- SmolVLA: https://huggingface.co/docs/lerobot/smolvla
- OpenVLA-OFT: https://github.com/moojink/openvla-oft
- MuJoCo Menagerie (Franka Panda model): https://github.com/google-deepmind/mujoco_menagerie
- LoRA: Hu et al., 2021, https://arxiv.org/abs/2106.09685
- PEFT: https://github.com/huggingface/peft

## License

Copyright (c) 2026 Mohammed Diab. Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use, study, modify and share this code for non-commercial purposes only. Commercial use needs written permission from the author. The models above have their own licenses.

Made by [Mohammed Diab](https://mohammeddiab1.github.io/) as part of a video series on transformer-based robot learning.
