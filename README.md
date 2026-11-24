# finetune_vla

![A Franka Panda in MuJoCo: the pretrained policy picks up the box on its own setup, fails on a new one, and picks it up again after fine-tuning](docs/demo.gif)

**Fine-tune a robot foundation model on a new robot: explained, and runnable on a laptop.**

A pretrained policy picks up a box with a Franka Panda arm in MuJoCo. Mount the same arm differently and it fails. Fine-tuning on 200 demonstrations brings it back. This repo runs that in one command and compares three fine-tuning recipes.

**Videos**
- [How fine-tuning works](docs/finetuning_explained.mp4): the concept, LoRA in depth, and GR00T and π0.5 examples (about 5 minutes). See [The video and this code](#the-video-and-this-code) for how each part maps to the repo.
- [The demo in MuJoCo](docs/panda_finetune_mujoco.mp4): the robot before and after fine-tuning (1 minute)

## Quick start

macOS or Linux:

```bash
git clone https://github.com/MohammedDiab1/finetune_vla.git
cd finetune_vla
./setup.sh      # once: finds Python 3.10 to 3.13, installs everything into .venv
./run.sh        # trains, tests, then opens MuJoCo's viewer
```

Docker (no window; it records the robot to `minivla/checkpoints/rollouts.mp4` instead):

```bash
docker build -t finetune-vla .
docker run --rm -v "$(pwd)/minivla/checkpoints:/app/minivla/checkpoints" finetune-vla
```

The first run takes 20 to 30 minutes on a laptop CPU and is cached after that. Replay the robot any time with `./run.sh watch`.

## Results

Success at picking up the box, over 100 test episodes:

| Policy | Weights trained | Success |
|---|---|---|
| Pretrained, on the arm it was trained on | | 86% |
| Same policy, arm mounted differently | | 0% |
| Fine-tuned: full | 100% | 73% |
| Fine-tuned: LoRA | 20% | 70% |
| Fine-tuned: frozen backbone (action head only) | 16% | 41% |

LoRA matches full fine-tuning while training a fifth of the weights. Retraining only the action head is not enough to learn grasping from 200 demos. Numbers vary by a few points between runs.

## How it works

- **Model.** MiniVLA, a miniature vision-language-action model: camera image, instruction and robot state go through a transformer backbone and an action head, which outputs a chunk of four actions (hand move plus gripper open or close).
- **Data.** Recorded in MuJoCo by a scripted demonstrator: 1,500 demonstrations on setup A for pretraining, 200 on setup B for fine-tuning. Setup B is the same Panda mounted on the other side of the table with a different motion scale.
- **Recipes.** `recipes/strategies.py` applies full fine-tuning, LoRA or a frozen backbone to any PyTorch model: `apply_strategy(model, "lora", ...)`.

## The video and this code

The explainer tells the idea with a robot that cannot open a fridge, then shows real models (GR00T, π0.5). This repo implements the same idea at laptop scale. Where to find each part:

| In the video | In this repo |
|---|---|
| A robot trained on millions of videos fails on a new robot | Setup A is the arm MiniVLA was pretrained on; setup B is the same Panda mounted on the other side of the table. Pretrained: 86% on A, 0% on B (`minivla/env.py`) |
| The task: open the fridge door | Simpler task: pick up a box and lift it |
| The model as a book: **See**, **Read**, **Move** | `minivla/model.py`. See and Read are the `Backbone`: image patches plus the instruction token, through 4 transformer blocks (557,568 weights). Move is the `ActionHead`, which also takes the robot's state (103,952 weights) |
| Option 1, rewrite the whole book | `"full"` in `recipes/strategies.py`: every weight trains |
| Option 2, sticky notes (LoRA): W = W₀ + (α/r)·B·A, B starts at zero | `"lora"`: PEFT adds rank-8 adapters (α = 16) to the q, k, v, o and MLP layers of every backbone block; the action head trains in full |
| Option 3, a new last chapter | `"frozen"`: the backbone is frozen, only the action head trains |
| Count the bytes, which GPU fits | Not needed here: MiniVLA has 661,520 weights and trains on a laptop CPU |
| Flow matching in the action expert | Simplified: the action head predicts the four-step action chunk directly and trains with mean-squared error |
| The PEFT code lines | The same pattern inside `apply_strategy` in `recipes/strategies.py` |
| GR00T N1.7 and π0.5 worked examples | `scripts/models/gr00t_n17.sh` and `openpi_pi05.sh`. These need each project, a large GPU and your own recorded dataset, so they were not run here |
| Record demos, fine-tune, run on the robot | A scripted demonstrator stands in for a person: 1,500 demos on setup A, 200 on setup B (`collect_demos`). Then `minivla/finetune_demo.py` fine-tunes and tests, and `minivla/watch.py` plays the result |
| "Try it yourself" scene | Exactly this demo, with the numbers in the Results table above |

One difference in the results: the video's "which option fits your GPU" scene is about large models, where all three recipes work. In this small grasping task, the frozen backbone falls clearly behind, because retraining only the action head cannot learn to grasp from 200 demos.

## Fine-tuning real models

`scripts/models/` has launch scripts for **GR00T N1.7**, **π0.5** (openpi), **MolmoAct 2**, **SmolVLA** and **OpenVLA-OFT**. Each runs inside that project's own repository and lists its source, GPU needs and data format at the top. They follow each project's documentation but were not run here.

## Notes

- Needs Python 3.10 to 3.13. A Mac's built-in `python3` is 3.9; `setup.sh` tells you how to get a newer one. On Windows, use Docker or WSL.
- This is a simulation with a scripted demonstrator, not hardware. It shows the method and the pattern, not numbers to expect on a real robot.
- The Franka Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0) and is downloaded on the first run.

## License

Copyright (c) 2026 Mohammed Diab. [PolyForm Noncommercial 1.0.0](LICENSE): free for non-commercial use; commercial use needs written permission. The models above have their own licenses.
