"""
Fine-tune a miniature VLA on a new robot, in MuJoCo.

    python -m minivla.finetune_demo                     # all three recipes
    python -m minivla.finetune_demo --strategy lora     # just one
    python -m minivla.finetune_demo --demos 200         # more demonstrations

What happens:
  1. MiniVLA is pretrained on setup A: a Franka Panda arm that must pick up a box and lift it,
     seen by a camera beside the table.
  2. The same model is put on setup B: the same kind of arm, mounted on the opposite side of the
     table and driven with a different command scale. It sees the scene fine but sends setup A's
     commands, so it fails (the problem).
  3. It is fine-tuned on a few demonstrations recorded on setup B, with each recipe, and tested by
     letting it control the simulated arm (the solution).

Success is measured closed-loop in MuJoCo: the policy looks at the camera, sends a chunk of
commands, the physics runs, and the episode counts if the box is lifted off the table.
"""

import argparse
import copy
import math
import os
import time

import torch
import torch.nn.functional as F

from recipes.strategies import STRATEGIES, apply_strategy, describe
from minivla import env as sim
from minivla import model as mv

HERE = os.path.dirname(__file__)
CKPT = os.path.join(HERE, "checkpoints", "pretrained_robot_A.pt")
DATA = os.path.join(HERE, "checkpoints", "pretrain_data_robot_A.pt")

# Full fine-tuning uses a smaller learning rate so it does not wreck what pretraining learned;
# adapters and the action head can move faster.
LR = {"full": 3e-4, "lora": 1e-3, "frozen": 1e-3}


def pretrain(steps: int, episodes: int) -> mv.MiniVLA:
    """Stand-in for a foundation model: lots of data from setup A. Resumes if interrupted."""
    torch.manual_seed(0)
    model = mv.MiniVLA()
    done = 0
    if os.path.exists(CKPT):
        state = torch.load(CKPT)
        model.load_state_dict(state["model"])
        done = state["step"]
        if done >= steps:
            print(f"Loaded pretrained model from {CKPT}")
            return model
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    # Record the pretraining demonstrations in parts, saving as we go, so an interrupted run picks up where it stopped.
    parts = torch.load(DATA) if os.path.exists(DATA) else []
    part = 250
    while len(parts) * part < episodes:
        if not parts:
            print(f"Recording {episodes:,} pick-up demonstrations on setup A in MuJoCo...")
        t = time.time()
        parts.append(sim.collect_demos("A", part, seed=1 + len(parts)))
        torch.save(parts, DATA)
        print(f"    {len(parts) * part:6,} demos  ({time.time() - t:.0f}s for the last {part:,})", flush=True)
    data = tuple(torch.cat([p[i] for p in parts]) for i in range(4))
    print(f"Pretraining on setup A (steps {done} to {steps}). This runs once and is cached.")
    img, ins, st, act = data
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(done)
    model.train()
    t = time.time()
    for step in range(done, steps):
        for group in opt.param_groups:
            group["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * step / steps))
        idx = torch.randint(0, len(img), (128,), generator=g)
        loss = F.mse_loss(model(img[idx], ins[idx], st[idx]), act[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 250 == 0 or step + 1 == steps:
            torch.save({"model": model.state_dict(), "step": step + 1}, CKPT)
            print(f"    step {step + 1:5d}  loss {loss.item():.5f}  ({time.time() - t:.0f}s)", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=STRATEGIES + ("all",), default="all")
    ap.add_argument("--demos", type=int, default=200, help="demonstrations (episodes) recorded on setup B")
    ap.add_argument("--steps", type=int, default=2000, help="fine-tuning steps")
    ap.add_argument("--pretrain-steps", type=int, default=1500)
    ap.add_argument("--pretrain-episodes", type=int, default=1500, help="demonstrations recorded on setup A for pretraining")
    ap.add_argument("--episodes", type=int, default=100, help="test episodes per evaluation")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--no-show", action="store_true", help="do not open the MuJoCo viewer (or record a video) at the end")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    base = pretrain(args.pretrain_steps, args.pretrain_episodes)

    ok_a = sim.rollout_success(base, "A", args.episodes)
    ok_b = sim.rollout_success(base, "B", args.episodes)
    print("\nTHE PROBLEM (closed-loop in MuJoCo, %d test episodes each)" % args.episodes)
    print(f"  pretrained model on setup A (where it was trained): success {ok_a:6.1%}")
    print(f"  pretrained model on setup B (YOUR robot):           success {ok_b:6.1%}")

    demos_B = sim.collect_demos("B", args.demos, seed=7)
    held_out = sim.collect_demos("B", 40, seed=99)
    print(f"\nTHE SOLUTION: fine-tune on {args.demos} demos from setup B "
          f"({len(demos_B[0])} recorded steps, {args.steps} training steps each)")
    rows = []
    for strategy in (STRATEGIES if args.strategy == "all" else (args.strategy,)):
        model = apply_strategy(
            copy.deepcopy(base), strategy,
            backbone_prefixes=mv.BACKBONE_PREFIXES,
            head_prefixes=mv.HEAD_PREFIXES,
            lora_targets=mv.LORA_TARGETS,
            lora_rank=args.lora_rank,
        )
        print(f"\n  [{strategy}] {describe(model)}")
        t = time.time()
        mv.train(model, demos_B, steps=args.steps, lr=LR[strategy], batch=64)
        ok = sim.rollout_success(model, "B", args.episodes)
        mse = mv.evaluate(model, held_out)
        torch.save({"model": model.state_dict(), "lora_rank": args.lora_rank}, os.path.join(HERE, "checkpoints", f"finetuned_{strategy}.pt"))
        trainable, total = mv.count_parameters(model)
        rows.append((strategy, trainable, total, ok, mse))
        print(f"  [{strategy}] setup B success {ok:6.1%}   mse {mse:.5f}   ({time.time() - t:.0f}s)")

    print("\nSUMMARY (setup B, closed-loop in MuJoCo)")
    print(f"  {'recipe':<8} {'trainable params':>18} {'success':>9}")
    print(f"  {'none':<8} {'0':>18} {ok_b:>9.1%}")
    for s, tr, tot, ok, _ in rows:
        print(f"  {s:<8} {f'{tr:,} ({100 * tr / tot:.0f}%)':>18} {ok:>9.1%}")
    print("\nNote: numbers vary with seeds and settings; the pattern is what matters.")

    if not args.no_show:
        from minivla import watch
        show = "lora" if "lora" in [r[0] for r in rows] else rows[-1][0]
        policies = watch.load_policies(show)
        print("\nNow showing the policies in MuJoCo (skip with --no-show; replay any time with `python -m minivla.watch`).")
        if watch.has_display():
            try:
                watch.view(policies, slow=2.0)
            except SystemExit as e:
                print(e)
        else:
            out = os.path.join(HERE, "checkpoints", "rollouts.mp4")
            print("No screen found (for example inside Docker), so recording a video instead.")
            watch.record(policies, out)


if __name__ == "__main__":
    main()
