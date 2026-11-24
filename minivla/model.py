"""
MiniVLA: a miniature vision-language-action model. The robot world it runs in is in env.py (MuJoCo).

It mirrors the anatomy of real VLAs (GR00T, pi0.5, MolmoAct 2, SmolVLA, OpenVLA):

    camera image ─┐
                  ├─> backbone (vision + language transformer) ─┐
    instruction ──┘                                              ├─> action head ─> action chunk
    robot state (hand position, finger opening) ──────────────────────────┘

It is small enough to pretrain and fine-tune on a laptop CPU in a few minutes,
so you can see what each fine-tuning recipe does before spending GPU hours.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 32          # image size (pixels)
PATCH = 8         # patch size -> 4 x 4 = 16 image tokens
VOCAB = 4         # instruction tokens: 0 = "reach the block", 1 = "reach it slowly", 2/3 unused
HORIZON = 4       # actions predicted per call (an "action chunk")
ACT_DIM = 4       # (dx, dy, dz) of the hand, and the gripper (+1 close, -1 open)
STATE_DIM = 4     # what the robot reports: hand position (x, y, z) in its own base frame, and finger opening


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class Block(nn.Module):
    """A plain transformer block with named Linear layers, so LoRA can target them."""

    def __init__(self, d: int, heads: int = 4, mlp: int = 256):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp)
        self.fc2 = nn.Linear(mlp, d)

    def forward(self, x):
        b, n, d = x.shape
        h = self.norm1(x)
        split = lambda t: t.view(b, n, self.heads, d // self.heads).transpose(1, 2)
        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        att = F.scaled_dot_product_attention(q, k, v)
        x = x + self.o(att.transpose(1, 2).reshape(b, n, d))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class Backbone(nn.Module):
    """Vision patches + instruction token -> fused tokens (the 'VLM' part)."""

    def __init__(self, d: int = 128, depth: int = 4):
        super().__init__()
        self.patchify = nn.Conv2d(3, d, kernel_size=PATCH, stride=PATCH)
        n_tokens = (IMG // PATCH) ** 2
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, d) * 0.02)
        self.text = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)

    def forward(self, image, instruction):
        patches = self.patchify(image).flatten(2).transpose(1, 2)        # (B, 16, d)
        text = self.text(instruction).unsqueeze(1)                       # (B, 1, d)
        x = torch.cat([text, patches], dim=1) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class ActionHead(nn.Module):
    """Turns the backbone's summary, plus the robot's own state, into a chunk of continuous actions."""

    def __init__(self, d: int = 128, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + STATE_DIM, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, HORIZON * ACT_DIM))

    def forward(self, tokens, state):
        return self.net(torch.cat([tokens.mean(dim=1), state], dim=-1)).view(-1, HORIZON, ACT_DIM)


class MiniVLA(nn.Module):
    def __init__(self, d: int = 128, depth: int = 4):
        super().__init__()
        self.backbone = Backbone(d, depth)
        self.action_head = ActionHead(d)

    def forward(self, image, instruction, state):
        return self.action_head(self.backbone(image, instruction), state)


# Names used by the recipes in recipes/strategies.py
BACKBONE_PREFIXES = ("backbone.",)
HEAD_PREFIXES = ("action_head.",)
LORA_TARGETS = ["q", "k", "v", "o", "fc1", "fc2"]


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def evaluate(model, data, batch=256):
    """Mean squared error between predicted and demonstrated action chunks."""
    model.eval()
    img, ins, st, act = data
    preds = []
    with torch.no_grad():
        for i in range(0, len(img), batch):
            preds.append(model(img[i:i + batch], ins[i:i + batch], st[i:i + batch]))
    return F.mse_loss(torch.cat(preds), act).item()


def train(model, data, steps, lr, batch=64, log_every=0, seed=0):
    torch.manual_seed(seed)
    img, ins, st, act = data
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    model.train()
    for step in range(steps):
        idx = torch.randint(0, len(img), (min(batch, len(img)),))
        loss = F.mse_loss(model(img[idx], ins[idx], st[idx]), act[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step + 1:5d}  loss {loss.item():.5f}")
    return model
