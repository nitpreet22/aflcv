"""Train small jersey-number classifiers on a Colab GPU (run with `colab exec -f`), from dataset.npz
(make_dataset.py), uploaded to /content/small in parts.

Model: an ImageNet-pretrained torchvision backbone (MobileNetV3-small or ResNet18, BSD-3) with three heads: how
many digits (0 = no legible number, 1 or 2), the first digit and the second. A number's probability is the
product of its heads' probabilities, so numbers never seen in training can still be read. Input: BGR uint8
crops, 64 x 96 (the model converts them, so CPU inference needs no preprocessing beyond the resize).

For each backbone: EPOCHS of training on Q1-Q3 with light augmentation (no flips: digits aren't symmetric), then
agreement with Qwen on Q4 (val), and predictions on the hand-labelled test crops and the 26-bounce crops, written
as reads_small_<backbone>.json ({crop id: {number, p}}) for score_reads.py. Weights: small_<backbone>.pt.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

ROOT = Path("/content/small")
EPOCHS, BATCH, LR = 25, 256, 2e-3
SUFFIX = "_r3"     # round 3: as round 2 (Qwen-unsure crops as "not legible", no label smoothing), on crops aligned with the tracks
DEVICE = "cuda"

if not (ROOT / "dataset.npz").exists():   # uploaded in 40 MB parts
    with open(ROOT / "dataset.npz", "wb") as joined:
        for part in sorted(ROOT.glob("dataset.npz.part*")):
            joined.write(part.read_bytes())
data = np.load(ROOT / "dataset.npz")


def heads_of(numbers: np.ndarray) -> np.ndarray:
    """(digits, first, second) per number; -100 where a head doesn't apply (ignored by the loss)."""
    out = np.full((len(numbers), 3), -100, dtype=np.int64)
    for i, number in enumerate(numbers):
        out[i, 0] = len(number)
        if len(number) >= 1:
            out[i, 1] = int(number[0])
        if len(number) == 2:
            out[i, 2] = int(number[1])
    return out


class NumberNet(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        if backbone == "mobilenet":
            net = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1")
            features = net.classifier[0].in_features
            net.classifier = nn.Identity()
        else:
            net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
            features = net.fc.in_features
            net.fc = nn.Identity()
        self.backbone = net
        self.digits, self.first, self.second = nn.Linear(features, 3), nn.Linear(features, 10), nn.Linear(features, 10)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, bgr_uint8: torch.Tensor):
        """bgr_uint8: (N, 64, 96, 3) -> logits of (digits, first, second)."""
        x = bgr_uint8.flip(-1).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(96, 144), mode="bilinear", align_corners=False)   # pretrained features like bigger inputs
        f = self.backbone((x - self.mean) / self.std)
        return self.digits(f), self.first(f), self.second(f)


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Random shift / scale / small rotation and brightness-contrast, on the GPU, uint8 in and out."""
    x = batch.permute(0, 3, 1, 2).float()
    n = x.shape[0]
    angle = (torch.rand(n, device=x.device) - 0.5) * 2 * np.deg2rad(6)
    scale = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1] = torch.cos(angle) / scale, -torch.sin(angle) / scale
    theta[:, 1, 0], theta[:, 1, 1] = torch.sin(angle) / scale, torch.cos(angle) / scale
    theta[:, :, 2] = (torch.rand(n, 2, device=x.device) - 0.5) * 0.15
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    contrast = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.5
    brightness = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 50
    x = (x - 128) * contrast + 128 + brightness
    return x.clamp(0, 255).permute(0, 2, 3, 1).to(torch.uint8)


def read(model: nn.Module, images: np.ndarray) -> list[tuple[str, float]]:
    """(number, probability) per image: the most likely digit count, then the most likely digits."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(images), 1024):
            digits, first, second = (F.softmax(z, -1) for z in model(torch.from_numpy(images[start:start + 1024]).to(DEVICE)))
            for d, a, b in zip(digits.cpu().numpy(), first.cpu().numpy(), second.cpu().numpy()):
                count = int(d.argmax())
                if count == 0:
                    out.append(("", float(d[0])))
                elif count == 1:
                    out.append((str(a.argmax()), float(d[1] * a.max())))
                else:
                    out.append((f"{a.argmax()}{b.argmax()}", float(d[2] * a.max() * b.max())))
    return out


train = data["period"] < 4
images, targets = data["images"], heads_of(data["numbers"])
x_train = torch.from_numpy(images[train]).to(DEVICE)
y_train = torch.from_numpy(targets[train]).to(DEVICE)
summary = {}
for backbone in ("mobilenet", "resnet18"):
    torch.manual_seed(0)
    model = NumberNet(backbone).to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (len(x_train) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=LR, total_steps=steps)
    started = time.time()
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(x_train), device=DEVICE)
        for i in range(len(x_train) // BATCH):
            idx = order[i * BATCH:(i + 1) * BATCH]
            logits = model(augment(x_train[idx]))
            y = y_train[idx]
            loss = sum(F.cross_entropy(z, y[:, k], ignore_index=-100, label_smoothing=0.0) for k, z in enumerate(logits))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        if epoch % 5 == 4 or epoch == EPOCHS - 1:
            val = read(model, images[~train])
            agree = np.mean([n == t for (n, _), t in zip(val, data["numbers"][~train])])
            print(f"{backbone} epoch {epoch + 1}: loss {loss.item():.3f}, agreement with Qwen on Q4 {agree:.3f} "
                  f"({time.time() - started:.0f} s)", flush=True)
    val = read(model, images[~train])
    numbered = data["numbers"][~train] != ""
    confident = np.array([p >= 0.9 for _, p in val])
    summary[backbone] = {
        "q4_agreement": float(np.mean([n == t for (n, _), t in zip(val, data["numbers"][~train])])),
        "q4_numbers_right": float(np.mean([n == t for (n, _), t, k in zip(val, data["numbers"][~train], numbered) if k])),
        "q4_confident_share": float(confident.mean()),
        "q4_confident_agreement": float(np.mean([n == t for (n, _), t, c in zip(val, data["numbers"][~train], confident) if c])),
    }
    reads = {}
    for ids, key in ((data["test_ids"], "test_images"), (data["bounce_ids"], "bounce_images")):
        for crop_id, (number, p) in zip(ids, read(model, data[key])):
            reads[str(crop_id)] = {"number": number, "p": p}
    (ROOT / f"reads_small_{backbone}{SUFFIX}.json").write_text(json.dumps(reads))
    torch.save(model.state_dict(), ROOT / f"small_{backbone}{SUFFIX}.pt")
    print(backbone, json.dumps(summary[backbone]), flush=True)
(ROOT / f"summary{SUFFIX}.json").write_text(json.dumps(summary, indent=1))
print("ALL DONE", flush=True)
