"""A small jersey-number classifier that reads numbers on the CPU, in place of the vision-language model.

Trained on Melbourne v GWS (round 1 2025), quarters 1-3, from Qwen3-VL-4B's reads of every tracked player box
60 px and taller once a second (objects.numbers): 43,724 crops it read confidently as a number, and 15,804 it
confidently read as no number or was unsure of, as "not legible" (tools/numbers). An ImageNet-pretrained
torchvision backbone (BSD-3) with three heads: how many digits (0 = no legible number, 1 or 2), the first digit
and the second. A number's probability is the product of its heads', so numbers never seen in training can still
be read. Input: the back crops numbers.back_crop cuts, resized to INPUT (w x h), BGR.

On the owner's 197 hand-labelled side-camera crops, at p >= 0.9 (numbers.MIN_P): 47 right, 2 wrong, 26 missed,
0 false reads on the 122 with no legible number; Qwen3-VL-4B on the same crops: 46, 5, 24 and 2. About 500 crops a
second on 4 CPU cores (a whole match, with its video decoding, about an hour). One match, so other kits and
cameras are untested.

Checkpoint: a torch file holding {"backbone": "mobilenet" | "resnet18", "state_dict": ...}.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

INPUT = (96, 64)          # crops are resized to this (w, h) before the network, as in training
BATCH = 256


def build(backbone: str):
    """The network, untrained (no download: the checkpoint supplies every weight)."""
    import torch
    import torch.nn.functional as F
    import torchvision
    from torch import nn

    class NumberNet(nn.Module):
        def __init__(self):
            super().__init__()
            if backbone == "mobilenet":
                net = torchvision.models.mobilenet_v3_small(weights=None)
                features = net.classifier[0].in_features
                net.classifier = nn.Identity()
            else:
                net = torchvision.models.resnet18(weights=None)
                features = net.fc.in_features
                net.fc = nn.Identity()
            self.backbone = net
            self.digits, self.first, self.second = nn.Linear(features, 3), nn.Linear(features, 10), nn.Linear(features, 10)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, bgr_uint8):
            """(N, 64, 96, 3) BGR uint8 -> logits of (digits, first, second)."""
            x = bgr_uint8.flip(-1).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(96, 144), mode="bilinear", align_corners=False)
            f = self.backbone((x - self.mean) / self.std)
            return self.digits(f), self.first(f), self.second(f)

    return NumberNet()


class SmallReader:
    """Reads numbers off back crops with the classifier; the same read() as numbers.Reader."""

    def __init__(self, checkpoint: Path, device: str = "cpu"):
        import torch

        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        self.torch, self.device = torch, device
        self.model = build(saved["backbone"]).to(device)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()

    def read(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, float]]:
        """(number, probability) per crop: '' for no legible number."""
        import cv2

        torch = self.torch
        results = []
        for first in range(0, len(crops_bgr), BATCH):
            batch = np.stack([cv2.resize(crop, INPUT, interpolation=cv2.INTER_AREA if crop.shape[0] > INPUT[1]
                                         else cv2.INTER_LINEAR) for crop in crops_bgr[first:first + BATCH]])
            with torch.no_grad():
                digits, tens, units = (torch.softmax(z, -1).cpu().numpy()
                                       for z in self.model(torch.from_numpy(batch).to(self.device)))
            results += [_decode(d, a, b) for d, a, b in zip(digits, tens, units)]
        return results


def _decode(digits: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[str, float]:
    """The most likely digit count, then the most likely digits; the probability is their product."""
    count = int(digits.argmax())
    if count == 0:
        return "", float(digits[0])
    if count == 1:
        return str(first.argmax()), float(digits[1] * first.max())
    return f"{first.argmax()}{second.argmax()}", float(digits[2] * first.max() * second.max())
