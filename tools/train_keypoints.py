"""Train the RF-DETR keypoint model on the AFL ground keypoint dataset.

    python tools/train_keypoints.py <dataset_dir> <output_dir> [--epochs 200] [--resolution 576] ...

<dataset_dir> is what `footylab keypoints export` writes (train/valid/test COCO folders). Runs the same
way on a Colab GPU (`colab run`) or on a CPU for a smoke test (tiny epochs and resolution). Writes
rf-detr's checkpoints to <output_dir>, plus run.json with the settings and validation metrics.

Needs `rfdetr[train]` from rf-detr's develop branch (keypoint preview), as in
notebooks/rfdetr_keypoint_preview_sport_keypoints_colab.ipynb.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--resolution", type=int, default=576, help="square input size, a multiple of 24 (the model card uses 576)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4, help="batches per optimiser step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-encoder", type=float, default=1.5e-4)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: rf-detr's choice)")
    parser.add_argument("--resume", type=Path, help="carry on from this last.ckpt (e.g. after Colab reclaims the VM)")
    parser.add_argument("--weights", type=Path,
                        help="start from these trained weights instead of rf-detr's (e.g. a lower-lr top-up of a finished run)")
    args = parser.parse_args()

    from rfdetr import RFDETRKeypointPreview
    from rfdetr.datasets._keypoint_schema import infer_coco_keypoint_schema

    schema = infer_coco_keypoint_schema(args.dataset_dir / "train" / "_annotations.coco.json")
    if schema.keypoint_flip_pairs:  # the schema's names are chosen so this never happens; see footylab.keypoints.schema
        raise SystemExit(f"Unexpected flip pairs {schema.keypoint_flip_pairs}: horizontal flips would corrupt labels.")
    print(f"classes {schema.class_names}, keypoints per class {schema.num_keypoints_per_class}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights = {"pretrain_weights": str(args.weights)} if args.weights else {}
    model = RFDETRKeypointPreview(
        resolution=args.resolution, num_classes=len(schema.class_names),
        num_keypoints_per_class=schema.num_keypoints_per_class, **weights,
    )
    settings = {
        "dataset_file": "roboflow", "dataset_dir": str(args.dataset_dir), "class_names": schema.class_names,
        "keypoint_oks_sigmas": schema.keypoint_oks_sigmas, "epochs": args.epochs, "lr": args.lr,
        "lr_encoder": args.lr_encoder, "resolution": args.resolution, "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum, "use_ema": True, "run_test": False, "output_dir": str(args.output_dir),
    }
    if args.device:
        settings["device"] = args.device
    if args.resume:
        settings["resume"] = str(args.resume)
    started = time.time()
    model.train(**settings)
    training_only = ("epochs", "lr", "lr_encoder", "grad_accum_steps", "use_ema")
    metrics = model.evaluate(split="val", **{key: value for key, value in settings.items() if key not in training_only})

    run = {"settings": {k: v for k, v in settings.items() if k != "class_names"}, "class_names": schema.class_names,
           "num_keypoints_per_class": schema.num_keypoints_per_class, "train_seconds": round(time.time() - started),
           "validation": metrics}
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=1, default=str))
    print(json.dumps(run["validation"], default=str)[:2000], flush=True)


if __name__ == "__main__":
    main()
