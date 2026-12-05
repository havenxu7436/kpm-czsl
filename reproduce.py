"""Train a backbone, freeze it, fit KPM and evaluate closed and open worlds."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
TROIKA_REVISION = "1f3c546d2ba653e4e2918f0a0437496cd6dbb588"
PRETRAINED = {
    "cpf": (
        "https://github.com/lukemelas/PyTorch-Pretrained-ViT/releases/download/0.0.2/B_16.pth",
        "44c240459c1ea629309fd90907d6b3224e6f595fcf1c4d0a5050d1cc1f36b35f",
    ),
    "clip": (
        "https://openaipublic.azureedge.net/clip/models/"
        "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
        "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836",
    ),
}


def call(script, *args, capture=False):
    cmd = [sys.executable, str(ROOT / script), *map(str, args)]
    print("+", subprocess.list2cmdline(cmd), flush=True)
    return subprocess.run(
        cmd, check=True, stdout=subprocess.PIPE if capture else None, text=True
    ).stdout


def pretrained_weights(directory, backbone):
    url, expected = PRETRAINED["cpf" if backbone == "cpf" else "clip"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / url.rsplit("/", 1)[1]
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = target if target.exists() else Path(tmp) / target.name
        if path != target:
            print(f"Downloading {target.name}", flush=True)
            with urlopen(url, timeout=120) as source, path.open("wb") as out:
                shutil.copyfileobj(source, out, length=1 << 20)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}: {digest}")
        if path != target:
            path.replace(target)
    return target


def troika_checkout(code):
    if code is None:
        folder = ROOT.parent / "Troika"
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                clone = Path(tmp) / "Troika"
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--no-checkout",
                        "https://github.com/bighuang624/Troika.git",
                        clone,
                    ],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", clone, "checkout", "--detach", TROIKA_REVISION],
                    check=True,
                )
                clone.rename(folder)
        revision = subprocess.check_output(
            ["git", "-C", folder, "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != TROIKA_REVISION:
            raise ValueError(
                f"Expected Troika {TROIKA_REVISION} at {folder}. See docs/usage.md."
            )
        code = folder / "code"
    if not (code / "model/troika.py").is_file():
        raise ValueError(f"Expected the pinned Troika code directory at {code}")
    return code.resolve()


def kpm_stages(args, data, weights, output, code, clip, seed):
    common = [
        "--backbone",
        args.backbone,
        "--dataset",
        args.dataset,
        "--data",
        data,
        "--checkpoint",
        weights,
        "--batch-size",
        args.extract_batch,
        "--workers",
        args.workers,
    ]
    phases = [("train", "cw"), ("val", "cw"), ("test", "cw"), ("test", "ow")]
    if code:
        phases.insert(2, ("val", "ow"))
    for split, world in phases:
        extra = []
        if code:
            suffix = "-ow.yml" if world == "ow" else ".yml"
            config = code / "config/troika" / (args.dataset + suffix)
            extra = ["--troika-code", code, "--config", config, "--clip-weights", clip]
        call(
            "extract.py",
            *common,
            *extra,
            "--split",
            split,
            "--world",
            world,
            "--out",
            output / f"{split}-{world}",
        )
    head = output / "head.pt"
    call(
        "train.py",
        "--train",
        output / "train-cw",
        "--val",
        output / "val-cw",
        "--out",
        head,
        "--seed",
        seed,
    )
    extra = []
    for world in ("cw", "ow"):
        if code and world == "ow":
            extra = ["--feasibility", code / "data" / f"feasibility_{args.dataset}.pt"]
            result = call(
                "evaluate.py",
                "--cache",
                output / "val-ow",
                "--head",
                head,
                *extra,
                capture=True,
            )
            threshold = json.loads(result)["threshold"]
            (output / "calibration.json").write_text(result, encoding="utf8")
            extra += ["--threshold", threshold]
        result = call(
            "evaluate.py",
            "--cache",
            output / f"test-{world}",
            "--head",
            head,
            *extra,
            capture=True,
        )
        (output / f"test-{world}.json").write_text(result, encoding="utf8")
        print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backbone", choices=["cpf", "clip-cpf", "troika"])
    p.add_argument("dataset", choices=["ut-zappos", "mit-states", "cgqa"])
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--clip-selection",
        choices=["cw", "ow"],
        default="cw",
        help="CLIP-based CPF validation profile",
    )
    p.add_argument("--data-root", type=Path, default=Path("datasets"))
    p.add_argument("--data", type=Path, help="Existing prepared benchmark directory")
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--out", type=Path)
    p.add_argument("--troika-code", type=Path)
    p.add_argument(
        "--from-backbone", type=Path, help="Use a backbone you have already trained"
    )
    p.add_argument(
        "--clip-weights",
        type=Path,
        help="CLIP file for an already trained Troika model",
    )
    p.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 4)
    p.add_argument("--extract-batch", type=int, default=16)
    p.add_argument(
        "--micro-batch", type=int, help="CPF-family training micro-batch size"
    )
    args = p.parse_args()
    if args.clip_selection != "cw" and args.backbone != "clip-cpf":
        p.error("--clip-selection applies to clip-cpf")
    if (
        args.workers < 0
        or args.extract_batch < 1
        or (args.micro_batch is not None and args.micro_batch < 1)
    ):
        p.error("Use a nonnegative worker count and positive batch sizes")
    if args.micro_batch is not None and args.backbone == "troika":
        p.error("Troika uses its upstream batch size")
    seed = (
        args.seed
        if args.seed is not None
        else (0 if args.backbone == "troika" else 3351)
    )
    profile = "-" + args.clip_selection if args.backbone == "clip-cpf" else ""
    out = (
        args.out
        or Path("runs") / args.backbone / args.dataset / f"seed-{seed}{profile}"
    ).resolve()
    if out.exists():
        p.error(f"Choose a fresh output directory: {out}")
    data = (
        args.data if args.data is not None else args.data_root / args.dataset
    ).resolve()
    if not data.is_dir() and args.data is None:
        call("scripts/prepare_data.py", args.dataset, "--root", args.data_root)
    if not (data / "compositional-split-natural/train_pairs.txt").is_file():
        p.error(f"Missing prepared dataset at {data}")
    code = troika_checkout(args.troika_code) if args.backbone == "troika" else None
    if args.from_backbone and not args.from_backbone.is_file():
        p.error(f"Missing backbone: {args.from_backbone}")
    clip = args.clip_weights
    if args.from_backbone is None or (code and clip is None):
        pretrained = pretrained_weights(args.weights_dir.resolve(), args.backbone)
        if code:
            clip = pretrained
    if code and not clip.is_file():
        p.error(f"Missing CLIP weights: {clip}")
    out.mkdir(parents=True)
    weights = args.from_backbone
    if weights is None:
        weights = out / "backbone.pt"
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            selected = Path(tmp) / "backbone.pt"
            common = [
                "--data",
                data,
                "--pretrained",
                pretrained,
                "--checkpoint",
                selected,
                "--seed",
                seed,
                "--workers",
                args.workers,
            ]
            if code:
                call("scripts/train_troika.py", args.dataset, "--code", code, *common)
            else:
                extra = ["--micro-batch", args.micro_batch] if args.micro_batch else []
                call(
                    "train_backbone.py",
                    args.backbone,
                    args.dataset,
                    "--selection-world",
                    args.clip_selection,
                    *common,
                    *extra,
                )
            selected.rename(weights)
    kpm_stages(args, data, weights, out, code, clip, seed)


if __name__ == "__main__":
    main()
