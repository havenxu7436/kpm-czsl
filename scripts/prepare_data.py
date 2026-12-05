"""Download a benchmark and prepare the natural compositional split."""

import argparse
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

MIT_UT = (
    "AaronWu901225/MIT_states_UT_zappos",
    "d3f1d1b05431a92aed318c5dd9f660866fcfa2a6",
    "dataset.zip",
)
CGQA = ("nihalnayak/cgqa", "44a49dcc7277e15bdfd631bf0de5707da47e13d6", "cgqa.zip")
ARCHIVES = {"mit-states": MIT_UT, "ut-zappos": MIT_UT, "cgqa": CGQA}
PREFIXES = {"mit-states": "dataset/mitstates", "ut-zappos": "dataset/ut-zappos"}
SPLIT = "compositional-split-natural"
METADATA = f"metadata_{SPLIT}.t7"


def prepare(dataset, root, archive):
    dest = root / dataset
    if dest.exists():
        raise SystemExit(f"Destination already exists: {dest}")
    root.mkdir(parents=True, exist_ok=True)
    if archive is None:
        from huggingface_hub import hf_hub_download

        repo_id, revision, filename = ARCHIVES[dataset]
        archive = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            filename=filename,
            cache_dir=root / ".archives",
        )
    with ZipFile(archive) as package, TemporaryDirectory(dir=root) as temp:
        if dataset == "cgqa":
            locations = [
                PurePosixPath(n).parent
                for n in package.namelist()
                if PurePosixPath(n).name == METADATA and "__MACOSX" not in n
            ]
            if len(locations) != 1:
                raise ValueError("Expected one C-GQA natural-split metadata file")
            prefix = locations[0]
        else:
            prefix = PurePosixPath(PREFIXES[dataset])
        stage = Path(temp) / dataset
        count = 0
        for member in package.infolist():
            name = PurePosixPath(member.filename)
            if member.is_dir() or not name.is_relative_to(prefix):
                continue
            parts = name.relative_to(prefix).parts
            if not parts or parts[0] not in ("images", SPLIT, METADATA):
                continue
            if any(p == ".." or "\\" in p or ":" in p for p in parts):
                raise ValueError(f"Invalid archive path: {name}")
            target = stage.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            if parts[0] == "images":
                count += 1
        required = [
            stage / METADATA,
            *(stage / SPLIT / f"{s}_pairs.txt" for s in ("train", "val", "test")),
        ]
        if not count or not all(p.is_file() for p in required):
            raise ValueError(f"Missing images or natural-split files for {dataset}")
        stage.rename(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded ZIP")
    args = parser.parse_args()
    prepare(args.dataset, args.root, args.archive)
