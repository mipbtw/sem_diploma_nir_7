import json, sys
from pathlib import Path

settings = json.loads(Path(sys.argv[1]).read_text())
TRAIN_SOURCE = settings["TRAIN_SOURCE"]
VAL_SOURCE = settings["VAL_SOURCE"]
OUTPUT = settings["OUTPUT"]
SEEDS = settings["SEEDS"]
SIZE = settings["SIZE"]
BATCH_SIZE = settings["BATCH_SIZE"]
ACCUMULATION_STEPS = settings["ACCUMULATION_STEPS"]
WORKERS = settings["WORKERS"]
BF16 = settings["BF16"]
UNCERTAINTY = settings["UNCERTAINTY"]
EARLY_STOPPING = settings["EARLY_STOPPING"]
PRETRAINED = settings["PRETRAINED"]
REPO_COMMIT = settings["REPO_COMMIT"]
import os, sys, json, shutil, hashlib
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path("/content/SegMAN_official")
sys.path.insert(0, str(REPO / "segmentation"))
import torch

print(
    "GPU:",
    torch.cuda.get_device_name(),
    "; Python:",
    sys.version,
    "; Torch:",
    torch.__version__,
    flush=True,
)
import mmcv

print("Official SegMAN imports OK; MMCV:", mmcv.__version__, flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
import segman_training as training
import trainval_staging as staging

training = importlib.reload(training)
staging = importlib.reload(staging)
DATA = Path("/content/segman_s_train_only_data")
DATA.mkdir(exist_ok=True)


def stage(source, destination):
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    with staging.source_files(source) as (files, read):
        index = {"images": {}, "masks": {}}
        for name in sorted(files):
            p = staging.PurePosixPath(name)
            if (
                "__MACOSX" in p.parts
                or p.name.startswith("._")
                or p.suffix.lower() not in staging.EXTENSIONS
            ):
                continue
            parts = [x.lower() for x in p.parts]
            at = [i for i, x in enumerate(parts[:-1]) if x in {"image", "images", "mask", "masks"}]
            if not at:
                continue
            i = at[-1]
            side = "images" if parts[i] in {"image", "images"} else "masks"
            key = staging.PurePosixPath(*p.parts[i + 1 :]).with_suffix("").as_posix()
            index[side][key] = name
        records = []
        for side in index:
            (destination / side).mkdir()
        for number, key in enumerate(sorted(index["images"]), 1):
            for side in index:
                name = index[side][key]
                extension = staging.PurePosixPath(name).suffix.lower()
                target = destination / side / f"{number:06d}{extension}"
                target.write_bytes(read(name))
            records.append(
                dict(
                    sample_id=f"{number:06d}",
                    source_key=key,
                    source_image=index["images"][key],
                    source_mask=index["masks"][key],
                )
            )
        staging.write_csv(destination / "source_manifest.csv", records)
    print(f"Staged {source}: {len(records)} pairs", flush=True)


INPUTS = DATA / "input_archives"
INPUTS.mkdir(exist_ok=True)


def local_source(source, label):
    source = Path(source)
    if source.is_dir():
        return source
    destination = INPUTS / f"{label}.zip"
    temporary = destination.with_suffix(".zip.partial")
    print(f"Copying from Drive: {source.name}", flush=True)
    shutil.copyfile(source, temporary)
    temporary.replace(destination)
    return destination


train_input = local_source(TRAIN_SOURCE, "train")
val_input = local_source(VAL_SOURCE, "val")
stage(train_input, DATA / "train")
stage(val_input, DATA / "val")
cfg = training.Config(
    synthetic_root=str(DATA / "train"),
    real_val_root=str(DATA / "val"),
    output=OUTPUT,
    cache="/content/segman_s_train_cache",
    size=SIZE,
    batch_size=BATCH_SIZE,
    accumulation_steps=ACCUMULATION_STEPS,
    workers=WORKERS,
    seeds=SEEDS,
    epochs=100,
    modes=["curriculum"],
    encoder="segman-s",
    encoder_weights="imagenet",
    pretrained_path=PRETRAINED,
    pretrained_sha256=hashlib.sha256(Path(PRETRAINED).read_bytes()).hexdigest(),
    repository_root=str(REPO),
    repository_commit=REPO_COMMIT,
    early_stopping=EARLY_STOPPING,
    patience=15,
    min_delta=0.0,
    bf16=BF16,
    uncertainty=UNCERTAINTY,
    strict_determinism=False,
    augmentation=True,
)
cfg.active_seeds = settings["ACTIVE_SEEDS"]
report = training.train_only(DATA / "train", DATA / "val", cfg)
print(json.dumps(report, ensure_ascii=False, indent=2))
print("Training finished. Checkpoints:", OUTPUT, flush=True)
