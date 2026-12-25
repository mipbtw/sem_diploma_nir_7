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

os.environ["MPLBACKEND"] = "Agg"
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offseg_training as training
import trainval_staging as preparation

print("GPU:", torch.cuda.get_device_name(), "; Torch:", torch.__version__, flush=True)
weights = Path(PRETRAINED)
weights.parent.mkdir(parents=True, exist_ok=True)
if not weights.exists():
    import gdown

    temporary = weights.with_suffix(".download.pth")
    print("Downloading official ImageNet EfficientFormerV2-S2 checkpoint...", flush=True)
    result = gdown.download(id="1gjbFyB5T_yAkmzHNuXEljqScYVQZafMQ", output=str(temporary), quiet=False)
    temporary.replace(weights)
weights_digest = hashlib.sha256(weights.read_bytes()).hexdigest()
cfg = training.Config(
    output=OUTPUT,
    cache="/content/offseg_train_cache_v1",
    size=SIZE,
    batch_size=BATCH_SIZE,
    accumulation_steps=ACCUMULATION_STEPS,
    workers=WORKERS,
    seeds=SEEDS,
    pretrained_path=PRETRAINED,
    pretrained_sha256=weights_digest,
    repository_root="/content/OffSeg_official",
    repository_commit=REPO_COMMIT,
    bf16=BF16,
    uncertainty=UNCERTAINTY,
    early_stopping=EARLY_STOPPING,
    min_delta=0.0,
    augmentation=True,
)
DATA = Path("/content/sem_protocol_data")
cfg.synthetic_root = str(DATA / "train")
cfg.real_val_root = str(DATA / "val")
DATA.mkdir(exist_ok=True)


def stage(source, destination):
    destination = Path(destination)
    source = Path(source)
    stamp = {
        "source": str(source),
        "size": source.stat().st_size,
        "mtime_ns": source.stat().st_mtime_ns,
    }
    marker = destination / "STAGING_COMPLETE.json"
    if source.is_file() and marker.exists() and (json.loads(marker.read_text()) == stamp):
        print(f"Reusing local pairs: {destination}", flush=True)
        return
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    with preparation.source_files(source) as (files, read):
        index = {"images": {}, "masks": {}}
        for name in sorted(files):
            p = preparation.PurePosixPath(name)
            if (
                "__MACOSX" in p.parts
                or p.name.startswith("._")
                or p.suffix.lower() not in preparation.EXTENSIONS
            ):
                continue
            parts = [x.lower() for x in p.parts]
            at = [i for i, x in enumerate(parts[:-1]) if x in {"image", "images", "mask", "masks"}]
            if not at:
                continue
            i = at[-1]
            side = "images" if parts[i] in {"image", "images"} else "masks"
            key = preparation.PurePosixPath(*p.parts[i + 1 :]).with_suffix("").as_posix()
            index[side][key] = name
        records = []
        for side in index:
            (destination / side).mkdir()
        for number, key in enumerate(sorted(index["images"]), 1):
            for side in index:
                name = index[side][key]
                extension = preparation.PurePosixPath(name).suffix.lower()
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
        preparation.write_csv(destination / "source_manifest.csv", records)
    marker.write_text(json.dumps(stamp))
    print(f"Staged {source}: {len(records)} pairs", flush=True)


INPUTS = DATA / "input_archives"
INPUTS.mkdir(exist_ok=True)


def local_source(source, label):
    source = Path(source)
    if source.is_dir():
        return source
    destination = INPUTS / f"{label}.zip"
    temporary = destination.with_suffix(".zip.partial")
    stamp = {
        "source": str(source),
        "size": source.stat().st_size,
        "mtime_ns": source.stat().st_mtime_ns,
    }
    marker = destination.with_suffix(".source.json")
    if destination.exists() and marker.exists() and (json.loads(marker.read_text()) == stamp):
        print(f"Reusing local ZIP: {destination}", flush=True)
        return destination
    print(f"Copying from Drive: {source.name}", flush=True)
    shutil.copyfile(source, temporary)
    temporary.replace(destination)
    marker.write_text(json.dumps(stamp))
    return destination


train_input = local_source(TRAIN_SOURCE, "train")
val_input = local_source(VAL_SOURCE, "val")
stage(train_input, DATA / "train")
stage(val_input, DATA / "val")
cfg.active_seeds = settings["ACTIVE_SEEDS"]
training.train_runs(DATA / "train", DATA / "val", cfg)
print("Training and validation finished. Saved results:", OUTPUT, flush=True)
