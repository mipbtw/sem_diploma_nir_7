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
EXPECTED_TRAIN = settings["EXPECTED_TRAIN"]
import os, sys, json, shutil, hashlib, gc

os.environ["MPLBACKEND"] = "Agg"
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segformer_plain_training as training
import sem_test_suite as preparation

print("GPU:", torch.cuda.get_device_name(), "; Torch:", torch.__version__, flush=True)
weights = Path(PRETRAINED)
weights.mkdir(parents=True, exist_ok=True)
revision_file = weights / "imagenet_revision.json"
weight_names = ("model.safetensors", "pytorch_model.bin")
if not (
    revision_file.exists()
    and (weights / "config.json").exists()
    and any(((weights / n).exists() for n in weight_names))
):
    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().model_info("nvidia/mit-b2").sha
    print("Downloading ImageNet MiT-B2 encoder:", revision, flush=True)
    snapshot_download(
        repo_id="nvidia/mit-b2",
        revision=revision,
        local_dir=str(weights),
        allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin"],
    )
    revision_file.write_text(json.dumps({"repo": "nvidia/mit-b2", "revision": revision}))
revision = json.loads(revision_file.read_text())["revision"]


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


weight_file = next((weights / n for n in weight_names if (weights / n).exists()))
weights_digest = digest_file(weight_file)
cfg = training.Config(
    output=OUTPUT,
    cache="/content/segformer_train_cache_v1",
    size=SIZE,
    batch_size=BATCH_SIZE,
    accumulation_steps=ACCUMULATION_STEPS,
    workers=WORKERS,
    seeds=SEEDS,
    pretrained_path=PRETRAINED,
    pretrained_sha256=weights_digest,
    repository_root="nvidia/mit-b2",
    repository_commit=revision,
    bf16=BF16,
    uncertainty=UNCERTAINTY,
    early_stopping=EARLY_STOPPING,
    min_delta=0.0,
    augmentation=True,
    expected_train=EXPECTED_TRAIN,
    expected_val=1200,
)
DATA = Path("/content/sem_plain_protocol_data_v1")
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
val_items = training.pairs(DATA / "val")
for seed in settings["ACTIVE_SEEDS"]:
    folder = Path(OUTPUT) / f"seed_{seed}"
    metrics_path = folder / "validation_best" / "metrics.json"
    if metrics_path.exists():
        print(f"Reusing best-checkpoint validation metrics: seed={seed}", flush=True)
        continue
    checkpoint = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=False)
    model = training.make_model(cfg, pretrained=False).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    dl = training.loader(training.SEMInferenceDataset(val_items, cfg), cfg, seed, False)
    metrics = training.evaluate7(
        model,
        dl,
        cfg,
        torch.device("cuda"),
        save=folder / "validation_best",
        full=True,
        save_predictions=False,
    )
    training.dump_json(
        folder / "validation_best" / "checkpoint.json",
        dict(epoch=checkpoint["epoch"], seed=seed, train_pairs=EXPECTED_TRAIN),
    )
    print(f"Best checkpoint validation seed={seed}: {metrics}", flush=True)
    del model, checkpoint, dl
    gc.collect()
    torch.cuda.empty_cache()
print("Training/validation finished. Saved results:", OUTPUT, flush=True)
