import os

os.environ["MPLBACKEND"] = "Agg"
import sys, json, hashlib, importlib, gc, subprocess
from pathlib import Path
from types import SimpleNamespace
import torch
import sem_inference_common as metrics


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def clean_state(state):
    for prefix in ("module.", "_orig_mod."):
        if all((k.startswith(prefix) for k in state)):
            state = {k[len(prefix) :]: v for k, v in state.items()}
    return state


def run(job_file):
    job = json.loads(Path(job_file).read_text())
    path = Path(job["checkpoint"])
    print("Evaluation only:", job["name"], "seed", job["seed"], path, flush=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cp = torch.load(path, map_location="cpu", weights_only=False)
    config = cp.get("config", {}) if isinstance(cp, dict) else {}
    state = cp.get("model", cp.get("state_dict", cp)) if isinstance(cp, dict) else cp
    state = clean_state(state)
    epoch = cp.get("epoch") if isinstance(cp, dict) else None
    data = dict(config)
    data.setdefault(
        "encoder",
        {
            "unet": "resnet34",
            "segformer": "mit-b2",
            "directional": "mit-b2",
            "segman": "segman-s",
            "segman_cnn": "segman-s",
            "offseg": "offseg-b",
        }[job["arch"]],
    )
    data.setdefault("size", 512)
    if job["size"] is not None:
        data["size"] = job["size"]
    data.update(batch_size=job["batch_size"], workers=job["workers"], bf16=job["bf16"])
    data["repository_root"] = (
        "/content/OffSeg_official" if job["arch"] == "offseg" else "/content/SegMAN_official"
    )
    if job["arch"] == "segformer":
        data["pretrained_path"] = job["pretrained_path"]
        data["decoder_hidden_size"] = state["network.decode_head.classifier.weight"].shape[1]
    data.update(metric_workers=job["metric_workers"], chunk_images=job["chunk_images"])
    cfg = SimpleNamespace(**data)
    module = importlib.import_module("eval_arch_" + job["arch"])
    model = module.make_model(cfg)
    model.load_state_dict(state, strict=True)
    del state, cp
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).requires_grad_(False).eval()
    destination = Path(job["output"])
    destination.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        architecture=job["arch"],
        checkpoint=str(path),
        checkpoint_sha256=digest(path),
        checkpoint_epoch=epoch,
        seed=job["seed"],
        model_config=config,
        input_size=cfg.size,
        batch_size=cfg.batch_size,
        bf16=cfg.bf16,
        dataset_signature=job["dataset_signature"],
        model_source_sha256=digest(Path(module.__file__)),
        metric_source_sha256=digest(Path(metrics.__file__)),
        distance_policy="empty_one_diagonal_v1",
        save_predictions=job["save_predictions"],
    )
    p = destination / "evaluation_protocol.json"
    cached = p.exists() and json.loads(p.read_text()) == protocol
    metrics.dump_json(p, protocol)
    metrics.dump_json(
        destination / "environment.json",
        dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
            pip_freeze=subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        ),
    )
    result = dict(name=job["name"], seed=job["seed"], checkpoint_epoch=epoch, datasets={})
    for name in ("LithoBench-PDE", "NIST", "REFICS"):
        folder = destination / name
        if not cached and folder.exists():
            import shutil

            previous = destination / "previous"
            previous.mkdir(exist_ok=True)
            import tempfile

            shutil.move(str(folder), str(Path(tempfile.mkdtemp(dir=previous)) / name))
        finished = folder / "metrics.json"
        if cached and finished.exists() and (folder / "per_image.csv").exists():
            print("Reusing completed dataset:", name, flush=True)
            score = json.loads(finished.read_text())
        else:
            items = metrics.pairs(Path(job["data"]) / name)
            dataset = metrics.SEMInferenceDataset(items, cfg)
            dl = metrics.loader(dataset, cfg, job["seed"], False)
            print(name, ":", len(dataset), "images; no SDF/cutline cache.", flush=True)
            score = metrics.evaluate7(
                model, dl, cfg, device, folder, full=True, save_predictions=job["save_predictions"]
            )
        result["datasets"][name] = score
    metrics.dump_json(destination / "test_complete.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
