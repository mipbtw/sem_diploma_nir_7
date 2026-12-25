import csv
import json
import shutil
from pathlib import Path
import runtime
from runtime import APP, run, digest_file

PROJECT = APP.parent
MERGED = "merged_six_80_20_v1"
PLAIN = "segformer_b2_plain_fp32_v1"
NAMES = {"unet": "U-Net", "offseg": "OffSeg-B", "segman": "SegMAN-S", "segformer": "SegFormer-B2"}
PRETRAINED = {
    "segman": "SegMAN_Encoder_s.pth.tar",
    "offseg": "pretrained/eformer_s2_450.pth",
    "segformer": "pretrained/mit-b2",
}
COMMITS = {
    "segman": "9ced66ab27f23b0dbc1b0a2fe0ba42e133c55ac8",
    "offseg": "a203f52fb66399517c49f5acda3aaf931804036e",
}
TEST_FILES = ("LithoBench-PDE.zip", "nist_prepared.zip", "REFICS_dataset_25.zip")


def groups(root, arch):
    base = Path(root) / MERGED
    if arch == "segman":
        return [
            (base / "segman_s_seed52_batch8_acc4_v1", [52]),
            (base / "segman_s_seed53_54_batch8_acc4_v3", [53, 54]),
        ]
    folder = {
        "segformer": Path(root) / PLAIN / "train_4800",
        "unet": base / "unet_seed52_53_54_batch8_acc4_fp32_v1",
        "offseg": base / "offseg_b_seed52_53_54_batch8_acc4_v1",
    }[arch]
    return [(folder, [52, 53, 54])]


def checkpoint(root, arch, folder, seed):
    rel = Path(f"seed_{seed}") / "best_model.pt"
    path = folder / rel
    if arch == "segformer" and (not path.exists()) and (not path.parent.exists()):
        direct = Path(root) / PLAIN / rel
        if direct.is_file():
            return direct
    return path


def family(arch):
    return arch if arch in ("offseg", "segman") else "standard"


def train(root, arch):
    root = Path(root)
    for out, seeds in groups(root, arch):
        pending = []
        for seed in seeds:
            best = checkpoint(root, arch, out, seed)
            folder = best.parent
            if (folder / "training_complete.json").exists():
                continue
            elif best.is_file() and (not (folder / "last.pt").exists()):
                print("Сохраняю готовые веса без last.pt", best)
            elif folder.parent != out:
                print("Найдены веса в отдельной папке", best)
            else:
                pending.append(seed)
        if not pending:
            print(NAMES[arch], seeds, "— веса уже есть")
            continue
        train_zip, val_zip = (root / "synthetic_train.zip", root / "synthetic_val.zip")
        weights = root / PRETRAINED.get(arch, "")
        out.mkdir(parents=True, exist_ok=True)
        runtime.LOG = out / "setup_and_training.log"
        python, env = runtime.environment(family(arch))
        config = dict(
            TRAIN_SOURCE=str(train_zip),
            VAL_SOURCE=str(val_zip),
            OUTPUT=str(out),
            SIZE=512,
            BATCH_SIZE=8,
            ACCUMULATION_STEPS=4,
            WORKERS=2,
            SEEDS=seeds,
            ACTIVE_SEEDS=pending,
            BF16=False,
            UNCERTAINTY=False,
            EARLY_STOPPING=True,
            PRETRAINED=str(weights),
            REPO_COMMIT=COMMITS.get(arch),
            EXPECTED_TRAIN=4800,
        )
        script = PROJECT / arch / "train.py"
        settings = script.with_name("settings.json")
        settings.write_text(json.dumps(config, indent=2))
        print(NAMES[arch], pending, out, flush=True)
        run([python, "-u", script, settings], env=env)


def plan(root, result, models):
    jobs = []
    for arch in models:
        for folder, seeds in groups(root, arch):
            for seed in seeds:
                path = checkpoint(root, arch, folder, seed)
                jobs.append(
                    dict(
                        name=NAMES[arch],
                        arch=arch,
                        seed=seed,
                        checkpoint=str(path),
                        output=str(Path(result) / NAMES[arch] / f"seed_{seed}"),
                        pretrained_path=str(Path(root) / PRETRAINED["segformer"]),
                        size=None,
                        batch_size=16,
                        workers=2,
                        bf16=False,
                        save_predictions=False,
                        metric_workers=4,
                        chunk_images=2048,
                    )
                )
    return jobs


def evaluate(root, result, models=tuple(NAMES)):
    result = Path(result)
    jobs = plan(root, result, models)
    archives = [Path(root) / name for name in TEST_FILES]
    result.mkdir(parents=True, exist_ok=True)
    runtime.LOG = result / "evaluation_setup.log"
    python, _ = runtime.environment("standard")
    test, signature = prepare(*archives, python)
    for i, job in enumerate(jobs, 1):
        print(i, "/", len(jobs), job["name"], job["seed"], flush=True)
        python, env = runtime.environment(family(job["arch"]))
        job.update(data=str(test), dataset_signature=signature)
        job_file = APP / f"eval_job_{i:03d}.json"
        job_file.write_text(json.dumps(job))
        run([python, "-u", APP / "evaluate_model.py", job_file], env=env)
    return summarize(jobs, result)


def prepare(LITHO_SOURCE, NIST_SOURCE, REFICS_SOURCE, STANDARD_PY):
    REFICS_MASK_THRESHOLD = 102
    DATA = PROJECT / "test_data"
    DATA.mkdir(exist_ok=True)
    archives = DATA / "archives"
    archives.mkdir(exist_ok=True)
    inputs = {}
    signature = {"refics_threshold": REFICS_MASK_THRESHOLD, "sources": {}}
    for name, source in [("litho", LITHO_SOURCE), ("nist", NIST_SOURCE), ("refics", REFICS_SOURCE)]:
        source = Path(source)
        target = archives / (name + ".zip")
        marker = target.with_suffix(".source.json")
        stamp = dict(path=str(source), size=source.stat().st_size, mtime_ns=source.stat().st_mtime_ns)
        if not (target.exists() and marker.exists() and (json.loads(marker.read_text()) == stamp)):
            print("Copying ZIP:", source.name, flush=True)
            temporary = target.with_suffix(".partial")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
            marker.write_text(json.dumps(stamp))
        inputs[name] = str(target)
        signature["sources"][name] = dict(sha256=digest_file(target), source_path=str(source))
    TEST = DATA / "test"
    marker = TEST / "EVALUATION_PREPARATION_COMPLETE.json"
    if not (
        marker.exists()
        and json.loads(marker.read_text()) == signature
        and (not (TEST / "INCOMPLETE.txt").exists())
    ):
        if TEST.exists():
            shutil.rmtree(TEST)
        config = dict(inputs, out=str(TEST), threshold=REFICS_MASK_THRESHOLD)
        f = APP / "prepare_job.json"
        f.write_text(json.dumps(config))
        run([STANDARD_PY, "-u", APP / "prepare_test.py", f])
        marker.write_text(json.dumps(signature))
    else:
        print("Reusing prepared test collection.", flush=True)
    return (TEST, signature)


def summarize(jobs, RESULT):
    rows = []
    grouped = {}
    metric_names = (
        "miou",
        "dice",
        "boundary_iou",
        "hd95_px",
        "assd_px",
        "merge",
        "split",
        "empty_contour_failure",
        "gt_objects",
        "pred_objects",
        "images",
        "empty_contour_failure_count",
        "merge_total",
        "split_total",
        "nonempty_contour_pair_count",
        "both_empty_count",
        "distance_penalty_count",
    )
    for job in jobs:
        r = json.loads((Path(job["output"]) / "test_complete.json").read_text())
        for dataset, values in r["datasets"].items():
            row = dict(
                model=job["name"],
                seed=job["seed"],
                checkpoint_epoch=r["checkpoint_epoch"],
                dataset=dataset,
                **values,
            )
            rows.append(row)
            grouped.setdefault((job["name"], dataset), []).append(values)
    with (RESULT / "all_models_per_seed.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import statistics

    summary = []
    for (model, dataset), values in grouped.items():
        for metric in metric_names:
            v = [r[metric] for r in values if r[metric] is not None]
            summary.append(
                dict(
                    model=model,
                    dataset=dataset,
                    metric=metric,
                    mean=statistics.mean(v) if v else None,
                    std=statistics.stdev(v) if len(v) > 1 else None,
                    n=len(v),
                )
            )
    with (RESULT / "summary_models_seeds.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (RESULT / "summary_models_seeds.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Результаты сохранены в", RESULT)
    return summary
