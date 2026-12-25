import os

os.environ["MPLBACKEND"] = "Agg"
import csv, json, math, random
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and (not math.isfinite(x)):
            return None
        return x

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def pairs(root):
    root = Path(root)
    image_dir = root / ("images" if (root / "images").is_dir() else "image")
    mask_dir = root / ("masks" if (root / "masks").is_dir() else "mask")
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    def index(folder):
        out = {}
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                k = p.relative_to(folder).with_suffix("").as_posix()
                out[k] = p
        return out

    a, b = (index(image_dir), index(mask_dir))
    return [(a[k], b[k]) for k in sorted(a)]


class SEMInferenceDataset(Dataset):
    def __init__(self, items, cfg):
        self.items = items
        self.cfg = cfg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image_path, _ = self.items[index]
        with Image.open(image_path) as im:
            a = (
                np.array(
                    im.convert("L").resize((self.cfg.size, self.cfg.size), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255
            )
        x = np.repeat(a[None], 3, axis=0)
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )[:, None, None]
        return dict(x=torch.from_numpy(x), id=str(image_path))


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader(dataset, cfg, seed, train):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=train,
        num_workers=cfg.workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=gen,
        persistent_workers=False,
        drop_last=False,
    )


def amp_context(cfg, device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if cfg.bf16 and device.type == "cuda"
        else nullcontext()
    )


def seven_metrics(pred, gt, d=2, min_overlap=3, overlap_fraction=0.1, full=True):
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())

    def ratio(a, b):
        return a / b if b else 1.0

    def edge(m):
        return m & ~ndi.binary_erosion(m, structure=ndi.generate_binary_structure(2, 1), border_value=0)

    def band(m):
        dist = ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        return m & (dist <= d)

    a, b = (band(pred), band(gt))
    if not full:
        return dict(
            miou=(ratio(tp, tp + fp + fn) + ratio(tn, tn + fp + fn)) / 2,
            dice=ratio(2 * tp, 2 * tp + fp + fn),
            boundary_iou=ratio(int((a & b).sum()), int((a | b).sum())),
            hd95_px=None,
            assd_px=None,
            merge=None,
            split=None,
            empty_contour_failure=None,
            gt_objects=None,
            pred_objects=None,
        )
    ep, eg = (edge(pred), edge(gt))
    empty_failure = bool(ep.any() != eg.any())
    if empty_failure:
        hd = assd = float(math.hypot(*pred.shape))
    elif not ep.any():
        hd = assd = 0.0
    else:
        p2g = ndi.distance_transform_edt(~eg)[ep]
        g2p = ndi.distance_transform_edt(~ep)[eg]
        hd = float(max(np.percentile(p2g, 95), np.percentile(g2p, 95)))
        assd = float((p2g.sum() + g2p.sum()) / (len(p2g) + len(g2p)))
    lp, npred = ndi.label(pred, structure=np.ones((3, 3)))
    lg, ngt = ndi.label(gt, structure=np.ones((3, 3)))
    pa = np.bincount(lp.ravel())
    ga = np.bincount(lg.ravel())
    mask = (lp > 0) & (lg > 0)
    pdegree = np.zeros(npred + 1, int)
    gdegree = np.zeros(ngt + 1, int)
    if mask.any():
        ids, counts = np.unique(lp[mask].astype(np.int64) * (ngt + 1) + lg[mask], return_counts=True)
        pi, gi = (ids // (ngt + 1), ids % (ngt + 1))
        keep = (
            (counts >= min_overlap)
            & (counts >= overlap_fraction * pa[pi])
            & (counts >= overlap_fraction * ga[gi])
        )
        np.add.at(pdegree, pi[keep], 1)
        np.add.at(gdegree, gi[keep], 1)
    return dict(
        miou=(ratio(tp, tp + fp + fn) + ratio(tn, tn + fp + fn)) / 2,
        dice=ratio(2 * tp, 2 * tp + fp + fn),
        boundary_iou=ratio(int((a & b).sum()), int((a | b).sum())),
        hd95_px=hd,
        assd_px=assd,
        merge=int(np.maximum(pdegree[1:] - 1, 0).sum()),
        split=int(np.maximum(gdegree[1:] - 1, 0).sum()),
        empty_contour_failure=int(empty_failure),
        gt_objects=ngt,
        pred_objects=npred,
    )


from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time


class NativeMaskDataset(Dataset):
    def __init__(self, dataset, start):
        self.dataset = dataset
        self.start = start

    def __len__(self):
        return len(self.dataset) - self.start

    def __getitem__(self, index):
        index += self.start
        sample = self.dataset[index]
        with Image.open(self.dataset.items[index][1]) as mask:
            target = np.array(mask) > 0
        return (sample["x"], sample["id"], target)


def collate_native_masks(samples):
    tensors, ids, targets = zip(*samples)
    return (torch.stack(tensors), ids, targets)


def batch_predictions(probability, targets):
    groups = {}
    for index, target in enumerate(targets):
        groups.setdefault(target.shape, []).append(index)
    predictions = [None] * len(targets)
    for shape, indices in groups.items():
        resized = F.interpolate(probability[indices], size=shape, mode="bilinear", align_corners=False)
        masks = (resized[:, 0] >= 0.5).cpu().numpy()
        for index, mask in zip(indices, masks):
            predictions[index] = mask
    return predictions


def score_image(ident, pred, target, prediction_path, number):
    row = dict(image=ident, **seven_metrics(pred, target, full=True))
    if prediction_path is not None:
        name = f"{number:06d}.png"
        Image.fromarray(pred.astype("uint8") * 255).save(prediction_path / name)
        row["prediction"] = name
    return row


@torch.inference_mode()
def evaluate7(model, dl, cfg, device, save=None, full=True, save_predictions=True):
    model.eval()
    destination = Path(save)
    chunks = destination / "_metric_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(chunks.glob("*.json")):
        chunk = json.loads(path.read_text())
        start = len(rows)
        rows.extend(chunk)
    start = len(rows)
    original_dataset = dl.dataset
    if start:
        print(f"Resuming at {start}/{len(original_dataset)} images", flush=True)
    active_loader = DataLoader(
        NativeMaskDataset(original_dataset, start),
        batch_size=cfg.batch_size,
        num_workers=cfg.workers,
        pin_memory=True,
        collate_fn=collate_native_masks,
        shuffle=False,
        **{"prefetch_factor": 1} if cfg.workers else {},
    )
    prediction_path = destination if save_predictions else None

    def commit_chunk():
        nonlocal start
        if len(rows) > start:
            dump_json(chunks / f"{start:09d}.json", rows[start:])
            start = len(rows)
            print(f"Saved metrics: {start}/{len(original_dataset)}", flush=True)

    with ThreadPoolExecutor(max_workers=cfg.metric_workers) as executor:
        pending = deque()
        submitted = start

        def collect_batch():
            rows.extend((future.result() for future in pending.popleft()))
            if len(rows) - start >= cfg.chunk_images:
                commit_chunk()

        started = time.perf_counter()
        for x, ids, targets in active_loader:
            with amp_context(cfg, device):
                out = model(x.to(device, non_blocking=True))
            predictions = batch_predictions(out.float().sigmoid(), targets)
            pending.append(
                [
                    executor.submit(score_image, ident, pred, target, prediction_path, submitted + i)
                    for i, (ident, pred, target) in enumerate(zip(ids, predictions, targets), 1)
                ]
            )
            submitted += len(ids)
            if len(pending) >= 3:
                collect_batch()
        while pending:
            collect_batch()
        commit_chunk()
        if len(original_dataset) - len(active_loader.dataset) < submitted:
            processed = submitted - active_loader.dataset.start
            print(f"Throughput: {processed / (time.perf_counter() - started):.2f} images/s", flush=True)
    summary = {}
    for k in rows[0]:
        if k in ("image", "prediction"):
            continue
        vals = [r[k] for r in rows if r[k] is not None]
        summary[k] = float(np.mean(vals)) if vals else None
    summary["images"] = len(rows)
    summary["empty_contour_failure_count"] = (
        sum((r["empty_contour_failure"] for r in rows)) if full else None
    )
    summary["merge_total"] = sum((r["merge"] for r in rows)) if full else None
    summary["split_total"] = sum((r["split"] for r in rows)) if full else None
    summary["full_metrics_computed"] = True
    summary["nonempty_contour_pair_count"] = sum(
        (r["empty_contour_failure"] == 0 and r["gt_objects"] > 0 for r in rows)
    )
    summary["both_empty_count"] = sum((r["gt_objects"] == 0 and r["pred_objects"] == 0 for r in rows))
    summary["distance_penalty_count"] = summary["empty_contour_failure_count"]
    summary["distance_policy"] = (
        "one empty contour: image diagonal hypot(height,width) in px; both empty: 0; otherwise measured distances; macro average over ALL images"
    )
    if save:
        csv_path = Path(save) / "per_image.csv"
        temporary = csv_path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        temporary.replace(csv_path)
        dump_json(Path(save) / "metrics.json", summary)
        for path in chunks.glob("*.json"):
            path.unlink()
    return summary
