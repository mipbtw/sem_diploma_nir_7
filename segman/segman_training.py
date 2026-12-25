import os

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import csv, hashlib, json, math, random, time
from dataclasses import dataclass, asdict, field
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

LOSS_NAMES = ("dice", "boundary", "cd", "epe", "ext")


@dataclass
class Config:
    synthetic_root: str = "/content/drive/MyDrive/SEM/merged_dataset"
    real_val_root: str = "/content/drive/MyDrive/SEM/real_val"
    output: str = "/content/drive/MyDrive/diploma/merged_six_80_20_v1/segman_s_seed52_batch8_acc4_v1"
    cache: str = "/content/sem_cache"
    encoder: str = "segman-s"
    pretrained_path: str = ""
    pretrained_sha256: str = ""
    repository_root: str = "/content/SegMAN_official"
    repository_commit: str = "9ced66ab27f23b0dbc1b0a2fe0ba42e133c55ac8"
    encoder_weights: str = "imagenet"
    size: int = 512
    batch_size: int = 8
    workers: int = 2
    accumulation_steps: int = 4
    epochs: int = 100
    seeds: list = field(default_factory=lambda: [52])
    train_sizes: list = field(default_factory=lambda: [None])
    modes: list = field(default_factory=lambda: ["curriculum"])
    split_seed: int = 17
    synthetic_val_fraction: float = 0.1
    cutlines: int = 24
    samples: int = 512
    sdf_clip: float = 32.0
    tau: float = 0.1
    ext_tau: float = 0.02
    loss_weights: list = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0])
    uncertainty: bool = False
    early_stopping: bool = True
    patience: int = 15
    min_delta: float = 0.0001
    bf16: bool = False
    compile: bool = False
    strict_determinism: bool = False
    nm_per_native_pixel: float | None = None
    calibration_csv: str | None = None
    defect_events_json: str | None = None
    augmentation: bool = True
    resume: bool = False
    save_every: int = 1
    max_val_images: int | None = None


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


def seed_all(seed, strict=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(strict, warn_only=False)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def group_of(path):
    first = path.stem.split("_")[0]
    return first if first in ("g1", "g2", "g3") else "all"


def split_synthetic(items, cfg):
    rng = random.Random(cfg.split_seed)
    groups = {}
    for item in items:
        groups.setdefault(group_of(item[0]), []).append(item)
    train = []
    val = []
    for group in sorted(groups):
        a = groups[group].copy()
        rng.shuffle(a)
        n = max(1, round(len(a) * cfg.synthetic_val_fraction))
        val += a[:n]
        train.append(a[n:])
    interleaved = []
    for i in range(max(map(len, train))):
        interleaved += [g[i] for g in train if i < len(g)]
    return (interleaved, val)


def audit_splits(split_items):
    records = []
    for split, items in split_items.items():
        for image, mask in items:
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            records.append(
                dict(
                    split=split,
                    image=str(image),
                    mask=str(mask),
                    sha256=digest,
                    mask_sha256=hashlib.sha256(mask.read_bytes()).hexdigest(),
                )
            )
    return records


def read_pair(image_path, mask_path, size):
    with Image.open(image_path) as im:
        original_size = im.size
        image = (
            np.asarray(im.convert("L").resize((size, size), Image.Resampling.BILINEAR), np.float32)
            / 255
        )
    with Image.open(mask_path) as im:
        raw = np.asarray(im)
        mask = (
            np.asarray(
                Image.fromarray((raw > 0).astype("uint8") * 255).resize(
                    (size, size), Image.Resampling.NEAREST
                )
            )
            > 0
        )
    return (image, mask, original_size)


def make_cutlines(mask, K, S):
    H, W = mask.shape
    grid = np.zeros((K, S, 2), np.float32)
    target = np.zeros((K, 2), np.float32)
    spacing = np.ones(K, np.float32)
    direction = np.zeros((K, 2), np.float32)
    valid = np.zeros(K, bool)
    labels, n = ndi.label(mask)
    components = []
    for lab in range(1, n + 1):
        points = np.argwhere(labels == lab)[:, ::-1].astype(float)
        if len(points) < 12:
            continue
        center = points.mean(0)
        cov = np.cov(points - center, rowvar=False)
        _, vectors = np.linalg.eigh(cov)
        major = vectors[:, -1]
        minor = np.array([-major[1], major[0]])
        projection = (points - center) @ major
        components.append((points, center, major, minor, np.quantile(projection, [0.15, 0.85])))
    if not components:
        return (grid, target, spacing, direction, valid)
    count = 0
    span = math.hypot(H - 1, W - 1)
    for q in range(max(K * 6, 1)):
        _, center, major, minor, extent = components[q % len(components)]
        f = (q // len(components) + 0.5) / math.ceil(K * 6 / len(components))
        center = center + major * (extent[0] + f * (extent[1] - extent[0]))
        t = np.linspace(-span / 2, span / 2, S)
        xy = center[None] + t[:, None] * minor
        inside = (
            ndi.map_coordinates(
                mask.astype(float), [xy[:, 1], xy[:, 0]], order=0, mode="constant", cval=0
            )
            > 0
        )
        starts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])
        ends = np.flatnonzero(inside & ~np.r_[inside[1:], False])
        if len(starts) != 1 or starts[0] == 0 or ends[0] == S - 1 or (ends[0] - starts[0] < 2):
            continue
        if (
            np.any(xy[inside, 0] < 0.5)
            or np.any(xy[inside, 0] > W - 1.5)
            or np.any(xy[inside, 1] < 0.5)
            or np.any(xy[inside, 1] > H - 1.5)
        ):
            continue
        ds = span / (S - 1)
        grid[count, :, 0] = 2 * xy[:, 0] / (W - 1) - 1
        grid[count, :, 1] = 2 * xy[:, 1] / (H - 1) - 1
        target[count] = [(starts[0] - 0.5) * ds, (ends[0] + 0.5) * ds]
        spacing[count] = ds
        direction[count] = minor
        valid[count] = True
        count += 1
        if count == K:
            break
    return (grid, target, spacing, direction, valid)


def prepare_item(item, cfg):
    image_path, mask_path = item
    identity = dict(
        version=4,
        size=cfg.size,
        K=cfg.cutlines,
        S=cfg.samples,
        sdf_clip=cfg.sdf_clip,
        image=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        mask=hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = Path(cfg.cache) / (key + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        image, mask, original = read_pair(image_path, mask_path, cfg.size)
        if mask.any() and (~mask).any():
            sdf = ndi.distance_transform_edt(~mask) - ndi.distance_transform_edt(mask)
        else:
            sdf = np.full(mask.shape, -cfg.sdf_clip if mask.all() else cfg.sdf_clip)
        grid, target, spacing, direction, valid = make_cutlines(mask, cfg.cutlines, cfg.samples)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            image=np.rint(image * 255).astype(np.uint8),
            mask=mask.astype(np.uint8),
            sdf=np.clip(sdf, -cfg.sdf_clip, cfg.sdf_clip).astype(np.float16),
            grid=grid,
            target=target,
            spacing=spacing,
            direction=direction,
            valid=valid,
            original=np.array(original),
        )
        tmp.replace(path)
    return path


class SEMDataset(Dataset):
    def __init__(self, items, cfg, train=False):
        self.items = items
        self.cfg = cfg
        self.train = train
        self.paths = []
        for i, item in enumerate(items, 1):
            self.paths.append(prepare_item(item, cfg))
            if i % 500 == 0:
                print(f"Cache: {i}/{len(items)}", flush=True)
        self.calibration = {}
        if cfg.calibration_csv:
            with open(cfg.calibration_csv, newline="", encoding="utf-8-sig") as stream:
                self.calibration = {
                    r["filename"]: float(r["nm_per_pixel"]) for r in csv.DictReader(stream)
                }

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.paths[index]) as source:
            d = {k: source[k].copy() for k in source.files}
        d["image"] = d["image"].astype(np.float32) / 255
        d["mask"] = d["mask"].astype(np.float32)
        if self.train and self.cfg.augmentation:
            d["image"] = np.clip(
                d["image"] * np.random.uniform(0.85, 1.15)
                + np.random.normal(0, np.random.uniform(0, 0.025), d["image"].shape),
                0,
                1,
            ).astype(np.float32)
        x = np.repeat(d.pop("image")[None], 3, axis=0)
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )[:, None, None]
        d["x"] = x
        d["y"] = d.pop("mask")[None]
        original = d.pop("original")
        d["native_size"] = original.astype(np.float32)
        nm = self.calibration.get(self.items[index][0].name, self.cfg.nm_per_native_pixel)
        d["nm_scale"] = (
            np.array(original, dtype=np.float32) / self.cfg.size * (nm if nm is not None else np.nan)
        )
        d["id"] = str(self.items[index][0])
        return {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in d.items()}


class SEMValidationDataset(Dataset):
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


def mean_valid(values, valid):
    return (values * valid).sum() / valid.sum().clamp_min(1)


def sampled_profiles(prob, batch):
    profiles = F.grid_sample(
        prob.float(), batch["grid"].float(), mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0]
    return profiles


def soft_edges(profiles, spacing, tau):
    floor = torch.sigmoid(profiles.new_tensor(-0.5 / tau))
    ceiling = torch.sigmoid(profiles.new_tensor(0.5 / tau))
    occupancy = ((torch.sigmoid((profiles - 0.5) / tau) - floor) / (ceiling - floor)).clamp(0, 1)
    padded = F.pad(occupancy, (1, 1), value=0)
    changes = padded[..., 1:] - padded[..., :-1]
    coordinate = (
        torch.arange(changes.shape[-1], device=profiles.device, dtype=torch.float32) - 0.5
    ) * spacing[..., None]
    left = F.relu(changes)
    right = F.relu(-changes)
    le = (left * coordinate).sum(-1) / left.sum(-1).clamp_min(1e-07)
    re = (right * coordinate).sum(-1) / right.sum(-1).clamp_min(1e-07)
    width = occupancy.sum(-1) * spacing
    return (occupancy, le, re, width)


class FiveLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.log_vars = nn.Parameter(torch.zeros(5), requires_grad=cfg.uncertainty)

    def components(self, logits, batch):
        p = logits.float().sigmoid()
        y = batch["y"].float()
        dims = (1, 2, 3)
        dice = (1 - (2 * (p * y).sum(dims) + 1e-06) / (p.sum(dims) + y.sum(dims) + 1e-06)).mean()
        sdf = batch["sdf"][:, None].float()
        diag = math.hypot(*p.shape[-2:])
        raw_boundary = (p * sdf).mean()
        boundary = ((p - y) * sdf).mean() / diag
        profiles = sampled_profiles(p, batch)
        _, left, right, width = soft_edges(profiles, batch["spacing"].float(), self.cfg.tau)
        valid = batch["valid"].float()
        target = batch["target"].float()
        gt_width = target[..., 1] - target[..., 0]
        cd_error = (width - gt_width) / diag
        cd = mean_valid(cd_error.abs(), valid)
        epe = mean_valid(
            ((left - target[..., 0]).abs() + (right - target[..., 1]).abs()) / (2 * diag), valid
        )
        tau = self.cfg.ext_tau
        neg = torch.finfo(cd_error.dtype).min
        n = valid.sum(-1).clamp_min(1)
        upper = tau * (
            torch.logsumexp((F.relu(cd_error) / tau).masked_fill(valid == 0, neg), dim=-1) - n.log()
        )
        lower = tau * (
            torch.logsumexp((F.relu(-cd_error) / tau).masked_fill(valid == 0, neg), dim=-1) - n.log()
        )
        ext = mean_valid(
            torch.where(valid.sum(-1) > 0, (upper + lower) / 2, torch.zeros_like(upper)),
            (valid.sum(-1) > 0).float(),
        )
        raw = dict(
            dice=dice,
            boundary=raw_boundary,
            cd=mean_valid((width - gt_width).abs(), valid),
            epe=mean_valid(((left - target[..., 0]).abs() + (right - target[..., 1]).abs()) / 2, valid),
            ext=ext,
        )
        return (torch.stack([dice, boundary, cd, epe, ext]), raw)

    def forward(self, logits, batch, epoch, mode):
        losses, raw = self.components(logits, batch)
        active = 1 if mode == "dice" or epoch <= 35 else 2 if epoch <= 65 else 5
        weights = losses.new_tensor(self.cfg.loss_weights)
        lv = self.log_vars[:active].clamp(-6, 6)
        if self.cfg.uncertainty:
            total = (0.5 * torch.exp(-lv) * weights[:active] * losses[:active] + 0.5 * lv).sum()
        else:
            total = (weights[:active] * losses[:active]).sum()
        return (total, raw)


def stage_lr(epoch):
    if epoch <= 5:
        return 1e-06 + (0.0001 - 1e-06) * (epoch - 1) / 4
    if epoch <= 35:
        return 0.0001 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (epoch - 6) / 29)))
    if epoch <= 65:
        return 5e-05 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (epoch - 36) / 29)))
    return 1e-05 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (epoch - 66) / 34)))


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def edge_distances(a, b):
    ea = a & ~ndi.binary_erosion(a)
    eb = b & ~ndi.binary_erosion(b)
    if not ea.any() and (not eb.any()):
        return (np.array([0.0]), ea, eb)
    if not ea.any() or not eb.any():
        return (np.array([math.hypot(*a.shape)]), ea, eb)
    distances = np.r_[ndi.distance_transform_edt(~eb)[ea], ndi.distance_transform_edt(~ea)[eb]]
    return (distances, ea, eb)


def binary_metrics(pred, target):
    tp = int((pred & target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    fg = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    bg_union = np.logical_or(~pred, ~target).sum()
    bg = np.logical_and(~pred, ~target).sum() / bg_union if bg_union else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    distances, ep, et = edge_distances(pred, target)
    bp = pred & ~ndi.binary_erosion(pred, iterations=2)
    bt = target & ~ndi.binary_erosion(target, iterations=2)
    union = (bp | bt).sum()
    boundary_iou = (bp & bt).sum() / union if union else 1.0
    out = dict(
        iou_fg=fg,
        miou=(fg + bg) / 2,
        dice=dice,
        boundary_iou=boundary_iou,
        hd95_px=float(np.percentile(distances, 95)),
    )
    for tolerance in (1, 2):
        if not ep.any() and (not et.any()):
            score = 1.0
        elif not ep.any() or not et.any():
            score = 0.0
        else:
            precision = float((ndi.distance_transform_edt(~et)[ep] <= tolerance).mean())
            recall = float((ndi.distance_transform_edt(~ep)[et] <= tolerance).mean())
            score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[f"boundary_f1_{tolerance}px"] = score
    return out


from contextlib import nullcontext
import gc


def amp_context(cfg, device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if cfg.bf16 and device.type == "cuda"
        else nullcontext()
    )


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
        hd = assd = None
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


@torch.inference_mode()
def evaluate7(model, dl, cfg, device, save=None, full=True):
    model.eval()
    rows = []
    lookup = {str(a): b for a, b in dl.dataset.items}
    if save:
        Path(save).mkdir(parents=True, exist_ok=True)
    for batch in dl:
        x = batch["x"].to(device, non_blocking=True)
        with amp_context(cfg, device):
            out = model(x)
        probability = out.float().sigmoid()
        for i, ident in enumerate(batch["id"]):
            with Image.open(lookup[ident]) as im:
                gt = np.array(im) > 0
            pred = (
                (
                    F.interpolate(
                        probability[i : i + 1], size=gt.shape, mode="bilinear", align_corners=False
                    )[0, 0]
                    >= 0.5
                )
                .cpu()
                .numpy()
            )
            row = dict(image=ident, **seven_metrics(pred, gt, full=full))
            rows.append(row)
            if save:
                name = f"{len(rows):06d}.png"
                Image.fromarray((pred * 255).astype("uint8")).save(Path(save) / name)
                row["prediction"] = name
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
    summary["full_metrics_computed"] = bool(full)
    if save:
        with (Path(save) / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        dump_json(Path(save) / "metrics.json", summary)
    return summary


class BinarySegMANS(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        import sys

        sys.path.insert(0, str(Path(cfg.repository_root) / "segmentation"))
        from mmseg.models.backbones.segman_encoder import SegMANEncoder_s
        from mmseg.models.decode_heads.segman_decoder import SegMANDecoder

        self.encoder = SegMANEncoder_s(pretrained=None, image_size=224)
        self.decoder = SegMANDecoder(
            in_channels=[64, 144, 288, 512],
            in_index=[0, 1, 2, 3],
            channels=144,
            feat_proj_dim=288,
            dropout_ratio=0.1,
            num_classes=2,
            out_channels=1,
            threshold=0.5,
            norm_cfg=dict(type="BN", requires_grad=True),
            align_corners=False,
            image_size=cfg.size,
            loss_decode=dict(type="CrossEntropyLoss", use_sigmoid=True, loss_weight=1.0),
        )
        self.decoder.conv_seg = nn.Conv2d(self.decoder.channels, 1, kernel_size=1)
        nn.init.normal_(self.decoder.conv_seg.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.decoder.conv_seg.bias)
        checkpoint = torch.load(cfg.pretrained_path, map_location="cpu", weights_only=False)
        state = checkpoint
        if isinstance(state, dict):
            for key in ("state_dict_ema", "state_dict", "model"):
                if isinstance(state.get(key), dict):
                    state = state[key]
                    break
        own = self.encoder.state_dict()
        candidates = []
        for prefix in ("", "module.", "backbone.", "module.backbone.", "encoder.", "module.encoder."):
            mapped = {
                k[len(prefix) :]: t
                for k, t in state.items()
                if isinstance(k, str) and k.startswith(prefix) and torch.is_tensor(t)
            }
            matched = {k: t for k, t in mapped.items() if k in own and t.shape == own[k].shape}
            candidates.append(matched)
        matched = max(candidates, key=lambda d: sum((t.numel() for t in d.values())))
        self.encoder.load_state_dict(matched, strict=False)
        print(
            f"Loaded SegMAN-S ImageNet encoder: {len(matched)} tensors from {cfg.pretrained_path}",
            flush=True,
        )

    def forward(self, x):
        features = self.encoder(x)
        logits = self.decoder(features)
        return F.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)


def make_model(cfg):
    return BinarySegMANS(cfg)


def checkpoint_save(path, model, criterion, opt, epoch, best, bad, history, dl, cfg):
    state = dict(
        model=model.state_dict(),
        criterion=criterion.state_dict(),
        optimizer=opt.state_dict(),
        epoch=epoch,
        best=best,
        bad=bad,
        history=history,
        config=asdict(cfg),
        rng=dict(
            py=random.getstate(),
            np=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all(),
            loader=dl.generator.get_state(),
        ),
    )
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def train_only(train_root, val_root, cfg):
    train, val = (pairs(train_root), pairs(val_root))
    audit = audit_splits(dict(train=train, val=val))
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        config=asdict(cfg),
        train_root=str(train_root),
        val_root=str(val_root),
        audit=audit,
        metrics="native pixels; threshold .5; Boundary IoU d=2 Euclidean inner band; HD95=max(directed percentiles); ASSD=pooled surface distances",
        topology="8-connectivity; overlap>=3 px AND >=10% of each component; surplus graph degree counts; no component filtering",
    )
    protocol_path = out / "protocol.json"
    dump_json(protocol_path, protocol)
    import subprocess, sys

    dump_json(
        out / "environment.json",
        dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            pip_freeze=subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        ),
    )
    reports = []
    for seed in cfg.seeds:
        if seed not in getattr(cfg, "active_seeds", cfg.seeds) and (
            not (out / f"seed_{seed}" / "training_complete.json").is_file()
        ):
            continue
        seed_all(seed, cfg.strict_determinism)
        device = torch.device("cuda")
        folder = out / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        if (folder / "training_complete.json").exists():
            reports.append(json.loads((folder / "training_complete.json").read_text()))
            print(f"Seed {seed}: training already finished.", flush=True)
            continue
        train_ds = SEMDataset(train, cfg, True)
        train_dl = loader(train_ds, cfg, seed, True)
        val_dl = loader(SEMValidationDataset(val, cfg), cfg, seed, False)
        model = make_model(cfg).to(device)
        criterion = FiveLoss(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
        if cfg.uncertainty:
            opt.add_param_group(dict(params=[criterion.log_vars], weight_decay=0.0))
        start = 1
        best = -float("inf")
        bad = 0
        history = []
        last = folder / "last.pt"
        if last.exists():
            cp = torch.load(last, map_location="cpu", weights_only=False)
            model.load_state_dict(cp["model"])
            criterion.load_state_dict(cp["criterion"])
            opt.load_state_dict(cp["optimizer"])
            for state in opt.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)
            start = cp["epoch"] + 1
            best = cp["best"]
            bad = cp["bad"]
            history = cp["history"]
            random.setstate(cp["rng"]["py"])
            np.random.set_state(cp["rng"]["np"])
            torch.set_rng_state(cp["rng"]["torch"])
            torch.cuda.set_rng_state_all(cp["rng"]["cuda"])
            train_dl.generator.set_state(cp["rng"]["loader"])
        if bad >= cfg.patience and cfg.early_stopping:
            start = 101
        for epoch in range(start, 101):
            model.train()
            total = 0.0
            n = 0
            losses = np.zeros(5)
            tic = time.perf_counter()
            lr = stage_lr(epoch)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_dl):
                b = move_batch(batch, device)
                with amp_context(cfg, device):
                    logits = model(b["x"])
                loss, raw = criterion(logits, b, epoch, "curriculum")
                bs = len(b["x"])
                window_start = step // cfg.accumulation_steps * cfg.accumulation_steps
                window_samples = min(
                    cfg.batch_size * cfg.accumulation_steps, len(train) - window_start * cfg.batch_size
                )
                (loss * bs / window_samples).backward()
                if (step + 1) % cfg.accumulation_steps == 0 or step + 1 == len(train_dl):
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()) + ([criterion.log_vars] if cfg.uncertainty else []),
                        2.0,
                    )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                n += bs
                total += loss.item() * bs
                losses += np.array([raw[k].detach().item() for k in LOSS_NAMES]) * bs
            full_validation = epoch % 5 == 0
            metrics = evaluate7(model, val_dl, cfg, device, full=full_validation)
            score = metrics["boundary_iou"]
            improved = epoch >= 66 and score > best + cfg.min_delta
            if improved:
                best = score
                bad = 0
            elif epoch >= 71:
                bad += 1
            record = dict(
                epoch=epoch,
                lr=lr,
                train_loss=total / n,
                seconds=time.perf_counter() - tic,
                **{f"raw_{k}": float(v / n) for k, v in zip(LOSS_NAMES, losses)},
                **{f"val_{k}": v for k, v in metrics.items()},
            )
            history.append(record)
            dump_json(folder / "history.json", history)
            if improved:
                checkpoint_save(
                    folder / "best_model.pt",
                    model,
                    criterion,
                    opt,
                    epoch,
                    best,
                    bad,
                    history,
                    train_dl,
                    cfg,
                )
            checkpoint_save(last, model, criterion, opt, epoch, best, bad, history, train_dl, cfg)
            print(
                f"seed={seed} epoch={epoch:03d} loss={total / n:.5f} val_Dice={metrics['dice']:.4f} val_mIoU={metrics['miou']:.4f} val_BIoU={score:.4f} full_metrics={full_validation} best={best:.4f} patience={bad}/{cfg.patience}",
                flush=True,
            )
            if cfg.early_stopping and epoch >= 71 and (bad >= cfg.patience):
                break
        best_record = next((r for r in history if r["epoch"] >= 66 and r["val_boundary_iou"] == best))
        report = dict(
            seed=seed,
            last_epoch=history[-1]["epoch"],
            best_epoch=best_record["epoch"],
            best_boundary_iou=best,
            best_checkpoint=str(folder / "best_model.pt"),
            last_checkpoint=str(last),
            best_validation={k: v for k, v in best_record.items() if k.startswith("val_")},
        )
        dump_json(folder / "training_complete.json", report)
        reports.append(report)
        del model, criterion, opt, train_dl, val_dl
        gc.collect()
        torch.cuda.empty_cache()
    dump_json(out / "training_summary.json", reports)
    flat = [
        dict(
            seed=r["seed"],
            last_epoch=r["last_epoch"],
            best_epoch=r["best_epoch"],
            best_boundary_iou=r["best_boundary_iou"],
        )
        for r in reports
    ]
    with (out / "training_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axs, ("val_miou", "val_boundary_iou")):
        for seed in cfg.seeds:
            history_path = out / f"seed_{seed}" / "history.json"
            if not history_path.is_file():
                continue
            h = json.loads(history_path.read_text())
            ax.plot([r["epoch"] for r in h], [r[metric] for r in h], label=str(seed))
        ax.axvline(35, color="gray", ls="--")
        ax.axvline(65, color="gray", ls="--")
        ax.set_title(metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)
    print("FINISHED:", out)
    return reports
