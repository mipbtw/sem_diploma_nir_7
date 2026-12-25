import csv
import io
import json
import shutil
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def source_files(path):
    path = Path(path)
    if path.is_dir():
        files = {p.relative_to(path).as_posix(): p for p in path.rglob("*") if p.is_file()}
        yield (files, lambda name: files[name].read_bytes())
    elif path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            files = {}
            for item in z.infolist():
                if item.is_dir():
                    continue
                name = item.filename.replace("\\", "/")
                files[name] = item
            yield (files, lambda name: z.read(files[name]))


def decode(data):
    with Image.open(io.BytesIO(data)) as im:
        return np.array(im)


def mask_binary(a):
    return a > 0


def prepare(args):
    out = Path(args.out)
    sources = [("LithoBench-PDE", args.litho), ("NIST", args.nist), ("REFICS", args.refics)]
    rows = []
    out.mkdir(parents=True)
    for dataset, path in sources:
        print(f"Preparing {dataset}...", flush=True)
        with source_files(path) as (files, read):
            sides = {"images": {}, "masks": {}}
            for name in sorted(files):
                p = PurePosixPath(name)
                if (
                    "__MACOSX" in p.parts
                    or p.name.startswith("._")
                    or p.suffix.lower() not in EXTENSIONS
                ):
                    continue
                parts = [s.lower() for s in p.parts]
                indices = [
                    i for i, s in enumerate(parts[:-1]) if s in {"image", "images", "mask", "masks"}
                ]
                if not indices:
                    continue
                i = indices[-1]
                side = "images" if parts[i] in {"image", "images"} else "masks"
                key = PurePosixPath(*p.parts[i + 1 :]).with_suffix("").as_posix()
                sides[side][key] = name
            images, masks = (sides["images"], sides["masks"])
            for side in sides:
                (out / dataset / side).mkdir(parents=True)
            for index, key in enumerate(sorted(images), 1):
                if index % 500 == 0:
                    print(f"Preparing {dataset}: {index}/{len(images)}", flush=True)
                image_data, mask_data = (read(images[key]), read(masks[key]))
                decode(image_data)
                raw_mask = decode(mask_data)
                threshold = getattr(args, "refics_threshold", None) if dataset == "REFICS" else None
                if threshold is not None:
                    mask = raw_mask > 0 if np.isin(raw_mask, [0, 1]).all() else raw_mask >= threshold
                else:
                    mask = mask_binary(raw_mask)
                ident = f"{index:06d}"
                image_rel = f"{dataset}/images/{ident}{PurePosixPath(images[key]).suffix.lower()}"
                mask_rel = f"{dataset}/masks/{ident}.png"
                (out / image_rel).write_bytes(image_data)
                Image.fromarray(mask.astype(np.uint8) * 255).save(out / mask_rel)
                rows.append(
                    dict(
                        dataset=dataset,
                        sample_id=ident,
                        image=image_rel,
                        mask=mask_rel,
                        source_key=key,
                        source_image=images[key],
                        source_mask=masks[key],
                        height=mask.shape[0],
                        width=mask.shape[1],
                    )
                )
            metadata = [
                n for n in files if PurePosixPath(n).name.lower() in {"metadata.csv", "manifest.csv"}
            ]
            for i, name in enumerate(metadata):
                target = out / dataset / "source_metadata"
                target.mkdir(exist_ok=True)
                (target / f"{i:02d}_{PurePosixPath(name).name}").write_bytes(read(name))
            print(f"[OK] {dataset}: {len(images)} pairs", flush=True)
    write_csv(out / "manifest.csv", rows)
    (out / "mask_policy.json").write_text(
        json.dumps(
            {
                "REFICS_threshold": getattr(args, "refics_threshold", None),
                "rule": "preserve 0/1; otherwise value >= threshold; original ZIP unchanged",
            },
            indent=2,
        )
    )
    print(f"[DONE] {out.resolve()}: {len(rows)} pairs")
    if args.zip:
        result = out.with_suffix(".zip")
        shutil.make_archive(str(result.with_suffix("")), "zip", root_dir=out)
        print(f"[ZIP] {result.resolve()}")
