from pathlib import Path
from contextlib import contextmanager
from zipfile import ZipFile
import csv

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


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


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
