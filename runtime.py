import os, sys, json, subprocess, shutil, signal, hashlib, importlib.util
from pathlib import Path
from functools import lru_cache

APP = Path(__file__).resolve().parent / "evaluation"
LOG = APP / "setup.log"


def run(command, env=None, cwd=None, allow_failure=False):
    child = os.environ.copy() if env is None else dict(env)
    child["MPLBACKEND"] = "Agg"
    child["PYTHONUNBUFFERED"] = "1"
    print("RUN:", " ".join(map(str, command)), flush=True)
    process = subprocess.Popen(
        list(map(str, command)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=child,
        cwd=cwd,
        start_new_session=True,
    )
    try:
        with LOG.open("a", encoding="utf-8") as f:
            for line in process.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
        code = process.wait()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
    if not allow_failure:
        subprocess.CompletedProcess(command, code).check_returncode()
    return code


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


STANDARD = Path("/content/segformer_eval_standard310")
STANDARD_PY = STANDARD / "bin/python"


@lru_cache(None)
def environment(family):
    run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    if importlib.util.find_spec("uv") is None:
        run([sys.executable, "-m", "pip", "install", "uv==0.9.11"])
    if family == "segman":
        return setup_segman()
    if family == "offseg":
        return setup_offseg()
    if not STANDARD_PY.exists():
        run([sys.executable, "-m", "uv", "venv", "--python", "3.10", "--seed", STANDARD])
    if not (STANDARD / "ready_v1").exists():
        run(
            [
                STANDARD_PY,
                "-m",
                "pip",
                "install",
                "torch==2.1.2",
                "torchvision==0.16.2",
                "--index-url",
                "https://download.pytorch.org/whl/cu121",
            ]
        )
        run(
            [
                STANDARD_PY,
                "-m",
                "pip",
                "install",
                "numpy==1.26.4",
                "scipy==1.13.1",
                "pillow==10.4.0",
                "matplotlib==3.9.4",
                "transformers==4.44.2",
                "huggingface-hub==0.36.0",
                "tokenizers==0.19.1",
                "safetensors==0.4.5",
                "segmentation-models-pytorch==0.5.0",
                "timm==1.0.15",
                "tqdm",
            ]
        )
        run(
            [
                STANDARD_PY,
                "-c",
                "import torch,segmentation_models_pytorch; from transformers import SegformerConfig",
            ]
        )
        (STANDARD / "ready_v1").write_text("evaluation dependencies")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return (str(STANDARD_PY), env)


def setup_segman():
    ENV = Path("/content/segman_python310_env")
    PYTHON = ENV / "bin/python"
    REPO_COMMIT = "9ced66ab27f23b0dbc1b0a2fe0ba42e133c55ac8"
    MAX_BUILD_JOBS = 2
    run([sys.executable, "-m", "pip", "install", "uv"])
    if not PYTHON.exists():
        run([sys.executable, "-m", "uv", "venv", "--python", "3.10", "--seed", str(ENV)])
    run([str(PYTHON), "-c", "import sys;print(sys.version)"])
    REPO = Path("/content/SegMAN_official")
    if not (REPO / ".git").is_dir():
        run(["git", "clone", "https://github.com/yunxiangfu2001/SegMAN.git", str(REPO)])
    run(["git", "-C", str(REPO), "checkout", "--detach", REPO_COMMIT])
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["MAX_JOBS"] = str(MAX_BUILD_JOBS)
    env["TORCH_CUDA_ARCH_LIST"] = "8.0"
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["MMCV_WITH_OPS"] = "1"
    env["FORCE_CUDA"] = "1"
    import urllib.request, tarfile

    CUDA = Path("/content/segman_cuda121")
    marker = CUDA / ".complete"
    if not marker.exists():
        CUDA.mkdir(parents=True, exist_ok=True)
        channel = "https://conda.anaconda.org/nvidia/label/cuda-12.1.1/linux-64/"
        print("Fetching official NVIDIA CUDA12.1 package metadata...", flush=True)
        with urllib.request.urlopen(channel + "repodata.json", timeout=120) as response:
            metadata = json.load(response)
        needed = {
            "cuda-nvcc": "12.1.105",
            "cuda-cudart": "12.1.105",
            "cuda-cudart-dev": "12.1.105",
            "cuda-cccl": "12.1.109",
            "cuda-driver-dev": "12.1.105",
            "cuda-nvtx": "12.1.105",
            "libcublas-dev": "12.1.3.1",
            "libcusparse-dev": "12.1.0.106",
            "libcusolver-dev": "11.4.5.107",
            "libcurand-dev": "10.3.2.106",
        }
        packages = metadata.get("packages", {})
        for package, version in needed.items():
            matches = [
                (name, record)
                for name, record in packages.items()
                if record.get("name") == package
                and record.get("version") == version
                and name.endswith(".tar.bz2")
            ]
            ((name, record),) = matches
            target = APP / name
            print("Downloading CUDA component:", name, flush=True)
            with (
                urllib.request.urlopen(channel + name, timeout=120) as response,
                target.open("wb") as output,
            ):
                shutil.copyfileobj(response, output, length=1024 * 1024)
            with tarfile.open(target, "r:bz2") as archive:
                archive.extractall(CUDA, filter="data")
            target.unlink()
        if not (CUDA / "lib64").exists() and (CUDA / "lib").is_dir():
            (CUDA / "lib64").symlink_to("lib", target_is_directory=True)
        marker.write_text("NVIDIA CUDA12.1.105 with CCCL12.1.109")
    if not shutil.which("gcc-12") or not shutil.which("g++-12"):
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "--no-install-recommends", "gcc-12", "g++-12"])
    env["CUDA_HOME"] = str(CUDA)
    env["PATH"] = str(CUDA / "bin") + os.pathsep + env.get("PATH", "")
    env["CC"] = shutil.which("gcc-12")
    env["CXX"] = shutil.which("g++-12")
    env["CUDAHOSTCXX"] = env["CXX"]
    run([CUDA / "bin/nvcc", "--version"], env=env)
    run([PYTHON, "-m", "pip", "install", "pip<25", "setuptools<70", "wheel", "ninja==1.11.1.1"])
    run(
        [
            PYTHON,
            "-m",
            "pip",
            "install",
            "torch==2.1.2",
            "torchvision==0.16.2",
            "--index-url",
            "https://download.pytorch.org/whl/cu121",
        ]
    )
    run(
        [
            PYTHON,
            "-m",
            "pip",
            "install",
            "numpy==1.26.4",
            "scipy==1.15.3",
            "pillow==10.4.0",
            "matplotlib==3.9.2",
            "einops==0.8.0",
            "fvcore==0.1.5.post20221221",
            "timm==0.6.12",
            "mmcls==0.25.0",
            "mmengine==0.10.5",
            "addict==2.4.0",
            "yapf==0.40.2",
            "packaging==24.1",
            "opencv-python-headless==4.10.0.84",
            "prettytable==3.11.0",
            "tqdm==4.66.5",
            "pandas==2.2.3",
            "seaborn==0.13.2",
            "huggingface-hub==0.24.6",
            "yacs",
            "termcolor",
            "requests",
            "PyYAML",
            "ftfy",
            "regex",
        ]
    )
    probe = run([PYTHON, "-c", "import mmcv; import mmcv._ext"], env=env, allow_failure=True)
    if probe:
        code = run(
            [
                PYTHON,
                "-m",
                "pip",
                "install",
                "--only-binary=mmcv-full",
                "--no-deps",
                "mmcv-full==1.7.2",
                "-f",
                "https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html",
            ],
            env=env,
            allow_failure=True,
        )
        if code:
            run(
                [
                    PYTHON,
                    "-m",
                    "pip",
                    "install",
                    "-v",
                    "--no-build-isolation",
                    "--no-deps",
                    "mmcv-full==1.7.2",
                ],
                env=env,
            )
    run(
        [
            PYTHON,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "https://github.com/SHI-Labs/NATTEN/releases/download/v0.17.3/natten-0.17.3%2Btorch210cu121-cp310-cp310-linux_x86_64.whl",
        ],
        env=env,
    )
    scan_setup = REPO / "kernels/selective_scan/setup.py"
    text = scan_setup.read_text()
    text = text.replace('MODES = ["core", "ndstate", "oflex"]', 'MODES = ["oflex"]')
    scan_setup.write_text(text)
    probe = run(
        [PYTHON, "-c", "import torch; import selective_scan_cuda_oflex"], env=env, allow_failure=True
    )
    if probe:
        run(
            [
                PYTHON,
                "-m",
                "pip",
                "install",
                "-v",
                "--no-build-isolation",
                "--no-deps",
                str(REPO / "kernels/selective_scan"),
            ],
            env=env,
        )
    probe = '''
    import json, os
    from pathlib import Path
    import torch
    x = torch.empty(1, device='cuda')
    paths = []
    for line in Path('/proc/self/maps').read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6:
            continue
        path = Path(parts[5])
        if path.name.startswith('libcuda.so') and path.is_file() and 'stubs' not in path.parts:
            paths.append(str(path.resolve()))
    if not paths:
        for directory in ('/usr/lib64-nvidia','/usr/local/nvidia/lib64',
                          '/usr/lib/x86_64-linux-gnu','/usr/lib64',
                          '/usr/local/lib/x86_64-linux-gnu'):
            for path in Path(directory).glob('libcuda.so*'):
                if path.is_file() and 'stubs' not in path.parts:
                    paths.append(str(path.resolve()))
    print(json.dumps(sorted(set(paths))))
    '''
    from textwrap import dedent

    completed_probe = subprocess.run(
        [str(PYTHON), "-c", dedent(probe)], env=env, text=True, capture_output=True
    )
    completed_probe.check_returncode()
    paths = json.loads(completed_probe.stdout)
    driver = Path(paths[0])
    print("Actual NVIDIA driver:", driver, flush=True)
    folder = Path("/content/segman_driver_lib")
    folder.mkdir(exist_ok=True)
    for name in ("libcuda.so", "libcuda.so.1"):
        link = folder / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(driver)
    Path("/etc/ld.so.conf.d/segman-driver.conf").write_text(str(folder) + "\n")
    subprocess.run(["/sbin/ldconfig"], check=True)
    env["LD_LIBRARY_PATH"] = str(folder) + ":" + env.get("LD_LIBRARY_PATH", "")
    run(
        [
            PYTHON,
            "-c",
            'import torch; from triton.common.build import libcuda_dirs; print("Triton driver directories:", libcuda_dirs())',
        ],
        env=env,
    )
    print("Driver discovery fixed.", flush=True)
    return (str(PYTHON), env)


def setup_offseg():
    UV = [sys.executable, "-m", "uv"]
    ENV = Path("/content/offseg_python310_env_v1")
    PYTHON = ENV / "bin/python"
    if not PYTHON.exists():
        run(UV + ["venv", "--python", "3.10", "--seed", str(ENV)])
    ready = ENV / "offseg_dependencies_ready_v1"
    if not ready.exists():
        run([PYTHON, "-m", "pip", "install", "--upgrade", "pip==25.3"])
        run(
            [
                PYTHON,
                "-m",
                "pip",
                "install",
                "torch==2.1.2",
                "torchvision==0.16.2",
                "--index-url",
                "https://download.pytorch.org/whl/cu121",
            ]
        )
        run(
            [
                PYTHON,
                "-m",
                "pip",
                "install",
                "numpy==1.26.4",
                "scipy==1.13.1",
                "pillow==10.4.0",
                "matplotlib==3.9.4",
                "mmengine==0.10.5",
                "mmdet==3.2.0",
                "timm==0.6.12",
                "transformers==4.28.0",
                "huggingface-hub==0.25.2",
                "tokenizers==0.13.3",
                "ftfy==6.3.1",
                "regex",
                "einops==0.8.1",
                "prettytable",
                "gdown==5.2.0",
                "tqdm",
                "yapf==0.40.1",
                "addict",
                "opencv-python-headless==4.10.0.84",
                "pycocotools",
            ]
        )
        run(
            [
                PYTHON,
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                "mmcv==2.1.0",
                "-f",
                "https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html",
            ]
        )
        run([PYTHON, "-c", "import torch,mmcv,mmcv._ext; print(torch.__version__,mmcv.__version__)"])
        ready.write_text("torch2.1.2cu121 mmcv2.1.0 py310")
    REPO = Path("/content/OffSeg_official")
    REPO_COMMIT = "a203f52fb66399517c49f5acda3aaf931804036e"
    if not (REPO / ".git").is_dir():
        run(["git", "clone", "https://github.com/HVision-NKU/OffSeg.git", REPO])
    run(["git", "-C", REPO, "checkout", "--detach", REPO_COMMIT])
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONPATH"] = str(REPO)
    env["TOKENIZERS_PARALLELISM"] = "false"
    return (str(PYTHON), env)
