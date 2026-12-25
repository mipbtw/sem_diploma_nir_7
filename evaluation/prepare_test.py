import sys, json
from pathlib import Path
from argparse import Namespace
import sem_test_suite as preparation

cfg = json.loads(Path(sys.argv[1]).read_text())
preparation.prepare(
    Namespace(
        litho=cfg["litho"],
        nist=cfg["nist"],
        refics=cfg["refics"],
        out=cfg["out"],
        zip=False,
        refics_threshold=cfg["threshold"],
    )
)
