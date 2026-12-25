from pathlib import Path
import pandas as pd
from IPython.display import display
import pipeline


def checkpoints(root, result, models):
    rows = []
    for job in pipeline.plan(root, result, models):
        path = Path(job["checkpoint"])
        rows.append(
            {
                "Модель": job["name"],
                "Seed": job["seed"],
                "Веса": "есть" if path.is_file() else "нет",
                "Путь от diploma": str(path.relative_to(root)),
            }
        )
    display(pd.DataFrame(rows).style.hide(axis="index"))
    print("Папка результатов", result)


def results(summary, result):
    metrics = ["miou", "dice", "boundary_iou", "hd95_px", "assd_px", "merge", "split"]
    table = pd.DataFrame(summary)
    table = table[table.metric.isin(metrics)].copy()
    table["Значение"] = table.apply(lambda row: f"{row['mean']:.4f} ± {row['std']:.4f}", axis=1)
    display(table.pivot(index=["model", "dataset"], columns="metric", values="Значение")[metrics])
    print(result / "all_models_per_seed.csv")
    print(result / "summary_models_seeds.csv")
