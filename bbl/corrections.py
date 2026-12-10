from pathlib import Path

import pandas as pd

from .scoring import score_rows

CORRECTIONS = Path(__file__).resolve().parents[1] / "data" / "benchmark_corrections.csv"


def load_corrections() -> pd.DataFrame:
    return pd.read_csv(CORRECTIONS, dtype=str, keep_default_na=False)


def question_of(index: str) -> str:
    parts = index.split("-")
    return "-".join(parts[:2] + parts[3:]) if len(parts) == 4 else index


def corrected_right(scored: pd.DataFrame, metric: str = "score_format_robust") -> tuple[pd.Series, pd.Series]:
    c = load_corrections()
    labels = dict(zip(c.target[c.kind == "wrong_label"], c.corrected_answer[c.kind == "wrong_label"]))
    removed = set(c.target[c.kind == "wrong_photo"])
    ids = pd.Series(scored.index, index=scored.index)
    right = scored[metric].astype(float) >= 0.5
    relabel = ids.map(lambda i: labels.get(question_of(i), labels.get(i)))
    todo = relabel.dropna()
    if len(todo):
        rescored = score_rows(pd.DataFrame({"index": [i if i.count("-") == 3 else _as_photo(i) for i in todo.index],
                                            "answer": todo.values, "prediction": scored.loc[todo.index, "prediction"].astype(str).values}))
        right.loc[todo.index] = (rescored[metric].values >= 0.5)
    return right, ids.isin(removed)


def _as_photo(group: str) -> str:
    bench, subset, qid = group.split("-")
    return f"{bench}-{subset}-1-{qid}"
