"""WildDoc scoring, ported from the official calculate_metric.py (bytedance/WildDoc).

The official script uses DataFrame.append (removed in pandas 2) and a 16-process
pool; the per-row logic below is identical and delegates to the vendored
official helpers in wilddoc_utils.py (GPL-3.0).

Besides the aggregate numbers we return per-row correctness, which the rest of
the project needs for harm rate, McNemar tests and per-condition breakdowns.
"""
import ast
import warnings

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)  # invalid escapes in upstream regexes
    from . import wilddoc_utils  # noqa: F401
from .wilddoc_utils import (
    anls_compute,
    calculate_consistency_WildDoc,
    check_denotation,
    fintabnet_normalize,
    hit_calculate,
    process_line_WildDoc,
    relaxed_correctness,
    to_value_list,
    tsv_unescape_list,
)

TABLE_SUBSETS = ["fintabnetqa", "vtabfact", "vwtq", "vwtq_syn"]


def parse_index(index: str) -> dict:
    """'ChartQA-test_human-3-17' -> bench, subset, capture (1-4), qid."""
    bench, subset, capture, qid = index.split("-")
    return {"bench": bench, "subset": subset, "capture": int(capture), "qid": qid,
            "doc_key": f"{bench}-{subset}-{qid}"}


def _answer_list(answer: str) -> list:
    s = answer.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return [str(x) for x in v]
        except (ValueError, SyntaxError):
            pass
    return [answer]


def _score_table_row(index, answer, pred):
    subset = index.split("-")[1]
    if subset == "fintabnetqa":
        pred, preds = fintabnet_normalize(pred)
        gt, gts = fintabnet_normalize(answer)
        return 1 if gt == pred or any(p == g for p in preds for g in gts) else 0
    if subset == "vtabfact":
        pred = pred.lower()
        if "true" in pred and "false" in pred:
            return 0
        if "true" in pred and answer == "1":
            return 1
        if "false" in pred and answer == "0":
            return 1
        return 0
    if subset in ("vwtq", "vwtq_syn"):
        pred = str(pred).replace("||", "|")
        if pred == "nan":
            pred = ""
        target = to_value_list(tsv_unescape_list(answer))
        predicted = to_value_list(tsv_unescape_list(pred))
        return 1 if check_denotation(target, predicted) else 0
    raise ValueError(f"Unknown TableVQA subset {subset}")


def score_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Add a per-row `score` column (1/0 for ChartQA/TableVQA, thresholded ANLS for DocVQA).

    Expects columns: index, answer, prediction.
    """
    out = df.copy()
    out["prediction"] = out["prediction"].fillna("").astype(str)
    out["answer"] = out["answer"].astype(str)
    scores, records = [], []
    for row in out.itertuples(index=False):
        bench = row.index.split("-")[0]
        line = {"index": row.index, "answer": row.answer, "prediction": row.prediction}
        if bench == "DocVQA":
            # DocVQA answers are stored as "['a', 'A']". The official repo checks
            # isinstance(..., list) and so never unpacks them; VLMEvalKit (which
            # produced the paper numbers) does. We follow VLMEvalKit.
            gts = _answer_list(row.answer)
            rec = {"index": row.index, "gt": gts, "pred": row.prediction,
                   "match": [anls_compute(g, row.prediction) for g in gts]}
            s = hit_calculate([rec], "DocVQA")[0]
        elif bench == "ChartQA":
            rec = process_line_WildDoc(line, method="relaxed_accuracy")
            s = float(np.max(rec["match"]))
        elif bench == "TableVQA":
            # official script strips a leading "Answer: " for TableVQA only
            pred = pd.Series([row.prediction]).str.replace("^Answer: ", "", regex=True)[0]
            m = _score_table_row(row.index, row.answer, pred)
            rec = {"index": row.index, "match": [m]}
            s = float(m)
        else:
            raise ValueError(f"Unknown benchmark {bench}")
        scores.append(s)
        records.append(rec)
    out["score"] = scores
    out["score_format_robust"] = [
        _format_robust(r.index, r.answer, r.prediction, s)
        for r, s in zip(out.itertuples(index=False), scores)]
    out.attrs["records"] = records
    return out


def _format_robust(index: str, answer: str, prediction: str, official: float) -> float:
    """Official score, except that a ChartQA answer ending in '%' is also tried without it.

    On photos the model often writes "62%" for a value of 62; the official metric
    reads that as 0.62. This score separates reading errors from that format error.
    """
    pred = prediction.strip()
    if official == 1 or not index.startswith("ChartQA") or not pred.endswith("%"):
        return official
    return float(relaxed_correctness(pred.rstrip("%").strip(), answer))


# In the released WildDoc data the 3rd ChartQA capture is a byte-identical copy of
# the 1st for every question (checked on all 2,500; none in TableVQA or DocVQA).
DUPLICATE_CAPTURES = {"ChartQA": {3}}


def drop_duplicate_captures(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only distinct photos: removes ChartQA capture 3."""
    bench = df["index"].str.split("-").str[0]
    capture = df["index"].str.split("-").str[2].astype(int)
    dup = pd.Series(False, index=df.index)
    for b, caps in DUPLICATE_CAPTURES.items():
        dup |= (bench == b) & capture.isin(caps)
    out = df[~dup].copy()
    if "records" in df.attrs:
        out.attrs["records"] = [r for r, d in zip(df.attrs["records"], dup) if not d]
    return out


def _consistency(recs):
    # Defined only when every question has all 4 captures (not for clean runs).
    groups = pd.Series([r["index"].rsplit("-", 2)[0] + "-" + r["index"].rsplit("-", 1)[1] for r in recs])
    if not recs or (groups.value_counts() != 4).any():
        return float("nan")
    return calculate_consistency_WildDoc(recs)


def _distinct_consistency(df: pd.DataFrame) -> float:
    """Share of questions answered correctly on all of their distinct photos."""
    f = df["index"].str.split("-", expand=True)
    bench = f[0].iloc[0]
    expected = 4 - len(DUPLICATE_CAPTURES.get(bench, ()))
    d = df.assign(group=f[0] + "-" + f[1] + "-" + f[3], capture=f[2].astype(int))
    d = d[~d["capture"].isin(DUPLICATE_CAPTURES.get(bench, ()))]
    per_group = d.groupby("group")["score"].agg(["count", "min"])
    if (per_group["count"] != expected).any():
        return float("nan")
    return (per_group["min"] == 1).mean() * 100


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """Aggregate numbers per benchmark.

    accuracy, consistency       official WildDoc metric (all 4 captures, incl. the duplicate)
    accuracy_format_robust      as accuracy, ignoring a trailing '%' on ChartQA answers
    n_distinct, accuracy_distinct, consistency_distinct
                                the same on distinct photos only (ChartQA capture 3 removed)

    TableVQA numbers are macro-averaged over its four subsets, as in the official
    script. Consistency needs all captures of a question (NaN for clean runs).
    """
    recs = scored.attrs.get("records")
    bench = scored["index"].str.split("-").str[0].to_numpy()
    subset = scored["index"].str.split("-").str[1].to_numpy()
    distinct = drop_duplicate_captures(scored)
    d_bench = distinct["index"].str.split("-").str[0].to_numpy()
    d_subset = distinct["index"].str.split("-").str[1].to_numpy()
    rows = []
    for b in ["DocVQA", "ChartQA", "TableVQA"]:
        mask = bench == b
        if not mask.any():
            continue
        parts = TABLE_SUBSETS if b == "TableVQA" else [None]
        vals = {k: [] for k in ["accuracy", "consistency", "accuracy_format_robust",
                                "accuracy_distinct", "consistency_distinct"]}
        for s in parts:
            m = mask if s is None else mask & (subset == s)
            dm = (d_bench == b) if s is None else (d_bench == b) & (d_subset == s)
            if not m.any():
                continue
            vals["accuracy"].append(scored["score"][m].mean() * 100)
            vals["accuracy_format_robust"].append(scored["score_format_robust"][m].mean() * 100)
            vals["consistency"].append(
                _consistency([r for r, k in zip(recs, m) if k]) if recs else float("nan"))
            vals["accuracy_distinct"].append(distinct["score"][dm].mean() * 100)
            vals["consistency_distinct"].append(_distinct_consistency(distinct[dm]))
        rows.append({"bench": b, "n": int(mask.sum()), "n_distinct": int((d_bench == b).sum()),
                     **{k: float(np.mean(v)) for k, v in vals.items()}})
    cols = ["bench", "n", "accuracy", "consistency", "accuracy_format_robust",
            "n_distinct", "accuracy_distinct", "consistency_distinct"]
    return pd.DataFrame(rows)[cols]
