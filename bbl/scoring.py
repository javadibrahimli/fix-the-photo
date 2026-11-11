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
    out.attrs["records"] = records
    return out


def _consistency(recs):
    # Defined only when every question has all 4 captures (not for clean runs).
    groups = pd.Series([r["index"].rsplit("-", 2)[0] + "-" + r["index"].rsplit("-", 1)[1] for r in recs])
    if not recs or (groups.value_counts() != 4).any():
        return float("nan")
    return calculate_consistency_WildDoc(recs)


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """Official aggregate numbers (accuracy / consistency) per benchmark.

    TableVQA accuracy and consistency are macro-averaged over its four subsets,
    as in the official script. Consistency is only meaningful when all four
    captures of a question are present.
    """
    recs = scored.attrs["records"]
    bench = scored["index"].str.split("-").str[0].to_numpy()
    subset = scored["index"].str.split("-").str[1].to_numpy()
    rows = []
    for b in ["DocVQA", "ChartQA", "TableVQA"]:
        mask = bench == b
        if not mask.any():
            continue
        if b == "TableVQA":
            accs, cons = [], []
            for s in TABLE_SUBSETS:
                m = mask & (subset == s)
                if m.any():
                    accs.append(scored["score"][m].mean() * 100)
                    cons.append(_consistency([r for r, k in zip(recs, m) if k]))
            acc, con = np.mean(accs), np.mean(cons)
        else:
            acc = scored["score"][mask].mean() * 100
            con = _consistency([r for r, k in zip(recs, mask) if k])
        rows.append({"bench": b, "n": int(mask.sum()), "accuracy": acc, "consistency": con})
    return pd.DataFrame(rows)
