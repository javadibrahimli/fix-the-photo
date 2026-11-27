"""WildDoc access: the question index, the fixed evaluation subset, and image extraction.

Index format: <bench>-<subset>-<capture 1..4>-<qid>. The same (bench, subset, qid)
appears once per capture, so a "question group" is 4 rows/photos.
"""
import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
WILDDOC_DIR = ROOT / "data" / "wilddoc"
IMAGE_DIR = ROOT / "data" / "images"
SUBSET_DIR = ROOT / "data" / "subsets"


def load_index() -> pd.DataFrame:
    """All 37,396 rows (no images) with parsed fields and their parquet shard."""
    cache = ROOT / "data" / "wilddoc_index.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    parts = []
    for shard in sorted(WILDDOC_DIR.glob("test-*.parquet")):
        t = pq.read_table(shard, columns=["index", "question", "answer"]).to_pandas()
        t["shard"] = shard.name
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    f = df["index"].str.split("-", expand=True)
    df["bench"], df["subset"], df["capture"], df["qid"] = f[0], f[1], f[2].astype(int), f[3]
    df["group"] = df["bench"] + "-" + df["subset"] + "-" + df["qid"]
    df.to_parquet(cache, index=False)
    return df


def make_subset(groups_per_stratum: dict, seed: int = 0, exclude: set | None = None) -> pd.DataFrame:
    """Sample whole question groups (all 4 captures) per (bench, subset) stratum.

    `exclude` removes question groups first, e.g. the evaluation subset when
    drawing a development subset, so that the two never share a question.
    """
    idx = load_index()
    complete = idx.groupby("group")["capture"].nunique().loc[lambda s: s == 4].index
    idx = idx[idx["group"].isin(complete)]
    if exclude:
        idx = idx[~idx["group"].isin(exclude)]
    picked = []
    for stratum, n in groups_per_stratum.items():
        bench, subset = stratum.split("/")
        groups = idx.loc[(idx.bench == bench) & (idx.subset == subset), "group"].drop_duplicates()
        if n > len(groups):
            raise ValueError(f"{stratum}: asked {n} groups, only {len(groups)} available")
        picked.append(groups.sample(n=n, random_state=seed))
    keep = set(pd.concat(picked))
    return idx[idx["group"].isin(keep)].sort_values(["group", "capture"]).reset_index(drop=True)


def image_path(index: str) -> Path:
    return IMAGE_DIR / f"{index}.jpg"


def extract_images(rows: pd.DataFrame) -> None:
    """Write the original image bytes for `rows` to data/images/<index>.<ext> (idempotent)."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    todo = rows[~rows["index"].map(lambda i: image_path(i).exists())]
    for shard, part in todo.groupby("shard"):
        wanted = set(part["index"])
        pf = pq.ParquetFile(WILDDOC_DIR / shard)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["index", "image"])
            for i, img in zip(t.column("index").to_pylist(), t.column("image").to_pylist()):
                if i in wanted:
                    _write_image(i, img["bytes"])


# --- clean source images -------------------------------------------------------
# Verified mapping (question text and answer match 100%):
#   ChartQA qid  = row in HuggingFaceM4/ChartQA test parquet (human rows 0-1249, then augmented)
#   TableVQA qid = row in terryoo/TableVQA-Bench <subset> parquet + per-subset offset
CLEAN_DIR = ROOT / "data" / "clean"
TABLE_OFFSET = {"fintabnetqa": 0, "vtabfact": 250, "vwtq_syn": 500, "vwtq": 750}


def clean_image_path(group: str) -> Path:
    return CLEAN_DIR / "images" / f"{group}.png"


def extract_clean_images(rows: pd.DataFrame) -> None:
    (CLEAN_DIR / "images").mkdir(parents=True, exist_ok=True)
    groups = rows.drop_duplicates("group")
    groups = groups[~groups["group"].map(lambda g: clean_image_path(g).exists())]
    for (bench, subset), part in groups.groupby(["bench", "subset"]):
        if bench == "ChartQA":
            src = next((CLEAN_DIR / "chartqa" / "data").glob("test-*.parquet"))
            offset = 0
        elif bench == "TableVQA":
            src = next((CLEAN_DIR / "tablevqa" / "data").glob(f"{subset}-*.parquet"))
            offset = TABLE_OFFSET[subset]
        else:
            raise ValueError(f"no clean source for {bench}")
        images = pq.read_table(src, columns=["image"]).column("image").to_pylist()
        for r in part.itertuples(index=False):
            clean_image_path(r.group).write_bytes(images[int(r.qid) - offset]["bytes"])


def _write_image(index: str, data: bytes) -> None:
    # Keep the original encoded bytes; re-encode to JPEG only if it isn't one.
    if data[:3] == b"\xff\xd8\xff":
        image_path(index).write_bytes(data)
    else:
        from PIL import Image
        Image.open(io.BytesIO(data)).convert("RGB").save(image_path(index), quality=95)
