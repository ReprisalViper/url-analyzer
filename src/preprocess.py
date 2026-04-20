import argparse
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

from src.feature_extractor import featurize_frame


def normalize_label_series(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        s = s.astype(str).str.strip().str.lower().map({
            "legitimate": 1, "benign": 1, "safe": 1, "1": 1,
            "phishing": 0, "malicious": 0, "0": 0
        }).fillna(pd.to_numeric(s, errors="coerce"))
    s = pd.to_numeric(s, errors="coerce").astype("Int64")
    return s.astype(int)


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"].ne("")].drop_duplicates(subset=["url"]).reset_index(drop=True)
    df["label"] = normalize_label_series(df["label"])
    return df[["url", "label"] + [c for c in df.columns if c not in {"url", "label"}]]


def load_phiusiil() -> pd.DataFrame:
    ds = fetch_ucirepo(id=967)
    X = ds.data.features.copy()
    y = ds.data.targets.copy()
    target_col = y.columns[0]
    df = pd.concat([X, y], axis=1)
    url_col = "URL" if "URL" in df.columns else "url"
    df = df.rename(columns={url_col: "url", target_col: "label"})
    return clean_df(df[["url", "label"]])


def load_legitphish(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    url_col = cols.get("url", None)
    label_col = cols.get("classlabel", None) or cols.get("label", None)
    if not url_col or not label_col:
        raise ValueError("Expected URL and label columns in LegitPhish CSV.")
    df = df.rename(columns={url_col: "url", label_col: "label"})
    return clean_df(df[["url", "label"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["phiusiil", "legitphish", "combine"])
    ap.add_argument("--input", default=None)
    ap.add_argument("--combine", nargs="*", default=None)
    ap.add_argument("--feature-mode", default="url_only", choices=["url_only", "as_is"])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    if args.source == "phiusiil":
        df = load_phiusiil()
        df["source"] = "phiusiil"
    elif args.source == "legitphish":
        if not args.input:
            raise ValueError("--input is required for legitphish")
        df = load_legitphish(args.input)
        df["source"] = "legitphish"
    else:
        if not args.combine:
            raise ValueError("--combine requires 1+ CSV files")
        frames = [pd.read_csv(p) for p in args.combine]
        df = pd.concat(frames, ignore_index=True)
        df = clean_df(df)
        if "source" not in df.columns:
            df["source"] = "combined"

    if args.feature_mode == "url_only":
        df = featurize_frame(df, "url")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved: {out} shape={df.shape}")


if __name__ == "__main__":
    main()
