import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.feature_extractor import extract_url_features


def explain_row(row: dict, phish_prob: float) -> str:
    reasons = []
    if row["has_ip_host"]:
        reasons.append("the host is an IP address")
    if row["url_length"] >= 75:
        reasons.append("the URL is unusually long")
    if row["subdomain_count"] >= 3:
        reasons.append("many subdomains are present")
    if row["suspicious_keyword_count"] > 0:
        reasons.append("suspicious keywords appear in the URL")
    if row["count_at"] > 0:
        reasons.append("an @ symbol is present")
    if row["tld_is_suspicious"]:
        reasons.append("the top-level domain looks risky")
    if row["suspicious_file_extension"]:
        reasons.append("the URL ends with a suspicious file extension")
    if row["url_entropy"] > 4.2:
        reasons.append("the URL text looks highly random")
    if row["count_hyphens"] > 2:
        reasons.append("the URL contains many hyphens")

    if not reasons:
        reasons.append("the prediction comes from the overall pattern of URL features")

    label = "Phishing" if phish_prob >= 0.5 else "Legitimate"
    return f"{label} probability {phish_prob:.3f}. Main reasons: " + "; ".join(reasons) + "."


def predict_urls(model, meta, urls, threshold=0.5):
    rows = [extract_url_features(u) for u in urls]
    X = pd.DataFrame(rows)[meta["feature_columns"]]

    # Dataset label convention:
    # 0 = phishing
    # 1 = legitimate
    p_legit = model.predict_proba(X)[:, 1]
    p_phish = model.predict_proba(X)[:, 0]
    pred = (p_legit >= threshold).astype(int)

    out = pd.DataFrame(
        {
            "url": urls,
            "pred_label": pred,
            "pred_text": ["legitimate" if x == 1 else "phishing" for x in pred],
            "prob_legitimate": p_legit,
            "prob_phishing": p_phish,
        }
    )

    out["risk_level"] = pd.cut(
        out["prob_phishing"],
        bins=[-0.001, 0.33, 0.66, 1.0],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    out["explanation"] = [explain_row(r, p) for r, p in zip(rows, p_phish)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--url", action="append", default=[])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    model_path = Path(args.model)
    meta_path = Path(args.meta) if args.meta else model_path.with_name("metadata.json")

    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    urls = list(args.url)
    if args.csv:
        df = pd.read_csv(args.csv)
        if "url" not in df.columns:
            raise ValueError("CSV must contain a 'url' column.")
        urls.extend(df["url"].astype(str).tolist())

    if not urls:
        raise ValueError("Provide at least one --url or a --csv file.")

    out = predict_urls(model, meta, urls, threshold=args.threshold)
    if args.output:
        out.to_csv(args.output, index=False)
        print(f"saved: {args.output}")
    else:
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()