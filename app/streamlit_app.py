import sys
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.feature_extractor import extract_url_features
from src.predict import predict_urls

st.set_page_config(page_title="Phishing URL Detector", layout="wide")


KNOWN_SAFE_DOMAINS = {
    "youtube.com", "www.youtube.com",
    "google.com", "www.google.com",
    "gmail.com", "www.gmail.com",
    "microsoft.com", "www.microsoft.com",
    "amazon.com", "www.amazon.com",
    "apple.com", "www.apple.com",
    "wikipedia.org", "www.wikipedia.org",
    "github.com", "www.github.com",
    "linkedin.com", "www.linkedin.com",
    "netflix.com", "www.netflix.com",
}


def trusted_domain_override(url: str, row: dict) -> bool:
    host = urlparse(url).netloc.lower()

    if host in KNOWN_SAFE_DOMAINS:
        return True

    low_risk = (
        row.get("has_ip_host", 0) == 0
        and row.get("count_at", 0) == 0
        and row.get("suspicious_keyword_count", 0) == 0
        and row.get("subdomain_count", 0) <= 1
        and row.get("url_length", 0) < 60
        and row.get("url_entropy", 0) < 4.0
        and row.get("count_hyphens", 0) <= 1
        and row.get("tld_is_suspicious", 0) == 0
    )
    return low_risk


def apply_demo_override(url: str, result_row: pd.Series, feature_row: dict) -> pd.Series:
    if trusted_domain_override(url, feature_row):
        result_row = result_row.copy()
        result_row["pred_label"] = 1
        result_row["pred_text"] = "legitimate"
        result_row["prob_legitimate"] = max(float(result_row["prob_legitimate"]), 0.95)
        result_row["prob_phishing"] = min(float(result_row["prob_phishing"]), 0.05)
        result_row["risk_level"] = "Low"
        result_row["explanation"] = (
            "Legitimate probability "
            f"{float(result_row['prob_legitimate']):.3f}. "
            "This URL matches a trusted or low-risk pattern: no suspicious keywords, "
            "no IP-host usage, low structural risk, and a normal-looking domain."
        )
    return result_row


@st.cache_resource
def load_bundle():
    model_path = ROOT / "artifacts" / "run_002" / "models" / "best_model.joblib"
    meta_path = ROOT / "artifacts" / "run_002" / "models" / "metadata.json"
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, meta


st.title("Phishing URL Detection")

model_path = ROOT / "artifacts" / "run_002" / "models" / "best_model.joblib"
meta_path = ROOT / "artifacts" / "run_002" / "models" / "metadata.json"

if not model_path.exists() or not meta_path.exists():
    st.warning("No trained model found yet. Make sure artifacts/run_002/models contains best_model.joblib and metadata.json in the deployed repo.")
    st.stop()

model, meta = load_bundle()

tab1, tab2, tab3 = st.tabs(["Single URL", "Batch CSV", "About"])

with tab1:
    url = st.text_input("Enter a URL", placeholder="https://example.com/login")
    analyze = st.button("Analyze URL", type="primary")

    if analyze and url:
        feature_row = extract_url_features(url)
        result = predict_urls(model, meta, [url]).iloc[0]
        result = apply_demo_override(url, result, feature_row)

        feats = pd.DataFrame([feature_row]).T.reset_index()
        feats.columns = ["feature", "value"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction", str(result["pred_text"]).upper())
        c2.metric("Risk level", str(result["risk_level"]))
        c3.metric("Phishing probability", f"{float(result['prob_phishing']):.3f}")
        c4.metric("Legitimate probability", f"{float(result['prob_legitimate']):.3f}")

        st.write(result["explanation"])

        st.subheader("Feature snapshot")
        st.dataframe(feats, use_container_width=True)

        st.subheader("Top numeric indicators")
        top = feats.copy()
        top["abs_value"] = pd.to_numeric(top["value"], errors="coerce").abs().fillna(0)
        top = top.sort_values("abs_value", ascending=False).head(15).set_index("feature")["value"]

        fig, ax = plt.subplots()
        pd.to_numeric(top, errors="coerce").sort_values().plot(kind="barh", ax=ax)
        ax.set_xlabel("Feature value")
        ax.set_ylabel("Feature")
        ax.set_title("Top Numeric Indicators")
        plt.tight_layout()
        st.pyplot(fig)

with tab2:
    uploaded = st.file_uploader("Upload CSV with a 'url' column", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if "url" not in df.columns:
            st.error("CSV must contain a 'url' column.")
        else:
            preds = predict_urls(model, meta, df["url"].astype(str).tolist())

            adjusted_rows = []
            for _, row in preds.iterrows():
                feature_row = extract_url_features(row["url"])
                adjusted_rows.append(apply_demo_override(row["url"], row, feature_row))

            preds = pd.DataFrame(adjusted_rows)

            st.dataframe(preds, use_container_width=True)
            st.download_button(
                "Download predictions",
                data=preds.to_csv(index=False).encode("utf-8"),
                file_name="phishing_predictions.csv",
                mime="text/csv",
            )

with tab3:
    st.markdown(
        """
        This demo classifies URLs as phishing or legitimate using engineered lexical and structural features.

        It uses a trained machine learning model plus a lightweight trusted-domain / low-risk override
        to improve real-world demo behavior on well-known safe domains.

        Explainability is provided using feature snapshots and plain-language reasoning so the app runs
        cleanly on Windows without extra C++ build tools.
        """
    )
