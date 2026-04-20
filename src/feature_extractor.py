import ipaddress
import math
import re
from urllib.parse import parse_qsl, urlsplit

import pandas as pd

SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "verification", "update", "secure",
    "account", "password", "bank", "billing", "confirm", "invoice",
    "refund", "payment", "authenticate", "portal", "wallet", "alert",
    "suspended", "unlock", "mfa", "2fa", "crypto"
]

BRAND_KEYWORDS = [
    "paypal", "apple", "amazon", "google", "microsoft", "netflix",
    "instagram", "facebook", "whatsapp", "dropbox", "outlook", "icloud"
]

COMMON_TLDS = {"com", "org", "net", "edu", "gov", "ca", "io", "co", "info"}
SUSPICIOUS_TLDS = {"zip", "mov", "click", "work", "country", "gq", "tk", "ml", "ga", "cf", "top"}
SUSPICIOUS_EXTENSIONS = {".exe", ".zip", ".rar", ".scr", ".js", ".vbs", ".bat", ".cmd", ".msi"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "ow.ly", "buff.ly"}

TOKEN_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")
IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _ensure_scheme(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    if "://" not in url:
        return "http://" + url
    return url


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    probs = [text.count(c) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def is_ip_host(host: str) -> bool:
    host = (host or "").strip("[]")
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def tokenize(text: str):
    return [t for t in TOKEN_SPLIT_RE.split((text or "").lower()) if t]


def extract_url_features(url: str) -> dict:
    raw = (url or "").strip()
    parsed = urlsplit(_ensure_scheme(raw))
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    tokens = tokenize(raw)

    parts = [p for p in host.split(".") if p]
    tld = ""
    if parts and not is_ip_host(host):
        tld = parts[-1]
    subdomain_count = max(len(parts) - 2, 0) if len(parts) >= 2 else 0

    suspicious_hits = [k for k in SUSPICIOUS_KEYWORDS if k in raw.lower()]
    brand_hits = [k for k in BRAND_KEYWORDS if k in raw.lower()]

    char_total = max(len(raw), 1)
    count_digits = sum(ch.isdigit() for ch in raw)
    count_alpha = sum(ch.isalpha() for ch in raw)
    count_special = sum(not ch.isalnum() for ch in raw)

    return {
        "url_length": len(raw),
        "hostname_length": len(host),
        "domain_name_length": len(parts[-2]) if len(parts) >= 2 else len(host),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "count_digits": count_digits,
        "digit_ratio": count_digits / char_total,
        "count_alpha": count_alpha,
        "alpha_ratio": count_alpha / char_total,
        "count_special_chars": count_special,
        "special_ratio": count_special / char_total,
        "count_dots": raw.count("."),
        "count_hyphens": raw.count("-"),
        "count_underscores": raw.count("_"),
        "count_slashes": raw.count("/"),
        "count_question": raw.count("?"),
        "count_equals": raw.count("="),
        "count_ampersand": raw.count("&"),
        "count_percent": raw.count("%"),
        "count_at": raw.count("@"),
        "count_colon": raw.count(":"),
        "count_plus": raw.count("+"),
        "count_comma": raw.count(","),
        "count_semicolon": raw.count(";"),
        "subdomain_count": subdomain_count,
        "query_param_count": len(parse_qsl(query, keep_blank_values=True)),
        "fragment_present": int(bool(fragment)),
        "double_slash_in_path": int("//" in path),
        "redirect_hint": int(raw.count("//") > 1),
        "www_prefix": int(host.startswith("www.")),
        "has_port": int(parsed.port is not None) if host else 0,
        "has_punycode": int("xn--" in host),
        "has_https_scheme": int(parsed.scheme.lower() == "https"),
        "has_http_scheme": int(parsed.scheme.lower() == "http"),
        "has_ip_host": int(is_ip_host(host)),
        "ipv4_like": int(bool(IPV4_RE.match(host))),
        "ipv6_like": int(":" in host and not bool(IPV4_RE.match(host))),
        "is_shortener": int(host in SHORTENERS),
        "tld_length": len(tld),
        "tld_is_common": int(tld in COMMON_TLDS),
        "tld_is_suspicious": int(tld in SUSPICIOUS_TLDS),
        "token_count": len(tokens),
        "unique_token_count": len(set(tokens)),
        "avg_token_length": (sum(map(len, tokens)) / len(tokens)) if tokens else 0.0,
        "max_token_length": max(map(len, tokens)) if tokens else 0,
        "long_token_count": sum(len(t) >= 10 for t in tokens),
        "url_entropy": shannon_entropy(raw.lower()),
        "suspicious_keyword_count": len(suspicious_hits),
        "brand_keyword_count": len(brand_hits),
        "contains_login": int("login" in raw.lower() or "signin" in raw.lower()),
        "contains_verify": int("verify" in raw.lower()),
        "contains_secure": int("secure" in raw.lower()),
        "contains_update": int("update" in raw.lower()),
        "contains_account": int("account" in raw.lower()),
        "contains_password": int("password" in raw.lower()),
        "contains_bank": int("bank" in raw.lower()),
        "contains_wallet": int("wallet" in raw.lower()),
        "suspicious_file_extension": int(any(raw.lower().endswith(ext) for ext in SUSPICIOUS_EXTENSIONS)),
    }


def featurize_series(urls) -> pd.DataFrame:
    return pd.DataFrame([extract_url_features(u) for u in urls])


def featurize_frame(df: pd.DataFrame, url_col: str = "url") -> pd.DataFrame:
    features = featurize_series(df[url_col].fillna("").astype(str).tolist())
    return pd.concat([df.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
