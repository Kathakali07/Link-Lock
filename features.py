import math
import re
from urllib.parse import urlparse
import tldextract

SUSPICIOUS_WORDS = {
    "login", "verify", "update", "secure", "account",
    "banking", "confirm", "signin", "wallet", "kyc"
}

def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    probs = [text.count(c) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in probs)

def extract_features(url: str):
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = parsed.netloc.lower()
    clean_host = host[4:] if host.startswith("www.") else host
    ext = tldextract.extract(url)
    subdomains = [s for s in ext.subdomain.split(".") if s]

    url_len = len(url)
    host_len = len(host)
    dot_count = clean_host.count(".")
    hyphen_count = url.count("-")
    at_count = url.count("@")
    digit_count = sum(c.isdigit() for c in url)
    letter_count = sum(c.isalpha() for c in url)
    digit_ratio = digit_count / max(letter_count, 1)
    has_https = 1 if parsed.scheme == "https" else 0
    has_ip = 1 if re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", host.split(":")[0]) else 0
    entropy = shannon_entropy(url)
    keyword_hits = sum(1 for w in SUSPICIOUS_WORDS if w in url.lower())

    vector = [
        url_len, host_len, dot_count, hyphen_count, at_count,
        len(subdomains), has_https, has_ip, digit_ratio, entropy, keyword_hits
    ]

    reasons = []
    if has_ip: reasons.append("Uses raw IP address instead of domain")
    if at_count > 0: reasons.append("Contains '@' redirect symbol")
    if len(subdomains) >= 3: reasons.append(f"Excessive subdomains ({len(subdomains)})")
    if keyword_hits > 0: reasons.append("Contains credential/urgency keywords")
    if not has_https: reasons.append("Not using HTTPS encryption")
    if url_len > 75: reasons.append(f"Unusually long URL ({url_len} chars)")
    if hyphen_count >= 3: reasons.append(f"Multiple hyphens in URL ({hyphen_count})")

    return vector, reasons