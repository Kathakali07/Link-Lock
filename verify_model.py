import joblib
import numpy as np
from scipy.special import expit, logsumexp
from features import extract_features

m = joblib.load("pnn_model.joblib")
denom = 2.0 * (m["sigma"] ** 2)

test_urls = [
    ("Legit", "https://www.google.com"),
    ("Legit", "https://github.com/fastapi/fastapi"),
    ("Legit", "https://en.wikipedia.org/wiki/Machine_learning"),
    ("Phish", "http://hdfc-kyc-update-verify-login.xyz/account"),
    ("Phish", "http://192.168.1.45/paypal.com/signin/confirm"),
    ("Phish", "http://secure-bank-alert-2026.top/login@verify"),
]

for expected, url in test_urls:
    vec, _ = extract_features(url)
    x = m["scaler"].transform([vec])[0]

    sq_legit = np.sum((m["centers_legit"] - x) ** 2, axis=1)
    sq_phish = np.sum((m["centers_phish"] - x) ** 2, axis=1)

    log_legit = logsumexp(-sq_legit / denom) - np.log(len(m["centers_legit"]))
    log_phish = logsumexp(-sq_phish / denom) - np.log(len(m["centers_phish"]))

    prob = float(expit(log_phish - log_legit))
    verdict = "Phish" if prob >= 0.5 else "Legit"
    print(f"Expected: {expected:<5} | Predicted: {verdict:<5} | Phish Prob: {prob:.4f} | {url}")