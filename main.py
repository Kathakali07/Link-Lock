import time
import joblib
import numpy as np
import os
import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from scipy.special import expit, logsumexp

from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from features import extract_features

app = FastAPI(title="LinkLock Optimised PNN API")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^chrome-extension://.*$",
    allow_origins=["http://localhost:3000", "http://127.0.0.1:5500", "http://localhost:5173"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

model = joblib.load("pnn_model.joblib")

# Ensure plots folder exists and expose it at /plots
os.makedirs("plots", exist_ok=True)
app.mount("/plots", StaticFiles(directory="plots"), name="plots")

PLOTS = [
    ("0a_dataset_before_after_cleaning.png", "1. Dataset Before vs. After Cleaning & Balancing"),
    ("0b_url_length_noise_before_after.png", "2. URL Length Noise & Outlier Reduction"),
    ("0c_pnn_noise_reduction_pca.png", "3. Pattern-Layer Noise Reduction (PCA Clusters)"),
    ("1_metrics_bar.png", "4. Final Test Set Performance Metrics"),
    ("2_sigma_line_graph.png", "5. Sigma (σ) Optimisation Curve"),
    ("3_roc_curve_line.png", "6. ROC Curve (Optimised PNN)"),
    ("4_probability_histogram.png", "7. Predicted Phishing Probability Distribution"),
]


@app.get("/dashboard", response_class=HTMLResponse)
def model_dashboard():
    available_plots = [
        {"src": f"/plots/{filename}", "title": title}
        for filename, title in PLOTS
        if os.path.exists(os.path.join("plots", filename))
    ]

    html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8" />
        <title>LinkLock PNN — Evaluation Dashboard</title>
        <style>
            * { box-sizing: border-box; }
            body {
                font-family: system-ui, sans-serif;
                background: #ffffff;
                color: #0f172a;
                margin: 0;
                padding: 28px 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
                min-height: 100vh;
            }
            header {
                width: 100%;
                max-width: 960px;
                border-bottom: 1px solid #e2e8f0;
                padding-bottom: 14px;
                margin-bottom: 24px;
                display: flex;
                justify-content: space-between;
                align-items: baseline;
                flex-wrap: wrap;
                gap: 8px;
            }
            h1 { margin: 0; font-size: 22px; }
            .meta { color: #475569; font-size: 13px; }
            .viewer {
                width: 100%;
                max-width: 960px;
                display: flex;
                align-items: center;
                gap: 16px;
            }
            .nav-btn {
                width: 44px;
                height: 44px;
                border-radius: 50%;
                border: 1px solid #cbd5e1;
                background: #ffffff;
                color: #0f172a;
                font-size: 20px;
                cursor: pointer;
                flex-shrink: 0;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: background 0.15s, border-color 0.15s;
            }
            .nav-btn:hover { background: #f1f5f9; border-color: #94a3b8; }
            .stage {
                flex: 1;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 20px;
                background: #ffffff;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
                text-align: center;
            }
            .stage-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 14px;
            }
            .stage-title { margin: 0; font-size: 16px; font-weight: 600; color: #1e293b; }
            .counter {
                font-size: 12px;
                font-weight: 600;
                color: #475569;
                background: #f1f5f9;
                padding: 4px 10px;
                border-radius: 999px;
            }
            .stage img {
                max-width: 100%;
                max-height: 62vh;
                object-fit: contain;
                border-radius: 6px;
                display: block;
                margin: 0 auto;
            }
            .dots {
                margin-top: 18px;
                display: flex;
                gap: 8px;
                justify-content: center;
            }
            .dot {
                width: 9px;
                height: 9px;
                border-radius: 50%;
                background: #cbd5e1;
                border: none;
                padding: 0;
                cursor: pointer;
            }
            .dot.active { background: #0f172a; transform: scale(1.2); }
            .hint { margin-top: 10px; font-size: 12px; color: #64748b; }
        </style>
    </head>
    <body>
        <header>
            <h1>LinkLock — Optimised PNN Evaluation</h1>
            <div class="meta">
                Best &sigma;: <strong>__SIGMA__</strong> &nbsp;|&nbsp;
                Clusters/Class: <strong>__CLUSTERS__</strong>
            </div>
        </header>

        <div class="viewer" id="viewer">
            <button class="nav-btn" id="prevBtn" aria-label="Previous graph">&#8592;</button>
            <div class="stage">
                <div class="stage-header">
                    <h2 class="stage-title" id="slideTitle"></h2>
                    <span class="counter" id="slideCounter"></span>
                </div>
                <a id="slideLink" target="_blank" title="Open full resolution">
                    <img id="slideImg" alt="Evaluation Graph" />
                </a>
            </div>
            <button class="nav-btn" id="nextBtn" aria-label="Next graph">&#8594;</button>
        </div>

        <div class="dots" id="dots"></div>
        <script>
            const plots = __PLOTS_JSON__;
            let current = 0;

            const viewer = document.getElementById("viewer");
            const img = document.getElementById("slideImg");
            const link = document.getElementById("slideLink");
            const title = document.getElementById("slideTitle");
            const counter = document.getElementById("slideCounter");
            const dotsEl = document.getElementById("dots");

            if (!plots.length) {
                viewer.innerHTML = "<p>No plots found in backend/plots/. Run trained_optimised_pnn.py first.</p>";
            } else {
                plots.forEach((_, idx) => {
                    const dot = document.createElement("button");
                    dot.className = "dot";
                    dot.onclick = () => showSlide(idx);
                    dotsEl.appendChild(dot);
                });

                function showSlide(index) {
                    current = (index + plots.length) % plots.length;
                    const item = plots[current];
                    img.src = item.src;
                    img.alt = item.title;
                    link.href = item.src;
                    title.textContent = item.title;
                    counter.textContent = `${current + 1} / ${plots.length}`;

                    document.querySelectorAll(".dot").forEach((d, i) => {
                        d.classList.toggle("active", i === current);
                    });
                }

                document.getElementById("prevBtn").onclick = () => showSlide(current - 1);
                document.getElementById("nextBtn").onclick = () => showSlide(current + 1);

                document.addEventListener("keydown", (e) => {
                    if (e.key === "ArrowRight") showSlide(current + 1);
                    if (e.key === "ArrowLeft") showSlide(current - 1);
                });

                showSlide(0);
            }
        </script>
    </body>
    </html>
    """

    return (
        html.replace("__PLOTS_JSON__", json.dumps(available_plots))
        .replace("__SIGMA__", str(model["sigma"]))
        .replace("__CLUSTERS__", str(len(model["centers_phish"])))
    )

class URLRequest(BaseModel):
    url: str


def log_gaussian_sum(x: np.ndarray, centers: np.ndarray, sigma: float) -> float:
    sq_dist = np.sum((centers - x) ** 2, axis=1)
    return float(logsumexp(-sq_dist / (2.0 * (sigma ** 2))) - np.log(len(centers)))


@app.get("/")
def health_check():
    return {
        "status": "running",
        "model": "Optimised PNN",
        "sigma": model["sigma"],
        "clusters_per_class": len(model["centers_phish"]),
    }


@app.post("/predict")
def predict_url(req: URLRequest):
    t0 = time.perf_counter()

    raw_vec, reasons = extract_features(req.url)
    x_scaled = model["scaler"].transform([raw_vec])[0]

    log_legit = log_gaussian_sum(x_scaled, model["centers_legit"], model["sigma"])
    log_phish = log_gaussian_sum(x_scaled, model["centers_phish"], model["sigma"])
    prob_phish = float(expit(log_phish - log_legit))

    if prob_phish >= 0.65:
        verdict = "Phishing"
        confidence = round(prob_phish * 100, 2)
    elif prob_phish >= 0.40:
        verdict = "Suspicious"
        confidence = round(prob_phish * 100, 2)
    else:
        verdict = "Safe"
        confidence = round((1.0 - prob_phish) * 100, 2)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "url": req.url,
        "verdict": verdict,
        "confidence": confidence,
        "latency_ms": latency_ms,
        "reasons": reasons[:4] if reasons else ["No obvious lexical red flags detected"],
    }