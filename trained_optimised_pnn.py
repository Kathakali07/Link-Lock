import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from features import extract_features


# ---------------------------------------------------------
# 1. Optimised PNN Implementation (From Scratch)
# ---------------------------------------------------------
class OptimisedPNN:
    def __init__(self, n_clusters_per_class: int = 300, sigma: float = 0.3):
        self.n_clusters_per_class = n_clusters_per_class
        self.sigma = sigma
        self.centers_legit = None
        self.centers_phish = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Non-iterative training + kernel reduction via MiniBatchKMeans."""
        X_legit = X_train[y_train == 0]
        X_phish = X_train[y_train == 1]

        k_legit = min(self.n_clusters_per_class, len(X_legit))
        k_phish = min(self.n_clusters_per_class, len(X_phish))

        km_legit = MiniBatchKMeans(
            n_clusters=k_legit, random_state=42, batch_size=2048, n_init="auto"
        )
        km_phish = MiniBatchKMeans(
            n_clusters=k_phish, random_state=42, batch_size=2048, n_init="auto"
        )

        self.centers_legit = km_legit.fit(X_legit).cluster_centers_
        self.centers_phish = km_phish.fit(X_phish).cluster_centers_
        return self

    def _class_score(
        self, X: np.ndarray, centers: np.ndarray, sigma: float, batch_size: int = 1024
    ) -> np.ndarray:
        """Vectorized Gaussian pattern + summation layer in memory-safe batches."""
        scores = np.empty(len(X), dtype=np.float64)
        denom = 2.0 * (sigma ** 2)
        for start in range(0, len(X), batch_size):
            end = start + batch_size
            sq_dists = cdist(X[start:end], centers, metric="sqeuclidean")
            activations = np.exp(-sq_dists / denom)
            scores[start:end] = np.mean(activations, axis=1)
        return scores

    def predict_proba(self, X: np.ndarray, sigma: float | None = None) -> np.ndarray:
        """Returns probability of class 1 (Phishing) for each sample."""
        s = self.sigma if sigma is None else sigma
        score_legit = self._class_score(X, self.centers_legit, s)
        score_phish = self._class_score(X, self.centers_phish, s)
        return score_phish / (score_legit + score_phish + 1e-12)

    def predict(self, X: np.ndarray, sigma: float | None = None) -> np.ndarray:
        return (self.predict_proba(X, sigma=sigma) >= 0.5).astype(int)

    def tune_sigma(self, X_val: np.ndarray, y_val: np.ndarray, sigma_grid=None):
        """Finds optimal smoothing parameter sigma on the validation set."""
        if sigma_grid is None:
            sigma_grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]

        best_sigma = self.sigma
        best_f1 = -1.0
        history = []

        print("\n--- Tuning Sigma on Validation Set ---")
        for s in sigma_grid:
            preds = self.predict(X_val, sigma=s)
            score = f1_score(y_val, preds)
            tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
            fpr = fp / (fp + tn)
            history.append((s, score, fpr))
            print(f"sigma = {s:<5} -> Val F1 = {score:.4f} | Val FPR = {fpr:.4f}")
            if score > best_f1:
                best_f1 = score
                best_sigma = s

        self.sigma = best_sigma
        print(f"Best sigma selected: {self.sigma} (Val F1 = {best_f1:.4f})")
        return best_sigma, history


# ---------------------------------------------------------
# 2. Load, Clean & Denoise Dataset (UCI PhiUSIIL)
# ---------------------------------------------------------
def load_dataset(csv_path: str, sample_size: int = 40000):
    print(f"Loading dataset from {csv_path}...")
    raw_df = pd.read_csv(csv_path, usecols=["URL", "label"])

    # Capture BEFORE-cleaning statistics
    raw_total = len(raw_df)
    raw_nulls = int(raw_df.isna().any(axis=1).sum())
    raw_dupes = int(raw_df.duplicated(subset=["URL"]).sum())
    raw_phish = int((raw_df["label"] == 0).sum())
    raw_legit = int((raw_df["label"] == 1).sum())
    raw_url_lengths = raw_df["URL"].dropna().astype(str).str.len().to_numpy()

    # Step A: Basic Cleaning (remove nulls, duplicates, whitespace)
    df = raw_df.dropna().drop_duplicates(subset=["URL"]).copy()
    df["URL"] = df["URL"].astype(str).str.strip()

    # Flip PhiUSIIL labels so 1 = Phishing, 0 = Legitimate
    df["target"] = (df["label"] == 0).astype(int)

    # Step B: Noise Reduction (remove malformed < 5 chars & extreme > 99.5th pct length outliers)
    url_lens = df["URL"].str.len()
    upper_cap = np.percentile(url_lens, 99.5)
    df = df[(url_lens >= 5) & (url_lens <= upper_cap)].reset_index(drop=True)
    clean_url_lengths = df["URL"].str.len().to_numpy()
    clean_total_before_sample = len(df)
    noise_removed = raw_total - clean_total_before_sample

    # Step C: Balanced Subset (fast on i5 laptop; set sample_size=None for full dataset)
    if sample_size is not None:
        half = sample_size // 2
        df_phish = df[df["target"] == 1].sample(
            n=min(half, (df["target"] == 1).sum()), random_state=42
        )
        df_legit = df[df["target"] == 0].sample(
            n=min(half, (df["target"] == 0).sum()), random_state=42
        )
        df = (
            pd.concat([df_phish, df_legit])
            .sample(frac=1, random_state=42)
            .reset_index(drop=True)
        )

    stats = {
        "raw_total": raw_total,
        "raw_phish": raw_phish,
        "raw_legit": raw_legit,
        "raw_nulls": raw_nulls,
        "raw_dupes": raw_dupes,
        "noise_removed": noise_removed,
        "clean_phish": int((df["target"] == 1).sum()),
        "clean_legit": int((df["target"] == 0).sum()),
        "raw_url_lengths": raw_url_lengths,
        "clean_url_lengths": clean_url_lengths,
        "upper_cap": upper_cap,
    }

    print(
        f"Raw rows: {raw_total} | Removed (nulls/dupes/outliers): {noise_removed} | "
        f"Final balanced set: {len(df)} (Phishing: {stats['clean_phish']}, Legit: {stats['clean_legit']})"
    )
    return df["URL"].tolist(), df["target"].to_numpy(), stats


# ---------------------------------------------------------
# 3. Plotting Helpers (Before/After + Evaluation)
# ---------------------------------------------------------
def save_dataset_and_noise_plots(stats, X_train, y_train, pnn):
    os.makedirs("plots", exist_ok=True)

    # Plot 0a: Before vs After Dataset Cleaning & Balancing
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    axes[0].bar(
        ["Legitimate", "Phishing", "Removed\n(Null/Dupe/Outlier)"],
        [stats["raw_legit"], stats["raw_phish"], stats["noise_removed"]],
        color=["#16a34a", "#dc2626", "#94a3b8"],
    )
    axes[0].set_title(f"Before Cleaning (Raw Dataset: {stats['raw_total']:,} rows)")
    axes[0].set_ylabel("Number of URLs")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    axes[1].bar(
        ["Legitimate", "Phishing"],
        [stats["clean_legit"], stats["clean_phish"]],
        color=["#16a34a", "#dc2626"],
    )
    axes[1].set_title(
        f"After Cleaning & Balancing ({stats['clean_legit'] + stats['clean_phish']:,} rows)"
    )
    axes[1].set_ylabel("Number of URLs")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("plots/0a_dataset_before_after_cleaning.png", dpi=300)
    plt.close()

    # Plot 0b: Before vs After Outlier Noise Reduction (URL Length Histogram)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    axes[0].hist(stats["raw_url_lengths"], bins=50, color="#64748b", alpha=0.85)
    axes[0].axvline(
        stats["upper_cap"],
        color="#dc2626",
        linestyle="--",
        label=f"99.5th pct cutoff ({int(stats['upper_cap'])} chars)",
    )
    axes[0].set_title("Before Noise Reduction (Raw URL Lengths with Outliers)")
    axes[0].set_xlabel("URL Length (characters)")
    axes[0].set_ylabel("Frequency (Log Scale)")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].hist(stats["clean_url_lengths"], bins=40, color="#0f766e", alpha=0.85)
    axes[1].set_title("After Noise Reduction (Cleaned URL Lengths)")
    axes[1].set_xlabel("URL Length (characters)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("plots/0b_url_length_noise_before_after.png", dpi=300)
    plt.close()

    # Plot 0c: 2D PCA — Noisy Training Data vs Denoised PNN Cluster Centers
    pca = PCA(n_components=2, random_state=42)
    X_train_2d = pca.fit_transform(X_train)
    centers_legit_2d = pca.transform(pnn.centers_legit)
    centers_phish_2d = pca.transform(pnn.centers_phish)

    # Subsample raw points for clear scatter visualization
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_train_2d), size=min(4000, len(X_train_2d)), replace=False)
    X_sub, y_sub = X_train_2d[idx], y_train[idx]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    axes[0].scatter(
        X_sub[y_sub == 0, 0], X_sub[y_sub == 0, 1],
        s=10, alpha=0.35, color="#16a34a", label="Legitimate Samples"
    )
    axes[0].scatter(
        X_sub[y_sub == 1, 0], X_sub[y_sub == 1, 1],
        s=10, alpha=0.35, color="#dc2626", label="Phishing Samples"
    )
    axes[0].set_title(f"Before Kernel Reduction ({len(X_train):,} Raw Training Points)")
    axes[0].set_xlabel("PCA Component 1")
    axes[0].set_ylabel("PCA Component 2")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].scatter(
        centers_legit_2d[:, 0], centers_legit_2d[:, 1],
        s=25, alpha=0.85, color="#15803d", edgecolors="white", linewidth=0.3,
        label=f"Legit Clusters ({len(centers_legit_2d)})"
    )
    axes[1].scatter(
        centers_phish_2d[:, 0], centers_phish_2d[:, 1],
        s=25, alpha=0.85, color="#b91c1c", edgecolors="white", linewidth=0.3,
        label=f"Phish Clusters ({len(centers_phish_2d)})"
    )
    axes[1].set_title(
        f"After Noise Reduction & Clustering ({len(centers_legit_2d) + len(centers_phish_2d)} PNN Prototypes)"
    )
    axes[1].set_xlabel("PCA Component 1")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("plots/0c_pnn_noise_reduction_pca.png", dpi=300)
    plt.close()


def save_evaluation_plots(y_test, preds_test, probs_test, sigma_history, best_sigma):
    os.makedirs("plots", exist_ok=True)

    # Plot 1: Metrics Bar Chart
    metrics = {
        "Accuracy": accuracy_score(y_test, preds_test),
        "Precision": precision_score(y_test, preds_test),
        "Recall": recall_score(y_test, preds_test),
        "F1-Score": f1_score(y_test, preds_test),
        "ROC-AUC": roc_auc_score(y_test, probs_test),
    }
    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        metrics.keys(),
        metrics.values(),
        color=["#1e3a8a", "#0f766e", "#0284c7", "#2563eb", "#0d9488"],
    )
    plt.ylim(0, 1.1)
    plt.ylabel("Score")
    plt.title("Optimised PNN — Final Test Set Performance")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.4f}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/1_metrics_bar.png", dpi=300)
    plt.close()

    # Plot 2: Line Graph — Sigma Tuning
    sigmas = [h[0] for h in sigma_history]
    val_f1s = [h[1] for h in sigma_history]
    val_fprs = [h[2] for h in sigma_history]

    plt.figure(figsize=(8, 5))
    plt.plot(sigmas, val_f1s, marker="o", linewidth=2, color="#1d4ed8", label="Validation F1-Score")
    plt.plot(sigmas, val_fprs, marker="s", linewidth=2, linestyle="--", color="#dc2626", label="Validation FPR")
    plt.axvline(best_sigma, color="#16a34a", linestyle=":", label=f"Best σ = {best_sigma}")
    plt.xlabel("Smoothing Parameter (σ)")
    plt.ylabel("Score / Rate")
    plt.title("Line Graph: Effect of σ on Validation F1-Score & FPR")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plots/2_sigma_line_graph.png", dpi=300)
    plt.close()

    # Plot 3: Line Graph — ROC Curve
    fpr_curve, tpr_curve, _ = roc_curve(y_test, probs_test)
    auc_val = roc_auc_score(y_test, probs_test)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr_curve, tpr_curve, linewidth=2.5, color="#0f766e", label=f"Optimised PNN (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Random Classifier")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Line Graph: ROC Curve — Optimised PNN")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plots/3_roc_curve_line.png", dpi=300)
    plt.close()

    # Plot 4: Histogram — Predicted Phishing Probability Distribution
    plt.figure(figsize=(8, 5))
    plt.hist(probs_test[y_test == 0], bins=30, alpha=0.65, color="#16a34a", label="Legitimate URLs (True 0)")
    plt.hist(probs_test[y_test == 1], bins=30, alpha=0.65, color="#dc2626", label="Phishing URLs (True 1)")
    plt.axvline(0.5, color="#0f172a", linestyle="--", linewidth=1.5, label="Decision Threshold (0.50)")
    plt.xlabel("Predicted Phishing Probability")
    plt.ylabel("Number of URLs")
    plt.title("Histogram: PNN Predicted Probability Distribution")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plots/4_probability_histogram.png", dpi=300)
    plt.close()


# ---------------------------------------------------------
# 4. Full Pipeline: Split -> Extract -> Scale -> Train -> Eval
# ---------------------------------------------------------
if __name__ == "__main__":
    urls, y, cleaning_stats = load_dataset(
        "data/PhiUSIIL_Phishing_URL_Dataset.csv", sample_size=40000
    )

    # Stratified 70% Train / 15% Val / 15% Test split BEFORE scaling
    urls_train, urls_temp, y_train, y_temp = train_test_split(
        urls, y, test_size=0.30, stratify=y, random_state=42
    )
    urls_val, urls_test, y_val, y_test = train_test_split(
        urls_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    print("Extracting lexical URL features...")
    t_feat = time.perf_counter()
    X_train_raw = np.array([extract_features(u)[0] for u in urls_train], dtype=np.float64)
    X_val_raw = np.array([extract_features(u)[0] for u in urls_val], dtype=np.float64)
    X_test_raw = np.array([extract_features(u)[0] for u in urls_test], dtype=np.float64)
    print(f"Feature extraction finished in {time.perf_counter() - t_feat:.2f}s")

    # Fit scaler ONLY on training data (prevents data leakage)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    # Train Optimised PNN (Kernel Clustering)
    t_train = time.perf_counter()
    pnn = OptimisedPNN(n_clusters_per_class=300)
    pnn.fit(X_train, y_train)
    train_time = time.perf_counter() - t_train
    print(f"PNN clustering/training time: {train_time:.2f}s")

    # Tune smoothing parameter sigma on Validation set
    best_sigma, sigma_history = pnn.tune_sigma(X_val, y_val)

    # Final Evaluation on Test set
    t_inf = time.perf_counter()
    probs_test = pnn.predict_proba(X_test)
    inf_total_ms = (time.perf_counter() - t_inf) * 1000
    preds_test = (probs_test >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, preds_test).ravel()
    fpr = fp / (fp + tn)

    print("\n=== Final Test Set Results (Optimised PNN) ===")
    print(f"Accuracy  : {accuracy_score(y_test, preds_test):.4f}")
    print(f"Precision : {precision_score(y_test, preds_test):.4f}")
    print(f"Recall    : {recall_score(y_test, preds_test):.4f}")
    print(f"F1-Score  : {f1_score(y_test, preds_test):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_test, probs_test):.4f}")
    print(f"FPR       : {fpr:.4f}")
    print(f"Latency   : {inf_total_ms / len(X_test):.4f} ms per URL")

    # Save in the exact format expected by FastAPI (backend/main.py)
    artifacts = {
        "scaler": scaler,
        "centers_legit": pnn.centers_legit,
        "centers_phish": pnn.centers_phish,
        "sigma": pnn.sigma,
        "ood_threshold": 0.01,
    }
    joblib.dump(artifacts, "pnn_model.joblib")
    print("\nExported trained model to backend/pnn_model.joblib")

    # Generate all 7 graphs
    save_dataset_and_noise_plots(cleaning_stats, X_train, y_train, pnn)
    save_evaluation_plots(y_test, preds_test, probs_test, sigma_history, best_sigma)
    print("Saved all 7 graphs to backend/plots/")