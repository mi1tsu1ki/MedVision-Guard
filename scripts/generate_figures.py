"""Generate publication-quality evaluation figures from real JSON metrics and Grad-CAM."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medvision_guard.configs import get_dataset_spec
from medvision_guard.data import load_medmnist_splits
from medvision_guard.explain import GradCAM, render_gradcam_overlay
from medvision_guard.paths import CHECKPOINTS_DIR, FIGURES_DIR, METRICS_DIR, PROJECT_ROOT, configure_local_caches
from medvision_guard.pipeline import ScreeningEngine
from medvision_guard.train import set_seed

# Configure clean Chinese + English rendering across Windows, macOS, and Linux
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC", "Heiti SC", "STHeiti", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300


def _load_metrics(run_name: str) -> dict | None:
    path = METRICS_DIR / f"{run_name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_dataset_distribution() -> Path | None:
    derma = _load_metrics("dermamnist_resnet50_weighted_ce_s42")
    pneu = _load_metrics("pneumoniamnist_resnet50_weighted_ce_s42")
    if derma is None and pneu is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    if derma:
        counts = derma["dataset_stats"]["train_class_counts"]
        labels = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
        colors = ["#d9534f" if i in (0, 1, 4) else "#4a7c9b" for i in range(7)]
        bars = axes[0].bar(labels, counts, color=colors, edgecolor="#222", linewidth=0.6)
        axes[0].set_ylim(0, max(counts) * 1.14)
        axes[0].set_title("DermaMNIST 训练集类别长尾分布（N=7,007）", fontsize=11, fontweight="bold")
        axes[0].set_ylabel("样本数量（张）")
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, counts):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 80, str(val), ha="center", va="bottom", fontsize=8.5)
    if pneu:
        counts = pneu["dataset_stats"]["train_class_counts"]
        labels = ["Normal\n(正常)", "Pneumonia\n(肺炎)"]
        bars = axes[1].bar(labels, counts, color=["#4a7c9b", "#d9534f"], edgecolor="#222", linewidth=0.6, width=0.5)
        axes[1].set_ylim(0, max(counts) * 1.14)
        axes[1].set_title("PneumoniaMNIST 训练集类别分布（N=4,708）", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("样本数量（张）")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, counts):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 60, str(val), ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out = FIGURES_DIR / "fig_dataset_dist.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves() -> Path | None:
    runs_info = [
        ("dermamnist_resnet50_ce_s42", "ResNet50 + CE", "--", "#7f8c8d"),
        ("dermamnist_resnet50_weighted_ce_s42", "ResNet50 + Weighted-CE", "-", "#2980b9"),
        ("dermamnist_resnet50_focal_s42", "ResNet50 + Focal", "-.", "#8e44ad"),
        ("dermamnist_densenet121_weighted_ce_s42", "DenseNet121 + Weighted-CE", "-", "#27ae60"),
        ("dermamnist_convnext_tiny_weighted_ce_s42", "ConvNeXt-Tiny + Weighted-CE", "-", "#c0392b"),
    ]
    loaded = [(label, ls, color, _load_metrics(name)) for name, label, ls, color in runs_info]
    loaded = [item for item in loaded if item[3] is not None]
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for label, ls, color, data in loaded:
        hist = data["history"]
        epochs = [h["epoch"] for h in hist]
        axes[0].plot(epochs, [h["train_loss"] for h in hist], linestyle=ls, color=color, linewidth=1.8, label=label)
        axes[1].plot(epochs, [h["val_macro_f1"] for h in hist], linestyle=ls, color=color, linewidth=1.8, label=label)
        axes[2].plot(epochs, [h["val_roc_auc"] for h in hist], linestyle=ls, color=color, linewidth=1.8, label=label)

    axes[0].set_title("训练损失收敛曲线", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[1].set_title("验证集 Macro-F1 变化", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Macro-F1")
    axes[2].set_title("验证集 Macro ROC-AUC 变化", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Val ROC-AUC")

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out = FIGURES_DIR / "fig_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_calibration_reliability() -> Path | None:
    target = _load_metrics("dermamnist_convnext_tiny_weighted_ce_s42") or _load_metrics("dermamnist_resnet50_weighted_ce_s42")
    if target is None:
        return None

    before_bins = target["test_calibration_before"]["bins"]
    after_bins = target["test_calibration_after"]["bins"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, bins, title, ece in [
        (axes[0], before_bins, f"校准前可靠性图 (ECE={target['test_calibration_before']['ece']:.4f})", target["test_calibration_before"]["ece"]),
        (axes[1], after_bins, f"温度缩放+MC校准后 (ECE={target['test_calibration_after']['ece']:.4f}, T={target['temperature']:.2f})", target["test_calibration_after"]["ece"]),
    ]:
        centers = [(b["bin_lower"] + b["bin_upper"]) / 2.0 for b in bins]
        accs = [b["avg_accuracy"] for b in bins]
        confs = [b["avg_confidence"] for b in bins]
        counts = [b["count"] for b in bins]
        width = 1.0 / len(bins) * 0.88

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="理想完全校准线")
        ax.bar(centers, accs, width=width, color="#4c8cb5", edgecolor="#1b3b52", alpha=0.85, label="实际准确率")
        for c, acc, conf, cnt in zip(centers, accs, confs, counts):
            if cnt > 0 and abs(conf - acc) > 0.01:
                ax.bar(c, abs(conf - acc), bottom=min(acc, conf), width=width, color="#e74c3c", alpha=0.32, edgecolor="#c0392b", hatch="//")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("模型预测置信度 (Confidence)")
        ax.set_ylabel("区间实测准确率 (Accuracy)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out = FIGURES_DIR / "fig_calibration_reliability.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_selective_arc() -> Path | None:
    runs = [
        ("dermamnist_resnet50_ce_s42", "ResNet50 (CE)", "#7f8c8d", "--"),
        ("dermamnist_resnet50_weighted_ce_s42", "ResNet50 (Weighted-CE)", "#2980b9", "-"),
        ("dermamnist_densenet121_weighted_ce_s42", "DenseNet121 (Weighted-CE)", "#27ae60", "-"),
        ("dermamnist_convnext_tiny_weighted_ce_s42", "ConvNeXt-Tiny (Weighted-CE)", "#c0392b", "-"),
    ]
    loaded = [(label, color, ls, _load_metrics(name)) for name, label, color, ls in runs]
    loaded = [item for item in loaded if item[3] is not None]
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for label, color, ls, data in loaded:
        curve = data["selective_prediction"]["curve"]
        rej = [pt["rejection_rate"] * 100.0 for pt in curve]
        acc = [pt["accepted_accuracy"] * 100.0 for pt in curve]
        err_cap = [pt["error_capture_rate"] * 100.0 for pt in curve]
        axes[0].plot(rej, acc, color=color, linestyle=ls, linewidth=2.0, label=f"{label} (AURC={data['selective_prediction']['aurc']:.4f})")
        axes[1].plot(rej, err_cap, color=color, linestyle=ls, linewidth=2.0, label=label)

    axes[0].axvline(15, color="#e67e22", linestyle=":", linewidth=1.4, label="15% 临床复核阈值")
    axes[0].set_title("不确定性拒识-准确率提升曲线 (ARC)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("高不确定性样本拒识比例 (%)")
    axes[0].set_ylabel("自动通过子集准确率 (%)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].axvline(15, color="#e67e22", linestyle=":", linewidth=1.4, label="15% 临床复核阈值")
    axes[1].set_title("拒识对误判样本的拦截率 (Error Capture)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("高不确定性样本拒识比例 (%)")
    axes[1].set_ylabel("被拦截的误诊样本占比 (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out = FIGURES_DIR / "fig_selective_arc.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrices() -> Path | None:
    derma = _load_metrics("dermamnist_convnext_tiny_weighted_ce_s42") or _load_metrics("dermamnist_resnet50_weighted_ce_s42")
    pneu = _load_metrics("pneumoniamnist_convnext_tiny_weighted_ce_s42") or _load_metrics("pneumoniamnist_resnet50_weighted_ce_s42")
    if derma is None and pneu is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    if derma:
        cm = np.asarray(derma["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        labels = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0], cbar=False)
        axes[0].set_title(f"DermaMNIST 归一化混淆矩阵 ({derma['arch']})", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("预测类别")
        axes[0].set_ylabel("真实临床标签")
    if pneu:
        cm = np.asarray(pneu["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        labels = ["Normal", "Pneumonia"]
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[1], cbar=False)
        axes[1].set_title(f"PneumoniaMNIST 归一化混淆矩阵 ({pneu['arch']})", fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel("预测类别")
        axes[1].set_ylabel("真实临床标签")

    fig.tight_layout()
    out = FIGURES_DIR / "fig_confusion_matrix.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_gradcam_cases() -> Path | None:
    set_seed(42)
    ckpt = CHECKPOINTS_DIR / "dermamnist_convnext_tiny_weighted_ce_s42.pt"
    if not ckpt.exists():
        ckpt = CHECKPOINTS_DIR / "dermamnist_resnet50_weighted_ce_s42.pt"
    if not ckpt.exists():
        return None

    engine = ScreeningEngine(ckpt)
    spec = get_dataset_spec("dermamnist")
    _, _, test_ds = load_medmnist_splits("dermamnist", image_size=224)
    cam = GradCAM(engine.model, engine.arch)

    # Scan first 200 test samples to pick 2 low-uncertainty correct cases and 2 high-uncertainty abstained cases
    low_unc_cases: list[tuple[int, dict, Image.Image, Image.Image]] = []
    high_unc_cases: list[tuple[int, dict, Image.Image, Image.Image]] = []
    short_names = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

    for idx in range(min(220, len(test_ds))):
        pil_img, _ = test_ds.base_dataset[idx]
        if not isinstance(pil_img, Image.Image):
            pil_img = Image.fromarray(pil_img)
        pil_img = pil_img.convert("RGB")
        res = engine.screen_image(pil_img, mc_passes=6, with_vlm=False)
        true_lbl = int(test_ds.labels[idx])
        tensor = engine.transform(pil_img).unsqueeze(0).to(engine.device)
        hm, _, _ = cam.generate(tensor, target_class=res["predicted_index"])
        overlay, _ = render_gradcam_overlay(pil_img.resize((224, 224), Image.BILINEAR), hm)

        if not res["abstained"] and res["predicted_index"] == true_lbl and len(low_unc_cases) < 2:
            if len(low_unc_cases) == 0 or true_lbl != low_unc_cases[0][1]["predicted_index"]:
                low_unc_cases.append((true_lbl, res, pil_img, overlay))
        elif res["abstained"] and len(high_unc_cases) < 2:
            high_unc_cases.append((true_lbl, res, pil_img, overlay))
        if len(low_unc_cases) >= 2 and len(high_unc_cases) >= 2:
            break

    cases = low_unc_cases + high_unc_cases
    if not cases:
        return None

    fig, axes = plt.subplots(2, len(cases), figsize=(3.2 * len(cases), 6.2))
    if len(cases) == 1:
        axes = np.expand_dims(axes, axis=1)

    status_styles = {
        "CLINICIAN_REVIEW": ("拒识复核", "#c0392b"),
        "HIGH_RISK_ALERT": ("高危预警", "#d95f02"),
        "AUTO_ACCEPTED": ("自动通过", "#1b7837"),
    }

    for col, (true_lbl, res, orig, overlay) in enumerate(cases):
        default_status = "CLINICIAN_REVIEW" if res["abstained"] else "AUTO_ACCEPTED"
        status_zh, status_color = status_styles.get(res.get("decision_status", default_status), ("自动通过", "#1b7837"))
        pred_s = short_names[res["predicted_index"]]
        true_s = short_names[true_lbl]
        axes[0, col].imshow(orig)
        axes[0, col].set_title(f"原图 | 真实:{true_s}\n预测:{pred_s} ({res['confidence']*100:.1f}%)", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"Grad-CAM | {status_zh}\nU={res['combined_uncertainty']:.3f}", fontsize=9, color=status_color)
        axes[1, col].axis("off")

    fig.tight_layout()
    out = FIGURES_DIR / "fig_gradcam_cases.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_vlm_comparison() -> Path | None:
    derma_vlm_file = METRICS_DIR / "vlm_benchmark_dermamnist.json"
    pneu_vlm_file = METRICS_DIR / "vlm_benchmark_pneumoniamnist.json"
    if not derma_vlm_file.exists() and not pneu_vlm_file.exists():
        return None

    entries: list[tuple[str, dict]] = []
    if derma_vlm_file.exists():
        entries.append(("DermaMNIST", json.loads(derma_vlm_file.read_text(encoding="utf-8"))))
    if pneu_vlm_file.exists():
        entries.append(("PneumoniaMNIST", json.loads(pneu_vlm_file.read_text(encoding="utf-8"))))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(entries))
    width = 0.34

    cnn_acc = [e[1]["domain_model"]["accuracy"] * 100 for e in entries]
    vlm_acc = [e[1]["vlm_model"]["accuracy"] * 100 for e in entries]
    cnn_f1 = [e[1]["domain_model"]["macro_f1"] * 100 for e in entries]
    vlm_f1 = [e[1]["vlm_model"]["macro_f1_valid"] * 100 for e in entries]

    b1 = axes[0].bar(x - width / 2, cnn_acc, width, label="专有微调模型 (ConvNeXt-Tiny)", color="#2980b9")
    b2 = axes[0].bar(x + width / 2, vlm_acc, width, label="通用多模态大模型 (Qwen2.5-VL-7B)", color="#e67e22")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([e[0] for e in entries])
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("准确率 Accuracy (%)")
    axes[0].set_title("同测试子集准确率对比", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)
    for bar in list(b1) + list(b2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5)

    b3 = axes[1].bar(x - width / 2, cnn_f1, width, label="专有微调模型 (ConvNeXt-Tiny)", color="#2980b9")
    b4 = axes[1].bar(x + width / 2, vlm_f1, width, label="通用多模态大模型 (Qwen2.5-VL-7B)", color="#e67e22")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([e[0] for e in entries])
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_title("同测试子集 Macro-F1 对比", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)
    for bar in list(b3) + list(b4):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5)

    fig.tight_layout()
    out = FIGURES_DIR / "fig_vlm_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    configure_local_caches()
    generated: list[Path] = []
    for fn in (
        plot_dataset_distribution,
        plot_training_curves,
        plot_calibration_reliability,
        plot_selective_arc,
        plot_confusion_matrices,
        plot_gradcam_cases,
        plot_vlm_comparison,
    ):
        res = fn()
        if res is not None:
            generated.append(res)
            print(f"Generated figure: {res}")

    thesis_images_dir = PROJECT_ROOT.parent / "thesis" / "images"
    if thesis_images_dir.exists():
        for path in generated:
            shutil.copy2(path, thesis_images_dir / path.name)
        print(f"Copied {len(generated)} figures to {thesis_images_dir}")


if __name__ == "__main__":
    main()
