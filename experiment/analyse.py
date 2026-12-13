"""Recompute descriptive results and paired patient uncertainty from frozen tests."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import sha256, timestamp, write_json
from metrics import METRICS

ROOT = Path(__file__).resolve().parent
COLORS = {"neutral": "#536d8b", "paired": "#b55d31"}
LABELS = {"neutral": "Image + fixed neutral text", "paired": "Image + paired description"}


def paired_patient_statistics(image_means: pd.DataFrame, *, repeats: int = 10000,
                              seed: int = 20261209) -> dict:
    """Keep the same cluster draw for both conditions and every image in a patient."""
    grouped = image_means.groupby("group").agg(delta_sum=("delta", "sum"),
                                               delta_mean=("delta", "mean"), images=("delta", "size"))
    n_groups = len(grouped)
    assert n_groups > 1 and np.isfinite(image_means.delta).all()
    generator = np.random.default_rng(seed)
    sums, means, counts = (grouped[c].to_numpy() for c in ["delta_sum", "delta_mean", "images"])
    image_bootstrap, group_bootstrap = [], []
    for start in range(0, repeats, 250):
        selected = generator.integers(n_groups, size=(min(250, repeats-start), n_groups))
        image_bootstrap.extend(sums[selected].sum(axis=1)/counts[selected].sum(axis=1))
        group_bootstrap.extend(means[selected].mean(axis=1))
    positive, negative = int((means > 1e-12).sum()), int((means < -1e-12).sum())
    ties = n_groups-positive-negative
    sign = binomtest(positive, positive+negative, 0.5, alternative="two-sided") if positive+negative else None
    return {"patients": n_groups, "images": len(image_means), "replicates": repeats, "bootstrap_seed": seed,
            "image_weighted_delta_DSC": float(image_means.delta.mean()),
            "image_weighted_delta_CI95": np.quantile(image_bootstrap, [.025, .975]).tolist(),
            "patient_macro_delta_DSC": float(means.mean()),
            "patient_macro_delta_CI95": np.quantile(group_bootstrap, [.025, .975]).tolist(),
            "patient_delta_median": float(np.median(means)),
            "patient_delta_IQR": np.quantile(means, [.25, .75]).tolist(),
            "patients_improved": positive, "patients_worsened": negative, "patients_tied": ties,
            "nonzero_patient_win_fraction": positive/(positive+negative) if positive+negative else None,
            "two_sided_sign_test_p": float(sign.pvalue) if sign else 1.0,
            "sign_test_null": "P(patient-macro delta > 0 | nonzero delta) = 0.5",
            "inference_limitation": "Conditional on this split and three fixed trained models per condition; not a population estimate of training variability."}


def validated_results() -> tuple[pd.DataFrame, dict, dict]:
    done = json.loads((ROOT / "outcomes/evaluation_complete.json").read_text())
    assert done["status"] == "complete" and done["rows"] == 12678 and done["runs"] == 6
    assert done["per_image_sha256"] == sha256(ROOT / "outcomes/per_image.csv")
    identity = json.loads((ROOT / "outcomes/evaluation_identity.json").read_text())
    assert done["identity"] == identity
    for name, expected in identity["code_sha256"].items():
        assert sha256(ROOT / name) == expected, f"Evaluation code changed: {name}"
    table = pd.read_csv(ROOT / "outcomes/per_image.csv")
    manifest = pd.read_csv(ROOT / "prepared/manifest.csv")
    test_rows = manifest[manifest.split == "test"].set_index("index")
    assert not table.duplicated(["condition", "seed", "index"]).any()
    assert np.isfinite(table[list(METRICS)].to_numpy()).all()
    assert table.DSC.between(0, 1).all() and table.IoU.between(0, 1).all()
    assert (table[["95HD", "ASD"]] >= 0).all().all()
    metadata = {}
    for (condition, seed), frame in table.groupby(["condition", "seed"]):
        assert set(frame["index"]) == set(test_rows.index)
        ordered = frame.set_index("index").loc[test_rows.index]
        assert (ordered.group == test_rows.group).all()
        assert (ordered.image_id == test_rows.image_id).all()
        assert (ordered.text_id == test_rows.text_id).all()
        expected_input = test_rows.text_id if condition == "paired" else 0
        assert (ordered.input_text_id == expected_input).all()
        run = ROOT / f"runs/formal/{condition}_s{seed}"
        summary = json.loads((run / "summary.json").read_text())
        assert summary["status"] == "complete"
        metadata[f"{condition}_s{seed}"] = summary
        evaluation = ROOT / f"outcomes/{condition}_s{seed}"
        completion = json.loads((evaluation / "complete.json").read_text())
        assert completion["identity"] == identity
        for name, expected in completion["outputs_sha256"].items():
            assert sha256(evaluation / name) == expected
    assert set(table.condition) == {"neutral", "paired"} and set(table.seed) == {17, 29, 43}
    for seed in [17, 29, 43]:
        assert metadata[f"neutral_s{seed}"]["initial_state_sha256"] == metadata[f"paired_s{seed}"]["initial_state_sha256"]
    return table, metadata, done


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def figures(table: pd.DataFrame, run_table: pd.DataFrame, image_means: pd.DataFrame, output: Path) -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, metric in zip(axes, METRICS):
        for seed in [17, 29, 43]:
            values = [run_table[(run_table.condition == c) & (run_table.seed == seed)][metric].item() for c in ["neutral", "paired"]]
            ax.plot([0, 1], values, color="#bcbcbc", lw=0.8, zorder=1)
        for i, condition in enumerate(["neutral", "paired"]):
            values = run_table[run_table.condition == condition][metric].to_numpy()
            ax.scatter(np.full(len(values), i), values, s=22, color=COLORS[condition], alpha=.65, zorder=3)
            ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt="D", markersize=5,
                        color=COLORS[condition], capsize=4, elinewidth=1.5, zorder=4)
        ax.set_xticks([0, 1], ["Fixed neutral", "Paired text"], rotation=15)
        ax.set_title(metric+(" (pixels, lower is better)" if metric in ["95HD", "ASD"] else " (higher is better)"), fontsize=9)
        ax.set_xlim(-.45, 1.45); ax.grid(axis="y", alpha=.15)
    fig.suptitle("Held-out test results | dots: seeds 17, 29, 43 | diamonds/error bars: mean ± sample SD", fontsize=10)
    fig.tight_layout()
    save_figure(fig, output, "01_test_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for condition in ["neutral", "paired"]:
        for seed in [17, 29, 43]:
            h = pd.read_csv(ROOT / f"runs/formal/{condition}_s{seed}/history.csv")
            label = LABELS[condition] if seed == 17 else None
            axes[0].plot(h.epoch, h.train_loss, color=COLORS[condition], alpha=.7, lw=1, label=label)
            axes[1].plot(h.epoch, h.val_group_DSC, color=COLORS[condition], alpha=.7, lw=1, label=label)
    for ax, title in zip(axes, ["Training loss", "Validation patient/duplicate-group DSC"]):
        ax.set_title(title, fontsize=10); ax.set_xlabel("Epoch"); ax.grid(alpha=.15)
    axes[0].legend(frameon=False, fontsize=8); fig.tight_layout()
    save_figure(fig, output, "02_training_curves")
    patient = image_means.groupby("group").delta.mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.hist(patient*100, bins=30, color="#657b86", edgecolor="white", linewidth=.5)
    ax.axvline(0, color="#b55d31", linestyle="--", linewidth=1)
    ax.set_xlabel("Patient mean DSC difference (paired - neutral), percentage points")
    ax.set_ylabel("Patients"); ax.set_title("Three-seed-average paired differences")
    fig.tight_layout(); save_figure(fig, output, "03_patient_differences")
    # Fixed seed and a predeclared rank rule prevent selecting only favorable cases.
    seed_table = table[table.seed == 17].pivot(index="index", columns="condition", values="DSC")
    seed_table["delta"] = seed_table.paired-seed_table.neutral
    ordered = seed_table.sort_values(["delta"])
    selections = [int(ordered.index[round(q*(len(ordered)-1))]) for q in [.1, .5, .9]]
    manifest = pd.read_csv(ROOT / "prepared/manifest.csv").set_index("index")
    images = np.load(ROOT / "prepared/images.npy", mmap_mode="r")
    targets = np.load(ROOT / "prepared/masks.npy", mmap_mode="r")
    predictions = {}
    for condition in ["neutral", "paired"]:
        with np.load(ROOT / f"outcomes/{condition}_s17/predictions.npz") as saved:
            positions = {int(idx): i for i, idx in enumerate(saved["indices"])}
            predictions[condition] = {idx: np.unpackbits(saved["packed_masks"][positions[idx]], bitorder="little")[:224*224].reshape(224, 224).astype(bool) for idx in selections}
    fig, axes = plt.subplots(3, 4, figsize=(10, 9.4))
    selection_rows = []
    for row, (idx, quantile) in enumerate(zip(selections, [.1, .5, .9])):
        masks = [None, targets[idx].astype(bool), predictions["neutral"][idx], predictions["paired"][idx]]
        for col, mask in enumerate(masks):
            ax = axes[row, col]; ax.imshow(images[idx], cmap="gray", vmin=0, vmax=255)
            if mask is not None and mask.any():
                ax.contour(mask, levels=[.5], colors=["#e5ac30" if col == 1 else COLORS["neutral" if col == 2 else "paired"]], linewidths=.8)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(["X-ray", "Reference outline", "Fixed neutral", "Paired text"][col], fontsize=10)
            if col == 2:
                ax.set_xlabel(f"DSC {seed_table.loc[idx, 'neutral']:.3f}", fontsize=9)
            if col == 3:
                ax.set_xlabel(f"DSC {seed_table.loc[idx, 'paired']:.3f}", fontsize=9)
        axes[row, 0].set_ylabel(f"Difference quantile {quantile:.0%}", fontsize=9)
        axes[row, 0].text(0, -.19, "\n".join(textwrap.wrap(str(manifest.loc[idx, 'report']), 100)),
                          transform=axes[row, 0].transAxes, fontsize=8, va="top")
        selection_rows.append({"index": idx, "image_id": str(manifest.loc[idx, "image_id"]), "quantile": quantile,
                              "seed": 17, "neutral_DSC": float(seed_table.loc[idx, "neutral"]),
                              "paired_DSC": float(seed_table.loc[idx, "paired"]),
                              "delta_DSC": float(seed_table.loc[idx, "delta"]),
                              "report": str(manifest.loc[idx, "report"])})
    fig.subplots_adjust(hspace=.50, wspace=.08, left=.05, right=.99, top=.96, bottom=.08)
    save_figure(fig, output, "04_segmentation_cases")
    write_json(output.parent / "case_selection.json", selection_rows)
    return selection_rows


def main() -> None:
    table, metadata, evaluation = validated_results()
    output = ROOT / "analysis-output"; output.mkdir(exist_ok=True)
    run_table = table.groupby(["condition", "seed"], as_index=False)[list(METRICS)].mean()
    grouped = table.groupby(["condition", "seed", "group"], as_index=False)[list(METRICS)].mean()
    group_runs = grouped.groupby(["condition", "seed"], as_index=False)[list(METRICS)].mean()
    group_runs = group_runs.rename(columns={metric: "group_"+metric for metric in METRICS})
    run_table = run_table.merge(group_runs, on=["condition", "seed"], validate="one_to_one")
    for i, r in run_table.iterrows():
        m = metadata[f"{r.condition}_s{r.seed}"]
        run_table.loc[i, "selected_epoch"] = m["best_epoch"]
        run_table.loc[i, "trained_epochs"] = m["epochs"]
        run_table.loc[i, "training_hours"] = m["elapsed_seconds"]/3600
        run_table.loc[i, "empty_predictions"] = table[(table.condition == r.condition) & (table.seed == r.seed)].empty_prediction.sum()
    run_table.to_csv(output / "per_run.csv", index=False, float_format="%.15g")
    summary_rows = []
    for condition, frame in run_table.groupby("condition"):
        values = {"condition": condition, "seeds": len(frame)}
        for metric in METRICS:
            values[metric+"_mean"], values[metric+"_sd"] = float(frame[metric].mean()), float(frame[metric].std(ddof=1))
        summary_rows.append(values)
    summary = pd.DataFrame(summary_rows).set_index("condition").loc[["neutral", "paired"]].reset_index()
    summary.to_csv(output / "summary.csv", index=False, float_format="%.15g")
    averaged = table.groupby(["index", "group", "condition"], as_index=False)[list(METRICS)].mean()
    image_means = averaged.pivot(index=["index", "group"], columns="condition", values="DSC").reset_index()
    image_means["delta"] = image_means.paired-image_means.neutral
    image_means.to_csv(output / "paired_image_DSC.csv", index=False, float_format="%.15g")
    statistics = paired_patient_statistics(image_means)
    write_json(output / "statistics.json", statistics)
    selections = figures(table, run_table, image_means, output / "figures")
    numbered = summary.set_index("condition")
    base, paired = numbered.loc["neutral"], numbered.loc["paired"]
    lo, hi = statistics["image_weighted_delta_CI95"]
    if lo > 0:
        allowed = "在本次固定数据划分和三个训练种子下，加入作者结构化描述提高了平均测试DSC，患者聚类重采样区间为正。"
    elif hi < 0:
        allowed = "在本次固定数据划分和三个训练种子下，加入作者结构化描述降低了平均测试DSC，患者聚类重采样区间为负。"
    else:
        allowed = "本次测试的平均DSC存在数值差异，但患者聚类重采样区间包含零，不能据此确认稳定的平均增益。"
    table_lines = ["| 输入条件 | DSC | IoU | 95HD（像素） | 对称ASD（像素） |",
                   "|---|---:|---:|---:|---:|"]
    for _, row in summary.iterrows():
        label = "图像＋固定中性文本" if row.condition == "neutral" else "图像＋配对病例描述"
        table_lines.append("| "+label+" | "+" | ".join(f"{row[m+'_mean']:.4f} ± {row[m+'_sd']:.4f}" for m in METRICS)+" |")
    comparison = "\n".join(table_lines)
    analysis = f"""# 胸片感染区域分割的图文对照结果

三个训练种子分别为 17、29、43。下表给出六个冻结模型在 2,113 张测试胸片上的逐图指标，按种子报告均值和样本标准差。

{comparison}

病例描述组减去固定句组的 DSC 差为 {statistics['image_weighted_delta_DSC']*100:.3f} 个百分点。
按患者配对重采样得到的 95% 区间为 [{lo*100:.3f}, {hi*100:.3f}] 个百分点。
若每位患者权重相同，差值为 {statistics['patient_macro_delta_DSC']*100:.3f} 个百分点。

## 患者间差异

474 位患者中，{statistics['patients_improved']} 位平均得分提高，{statistics['patients_worsened']} 位降低，{statistics['patients_tied']} 位持平。
双侧符号检验的 p 值为 {statistics['two_sided_sign_test_p']:.6g}。该检验衡量变化方向的一致性。

{allowed}
"""
    (output / "analysis-report.md").write_text(analysis, encoding="utf-8")
    appendix = f"""# 统计附录

主比较只有一个：DSC的配对病例描述减固定中性文本。预先规则见evaluation_protocol.json。DSC和IoU越高越好；95HD和对称ASD越低越好，单位为224×224网格像素。空预测不丢弃，距离用图像对角线作有限惩罚，逐run空预测数在per_run.csv。

## 重复单位和不确定性
训练重复为3个种子，误差条为样本SD（ddof=1），不是SEM。测试重复单位为474个患者/重复组，同患者多图不按独立患者处理。先对每图的3种子指标求均值，再用相同的组抽样同时计算双方差值；10000次，随机种子20261209。图像加权估计用被抽组的差值和除以图像数；患者宏平均估计先给每组等权重。使用2.5/97.5百分位区间。

患者方向检验预先选择无需正态假设的双侧二项符号检验，零差阈值1e-12；没有根据结果切换检验。不进行三种子t检验，不将2113×3行视为6339个独立病例。只有DSC检验为主比较，其余指标和可视化为描述性结果，无额外显著性声明。绝对DSC差作为主要效应量。

原始统计数据：
```json
{json.dumps(statistics, indent=2, ensure_ascii=False)}
```

## 限制
患者bootstrap只反映本测试患者抽样不确定性，不包括全部训练、划分或数据选择不确定性。训练/验证中covid_*文件缺少患者编号，已剔除检测到的重复，仍无法证明所有隐含患者完全隔离。文本是作者附加的描述并曾以掩膜校验；属于额外位置知识输入。
"""
    (output / "stats-appendix.md").write_text(appendix, encoding="utf-8")
    catalog = """# 图件目录与解释边界

## 01_test_comparison
目的：同时展示六个模型及三种子波动，避免只展示最好种子。来源：per_run.csv。每个点是一个种子，线连接同种子两组，菱形及误差条为均值±样本SD。检查：DSC/IoU方向向上，距离方向向下；不可把SD称为95% CI。

## 02_training_curves
目的：检查两组是否有相似预算和收敛过程。来源：六份history.csv。左图训练损失，右图验证患者/重复组DSC；每组3条曲线，没有测试成绩参与选优。检查：区分验证最优轮与最后轮，不把早期差值直接当最终增益。

## 03_patient_differences
目的：检查增益是否集中在少数患者。来源：paired_image_DSC.csv，先跨种子再同患者求均值。零线左右分别代表变差和改善。检查：与statistics.json中的正/负患者数一致，不推断每个患者都获益。

## 04_segmentation_cases
目的：观察不同增益水平的分割变化。固定种子17，选差值分布10%、50%、90%分位最近图像，原图、人工轮廓、固定中性输入、配对文本预测并排。选择清单case_selection.json，附原始英文描述。检查：展示负结果（若相应分位为负），不把选图当独立统计证据。病例选择规则是在正式测试前写入的。
"""
    (output / "figure-catalog.md").write_text(catalog, encoding="utf-8")
    provenance = {"completed": timestamp(), "status": "complete", "evaluation_sha256": sha256(ROOT / "outcomes/evaluation_complete.json"),
                  "per_image_sha256": evaluation["per_image_sha256"], "analysis_code_sha256": sha256(ROOT / "analyse.py"),
                  "evaluation_protocol_sha256": sha256(ROOT / "evaluation_protocol.json"),
                  "output_sha256": {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*"))
                                    if p.is_file() and p.name != "provenance.json"}}
    write_json(output / "provenance.json", provenance)
    print(json.dumps({"analysis": "complete", "DSC_difference": statistics["image_weighted_delta_DSC"],
                      "CI95": statistics["image_weighted_delta_CI95"]}), flush=True)


if __name__ == "__main__":
    main()
