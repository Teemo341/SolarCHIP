"""Append the paired scratch results once the 40 validation reports are ready."""

import json
import os
from pathlib import Path
import shutil

import nbformat
import numpy as np
from nbformat.v4 import new_code_cell, new_markdown_cell

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "utils/visualize_flare_split.ipynb"
RESULTS = ROOT / "logs/test_results/flare_split_scratch"
RATIOS = range(10, 101, 10)
MODELS = ("CNN", "ViT")
SERIES = ("best", "last")
METRICS = {
    "c_plus": ("≥C", "C_PLUS_", "C_PLUS_RATIOS"),
    "m_plus": ("≥M", "M_PLUS_", "M_PLUS_RATIOS"),
    "4class": ("4 classes", "", "SPLIT_RATIOS"),
}


def accuracies(report):
    matrix = np.asarray(report["confusion_matrices"]["grouped"])
    if (report["split"] != "validation" or report["sample_count"] != 1182
            or report["class_groups"] != ["0AB", "C", "M", "X"]
            or matrix.shape != (4, 4)
            or matrix.sum(axis=1).tolist() != [458, 453, 236, 35]):
        raise ValueError(f"Unexpected validation split: {report['checkpoint']}")
    # overall_acc combines M and X, so use the original four-class matrix.
    return {
        "c_plus": 100 * report["metrics"]["c_plus_acc"],
        "m_plus": 100 * report["metrics"]["m_plus_acc"],
        "4class": 100 * int(matrix.trace()) / int(matrix.sum()),
    }


def collect():
    scores = {}
    for model in MODELS:
        for ratio in RATIOS:
            name = f"solar_predictor_{model.lower()}_scratch_ratio{ratio}"
            runs = set()
            for series in SERIES:
                report = json.loads((RESULTS / f"{name}_{series}.json").read_text())
                run = Path(report["run_directory"])
                checkpoint = Path(report["checkpoint"])
                expected = "last.ckpt" if series == "last" else "epoch=*-val_macro_f1=*.ckpt"
                if (run.parent.name != name or checkpoint.parent != run / "checkpoints"
                        or not checkpoint.match(expected)):
                    raise ValueError(f"Wrong {series} checkpoint for {name}: {checkpoint}")
                runs.add(run)
                scores[model, series, ratio] = accuracies(report)
            if len(runs) != 1:
                raise ValueError(f"Best and last are from different runs: {name}")
    return scores


INTRO = """## 随机初始化与 SolarCHIP 预训练的配对实验

同一比例的两种初始化方式使用相同的训练样本，所有实验共享 1,182 条验证样本。随机初始化组使用种子 42，前 20 轮照常冻结骨干。两组在 10%–90% 时的轮数上限与余弦周期均为 100，在 100% 时均为 200。上文横线使用的旧全量 scratch 实验上限为 100 轮，本节的全量组已按 200 轮上限重新训练。

每个比例只运行了一个随机种子，选取 Best 和报告准确率使用同一验证集。曲线反映本次验证集上的差异，无法单独证明独立测试集上的泛化提升。历史预训练 CNN 的 PyTorch Lightning 版本为 2.6.5，历史预训练 ViT 和本次全部 scratch 实验为 2.4.0。

下面三个代码块分别记录 ≥C、≥M 和四分类准确率，单位为百分数。Best 由验证集 macro-F1 选择，Last 取最后一轮。≥C 与 ≥M 使用测试报告的二分类准确率，四分类按 0AB、C、M、X 混淆矩阵的对角线之和除以样本数计算。

可直接修改下方数组，重新运行对应的数组单元和绘图单元。实线取自上文的预训练数组，虚线取自本节的随机初始化数组。CSV 中的差值为预训练减去随机初始化，单位是百分点。"""


def data_cell(metric, scores):
    title = METRICS[metric][0]
    lines = [f"# {title} · 随机初始化准确率 (%)，每行按训练比例从 0.1 到 1.0 排列。"]
    if metric == "c_plus":
        lines.append(f"RANDOM_RATIOS = np.array({[r / 100 for r in RATIOS]})")
    lines.append(f"RANDOM_{metric.upper()} = {{")
    for series in SERIES:
        for model in MODELS:
            values = [scores[model, series, ratio][metric] for ratio in RATIOS]
            lines.append(f'    ("{series}", "{model}"): np.array([')
            for start in range(0, len(values), 2):
                lines.append("        " + ", ".join(map(str, values[start:start + 2])) + ",")
            lines.append("    ]),")
    lines.append("}")
    return new_code_cell("\n".join(lines), id=f"scratch-{metric}-values")


PLOT = '''def plot_initializations(metric, tag, ratios, pretrained, scratch):
    x = np.asarray(RANDOM_RATIOS)
    if not np.array_equal(x, ratios):
        raise ValueError("两组训练比例不同，无法逐点比较。")
    records = []
    for series in SERIES_ORDER:
        for model in MODEL_ORDER:
            transfer = np.asarray(pretrained[series, model])
            random = np.asarray(scratch[series, model])
            for values in (transfer, random):
                if (values.shape != x.shape or not np.isfinite(values).all()
                        or np.any((values < 0) | (values > 100))):
                    raise ValueError(f"请检查 {metric} / {model} / {series} 的百分数数组。")
            records.extend({
                "split_ratio": ratio, "series": series, "model": model,
                "pretrained_pct": a, "scratch_pct": b, "gain_pp": a - b,
            } for ratio, a, b in zip(x, transfer, random))
    details = pd.DataFrame(records)
    print(f"{metric} · scratch accuracy (%)")
    display(details.pivot(index="split_ratio", columns=["series", "model"],
                          values="scratch_pct").round(2))

    colors = {"CNN": "#2563EB", "ViT": "#C65D09"}
    values = details[["pretrained_pct", "scratch_pct"]].to_numpy()
    margin = max(3, .12 * np.ptp(values))
    lo = max(0, 5 * np.floor((values.min() - margin) / 5))
    hi = min(100, 5 * np.ceil((values.max() + margin) / 5))
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), dpi=125, sharex=True, sharey=True)
    for row, model in enumerate(MODEL_ORDER):
        for col, series in enumerate(SERIES_ORDER):
            ax = axes[row, col]
            a, b = pretrained[series, model], scratch[series, model]
            ax.plot(x, a, "-o", color=colors[model], lw=2, ms=5, label="SolarCHIP")
            ax.plot(x, b, "--s", color="#475569", lw=1.8, ms=5, markerfacecolor="white",
                    label="Scratch")
            for ratio, va, vb in zip(x, a, b):
                # 两条曲线交叉时，把较高的数值放在上方。
                for value, above, color in [(va, va >= vb, colors[model]), (vb, vb > va, "#475569")]:
                    ax.annotate(f"{value:.2f}", (ratio, value), xytext=(0, 7 if above else -7),
                                textcoords="offset points", ha="center",
                                va="bottom" if above else "top", color=color, fontsize=8.5,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=.6))
            ax.set_xlim(x.min() - .045, x.max() + .045)
            ax.set_ylim(lo, hi)
            ax.set_yticks(np.arange(lo, hi + .1, 5))
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.set_xticks(x, [f"{r:.1f}" for r in x])
            ax.grid(axis="y", color="#CBD5E1", alpha=.6)
            ax.set_axisbelow(True)
            ax.spines[["right", "top"]].set_visible(False)
            if row == 0:
                ax.set_title("Best checkpoint (val_macro_f1)" if series == "best"
                             else "Last checkpoint", fontsize=13, pad=12)
            else:
                ax.set_xlabel("Training data ratio")
            if col == 0:
                ax.set_ylabel(f"{model} accuracy", color=colors[model], fontsize=12)
    fig.legend([axes[0, 0].lines[0], axes[1, 0].lines[0], axes[0, 0].lines[1]],
               ["CNN SolarCHIP", "ViT SolarCHIP", "Scratch"],
               loc="upper center", bbox_to_anchor=(.5, .95), ncol=3, frameon=False)
    fig.suptitle(f"Flare classification · {metric} · SolarCHIP vs. random initialization", fontsize=16)
    fig.text(.5, .018, FIGURE_NOTE, ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .045, 1, .91))
    if SAVE_OUTPUTS:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        prefix = OUTPUT_DIR / f"flare_split_scratch_{tag}_best_last"
        details.to_csv(prefix.with_suffix(".csv"), index=False)
        for extension in (".png", ".pdf"):
            fig.savefig(prefix.with_suffix(extension), dpi=300, bbox_inches="tight")
    plt.show()
    return details
'''


def render_cell(metric):
    title, prefix, ratios = METRICS[metric]
    name = "four_class" if metric == "4class" else metric
    lines = [f"{name}_comparison = plot_initializations(",
             f'    "{title}", "{metric}", {ratios},', "    pretrained={"]
    for series in SERIES:
        for model in MODELS:
            variable = f"{prefix}{model.upper()}_{series.upper()}_ACC"
            lines.append(f'        ("{series}", "{model}"): {variable},')
    lines.extend(["    },", f"    scratch=RANDOM_{metric.upper()},", ")"])
    return new_code_cell("\n".join(lines), id=f"scratch-{metric}-plot")


def append_section(notebook, scores):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    section = [
        new_markdown_cell(INTRO, id="scratch-paired"),
        *(data_cell(metric, scores) for metric in METRICS),
        new_markdown_cell("### 按模型与 checkpoint 对比两种初始化方式", id="scratch-plots"),
        new_code_cell(PLOT, id="scratch-plot-helper"),
        *(render_cell(metric) for metric in METRICS),
    ]
    # Execute only the setup and array cells needed by the new plots. Keep all
    # earlier cells and saved outputs unchanged.
    shell = InteractiveShell.instance()
    cells = {cell.id: cell for cell in notebook.cells}
    for key in ("cell-2", "cell-4", "c-plus-editable-values", "m-plus-editable-values"):
        shell.run_cell(cells[key].source).raise_error()
    count = max(cell.get("execution_count") or 0 for cell in notebook.cells)
    for cell in section:
        if cell.cell_type == "code":
            with capture_output() as captured:
                result = shell.run_cell(cell.source)
            result.raise_error()
            count += 1
            cell.execution_count = count
            if captured.stdout:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
            for display in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output("display_data", data=display.data,
                                                            metadata=display.metadata))
    notebook.cells.extend(section)
    nbformat.validate(notebook)


def main():
    os.chdir(ROOT)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    scores = collect()
    original_mtime = NOTEBOOK.stat().st_mtime_ns
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    if any(cell.id == "scratch-paired" for cell in notebook.cells):
        print("Scratch section already present. Preserving the editable arrays.")
        return
    append_section(notebook, scores)
    temporary = NOTEBOOK.with_suffix(".scratch.tmp")
    nbformat.write(notebook, temporary)
    if NOTEBOOK.stat().st_mtime_ns != original_mtime:
        raise RuntimeError(f"Notebook changed while plotting. Saved a separate copy at {temporary}")
    shutil.copymode(NOTEBOOK, temporary)
    temporary.replace(NOTEBOOK)
    print(f"Updated {NOTEBOOK} with {len(scores)} checkpoints.")


if __name__ == "__main__":
    main()
