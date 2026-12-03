"""将五视角异常热图汇总到工件级，在正常校准集上定阈值，再统计测试结果。"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def object_scores(maps):
    maps = np.asarray(maps)
    if (maps.ndim != 4 or maps.shape[1] != 5 or min(maps.shape) < 1
            or not np.issubdtype(maps.dtype, np.number) or not np.isrealobj(maps)
            or not np.isfinite(maps).all()):
        raise ValueError("热图必须是有限实数数组，形状为 [工件数, 5, 高, 宽]")

    def top_mean(values):
        count = max(1, int(values.shape[-1] * 0.01))
        return np.partition(values, -count, axis=-1)[..., -count:].mean(axis=-1)

    n = len(maps)
    return {"pooled": top_mean(maps.reshape(n, -1)),
            "max_view": top_mean(maps.reshape(n, 5, -1)).max(axis=1)}


def evaluate(cal_maps, test_maps, labels, alpha):
    if not 0 < alpha < 1:
        raise ValueError("目标误报率必须在 0 与 1 之间")
    calibrated, tested = object_scores(cal_maps), object_scores(test_maps)
    if cal_maps.shape[1:] != test_maps.shape[1:]:
        raise ValueError("校准集和测试集必须使用相同的热图尺寸")
    labels = np.asarray(labels)
    if labels.shape != (len(test_maps),) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("每个测试工件须有一个 0/1 标签，且测试集同时包含正常件和缺陷件")
    rank = math.ceil((1 - alpha) * (len(cal_maps) + 1))
    if rank > len(cal_maps):
        raise ValueError("正常校准工件过少，无法为所选误报率估计有限阈值")
    for method, scores in calibrated.items():
        threshold = float(np.sort(scores)[rank - 1])
        alarm = tested[method] > threshold
        false_positives = int(alarm[labels == 0].sum())
        true_positives = int(alarm[labels == 1].sum())
        yield method, threshold, false_positives, true_positives


def synthetic_example():
    rng = np.random.default_rng(42)
    calibration = rng.normal(0, 1, (200, 5, 32, 32)).astype("float32")
    test = rng.normal(0, 1, (100, 5, 32, 32)).astype("float32")
    labels = np.repeat([0, 1], [50, 50])
    for i in range(50, 100):
        # 缺陷只在一个视角出现，或以更弱的信号分布在五个视角。
        row, col = rng.integers(1, 25, size=2)
        if i % 2:
            view = rng.integers(5)
            test[i, view, row:row + 4, col:col + 4] += 3
        else:
            test[i, :, row:row + 4, col:col + 4] += 1.8
    return calibration, test, labels


def recorded_results():
    path = Path(__file__).parent / "results" / "manta_20k.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        groups = defaultdict(list)
        for row in csv.DictReader(stream):
            groups[row["method"]].append(row)
    print("MANTA / 6 类等权 / 20,000 训练步 / 三个随机种子等权 / 标称误报率 1%")
    print("方法 | 总召回 | 单视角可见缺陷召回 | 实测误报率")
    for method, rows in groups.items():
        if len(rows) != 3 or {r["seed"] for r in rows} != {"1", "2", "3"}:
            raise ValueError(f"{method} 的种子记录不完整")
        values = [np.mean([float(r[k]) for r in rows]) for k in ("recall", "single_view_recall", "fpr")]
        print(f"{method} | " + " | ".join(f"{x:.2%}" for x in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="NPZ 文件，含 cal_maps、test_maps 和 labels")
    group.add_argument("--recorded", action="store_true", help="汇总随仓库提供的真实实验记录")
    parser.add_argument("--alpha", type=float, default=0.01, help="校准目标误报率，默认 0.01")
    args = parser.parse_args()
    if args.recorded:
        recorded_results()
        return
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            cal, test, labels = data["cal_maps"], data["test_maps"], data["labels"]
        print(f"输入文件 {args.input.name}")
    else:
        cal, test, labels = synthetic_example()
        print("合成热图演示（固定随机种子 42）")
    print(f"正常校准工件 {len(cal)}，测试工件 {len(test)}，目标误报率 {args.alpha:.1%}")
    for method, threshold, fp, tp in evaluate(cal, test, labels, args.alpha):
        print(f"{method:8s}  阈值 {threshold:.4f}  "
              f"误报 {fp}/{(labels == 0).sum()}  检出 {tp}/{(labels == 1).sum()}")


if __name__ == "__main__":
    main()
