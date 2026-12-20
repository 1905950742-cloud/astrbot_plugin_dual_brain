"""离线回放已有分数，不请求模型，不修改日志、学习样本或阈值。"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median


def rows_from(path):
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            yield row if isinstance(row, dict) else {}


def metrics(pairs, threshold):
    tp = fp = fn = tn = 0
    for score, actual in pairs:
        if score >= threshold:
            if actual:
                tp += 1
            else:
                fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn))


def valid_score(score):
    return type(score) in (float, int) and -2 <= score <= 2 and math.isfinite(score)


def report(root, threshold=0.08, margin=0.06, gold=None):
    """以 hybrid 阶段为主，丢弃 verify 重复行和无向量分数据。"""
    root = Path(root)
    counts = Counter()
    scores = []
    observed = 0
    for path in (root / "gate_decisions.previous.jsonl", root / "gate_decisions.jsonl"):
        for row in rows_from(path):
            backend = row.get("backend")
            if backend not in ("hybrid", "hybrid-llm", "embed") or not valid_score(row.get("score")):
                counts["excluded"] += 1
                continue
            counts[backend] += 1
            if backend != "embed":
                scores.append(row["score"])
                if backend == "hybrid-llm" and row.get("verdict") == "TASK":
                    observed += 1
    lines = [f"向量阈值 {threshold:+.4f}，灰区半宽 {margin:.4f}。"
             f"混合 {len(scores)} 条，纯向量 {counts['embed']} 条，排除 {counts['excluded']} 行。"]
    if scores:
        gray = sum(threshold - margin < s < threshold + margin for s in scores)
        lines.append(f"混合分数最小/中位/最大 {min(scores):+.4f} / {median(scores):+.4f} / {max(scores):+.4f}。")
        lines.append(f"按记录分数估计灰区 {gray}/{len(scores)}（{gray/len(scores):.1%}）。"
                     f"历史灰区记录 {counts['hybrid-llm']} 条，其中判任务 {observed} 条。")
    else:
        lines.append("没有可用混合判定明细，未模拟灰区。")
    path = root / "verify_review.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        status = Counter(r.get("status") for r in data if isinstance(r, dict))
        lines.append(f"复盘待定 {status['pending']}、采纳 {status['accepted']}、推翻 {status['overturned']}。")
    if gold is None:
        lines.append("缺少独立人工标注集，无法估算准确率或推荐阈值。判官结论和训练例句不能作真值。")
        return "\n".join(lines)
    gold = Path(gold)
    if not gold.is_file():
        raise FileNotFoundError(gold)
    pairs = []
    for i, row in enumerate(rows_from(gold), 1):
        if not valid_score(row.get("score")) or row.get("label") not in ("TASK", "CHAT"):
            raise ValueError(f"标注文件第 {i} 行应提供数值 score 和人工 label（TASK/CHAT）")
        pairs.append((row["score"], row["label"] == "TASK"))
    positives = sum(label for _, label in pairs)
    lines.append(f"人工样本中任务 {positives} 条，闲聊 {len(pairs)-positives} 条。以下仅评估向量单阈值。")
    if not positives or positives == len(pairs):
        return "\n".join(lines + ["请补齐两类标注。"])
    m = metrics(pairs, threshold)
    lines.append("当前 TP {tp} / FP {fp} / FN {fn} / TN {tn}，精确率 {precision:.1%}，"
                 "召回率 {recall:.1%}，F1 {f1:.3f}。".format(**m))
    if min(positives, len(pairs) - positives) < 10:
        lines.append("每类不足 10 条时只描述现状。")
    else:
        # 从高分往下移动边界，同分必须整体纳入。并列时优先误触更少者。
        buckets = {}
        for score, label in pairs:
            bins = buckets.setdefault(score, [0, 0])
            bins[int(label)] += 1
        fp = tp = 0
        best = (-1, 0, 0)
        for t in sorted(buckets, reverse=True):
            fp += buckets[t][0]
            tp += buckets[t][1]
            best = max(best, (2 * tp / (positives + tp + fp), -fp, t))
        lines.append(f"样本内 F1 最高的候选阈值 {best[2]:+.6f}（{best[0]:.3f}）。"
                     "请用另一批未参与调参的消息复验，未自动修改设置。")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="包含 gate_decisions.jsonl 的目录")
    parser.add_argument("--threshold", type=float, default=0.08)
    parser.add_argument("--margin", type=float, default=0.06)
    parser.add_argument("--gold", type=Path, help="人工标注 JSONL，每行提供 score、label")
    args = parser.parse_args()
    if not args.root.is_dir() or not -2 <= args.threshold <= 2 or not 0 <= args.margin <= 4:
        parser.error("请检查数据目录、阈值与灰区宽度")
    print(report(args.root, args.threshold, args.margin, args.gold))
