"""Builds results/results.md (paste into README) from results/*_results.json"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
out = []
for task in ["url", "sms"]:
    f = R / f"{task}_results.json"
    if not f.exists():
        continue
    data = json.loads(f.read_text())
    out.append(f"### {task.upper()} (test set)\n")
    out.append("| Model | Precision | Recall | F1 | ROC-AUC | FPR |")
    out.append("|---|---|---|---|---|---|")
    for name, m in data.items():
        out.append(f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
                   f"{m['roc_auc']:.4f} | {m['fpr']:.4f} |")
    out.append("")
(R / "results.md").write_text("\n".join(out))
print("\n".join(out))
