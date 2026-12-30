"""Stage 5: Compare DeBERTa-v3-base and Qwen2.5-1.5B LoRA on F1, size, and speed."""

from __future__ import annotations

import json

from fake_news.config import PATHS


def load_json(name: str) -> dict | None:
    """Load a JSON report if it exists, otherwise return None."""
    path = PATHS.reports / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Build a side-by-side Markdown comparison table for DeBERTa vs. Qwen LoRA."""
    deberta_data = load_json("deberta_experiments.json")
    qwen_data = load_json("qwen_lora_results.json")

    rows: list[dict[str, str]] = []
    if deberta_data:
        best_name = deberta_data.get("best_experiment")
        best = next(
            (e for e in deberta_data["experiments"] if e["experiment"] == best_name),
            deberta_data["experiments"][0],
        )
        rows.append(
            {
                "Model": f"DeBERTa-v3-base ({best['experiment']})",
                "In-Domain F1": f"{best['test_f1']:.4f}",
                "Cross-Dataset F1 (LIAR)": f"{best['liar_f1']:.4f}",
                "Trainable / Total Params": (
                    f"{best.get('trainable_params', 0):,} / {best.get('total_params', 0):,}"
                    if best.get("total_params")
                    else "184M / 184M (full)"
                ),
                "Saved Size (MB)": f"{best.get('disk_mb', '-')}",
                "Train Time (s)": f"{best['train_seconds']}",
                "Infer Speed (samples/s)": f"{best.get('test_samples_per_sec', '-')}",
            }
        )

    if qwen_data:
        rows.append(
            {
                "Model": f"Qwen2.5-1.5B ({qwen_data['method']})",
                "In-Domain F1": f"{qwen_data['test_metrics']['f1']:.4f}",
                "Cross-Dataset F1 (LIAR)": f"{qwen_data['liar_metrics']['f1']:.4f}",
                "Trainable / Total Params": (
                    f"{qwen_data['trainable_params']:,} / {qwen_data['total_params']:,}"
                ),
                "Saved Size (MB)": f"{qwen_data['adapter_disk_mb']} (adapter)",
                "Train Time (s)": f"{qwen_data['train_seconds']}",
                "Infer Speed (samples/s)": f"{qwen_data['test_samples_per_sec']}",
            }
        )

    if not rows:
        raise SystemExit(
            "No Stage 4/5 results found in reports/. "
            "Run train_deberta.py and train_qwen_lora.py on GPU first."
        )

    headers = list(rows[0].keys())
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r[h] for h in headers) + " |")
    table = "\n".join(md_lines)

    PATHS.reports.mkdir(parents=True, exist_ok=True)
    (PATHS.reports / "model_comparison.md").write_text(table + "\n", encoding="utf-8")
    (PATHS.reports / "model_comparison.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(table)


if __name__ == "__main__":
    main()
