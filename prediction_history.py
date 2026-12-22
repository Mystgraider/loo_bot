#!/usr/bin/env python3
"""Durable, idempotent archive and evaluation of successfully sent predictions."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from config import GAMES

HISTORY_PATH = Path("data/signal_history.jsonl")
STL_HISTORY_PATH = Path("data/stl_aklan_pares.csv")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(item, dict) or not item.get("prediction_id"):
                raise ValueError(f"Invalid signal record at {path}:{line_no}")
            records.append(item)
    return records


def append_signal_records(records: list[dict], path: str | Path = HISTORY_PATH) -> int:
    """Append only unseen prediction IDs; repeated workflow runs are safe."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_jsonl(target)
    known = {item["prediction_id"] for item in existing}
    additions = []
    for record in records:
        if not record.get("prediction_id") or record["prediction_id"] in known:
            continue
        if not record.get("predictions") or not record.get("target_draw_date"):
            raise ValueError("Signal record requires prediction_id, target_draw_date and predictions")
        additions.append(record)
        known.add(record["prediction_id"])
    if not additions:
        return 0
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        for record in additions:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return len(additions)


def lotto_records(results: dict) -> list[dict]:
    """Build archive records from a generated report; call only after Telegram success."""
    generated_at = results.get("generated_at", "")
    records = []
    for game_result in results.get("games", []):
        if "error" in game_result or not game_result.get("recommendation"):
            continue
        game_label = str(game_result["game"])
        game_name = game_label.split(" (", 1)[0].lower()
        cfg = GAMES.get(game_name)
        if cfg is None:
            continue
        slot = game_result.get("target_draw_time") or ""
        target_date = game_result.get("target_draw_date")
        if not target_date:
            continue
        prediction = [int(value) for value in game_result["recommendation"]]
        records.append({
            "prediction_id": f"pcso|{game_name}|{target_date}|{slot}",
            "source": "telegram_sent",
            "generated_at": generated_at,
            "game": game_name,
            "game_label": game_label,
            "target_draw_date": target_date,
            "target_draw_time": slot,
            "prediction": prediction,
            "predictions": [prediction],
            "ordered": bool(cfg.get("order_matters", False)),
            "allow_repetition": bool(cfg.get("allow_repetition", False)),
        })
    return records


def append_lotto_signals(results: dict, path: str | Path = HISTORY_PATH) -> int:
    return append_signal_records(lotto_records(results), path)


def append_stl_signal(slot: str, ranked: list[dict], target_date: str,
                      generated_at: str = "", path: str | Path = HISTORY_PATH) -> int:
    if slot not in ("2:00 PM", "7:00 PM"):
        raise ValueError(f"Unsupported Aklan STL slot: {slot}")
    pairs = [[int(v) for v in item["pair"]] for item in ranked]
    if not pairs:
        raise ValueError("Cannot archive an empty STL signal")
    record = {
        "prediction_id": f"stl-aklan-pares|{target_date}|{slot}",
        "source": "telegram_sent",
        "generated_at": generated_at,
        "game": "stl-aklan-pares",
        "game_label": f"Aklan STL Pares ({slot})",
        "target_draw_date": target_date,
        "target_draw_time": slot,
        "prediction": pairs[0],
        "predictions": pairs,
        "ordered": True,
        "allow_repetition": False,
    }
    return append_signal_records([record], path)


def _actual_pcso(game: str, target_date: str, slot: str) -> list[int] | None:
    cfg = GAMES.get(game)
    if cfg is None or not Path(cfg["csv"]).exists():
        return None
    with Path(cfg["csv"]).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("date", "")[:10] != target_date:
                continue
            if cfg.get("multi_draw_per_day") and row.get("slot", "") != slot:
                continue
            return [int(row[f"n{i}"]) for i in range(1, cfg["pick"] + 1)]
    return None


def _actual_stl(target_date: str, slot: str) -> list[int] | None:
    if not STL_HISTORY_PATH.exists():
        return None
    with STL_HISTORY_PATH.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("date") == target_date and row.get("slot") == slot:
                return [int(row["n1"]), int(row["n2"])]
    return None


def _match_counts(prediction: list[int], actual: list[int], allow_repetition: bool) -> int:
    if allow_repetition:
        return sum((Counter(prediction) & Counter(actual)).values())
    return len(set(prediction) & set(actual))


def evaluate_history(history_path: str | Path = HISTORY_PATH) -> list[dict]:
    """Evaluate each archived signal only when the matching actual draw is recorded."""
    evaluated = []
    for record in _read_jsonl(Path(history_path)):
        game = record["game"]
        target_date = record["target_draw_date"]
        slot = record.get("target_draw_time", "")
        actual = (
            _actual_stl(target_date, slot)
            if game == "stl-aklan-pares"
            else _actual_pcso(game, target_date, slot)
        )
        if actual is None:
            continue
        predictions = record["predictions"]
        ordered = bool(record.get("ordered", False))
        allow_repetition = bool(record.get("allow_repetition", False))
        matches = []
        for candidate in predictions:
            exact = candidate == actual if ordered else sorted(candidate) == sorted(actual)
            reversed_hit = (
                game == "stl-aklan-pares"
                and len(candidate) == 2
                and candidate[0] == actual[1]
                and candidate[1] == actual[0]
            )
            matches.append({
                "exact_hit": bool(exact),
                "reversed_hit": bool(reversed_hit),
                "partial_matches": _match_counts(candidate, actual, allow_repetition),
            })
        evaluated.append({
            "prediction_id": record["prediction_id"],
            "game": game,
            "target_draw_date": target_date,
            "target_draw_time": slot,
            "prediction_count": len(predictions),
            "actual": "-".join(f"{value:02d}" for value in actual),
            "exact_hit": any(item["exact_hit"] for item in matches),
            "reversed_hit": any(item["reversed_hit"] for item in matches),
            "best_partial_matches": max(item["partial_matches"] for item in matches),
            "matched_predictions": sum(item["exact_hit"] or item["reversed_hit"] for item in matches),
            "predictions": json.dumps(record["predictions"], separators=(",", ":")),
        })
    return evaluated


def write_evaluation(output_csv: str = "signal_evaluation.csv",
                     output_json: str = "signal_evaluation.json",
                     history_path: str | Path = HISTORY_PATH) -> dict:
    rows = evaluate_history(history_path)
    fields = [
        "prediction_id", "game", "target_draw_date", "target_draw_time",
        "prediction_count", "actual", "exact_hit", "reversed_hit",
        "best_partial_matches", "matched_predictions", "predictions",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "evaluated_draws": len(rows),
        "exact_winning_signals": sum(bool(row["exact_hit"]) for row in rows),
        "stl_reversed_hits": sum(bool(row["reversed_hit"]) for row in rows),
        "draws_with_partial_matches": sum(int(row["best_partial_matches"]) > 0 for row in rows),
        "by_game": {},
    }
    for game in sorted({row["game"] for row in rows}):
        subset = [row for row in rows if row["game"] == game]
        summary["by_game"][game] = {
            "evaluated_draws": len(subset),
            "exact_winning_signals": sum(bool(row["exact_hit"]) for row in subset),
            "reversed_hits": sum(bool(row["reversed_hit"]) for row in subset),
            "partial_match_draws": sum(int(row["best_partial_matches"]) > 0 for row in subset),
        }
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "results": rows}, handle, indent=2)
    return summary
