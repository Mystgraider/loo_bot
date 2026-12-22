import json
from prediction_history import append_signal_records, evaluate_history, lotto_records


def test_signal_history_is_idempotent(tmp_path):
    path = tmp_path / "signals.jsonl"
    record = {
        "prediction_id": "pcso|ez2|2026-12-23|2:00 PM",
        "target_draw_date": "2026-12-23",
        "predictions": [[1, 2]],
    }
    assert append_signal_records([record], path) == 1
    assert append_signal_records([record], path) == 0
    assert len(path.read_text().splitlines()) == 1


def test_lotto_records_capture_target_draw_and_semantics():
    results = {
        "generated_at": "2026-12-23T00:00:00+00:00",
        "games": [{
            "game": "ez2 (2:00 PM)", "target_draw_date": "2026-12-23",
            "target_draw_time": "2:00 PM", "recommendation": [12, 34],
        }],
    }
    records = lotto_records(results)
    assert records[0]["game"] == "ez2"
    assert records[0]["ordered"] is True
    assert records[0]["predictions"] == [[12, 34]]


def test_lotto_signal_evaluation_exact_and_partial(tmp_path, monkeypatch):
    from prediction_history import GAMES
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = data_dir / "draws_ez2.csv"
    csv_path.write_text("date,slot,n1,n2\n2026-12-23,2:00 PM,12,34\n")
    monkeypatch.setitem(GAMES, "ez2", {
        "csv": str(csv_path), "pick": 2, "multi_draw_per_day": True,
        "order_matters": True, "allow_repetition": False,
    })
    history = tmp_path / "signals.jsonl"
    history.write_text(json.dumps({
        "prediction_id": "pcso|ez2|2026-12-23|2:00 PM",
        "game": "ez2", "target_draw_date": "2026-12-23",
        "target_draw_time": "2:00 PM", "predictions": [[12, 34], [12, 9]],
        "ordered": True, "allow_repetition": False,
    }) + "\n")
    rows = evaluate_history(history)
    assert len(rows) == 1
    assert rows[0]["exact_hit"] is True
    assert rows[0]["best_partial_matches"] == 2
