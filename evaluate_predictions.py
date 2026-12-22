#!/usr/bin/env python3
"""Compare successfully sent Loobot signals with verified draw-result CSVs."""
import json
from prediction_history import write_evaluation

if __name__ == "__main__":
    summary = write_evaluation()
    print(json.dumps(summary, indent=2))
