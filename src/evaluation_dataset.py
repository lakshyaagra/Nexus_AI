import json
from pathlib import Path

def load_golden_dataset(file_path=None):

    if file_path is None:
        file_path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "golden_dataset.jsonl"
        )

    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                )

            required_fields = [
                "id",
                "question",
                "expected_answer",
                "expected_sources",
                "expected_pages",
                "is_answerable",
                "category",
            ]

            for field in required_fields:
                if field not in record:
                    raise ValueError(
                        f"Missing '{field}' on line {line_number}"
                    )
            if not isinstance(record["is_answerable"], bool):
                raise ValueError(
                    f"Invalid is_answerable on line {line_number}"
                )
            records.append(record)

    return records