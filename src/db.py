import json
import os
from typing import Any, Dict


class ApplianceDB:
    def __init__(self, db_path: str = "data/synthetic_db.json") -> None:
        self.db_path = db_path
        self.data: Dict[str, Any] = self.load()

    def load(self) -> Dict[str, Any]:
        with open(self.db_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def snapshot(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self.data))

    def restore(self, snap: Dict[str, Any]) -> None:
        self.data = json.loads(json.dumps(snap))
        self.save()
