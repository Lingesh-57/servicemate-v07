import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class TraceLogger:
    def __init__(self, log_path: str = "logs/agent_trace.jsonl", run_id: str = "default_run") -> None:
        self.log_path = log_path
        self.run_id = run_id
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)

    def log_event(
        self,
        *,
        session_id: str,
        session_date: str,
        customer_id: str,
        turn_id: int,
        step_index: int,
        event_type: str,
        component: str,
        name: str,
        language_mode: str = "en",
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        success: bool = True,
        error_code: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        in_tok = int(input_tokens or 0)
        out_tok = int(output_tokens or 0)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "session_id": session_id,
            "session_date": session_date,
            "customer_id": customer_id,
            "turn_id": turn_id,
            "step_index": step_index,
            "event_type": event_type,
            "component": component,
            "name": name,
            "language_mode": language_mode,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "latency_ms": round(float(latency_ms), 2),
            "success": bool(success),
            "error_code": error_code,
            "metadata": metadata or {},
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
