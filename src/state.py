import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ConversationState:
    session_id: str
    session_date: str
    customer_id: str
    turn_counter: int = 0
    messages: List[Dict[str, str]] = field(default_factory=list)
    collected_slots: Dict[str, Any] = field(default_factory=dict)
    pending_confirmation: Optional[Dict[str, Any]] = None
    interrupted_task: Optional[Dict[str, Any]] = None
    last_error: Optional[str] = None

    def add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def set_pending_confirmation(self, action: Dict[str, Any]) -> None:
        self.pending_confirmation = action

    def clear_pending_confirmation(self) -> None:
        self.pending_confirmation = None

    def save_checkpoint(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "session_id": self.session_id,
            "session_date": self.session_date,
            "customer_id": self.customer_id,
            "turn_counter": self.turn_counter,
            "messages": self.messages,
            "collected_slots": self.collected_slots,
            "pending_confirmation": self.pending_confirmation,
            "interrupted_task": self.interrupted_task,
            "last_error": self.last_error,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_checkpoint(cls, path: str) -> "ConversationState":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            session_id=d["session_id"],
            session_date=d["session_date"],
            customer_id=d["customer_id"],
            turn_counter=d.get("turn_counter", 0),
            messages=d.get("messages", []),
            collected_slots=d.get("collected_slots", {}),
            pending_confirmation=d.get("pending_confirmation"),
            interrupted_task=d.get("interrupted_task"),
            last_error=d.get("last_error"),
        )
