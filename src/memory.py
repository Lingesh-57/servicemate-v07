import json
import os
from typing import Any, Dict, List, Optional


class LongTermMemoryStore:
    def __init__(self, memory_path: str = "data/long_term_memory.json") -> None:
        self.memory_path = memory_path
        self.store: Dict[str, Any] = self.load()

    def load(self) -> Dict[str, Any]:
        if not os.path.exists(self.memory_path):
            return {"customers": {}}
        with open(self.memory_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.memory_path) or ".", exist_ok=True)
        with open(self.memory_path, "w", encoding="utf-8") as f:
            json.dump(self.store, f, indent=2, ensure_ascii=False)

    def _ensure_customer(self, customer_id: str) -> Dict[str, Any]:
        customers = self.store.setdefault("customers", {})
        if customer_id not in customers:
            customers[customer_id] = {
                "facts": {},
                "events": [],
                "forgotten_keys": [],
                "pending_save_consent": None,
            }
        return customers[customer_id]

    def propose_preference_save(self, customer_id: str, key: str, value: Any, session_date: str) -> str:
        rec = self._ensure_customer(customer_id)
        rec["pending_save_consent"] = {"key": key, "value": value, "date": session_date}
        self.save()
        return f"Would you like me to save your preference '{key} = {value}' for future visits?"

    def confirm_pending_save(self, customer_id: str, approved: bool, session_date: str) -> Dict[str, Any]:
        rec = self._ensure_customer(customer_id)
        pending = rec.get("pending_save_consent")
        rec["pending_save_consent"] = None
        if not pending:
            self.save()
            return {"saved": False, "reason": "no_pending_preference"}
        if not approved:
            self.save()
            return {"saved": False, "reason": "declined_by_customer", "key": pending["key"]}
        return self.upsert_fact(customer_id, pending["key"], pending["value"], session_date)

    def upsert_fact(self, customer_id: str, key: str, value: Any, session_date: str) -> Dict[str, Any]:
        rec = self._ensure_customer(customer_id)
        if key in rec["forgotten_keys"]:
            rec["forgotten_keys"].remove(key)
        old_value = rec["facts"].get(key)
        rec["facts"][key] = {"value": value, "updated_on": session_date}
        self.save()
        return {"saved": True, "key": key, "old_value": old_value, "new_value": value, "updated_on": session_date}

    def add_event(self, customer_id: str, summary: str, session_date: str) -> None:
        rec = self._ensure_customer(customer_id)
        rec["events"].append({"summary": summary, "date": session_date})
        self.save()

    def forget_fact(self, customer_id: str, key: str) -> Dict[str, Any]:
        rec = self._ensure_customer(customer_id)
        existed = key in rec["facts"]
        if existed:
            del rec["facts"][key]
        if key not in rec["forgotten_keys"]:
            rec["forgotten_keys"].append(key)
        self.save()
        return {"forgotten_key": key, "existed": existed}

    def retrieve_relevant(self, customer_id: str, query: str = "") -> Dict[str, Any]:
        rec = self._ensure_customer(customer_id)
        forgotten = set(rec.get("forgotten_keys", []))
        active_facts = {
            k: v for k, v in rec.get("facts", {}).items() if k not in forgotten
        }
        events = rec.get("events", [])
        if query:
            q_terms = {t.lower() for t in query.split() if len(t) > 3}
            if q_terms:
                prioritized = sorted(
                    events,
                    key=lambda e: sum(1 for t in q_terms if t in e.get("summary", "").lower()),
                    reverse=True,
                )
                events = prioritized[:5]
        return {
            "customer_id": customer_id,
            "facts": active_facts,
            "events": events[-5:],
            "forgotten_keys": sorted(forgotten),
        }

    def format_truthful_summary(self, customer_id: str) -> str:
        mem = self.retrieve_relevant(customer_id)
        facts = mem["facts"]
        events = mem["events"]
        if not facts and not events:
            return "I currently have no saved preferences or past events stored for your profile."
        parts: List[str] = []
        if facts:
            fact_str = ", ".join(f"{k}: {v['value']} (updated {v['updated_on']})" for k, v in facts.items())
            parts.append(f"Saved preferences/details: {fact_str}.")
        if events:
            ev_str = "; ".join(f"{e['summary']} [{e['date']}]" for e in events)
            parts.append(f"Recorded events: {ev_str}.")
        return " ".join(parts)
