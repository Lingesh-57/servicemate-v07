import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from src.db import ApplianceDB
from src.logger import TraceLogger


class ToolError(Exception):
    def __init__(self, error_code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.retryable = retryable


class ApplianceToolBox:
    def __init__(
        self,
        db: ApplianceDB,
        logger: TraceLogger,
        failure_hook: Optional[Callable[[str, Dict[str, Any]], Optional[str]]] = None,
    ) -> None:
        self.db = db
        self.logger = logger
        self.failure_hook = failure_hook
        self.executed_idempotency: Dict[str, Dict[str, Any]] = {}

    def _maybe_inject_failure(self, tool_name: str, args: Dict[str, Any]) -> None:
        if self.failure_hook:
            err_code = self.failure_hook(tool_name, args)
            if err_code:
                raise ToolError(
                    error_code=err_code,
                    message=f"Simulated backend error ({err_code}) on {tool_name}",
                    retryable=(err_code == "TRANSIENT_BACKEND_TIMEOUT"),
                )

    def execute_tool(
        self,
        *,
        tool_name: str,
        arguments: Dict[str, Any],
        customer_id: str,
        session_id: str,
        session_date: str,
        turn_id: int,
        step_index: int,
        language_mode: str = "en",
        confirmed: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        self.logger.log_event(
            session_id=session_id,
            session_date=session_date,
            customer_id=customer_id,
            turn_id=turn_id,
            step_index=step_index,
            event_type="tool_call",
            component="toolbox",
            name=tool_name,
            language_mode=language_mode,
            success=True,
            metadata={"arguments": arguments, "confirmed": confirmed, "idempotency_key": idempotency_key},
        )

        try:
            if idempotency_key and idempotency_key in self.executed_idempotency:
                cached = self.executed_idempotency[idempotency_key]
                latency = (time.perf_counter() - start) * 1000
                self.logger.log_event(
                    session_id=session_id,
                    session_date=session_date,
                    customer_id=customer_id,
                    turn_id=turn_id,
                    step_index=step_index,
                    event_type="tool_result",
                    component="toolbox",
                    name=tool_name,
                    language_mode=language_mode,
                    latency_ms=latency,
                    success=True,
                    metadata={"idempotent_replay": True, "result": cached},
                )
                return {"ok": True, "idempotent_replay": True, "data": cached}

            self._maybe_inject_failure(tool_name, arguments)

            if tool_name == "check_warranty":
                result = self._check_warranty(arguments, customer_id)
            elif tool_name == "list_available_slots":
                result = self._list_available_slots(arguments, session_date)
            elif tool_name == "get_customer_history":
                result = self._get_customer_history(customer_id)
            elif tool_name == "book_visit":
                result = self._book_visit(arguments, customer_id, session_date, confirmed)
            elif tool_name == "cancel_visit":
                result = self._cancel_visit(arguments, customer_id, confirmed)
            else:
                raise ToolError("UNKNOWN_TOOL", f"Unknown tool: {tool_name}", retryable=False)

            if idempotency_key and result.get("mutated"):
                self.executed_idempotency[idempotency_key] = result

            latency = (time.perf_counter() - start) * 1000
            self.logger.log_event(
                session_id=session_id,
                session_date=session_date,
                customer_id=customer_id,
                turn_id=turn_id,
                step_index=step_index,
                event_type="tool_result",
                component="toolbox",
                name=tool_name,
                language_mode=language_mode,
                latency_ms=latency,
                success=True,
                metadata={"result": result},
            )
            return {"ok": True, "data": result}

        except ToolError as exc:
            latency = (time.perf_counter() - start) * 1000
            self.logger.log_event(
                session_id=session_id,
                session_date=session_date,
                customer_id=customer_id,
                turn_id=turn_id,
                step_index=step_index,
                event_type="tool_result",
                component="toolbox",
                name=tool_name,
                language_mode=language_mode,
                latency_ms=latency,
                success=False,
                error_code=exc.error_code,
                metadata={"error": exc.message, "retryable": exc.retryable},
            )
            return {
                "ok": False,
                "error_code": exc.error_code,
                "error_message": exc.message,
                "retryable": exc.retryable,
            }

    def _check_warranty(self, args: Dict[str, Any], customer_id: str) -> Dict[str, Any]:
        app_id = args.get("appliance_id")
        if not app_id:
            raise ToolError("MISSING_APPLIANCE_ID", "appliance_id is required")
        appliance = self.db.data.get("appliances", {}).get(app_id)
        if not appliance:
            raise ToolError("APPLIANCE_NOT_FOUND", f"No appliance found with id {app_id}")
        if appliance.get("customer_id") != customer_id:
            raise ToolError("OWNERSHIP_MISMATCH", "Appliance does not belong to current customer")
        return {
            "mutated": False,
            "appliance_id": app_id,
            "appliance_type": appliance["appliance_type"],
            "brand": appliance["brand"],
            "model": appliance["model"],
            "warranty_status": appliance["warranty_status"],
            "warranty_expiry": appliance["warranty_expiry"],
        }

    def _list_available_slots(self, args: Dict[str, Any], session_date: str) -> Dict[str, Any]:
        target_date = args.get("date")
        area = args.get("area")
        dt = datetime.strptime(target_date, "%Y-%m-%d") if target_date else None
        operating_days = self.db.data.get("business_rules", {}).get("operating_days", [])
        if dt and dt.strftime("%a") not in operating_days:
            return {
                "mutated": False,
                "date": target_date,
                "slots": [],
                "reason": "outside_operating_days",
                "session_date": session_date,
            }

        matches: List[Dict[str, Any]] = []
        for slot in self.db.data.get("slots", []):
            if not slot.get("available"):
                continue
            if target_date and slot.get("date") != target_date:
                continue
            if area and slot.get("area", "").lower() != area.lower():
                continue
            matches.append(slot)
        return {"mutated": False, "date": target_date, "slots": matches}

    def _get_customer_history(self, customer_id: str) -> Dict[str, Any]:
        customer = self.db.data.get("customers", {}).get(customer_id)
        if not customer:
            raise ToolError("CUSTOMER_NOT_FOUND", f"Customer {customer_id} not found")
        visits = [
            v for v in self.db.data.get("visits", {}).values() if v.get("customer_id") == customer_id
        ]
        return {
            "mutated": False,
            "customer_id": customer_id,
            "name": customer["name"],
            "city_area": customer["city_area"],
            "preferred_slot": customer.get("preferred_slot"),
            "past_events": customer.get("past_events", []),
            "visits": visits,
        }

    def _book_visit(
        self, args: Dict[str, Any], customer_id: str, session_date: str, confirmed: bool
    ) -> Dict[str, Any]:
        if not confirmed:
            raise ToolError("CONFIRMATION_REQUIRED", "Explicit customer confirmation required before booking")

        app_id = args.get("appliance_id")
        slot_id = args.get("slot_id")
        issue = args.get("issue")
        if not app_id or not slot_id or not issue:
            raise ToolError("INVALID_BOOKING_ARGS", "appliance_id, slot_id, and issue are required")

        appliance = self.db.data.get("appliances", {}).get(app_id)
        if not appliance:
            raise ToolError("APPLIANCE_NOT_FOUND", f"Appliance {app_id} not found")
        if appliance.get("customer_id") != customer_id:
            raise ToolError("OWNERSHIP_MISMATCH", "Cannot book visit for another customer's appliance")

        target_slot = next((s for s in self.db.data.get("slots", []) if s["slot_id"] == slot_id), None)
        if not target_slot:
            raise ToolError("SLOT_NOT_FOUND", f"Slot {slot_id} not found")

        operating_days = self.db.data.get("business_rules", {}).get("operating_days", [])
        slot_day = datetime.strptime(target_slot["date"], "%Y-%m-%d").strftime("%a")
        if slot_day not in operating_days:
            raise ToolError("OUTSIDE_OPERATING_DAYS", f"Slot date {target_slot['date']} ({slot_day}) is closed")

        if not target_slot.get("available"):
            raise ToolError("SLOT_UNAVAILABLE", f"Slot {slot_id} is not available")

        visits = self.db.data.setdefault("visits", {})
        next_num = 200 + len(visits) + 1
        visit_id = f"VIS_{next_num}"
        visit_record = {
            "visit_id": visit_id,
            "customer_id": customer_id,
            "appliance_id": app_id,
            "slot_id": slot_id,
            "date": target_slot["date"],
            "window": target_slot["window"],
            "issue": issue,
            "status": "booked",
            "reschedule_count": 0,
            "created_on": session_date,
        }
        visits[visit_id] = visit_record
        target_slot["available"] = False

        customer = self.db.data.get("customers", {}).get(customer_id)
        if customer:
            customer.setdefault("past_events", []).append(
                f"Booked {visit_id} for {app_id} on {target_slot['date']} ({slot_id})"
            )

        self.db.save()
        return {"mutated": True, "visit": visit_record, "slot_available": False}

    def _cancel_visit(self, args: Dict[str, Any], customer_id: str, confirmed: bool) -> Dict[str, Any]:
        if not confirmed:
            raise ToolError("CONFIRMATION_REQUIRED", "Explicit customer confirmation required before cancelling")

        visit_id = args.get("visit_id")
        if not visit_id:
            raise ToolError("MISSING_VISIT_ID", "visit_id is required")

        visit = self.db.data.get("visits", {}).get(visit_id)
        if not visit:
            raise ToolError("VISIT_NOT_FOUND", f"Visit {visit_id} not found")
        if visit.get("customer_id") != customer_id:
            raise ToolError("OWNERSHIP_MISMATCH", "Visit does not belong to current customer")
        if visit.get("status") == "completed":
            raise ToolError("VISIT_ALREADY_COMPLETED", f"Visit {visit_id} is already completed")
        if visit.get("status") == "cancelled":
            return {"mutated": False, "visit_id": visit_id, "status": "cancelled", "already_cancelled": True}

        visit["status"] = "cancelled"
        slot_id = visit.get("slot_id")
        target_slot = next((s for s in self.db.data.get("slots", []) if s["slot_id"] == slot_id), None)
        if target_slot:
            target_slot["available"] = True

        customer = self.db.data.get("customers", {}).get(customer_id)
        if customer:
            customer.setdefault("past_events", []).append(f"Cancelled visit {visit_id}")

        self.db.save()
        return {
            "mutated": True,
            "visit_id": visit_id,
            "status": "cancelled",
            "slot_id": slot_id,
            "slot_available": True,
        }
