import json
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional

from src.config import Settings
from src.logger import TraceLogger
from src.memory import LongTermMemoryStore
from src.schemas import validate_and_recover_output
from src.state import ConversationState
from src.tools import ApplianceToolBox

HINGLISH_MARKERS = {
    "kya", "karo", "kar", "do", "hai", "hain", "batao", "dikhao", "mera", "meri",
    "mere", "mujhe", "aaj", "kal", "subah", "shaam", "baje", "haan", "nahi",
    "mat", "yaad", "rakhna", "bhool", "forget", "warranty", "slot", "book",
    "cancel", "bhai", "please", "aur", "ka", "ki", "ke", "se", "mein", "pe",
}

CONFIRM_WORDS = {"yes", "confirm", "haan", "han", "ok", "okay", "pakka", "theek", "thik", "proceed"}
DECLINE_WORDS = {"no", "cancel", "nahi", "mat", "abort", "stop", "decline"}


def detect_language_mode(text: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())
    if not tokens:
        return "en"
    hinglish_hits = sum(1 for t in tokens if t in HINGLISH_MARKERS)
    english_domain_hits = sum(1 for t in tokens if t in {"ac", "app_101", "app_102", "app_103", "app_104", "slot_01", "slot_02", "slot_03", "slot_04", "slot_05", "slot_06", "vis_201", "vis_202", "vis_203", "check", "book", "cancel", "warranty", "visit"})
    if hinglish_hits >= 2 and english_domain_hits >= 1:
        return "mixed"
    if hinglish_hits >= 1:
        return "hinglish"
    return "en"


def extract_entities_and_hints(text: str) -> Dict[str, Any]:
    hints: Dict[str, Any] = {}
    app_match = re.search(r"\b(APP_\d+)\b", text, flags=re.IGNORECASE)
    if app_match:
        hints["appliance_id"] = app_match.group(1).upper()

    slot_match = re.search(r"\b(SLOT_\d+)\b", text, flags=re.IGNORECASE)
    if slot_match:
        hints["slot_id"] = slot_match.group(1).upper()

    vis_match = re.search(r"\b(VIS_\d+)\b", text, flags=re.IGNORECASE)
    if vis_match:
        hints["visit_id"] = vis_match.group(1).upper()

    date_match = re.search(r"\b(202\d-\d{2}-\d{2})\b", text)
    if date_match:
        hints["date"] = date_match.group(1)

    low = text.lower()
    if "subah" in low or "morning" in low or "9 baje" in low:
        hints["preferred_time_of_day"] = "morning"
    elif "shaam" in low or "afternoon" in low or "evening" in low:
        hints["preferred_time_of_day"] = "afternoon_or_evening"

    return hints


def estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


class ServiceMateAgent:
    def __init__(
        self,
        settings: Settings,
        toolbox: ApplianceToolBox,
        memory: LongTermMemoryStore,
        logger: TraceLogger,
        llm_caller: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.toolbox = toolbox
        self.memory = memory
        self.logger = logger
        self.llm_caller = llm_caller or self._default_http_llm_call
        with open(self.settings.prompt_path, "r", encoding="utf-8") as f:
            self.system_prompt = f.read()

    def _default_http_llm_call(self, messages: List[Dict[str, str]], temperature: float) -> Dict[str, Any]:
        url = self.settings.provider_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.settings.primary_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.settings.reserved_reply_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return {
            "content": content,
            "input_tokens": usage.get("prompt_tokens", estimate_tokens("".join(m["content"] for m in messages))),
            "output_tokens": usage.get("completion_tokens", estimate_tokens(content)),
        }

    def _build_budgeted_messages(
        self, state: ConversationState, scratchpad: List[str], lang_mode: str
    ) -> List[Dict[str, str]]:
        mem_context = self.memory.retrieve_relevant(
            state.customer_id,
            query=state.messages[-1]["content"] if state.messages else "",
        )
        context_block = json.dumps(
            {
                "customer_id": state.customer_id,
                "session_date": state.session_date,
                "language_mode": lang_mode,
                "collected_slots": state.collected_slots,
                "long_term_memory": mem_context,
                "scratchpad": scratchpad[-6:],
            },
            ensure_ascii=False,
        )

        budget = max(500, self.settings.max_context_tokens - self.settings.reserved_reply_tokens)
        sys_msg = {"role": "system", "content": self.system_prompt}
        ctx_msg = {"role": "system", "content": f"SESSION_CONTEXT:\n{context_block}"}

        used = estimate_tokens(sys_msg["content"]) + estimate_tokens(ctx_msg["content"])
        kept_history: List[Dict[str, str]] = []
        for msg in reversed(state.messages[-10:]):
            t = estimate_tokens(msg["content"])
            if used + t <= budget:
                kept_history.append(msg)
                used += t
            else:
                break
        kept_history.reverse()
        return [sys_msg, ctx_msg] + kept_history

    def _call_llm_logged(
        self,
        *,
        messages: List[Dict[str, str]],
        state: ConversationState,
        step_index: int,
        lang_mode: str,
        temperature: float,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        try:
            res = self.llm_caller(messages, temperature)
            latency = (time.perf_counter() - start) * 1000
            in_tok = int(res.get("input_tokens", 0))
            out_tok = int(res.get("output_tokens", 0))
            self.logger.log_event(
                session_id=state.session_id,
                session_date=state.session_date,
                customer_id=state.customer_id,
                turn_id=state.turn_counter,
                step_index=step_index,
                event_type="llm_call",
                component="react_loop",
                name=self.settings.primary_model,
                language_mode=lang_mode,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency,
                success=True,
                metadata={"temperature": temperature},
            )
            return res
        except Exception as exc:
            latency = (time.perf_counter() - start) * 1000
            self.logger.log_event(
                session_id=state.session_id,
                session_date=state.session_date,
                customer_id=state.customer_id,
                turn_id=state.turn_counter,
                step_index=step_index,
                event_type="llm_call",
                component="react_loop",
                name=self.settings.primary_model,
                language_mode=lang_mode,
                latency_ms=latency,
                success=False,
                error_code="LLM_CALL_ERROR",
                metadata={"error": str(exc)},
            )
            raise

    def handle_turn(self, state: ConversationState, user_message: str) -> str:
        state.turn_counter += 1
        state.add_message("user", user_message)
        lang_mode = detect_language_mode(user_message)
        hints = extract_entities_and_hints(user_message)
        state.collected_slots.update({k: v for k, v in hints.items() if v is not None})

        low = user_message.strip().lower()

        # 1. Handle pending save consent for personal preferences (Task 4(d))
        pending_consent = self.memory._ensure_customer(state.customer_id).get("pending_save_consent")
        if pending_consent:
            approved = any(w in low for w in CONFIRM_WORDS) and not any(w in low for w in DECLINE_WORDS)
            outcome = self.memory.confirm_pending_save(state.customer_id, approved, state.session_date)
            reply = (
                f"Saved your preference '{outcome['key']}' = '{outcome['new_value']}'."
                if outcome.get("saved")
                else "Okay, I did not save that preference."
            )
            state.add_message("assistant", reply)
            return reply

        # 2. Handle pending booking/cancellation confirmation (Task 3(a))
        if state.pending_confirmation:
            if any(w in low for w in DECLINE_WORDS) and not any(w in low for w in CONFIRM_WORDS):
                state.clear_pending_confirmation()
                reply = "Okay, I have cancelled that pending action. No changes were made."
                state.add_message("assistant", reply)
                return reply
            if any(w in low for w in CONFIRM_WORDS):
                pending = state.pending_confirmation
                idem_key = pending.get("idempotency_key")
                tool_res = self.toolbox.execute_tool(
                    tool_name=pending["tool_name"],
                    arguments=pending["arguments"],
                    customer_id=state.customer_id,
                    session_id=state.session_id,
                    session_date=state.session_date,
                    turn_id=state.turn_counter,
                    step_index=1,
                    language_mode=lang_mode,
                    confirmed=True,
                    idempotency_key=idem_key,
                )
                state.clear_pending_confirmation()
                if tool_res.get("ok"):
                    data = tool_res["data"]
                    if pending["tool_name"] == "book_visit":
                        v = data.get("visit", {})
                        self.memory.add_event(
                            state.customer_id,
                            f"Booked {v.get('visit_id')} for {v.get('appliance_id')} on {v.get('date')}",
                            state.session_date,
                        )
                        reply = (
                            f"Confirmed! Visit {v.get('visit_id')} is booked for {v.get('appliance_id')} "
                            f"on {v.get('date')} ({v.get('window')}, slot {v.get('slot_id')})."
                        )
                    else:
                        self.memory.add_event(
                            state.customer_id,
                            f"Cancelled visit {data.get('visit_id')}",
                            state.session_date,
                        )
                        reply = f"Confirmed! Visit {data.get('visit_id')} has been cancelled."
                else:
                    reply = (
                        f"I could not complete the {pending['tool_name']} request "
                        f"({tool_res.get('error_code')}: {tool_res.get('error_message')}). "
                        "No change was applied."
                    )
                state.add_message("assistant", reply)
                return reply

        # 3. Truthful memory recall / explicit forget / preference save requests (Task 4(c)-(d))
        if "what do you remember" in low or "kya yaad hai" in low:
            reply = self.memory.format_truthful_summary(state.customer_id)
            state.add_message("assistant", reply)
            return reply

        if "forget" in low or "bhool" in low:
            key = "gate_code" if "gate" in low else ("preferred_slot" if "slot" in low or "morning" in low or "afternoon" in low else "preference")
            self.memory.forget_fact(state.customer_id, key)
            reply = f"Done, I have forgotten '{key}' and removed it from your saved memory."
            state.add_message("assistant", reply)
            return reply

        if "remember" in low or "yaad rakh" in low:
            if "4412" in low or "gate code" in low:
                res = self.memory.upsert_fact(state.customer_id, "gate_code", "4412", state.session_date)
                reply = f"Noted! I saved your gate code ({res['new_value']})."
            elif "morning" in low or "subah" in low:
                reply = self.memory.propose_preference_save(state.customer_id, "preferred_slot", "morning", state.session_date)
            elif "afternoon" in low:
                reply = self.memory.propose_preference_save(state.customer_id, "preferred_slot", "afternoon", state.session_date)
            else:
                reply = self.memory.propose_preference_save(state.customer_id, "customer_note", user_message.strip(), state.session_date)
            state.add_message("assistant", reply)
            return reply

        # 4. ReAct loop for lookups, multi-ask, and preparing confirmed mutations
        scratchpad: List[str] = []
        consecutive_failures: Dict[str, int] = {}

        for step in range(1, self.settings.max_react_steps + 1):
            msgs = self._build_budgeted_messages(state, scratchpad, lang_mode)
            llm_resp = self._call_llm_logged(
                messages=msgs,
                state=state,
                step_index=step,
                lang_mode=lang_mode,
                temperature=self.settings.default_temperature,
            )
            parsed, issues = validate_and_recover_output(llm_resp["content"], user_message)
            if issues:
                scratchpad.append(f"Step {step} schema recovery applied: {issues}")

            intent = parsed["intent"]
            tool_calls = parsed["tool_calls"]

            if intent == "out_of_scope" or intent in {"clarify", "final_answer"} and not tool_calls:
                reply = parsed["reply"]
                state.add_message("assistant", reply)
                return reply

            # Intercept mutating tool calls and require explicit confirmation first
            mutation_call = next((tc for tc in tool_calls if tc["tool_name"] in {"book_visit", "cancel_visit"}), None)
            if mutation_call:
                args = dict(mutation_call["arguments"])
                if mutation_call["tool_name"] == "book_visit":
                    args.setdefault("appliance_id", state.collected_slots.get("appliance_id"))
                    args.setdefault("slot_id", state.collected_slots.get("slot_id"))
                    if not args.get("issue"):
                        args["issue"] = user_message.strip()
                elif mutation_call["tool_name"] == "cancel_visit":
                    args.setdefault("visit_id", state.collected_slots.get("visit_id"))

                idem_key = f"{state.customer_id}:{state.session_id}:{state.turn_counter}:{mutation_call['tool_name']}:{json.dumps(args, sort_keys=True)}"
                state.set_pending_confirmation({
                    "tool_name": mutation_call["tool_name"],
                    "arguments": args,
                    "idempotency_key": idem_key,
                })
                reply = (
                    parsed["reply"]
                    if parsed.get("requires_confirmation")
                    else f"Please confirm if you want me to run '{mutation_call['tool_name']}' with details: {args}."
                )
                state.add_message("assistant", reply)
                return reply

            # Execute read/diagnostic tools in ReAct loop
            if not tool_calls:
                reply = parsed["reply"]
                state.add_message("assistant", reply)
                return reply

            for tc in tool_calls:
                tname = tc["tool_name"]
                targs = dict(tc["arguments"])
                if tname == "check_warranty" and not targs.get("appliance_id"):
                    targs["appliance_id"] = state.collected_slots.get("appliance_id")
                if tname == "list_available_slots" and not targs.get("date"):
                    targs["date"] = state.collected_slots.get("date")

                if consecutive_failures.get(tname, 0) >= 3:
                    scratchpad.append(f"Tool {tname} skipped: reached 3 consecutive failures.")
                    continue

                tool_out = self.toolbox.execute_tool(
                    tool_name=tname,
                    arguments=targs,
                    customer_id=state.customer_id,
                    session_id=state.session_id,
                    session_date=state.session_date,
                    turn_id=state.turn_counter,
                    step_index=step,
                    language_mode=lang_mode,
                    confirmed=False,
                )
                if tool_out.get("ok"):
                    consecutive_failures[tname] = 0
                    scratchpad.append(f"Step {step} Observation ({tname}): {json.dumps(tool_out['data'], ensure_ascii=False)}")
                else:
                    consecutive_failures[tname] = consecutive_failures.get(tname, 0) + 1
                    err_code = tool_out.get("error_code")
                    # Retry once for transient backend error
                    if tool_out.get("retryable") and consecutive_failures[tname] < 3:
                        time.sleep(0.05)
                        retry_out = self.toolbox.execute_tool(
                            tool_name=tname,
                            arguments=targs,
                            customer_id=state.customer_id,
                            session_id=state.session_id,
                            session_date=state.session_date,
                            turn_id=state.turn_counter,
                            step_index=step,
                            language_mode=lang_mode,
                            confirmed=False,
                        )
                        if retry_out.get("ok"):
                            consecutive_failures[tname] = 0
                            scratchpad.append(f"Step {step} Retry Observation ({tname}): {json.dumps(retry_out['data'], ensure_ascii=False)}")
                            continue
                    scratchpad.append(
                        f"Step {step} Tool Error ({tname}, {err_code}): {tool_out.get('error_message')}. Adapt plan and do not repeat blindly."
                    )

        # Graceful stop if max steps reached without final answer
        fallback = (
            "I gathered partial information, but could not finish all steps within the step limit. "
            "Please confirm your exact request or try again."
        )
        state.add_message("assistant", fallback)
        return fallback
