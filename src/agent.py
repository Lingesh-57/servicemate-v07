import json
import re
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional


def estimate_tokens(text: str) -> int:
    """Rough token estimator (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def detect_hinglish(text: str) -> bool:
    """Detect Romanized Hinglish or mixed Hindi/English cues."""
    if not text:
        return False
    if re.search(r"[\u0900-\u097F]", text):
        return True
    hinglish_words = {
        "mera", "meri", "mere", "bhai", "yaar", "kya", "kab", "kaise", "kyun",
        "nahi", "nahin", "haan", "ji", "krna", "karna", "karo", "kardo", "batao",
        "chahiye", "hai", "hain", "tha", "thi", "kal", "aaj", "subah", "shaam",
        "fridge", "washing", "machine", "ac", "geyser", "microwave", "repair",
        "book", "cancel", "reschedule", "status", "visit", "slot", "bhool", "yaad",
    }
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    hits = sum(1 for tok in tokens if tok in hinglish_words)
    return hits >= 2 or ("hai" in tokens and len(tokens) <= 6)


class ServiceMateAgent:
    """ReAct conversational agent for ServiceMate V07 (Appliance Repair Service)."""

    MUTATING_TOOLS = {
        "book_visit",
        "reschedule_visit",
        "cancel_visit",
        "update_memory",
        "forget_memory",
    }

    def __init__(
        self,
        settings: Any,
        db: Any = None,
        memory: Any = None,
        logger: Any = None,
        state: Any = None,
        tools: Optional[Dict[str, Callable[..., Any]]] = None,
        toolbox: Any = None,
        llm_call: Optional[Callable[[List[Dict[str, str]], float], Dict[str, Any]]] = None,
        customer_id: str = "CUST_01",
        session_id: str = "sess_01",
        session_date: str = "2026-11-15",
    ) -> None:
        self.settings = settings
        self.db = db
        self.memory = memory
        self.logger = logger
        self.state = state
        self.toolbox = toolbox
        self.tools: Dict[str, Callable[..., Any]] = dict(tools) if tools else {}
        if isinstance(toolbox, dict):
            self.tools.update(toolbox)
        self.llm_call = llm_call or self._default_http_llm_call
        self.customer_id = customer_id
        self.session_id = session_id
        self.session_date = session_date
        self.history: List[Dict[str, str]] = []
        self.pending_confirmation: Optional[Dict[str, Any]] = None
        self._sessions: Dict[str, Dict[str, Any]] = {
            self.session_id: {"history": self.history, "pending_confirmation": self.pending_confirmation}
        }
        self._turn_counters: Dict[str, int] = {}

    def _init_session_stores(self) -> None:
        if not hasattr(self, "_sessions"):
            self._sessions = {}
        if not hasattr(self, "_turn_counters"):
            self._turn_counters = {}

    def _get_session_bucket(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        self._init_session_stores()
        sid = session_id or self.session_id
        if sid not in self._sessions:
            self._sessions[sid] = {"history": [], "pending_confirmation": None}
        return self._sessions[sid]

    def _log(
        self,
        event_type: str,
        payload: Dict[str, Any],
        component: str = "react_loop",
        name: str = "",
        language_mode: str = "en",
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        success: bool = True,
        error_code: Optional[str] = None,
    ) -> None:
        if self.logger is None:
            return
        self._init_session_stores()
        turn_id = self._turn_counters.get(self.session_id, 1)
        step_index = int(payload.get("react_step", 1))
        meta = {
            **payload,
            "temperature": getattr(self.settings, "default_temperature", 0.2),
        }

        if hasattr(self.logger, "log_event") and callable(self.logger.log_event):
            self.logger.log_event(
                session_id=self.session_id,
                session_date=self.session_date,
                customer_id=self.customer_id,
                turn_id=turn_id,
                step_index=step_index,
                event_type=event_type,
                component=component,
                name=name or getattr(self.settings, "primary_model", "agent"),
                language_mode=language_mode,
                input_tokens=int(input_tokens or 0),
                output_tokens=int(output_tokens or 0),
                latency_ms=float(latency_ms or 0.0),
                success=bool(success),
                error_code=error_code,
                metadata=meta,
            )
            return

        record = {
            "run_id": getattr(self.logger, "run_id", self.session_id),
            "session_id": self.session_id,
            "session_date": self.session_date,
            "customer_id": self.customer_id,
            "turn_id": turn_id,
            "step_index": step_index,
            "event_type": event_type,
            "component": component,
            "name": name or getattr(self.settings, "primary_model", "agent"),
            "language_mode": language_mode,
            "input_tokens": int(input_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "latency_ms": float(latency_ms or 0.0),
            "success": bool(success),
            "error_code": error_code,
            "metadata": meta,
        }
        if hasattr(self.logger, "log") and callable(self.logger.log):
            self.logger.log(record)
        elif hasattr(self.logger, "append") and callable(self.logger.append):
            self.logger.append(record)

    def _load_system_prompt(self, hinglish: bool) -> str:
        base_prompt = (
            "You are ServiceMate (Variant V07), an appliance repair assistant. "
            "Be concise, helpful, and ask for explicit confirmation before any booking "
            "creation, rescheduling, cancellation, or long-term memory deletion/update. "
            "Respond in JSON when invoking a tool: "
            '{"thought": "...", "action": {"tool": "<name>", "args": {...}}} '
            'or {"thought": "...", "final_answer": "..."}.'
        )
        prompt_path = getattr(self.settings, "prompt_path", None)
        if prompt_path:
            try:
                with open(prompt_path, "r", encoding="utf-8") as f:
                    loaded = f.read().strip()
                    if loaded:
                        base_prompt = loaded
            except OSError:
                pass

        if hinglish:
            base_prompt += (
                "\nCustomer is speaking Hinglish/mixed Hindi-English. "
                "Reply naturally in clear, polite Hinglish while keeping technical IDs "
                "(like VIS_201, APP_101, dates, and time slots) accurate."
            )
        return base_prompt

    def _get_memory_context(self) -> str:
        if self.memory is None:
            return ""
        for method_name in ("get_context", "format_for_prompt", "get_summary", "list_memories"):
            fn = getattr(self.memory, method_name, None)
            if callable(fn):
                try:
                    res = fn(self.customer_id) if method_name != "format_for_prompt" else fn()
                    if res:
                        return str(res)
                except TypeError:
                    try:
                        res = fn()
                        if res:
                            return str(res)
                    except Exception:
                        pass
        return ""

    def _build_messages(self, user_message: str) -> List[Dict[str, str]]:
        hinglish = detect_hinglish(user_message)
        system_content = self._load_system_prompt(hinglish)
        mem_ctx = self._get_memory_context()
        if mem_ctx:
            system_content += f"\n\nLong-Term Memory:\n{mem_ctx}"

        max_ctx = getattr(self.settings, "max_context_tokens", 3000)
        reserved = getattr(self.settings, "reserved_reply_tokens", 400)
        budget = max(500, max_ctx - reserved)

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]
        used_tokens = estimate_tokens(system_content) + estimate_tokens(user_message)

        selected_history: List[Dict[str, str]] = []
        for msg in reversed(self.history):
            t = estimate_tokens(msg.get("content", ""))
            if used_tokens + t > budget:
                break
            selected_history.append(msg)
            used_tokens += t
        selected_history.reverse()

        messages.extend(selected_history)
        messages.append({"role": "user", "content": user_message})
        return messages

    def _default_http_llm_call(self, messages: List[Dict[str, str]], temperature: float) -> Dict[str, Any]:
        base = self.settings.provider_base_url.strip().rstrip("/")
        url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        safe_temp = max(1e-8, float(temperature))
        payload = {
            "model": self.settings.primary_model,
            "messages": messages,
            "temperature": safe_temp,
            "max_tokens": self.settings.reserved_reply_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "ServiceMate-V07/1.0",
        }
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        max_retries = 5
        for attempt in range(max_retries):
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < max_retries - 1:
                    retry_after = e.headers.get("Retry-After")
                    try:
                        wait_sec = max(2.0, float(retry_after)) if retry_after else (3.0 * (attempt + 1))
                    except ValueError:
                        wait_sec = 3.0 * (attempt + 1)
                    time.sleep(min(wait_sec, 30.0))
                    continue
                raise

        content = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return {
            "content": content,
            "input_tokens": usage.get("prompt_tokens", estimate_tokens("".join(m["content"] for m in messages))),
            "output_tokens": usage.get("completion_tokens", estimate_tokens(content)),
        }

    def _parse_llm_output(self, raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)

        parsed_obj: Optional[Dict[str, Any]] = None
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                parsed_obj = data
        except json.JSONDecodeError:
            brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if brace_match:
                try:
                    data = json.loads(brace_match.group(0))
                    if isinstance(data, dict):
                        parsed_obj = data
                except json.JSONDecodeError:
                    pass

        if parsed_obj is None:
            return {"final_answer": raw_text.strip()}

        if "action" not in parsed_obj and isinstance(parsed_obj.get("tool_calls"), list) and parsed_obj["tool_calls"]:
            first_call = parsed_obj["tool_calls"][0]
            if isinstance(first_call, dict):
                t_name = first_call.get("tool") or first_call.get("tool_name") or first_call.get("name")
                t_args = first_call.get("args") or first_call.get("arguments") or {}
                if t_name:
                    parsed_obj["action"] = {"tool": t_name, "args": t_args if isinstance(t_args, dict) else {}}

        return parsed_obj

    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Any:
        tool_fn = self.tools.get(tool_name)

        if tool_fn is None and self.toolbox is not None:
            if isinstance(self.toolbox, dict):
                tool_fn = self.toolbox.get(tool_name)
            else:
                if hasattr(self.toolbox, "get") and callable(self.toolbox.get):
                    tool_fn = self.toolbox.get(tool_name)
                if tool_fn is None:
                    tool_fn = getattr(self.toolbox, tool_name, None)
                if tool_fn is None:
                    for runner_name in ("execute", "run", "call", "invoke"):
                        runner = getattr(self.toolbox, runner_name, None)
                        if callable(runner):
                            self._log("tool_call", {"tool": tool_name, "args": args}, component="toolbox", name=tool_name)
                            try:
                                result = runner(tool_name, args)
                            except TypeError:
                                try:
                                    result = runner(name=tool_name, args=args)
                                except TypeError:
                                    result = runner(tool_name, **args)
                            self._log("tool_result", {"tool": tool_name, "result": result}, component="toolbox", name=tool_name)
                            return result

        if tool_fn is None and self.db is not None:
            tool_fn = getattr(self.db, tool_name, None)

        if tool_fn is None and self.memory is not None:
            tool_fn = getattr(self.memory, tool_name, None)

        if not callable(tool_fn):
            self._log(
                "tool_result",
                {"tool": tool_name, "args": args, "error": f"Unknown tool: {tool_name}"},
                component="toolbox",
                name=tool_name,
                success=False,
                error_code="UNKNOWN_TOOL",
            )
            return {"error": f"Unknown tool: {tool_name}"}

        self._log("tool_call", {"tool": tool_name, "args": args}, component="toolbox", name=tool_name)
        try:
            result = tool_fn(**args)
        except TypeError:
            result = tool_fn(args)
        self._log("tool_result", {"tool": tool_name, "result": result}, component="toolbox", name=tool_name)
        return result

    def _handle_pending_confirmation(self, user_message: str) -> Optional[str]:
        if not self.pending_confirmation:
            return None
        reply_lower = user_message.strip().lower()
        affirmatives = {"yes", "y", "haan", "ha", "confirm", "ok", "okay", "kar do", "kardo", "proceed"}
        negatives = {"no", "n", "nahi", "nahin", "cancel", "mat karo", "stop", "abort"}

        if any(reply_lower == w or reply_lower.startswith(w + " ") for w in affirmatives):
            pending = self.pending_confirmation
            self.pending_confirmation = None
            result = self._execute_tool(pending["tool"], pending["args"])
            return f"Confirmed and completed `{pending['tool']}`: {json.dumps(result, default=str)}"

        if any(reply_lower == w or reply_lower.startswith(w + " ") for w in negatives):
            cancelled_tool = self.pending_confirmation["tool"]
            self.pending_confirmation = None
            return f"Okay, `{cancelled_tool}` was cancelled. No changes were made."

        return (
            f"Please reply **yes** to confirm `{self.pending_confirmation['tool']}` "
            f"with `{json.dumps(self.pending_confirmation['args'], default=str)}`, or **no** to cancel."
        )

    def step(self, user_message: str) -> str:
        """Process a single user turn and return the assistant's response."""
        lang_mode = "hinglish" if detect_hinglish(user_message) else "en"
        self._log("user_message", {"message": user_message}, component="cli", name="user_input", language_mode=lang_mode)

        pending_reply = self._handle_pending_confirmation(user_message)
        if pending_reply is not None:
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "assistant", "content": pending_reply})
            self._log("assistant_message", {"response": pending_reply}, component="cli", name="assistant_reply", language_mode=lang_mode)
            return pending_reply

        max_steps = getattr(self.settings, "max_react_steps", 5)
        temp = getattr(self.settings, "default_temperature", 0.2)
        model_name = getattr(self.settings, "primary_model", "llm")
        messages = self._build_messages(user_message)

        final_response = ""
        for react_step in range(max_steps):
            t0 = time.perf_counter()
            try:
                llm_resp = self.llm_call(messages, temp)
            except urllib.error.HTTPError as e:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self._log(
                    "llm_call",
                    {"react_step": react_step + 1, "error": str(e)},
                    component="react_loop",
                    name=model_name,
                    language_mode=lang_mode,
                    latency_ms=elapsed_ms,
                    success=False,
                    error_code=f"HTTP_{e.code}",
                )
                raise

            elapsed_ms = (time.perf_counter() - t0) * 1000
            raw_content = llm_resp.get("content", "")
            in_tok = int(llm_resp.get("input_tokens", 0))
            out_tok = int(llm_resp.get("output_tokens", 0))
            self._log(
                "llm_call",
                {
                    "react_step": react_step + 1,
                    "content": raw_content,
                },
                component="react_loop",
                name=model_name,
                language_mode=lang_mode,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=elapsed_ms,
                success=True,
                error_code=None,
            )

            parsed = self._parse_llm_output(raw_content)
            action = parsed.get("action")

            if isinstance(action, dict) and action.get("tool"):
                tool_name = str(action["tool"])
                tool_args = action.get("args") if isinstance(action.get("args"), dict) else {}

                if tool_name in self.MUTATING_TOOLS and not tool_args.get("confirmed"):
                    self.pending_confirmation = {"tool": tool_name, "args": tool_args}
                    final_response = (
                        f"Please confirm before I run `{tool_name}` with details: "
                        f"{json.dumps(tool_args, default=str)} (reply yes or no)."
                    )
                    break

                tool_result = self._execute_tool(tool_name, tool_args)
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool `{tool_name}` result: {json.dumps(tool_result, default=str)}",
                    }
                )
                continue

            if "final_answer" in parsed and parsed["final_answer"]:
                final_response = str(parsed["final_answer"])
                break

            final_response = raw_content.strip()
            break

        if not final_response:
            final_response = "I could not complete that request within the step limit. Please try rephrasing."

        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": final_response})
        self._log("assistant_message", {"response": final_response}, component="cli", name="assistant_reply", language_mode=lang_mode)
        return final_response

    def to_checkpoint(self) -> Dict[str, Any]:
        return {
            "customer_id": self.customer_id,
            "session_id": self.session_id,
            "session_date": self.session_date,
            "history": self.history,
            "pending_confirmation": self.pending_confirmation,
        }

    def load_checkpoint(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self._init_session_stores()
        self.customer_id = data.get("customer_id", self.customer_id)
        self.session_id = data.get("session_id", self.session_id)
        self.session_date = data.get("session_date", self.session_date)
        self.history = list(data.get("history", []))
        self.pending_confirmation = data.get("pending_confirmation")
        self._sessions[self.session_id] = {
            "history": list(self.history),
            "pending_confirmation": self.pending_confirmation,
        }

    def handle_turn(self, state: Any, user_message: str) -> str:
        """CLI entry point that syncs conversation state per session and runs a turn."""
        self._init_session_stores()
        prev_sid = self.session_id

        if state is not None:
            self.state = state
            if isinstance(state, dict):
                self.customer_id = state.get("customer_id", self.customer_id)
                self.session_id = state.get("session_id", self.session_id)
                self.session_date = state.get("session_date", self.session_date)
                bucket = self._get_session_bucket(self.session_id)
                if "history" in state and isinstance(state["history"], list):
                    bucket["history"] = list(state["history"])
                if "pending_confirmation" in state:
                    bucket["pending_confirmation"] = state.get("pending_confirmation")
            else:
                self.customer_id = getattr(state, "customer_id", self.customer_id)
                self.session_id = getattr(state, "session_id", self.session_id)
                self.session_date = getattr(state, "session_date", self.session_date)
                bucket = self._get_session_bucket(self.session_id)
                state_history = getattr(state, "history", None)
                if isinstance(state_history, list):
                    bucket["history"] = list(state_history)
                state_pending = getattr(state, "pending_confirmation", None)
                if state_pending is not None:
                    bucket["pending_confirmation"] = state_pending
        else:
            bucket = self._get_session_bucket(self.session_id)

        self.history = bucket["history"]
        self.pending_confirmation = bucket["pending_confirmation"]
        self._turn_counters[self.session_id] = self._turn_counters.get(self.session_id, 0) + 1

        reply = self.step(user_message)

        bucket["history"] = list(self.history)
        bucket["pending_confirmation"] = self.pending_confirmation

        if state is not None:
            if isinstance(state, dict):
                state["history"] = list(self.history)
                state["pending_confirmation"] = self.pending_confirmation
            else:
                if hasattr(state, "history"):
                    state.history = list(self.history)
                if hasattr(state, "pending_confirmation"):
                    state.pending_confirmation = self.pending_confirmation

        self.session_id = prev_sid if state is None else self.session_id
        return reply
