import json
import re
from typing import Any, Dict, List, Tuple

ALLOWED_INTENTS = {
    "clarify",
    "out_of_scope",
    "tool_call",
    "memory_op",
    "confirm_prompt",
    "final_answer",
}

ALLOWED_TOOLS = {
    "check_warranty",
    "list_available_slots",
    "book_visit",
    "cancel_visit",
    "get_customer_history",
}


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def validate_and_recover_output(
    raw_text: str, user_message: str
) -> Tuple[Dict[str, Any], List[str]]:
    issues: List[str] = []
    parsed: Dict[str, Any] = {}

    try:
        candidate = extract_json_object(raw_text)
        if not isinstance(candidate, dict):
            raise ValueError("Top-level output is not a JSON object")
        parsed = candidate
    except Exception as exc:
        issues.append(f"json_parse_error:{exc}")
        fallback_reply = (
            "Maaf kijiye, main abhi aapki request samajh nahi paaya. Kya aap thoda clear bata sakte hain?"
            if any(w in user_message.lower() for w in ["kya", "karo", "hai", "batao", "mera", "mujhe"])
            else "Sorry, I had trouble processing that request. Could you please clarify what you need?"
        )
        return {
            "thought": "Recovered from invalid JSON output",
            "intent": "clarify",
            "detected_language": "hinglish" if "kya" in user_message.lower() else "en",
            "missing_fields": ["request_details"],
            "tool_calls": [],
            "requires_confirmation": False,
            "pending_action": None,
            "reply": fallback_reply,
        }, issues

    intent = parsed.get("intent")
    if intent not in ALLOWED_INTENTS:
        issues.append(f"invalid_intent:{intent}")
        intent = "final_answer" if parsed.get("reply") else "clarify"

    raw_tools = parsed.get("tool_calls")
    valid_tools: List[Dict[str, Any]] = []
    if isinstance(raw_tools, list):
        for item in raw_tools:
            if isinstance(item, dict) and item.get("tool_name") in ALLOWED_TOOLS:
                args = item.get("arguments")
                valid_tools.append({
                    "tool_name": item["tool_name"],
                    "arguments": args if isinstance(args, dict) else {},
                })
            else:
                issues.append(f"disallowed_or_malformed_tool:{item}")

    if intent == "tool_call" and not valid_tools:
        issues.append("tool_call_intent_without_valid_tools")
        intent = "clarify"

    reply = parsed.get("reply")
    if not isinstance(reply, str) or not reply.strip():
        issues.append("missing_or_empty_reply")
        reply = (
            "Please confirm if you would like me to proceed with this action."
            if parsed.get("requires_confirmation")
            else "Let me check that for you."
        )

    normalized = {
        "thought": str(parsed.get("thought") or ""),
        "intent": intent,
        "detected_language": str(parsed.get("detected_language") or "en"),
        "missing_fields": parsed.get("missing_fields") if isinstance(parsed.get("missing_fields"), list) else [],
        "tool_calls": valid_tools,
        "requires_confirmation": bool(parsed.get("requires_confirmation", False)),
        "pending_action": parsed.get("pending_action") if isinstance(parsed.get("pending_action"), dict) else None,
        "reply": reply.strip(),
    }
    return normalized, issues
