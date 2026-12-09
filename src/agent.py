from typing import Any, Dict, List, Optional
def _default_http_llm_call(self, messages: List[Dict[str, str]], temperature: float) -> Dict[str, Any]:
        url = self.settings.provider_base_url.rstrip("/") + "/chat/completions"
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
