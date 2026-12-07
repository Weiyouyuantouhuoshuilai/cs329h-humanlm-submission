"""Single LLM gateway: OpenRouter, project .env only, no implicit retries/fallbacks."""
import math
import os
import requests

class GatewayAccessError(RuntimeError):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code
        self.message = message

class ProviderMismatchError(RuntimeError):
    pass

def request_payload(prompt, config):
    return {
        "model": config["model"], "messages": [{"role": "user", "content": prompt}],
        "temperature": config["temperature"], "max_tokens": config["max_tokens"],
        "reasoning": {"enabled": False}, "transforms": [], "stream": False,
        "provider": {"only": [config["upstream_provider"]], "allow_fallbacks": False,
                     "require_parameters": True,
                     "max_price": {"prompt": config["input_usd_per_million"],
                                   "completion": config["output_usd_per_million"]}}
    }

class OpenRouterGateway:
    def __init__(self):
        self.session = requests.Session()
        self.key = os.environ["OPENROUTER_API_KEY"]

    def complete(self, prompt, config):
        response = self.session.post("https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
            json=request_payload(prompt, config), timeout=(15, config["timeout_seconds"]))
        body = response.json()
        if response.status_code >= 400 or body.get("error"):
            code = response.status_code if response.status_code >= 400 else body["error"].get("code", 502)
            message = str(body.get("error", {}).get("message", "Gateway request rejected"))
            if code in (400,401,402,403,404):
                raise GatewayAccessError(code, message)
            raise RuntimeError(f"Gateway HTTP {code}: {message}")
        choice = body["choices"][0]
        usage = body.get("usage", {})
        return {
            "text": choice["message"].get("content") or "",
            "usage": {**usage, "input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"]},
            "model": body.get("model"), "provider": body.get("provider"), "generation_id": body.get("id"),
            "stop_reason": choice.get("finish_reason"), "raw_response": body
        }

def reported_cost(result, config):
    cost = result["usage"].get("cost")
    if cost is None:
        cost = (result["usage"]["input_tokens"]*config["input_usd_per_million"] +
                result["usage"]["output_tokens"]*config["output_usd_per_million"])/1e6
    cost = float(cost)
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid gateway cost")
    return cost

def verify_provider(result, config):
    if (result["provider"] or "").lower() != config["upstream_provider"].lower():
        raise ProviderMismatchError("Gateway returned an unexpected upstream; raw response retained")
    if result["model"] not in (config["model"], config["canonical_model"]):
        raise ProviderMismatchError("Gateway returned an unexpected model; raw response retained")
