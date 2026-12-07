import json
import re
from pathlib import Path
from jinja2 import Environment
from .official_persona import format_persona
from .io import digest

ASSETS = Path(__file__).parent / "assets"
STATE_CONFIG = json.loads((ASSETS / "sebvgcr.json").read_text())
STATES = tuple(name for name in STATE_CONFIG if name != "response")
CHAT_TEMPLATE = (ASSETS / "qwen3_multi_role_template_think.jinja").read_text()
PROTOCOL_HASH = digest({p.name: p.read_text() for p in sorted(ASSETS.iterdir()) if p.suffix in (".txt", ".json", ".jinja")})

def messages_for(sample, task="response", states=None):
    if task not in STATE_CONFIG:
        raise ValueError(f"Unknown task: {task}")
    persona = sample["persona"]
    if isinstance(persona, str):
        persona = json.loads(persona)
    system = (ASSETS / f"sebvgcr_{task}.txt").read_text().strip().format(persona=format_persona(persona))
    if states is not None:
        if task != "response" or set(states) != set(STATES):
            raise ValueError("State conditioning requires exactly six states and response task")
        from .conditioning_prompt import append
        system = append(system, states)
    context = sample["prompt"]
    if isinstance(context, str):
        context = json.loads(context)
    messages = [{"role": "system", "name": "", "content": system}]
    for m in context:
        metadata = json.loads(m["metadata"]) if isinstance(m["metadata"], str) else m["metadata"]
        author = metadata["author"]
        messages.append({"role": "user", "name": "HUMAN" if author == sample["user_id"] else author, "content": m["content"]})
    # Never accesses completion / reference / current target metadata.
    return messages

def render_prompt(messages, task):
    return Environment().from_string(CHAT_TEMPLATE).render(
        messages=messages, tools=[], add_generation_prompt=True,
        speak_as="HUMAN", enable_thinking=(task == "response"))

def parse_generation(raw, task, finish_reason=None):
    reasoning = None
    if "</think>" in raw:
        reasoning, raw_final = raw.split("</think>", 1)
        reasoning = reasoning.removeprefix("<think>").strip()
    elif "<think>" in raw:
        return {"value": None, "reasoning": None, "status": "unclosed_thinking"}
    else:
        raw_final = raw
    matches = re.findall(rf"<{task}>\s*(.*?)\s*</{task}>", raw_final, flags=re.S)
    if len(matches) == 1 and matches[0].strip():
        status = "ok" if finish_reason != "length" else "ok_at_length_limit"
        return {"value": matches[0].strip(), "reasoning": reasoning, "status": status}
    return {"value": None, "reasoning": reasoning, "status": "invalid_or_truncated_format"}

def judge_context(sample):
    # Matches official utils.parse_messages with system stripping.
    from .official_judge import context
    return context(messages_for(sample))

def judge_prompt(sample, metric, candidate):
    context = judge_context(sample)
    if metric == "response_states":
        names = list(STATES)
        desc = {d: STATE_CONFIG[d]["desc"] for d in names}
        return (ASSETS / "state_reward_on_response.txt").read_text().format(
            state_desc=json.dumps(desc, indent=2), context=context, ground_truth=sample["completion"],
            generation_text=f"<|The Start of Generated Response|>\n{candidate}\n<|The End of Generated Response|>",
            other_guidelines="", state_names=names)
    if metric not in STATE_CONFIG:
        raise ValueError(metric)
    guidelines = (
        f"- If a {metric} contains non-text content, unnecessary wrappers like XML-like markup, or is "
        f"otherwise malformed, apply a penalty by multiplying its score by 0.5. If there are multiple {metric}s, "
        f"you should contrast them against each other to ensure that your evaluations are consistent and assign "
        f"different scores to different generated {metric}s."
    )
    generations_text = f"<|The Start of Generated {metric}s|>\n{json.dumps({1: candidate}, indent=2)}\n<|The End of Generated {metric}s|>"
    return (ASSETS / "state_reward.txt").read_text().format(
        state_name=metric, state_desc=STATE_CONFIG[metric]["desc"], context=context,
        ground_truth=sample["completion"], generations_text=generations_text,
        other_guidelines=guidelines, num_generations=1)
