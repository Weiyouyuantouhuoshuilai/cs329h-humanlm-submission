import time
from .io import digest, append_jsonl, read_jsonl
from .protocol import messages_for, render_prompt, parse_generation, STATES, PROTOCOL_HASH

def generation_for_task(generation, task):
    settings = dict(generation)
    settings.pop("state_max_new_tokens" if task == "response" else "response_max_new_tokens", None)
    if task != "response" and "no_repeat_ngram_size" in settings:
        settings["no_repeat_ngram_size"] = 0
    return settings

def requests_for(samples, config, tasks=None):
    tasks = tasks or ["response", *STATES]
    requests = []
    for sample in samples:
        for task in tasks:
            messages = messages_for(sample, task)
            prompt = render_prompt(messages, task)
            identity = {"sample_id": sample["sample_id"], "row_hash": sample["row_hash"], "task": task,
                        "model": config["model"], "generation": generation_for_task(config["generation"], task), "protocol_hash": PROTOCOL_HASH,
                        "prompt": prompt}
            requests.append({**identity, "cache_key": digest(identity), "messages": messages})
    return requests

def generate(requests, config, output_path, commit=lambda: None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    started = time.monotonic()
    model_cfg = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["repository"], revision=model_cfg["revision"], token=False)
    model = AutoModelForCausalLM.from_pretrained(model_cfg["repository"], revision=model_cfg["revision"],
                torch_dtype=torch.bfloat16, attn_implementation="sdpa", token=False).eval().to("cuda")
    cfg = config["generation"]
    existing = {r["cache_key"]: r for r in read_jsonl(output_path) if r.get("parsed", {}).get("value") is not None}
    results = []
    for request in requests:
        if request["cache_key"] in existing:
            results.append(existing[request["cache_key"]])
            continue
        task = request["task"]
        inputs = tokenizer(request["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda")
        n_input = inputs.input_ids.shape[-1]
        if n_input > cfg["max_prompt_tokens"]:
            record = {**request, "input_tokens": n_input, "error": "prompt_too_long",
                      "parsed": {"value": None, "status": "prompt_too_long"}}
        else:
            seed = int(digest({"seed": cfg["seed"], "sample": request["sample_id"], "task": task})[:8], 16)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            max_tokens = cfg["response_max_new_tokens"] if task == "response" else cfg["state_max_new_tokens"]
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=True, temperature=cfg["temperature"],
                    top_p=cfg["top_p"], top_k=cfg["top_k"], max_new_tokens=max_tokens,
                    no_repeat_ngram_size=cfg["no_repeat_ngram_size"] if task == "response" else 0,
                    stop_strings=[f"</{task}>"], tokenizer=tokenizer, pad_token_id=tokenizer.eos_token_id)
            token_ids = output[0, n_input:].tolist()
            raw = tokenizer.decode(token_ids, skip_special_tokens=True)
            reason = "stop" if f"</{task}>" in raw else "length" if len(token_ids) >= max_tokens else "eos"
            record = {**request, "raw_generation": raw, "parsed": parse_generation(raw, task, reason),
                      "input_tokens": n_input, "output_tokens": len(token_ids), "token_ids": token_ids,
                      "finish_reason": reason, "seed": seed, "latency_seconds": time.monotonic()-t0,
                      "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                      "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                                  "gpu": torch.cuda.get_device_name()}}
        append_jsonl(output_path, record)
        commit()
        results.append(record)
        print(f"generation {request['sample_id'][:10]} {task}: {record['parsed']['status']}", flush=True)
    return {"records": results, "elapsed_seconds": time.monotonic()-started}
