from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from math import ceil
from threading import Lock
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from .config import AIConfig
from .memory import MemoryStore


_LLM_CACHE: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
_CACHE_LOCK = Lock()
_CACHE_LIMIT = 16
_WARMUP_LOCK = Lock()
_WARMED_UP = False

_KW_MODEL = ("model", "qwen", "deepseek", "\u4f60\u662f\u4ec0\u4e48\u6a21\u578b", "\u73b0\u5728\u7528\u7684\u4ec0\u4e48\u6a21\u578b")
_KW_WHITELIST = ("\u767d\u540d\u5355", "\u63a7\u5236\u6307\u4ee4", "\u80fd\u6267\u884c\u4ec0\u4e48", "\u652f\u6301\u4ec0\u4e48\u6307\u4ee4")
_KW_RECOMMEND = ("\u9884\u8bbe\u95ee\u9898", "\u53ef\u4ee5\u95ee\u4ec0\u4e48", "\u63a8\u8350\u95ee\u9898")
_KW_STATUS = ("\u5f53\u524d\u72b6\u6001", "\u72b6\u6001\u8bf4\u660e", "\u89e3\u91ca\u5f53\u524d\u72b6\u6001", "status")
_KW_SCORE = ("\u5f02\u5e38\u5206\u6570", "score", "\u8bc4\u5206")
_KW_RULE_NORMAL = ("\u72b6\u6001", "\u5efa\u8bae", "\u529f\u7387", "\u5f02\u5e38\u5206\u6570")
_KW_RULE_FAULT = ("\u4e3a\u4ec0\u4e48", "\u539f\u56e0", "\u5efa\u8bae", "\u529f\u7387", "\u5f02\u5e38")
_KW_DOMAIN = (
    "\u5149\u4f0f",
    "\u50a8\u80fd",
    "\u7535\u6c60",
    "\u6e29\u5ea6",
    "soc",
    "\u529f\u7387",
    "\u7535\u538b",
    "\u7535\u6d41",
    "\u8d1f\u8f7d",
    "\u5f02\u5e38",
    "\u544a\u8b66",
    "\u72b6\u6001",
    "\u8fd0\u884c",
    "\u6a21\u5f0f",
    "\u7ee7\u7535\u5668",
    "\u98ce\u6247",
    "\u8702\u9e23\u5668",
    "mppt",
    "pv",
    "battery",
    "load",
    "relay",
    "fan",
    "buzzer",
    "trend",
    "score",
)
_KW_OFF_TOPIC = (
    "\u7b49\u4e8e\u51e0",
    "\u7b97\u4e00\u4e0b",
    "\u6570\u5b66\u9898",
    "\u5929\u6c14",
    "\u65b0\u95fb",
    "\u80a1\u7968",
    "\u5199\u4f5c\u6587",
    "\u5199\u4e00\u9996\u8bd7",
    "\u8bb2\u4e2a\u7b11\u8bdd",
    "\u7ffb\u8bd1",
    "\u5199\u4ee3\u7801",
    "\u5199\u4e2a\u51fd\u6570",
    "1+1",
    "2+2",
)


def answer_question(
    question: str,
    snapshot: dict[str, Any],
    config: AIConfig,
    memory: MemoryStore,
    mode: str,
) -> tuple[str, str, dict[str, Any]]:
    sample = snapshot.get("sample")
    diagnosis = snapshot.get("diagnosis")
    control = snapshot.get("control")
    if not sample or not diagnosis or not control:
        metrics = _base_metrics(config, route="bootstrap")
        return "\u7cfb\u7edf\u6b63\u5728\u91c7\u96c6\u9996\u6279\u6570\u636e\uff0c\u8bf7\u7a0d\u540e\u518d\u8bd5\u3002", "bootstrap", metrics

    normalized = _normalize_question(question)
    if mode == "quick_diagnosis":
        return _quick_diagnosis(sample, diagnosis, control), "rule", _base_metrics(config, route="quick_rule")
    if mode == "ai_summary":
        summary = _summary_rule(memory, sample, diagnosis, control, config.summary_history_limit)
        return summary, "rule", _base_metrics(config, route="summary_rule")
    if mode == "ai_explain":
        out_of_domain = _out_of_domain_answer(normalized)
        if out_of_domain is not None:
            return out_of_domain, "rule_out_of_domain", _base_metrics(config, route="out_of_domain_rule")
        direct = _direct_explain_answer(normalized, sample, diagnosis, control, config)
        if direct is not None:
            return direct, "rule_direct", _base_metrics(config, route="direct_rule")
        if _prefer_rule_answer(normalized, diagnosis):
            return _rule_explain(sample, diagnosis, control), "rule_prefilter", _base_metrics(config, route="prefilter_rule")

        prompt = _build_explain_prompt(question, sample, diagnosis, control, memory, config)
        prompt_tokens = _estimate_output_tokens(prompt)
        max_output_tokens = _decide_max_output_tokens(normalized, config)
        cache_key = _build_cache_key(normalized, sample, diagnosis, control, config, max_output_tokens)

        if config.enable_llm_cache:
            cached = _cache_get(cache_key)
            if cached is not None:
                answer, metrics = cached
                cached_metrics = dict(metrics)
                cached_metrics.update({"route": "llm_cache", "cache_hit": True, "ttft_ms": 0, "total_ms": 0})
                return answer, "llm_cache", cached_metrics

        try:
            if config.provider == "llama_cpp":
                answer, metrics = _call_llama_cpp(prompt, config, prompt_tokens, max_output_tokens)
            elif config.provider == "ollama":
                answer, metrics = _call_ollama(prompt, config, prompt_tokens, max_output_tokens)
            else:
                raise RuntimeError("unsupported provider")
            if config.enable_llm_cache:
                _cache_put(cache_key, answer, metrics)
            return answer, "llm", metrics
        except Exception:
            fallback = _rule_explain(sample, diagnosis, control)
            return fallback, "rule_fallback", _base_metrics(config, route="fallback_rule", prompt_tokens=prompt_tokens)
    return "\u672a\u77e5\u6a21\u5f0f\u3002", "invalid_mode", _base_metrics(config, route="invalid_mode")


def _normalize_question(question: str) -> str:
    text = question.strip().lower()
    return re.sub(r"\s+", " ", text)


def _quick_diagnosis(sample: dict[str, Any], diagnosis: dict[str, Any], control: dict[str, Any]) -> str:
    parts = [
        f"\u5f53\u524d\u7b49\u7ea7\uff1a{diagnosis['level']}",
        f"\u6545\u969c\u7c7b\u578b\uff1a{diagnosis['fault_type']}",
        f"\u5149\u4f0f\u529f\u7387\uff1a{sample['pv_power']} W",
        f"SOC\uff1a{round(sample['estimated_soc'] * 100)}%",
        f"\u8fd0\u884c\u6a21\u5f0f\uff1a{control['mode']}",
    ]
    if diagnosis["fault_type"] != "normal":
        parts.append(f"\u539f\u56e0\u5224\u65ad\uff1a{diagnosis['reason']}")
    parts.append(f"\u5f53\u524d\u52a8\u4f5c\uff1a{control['last_action']}")
    return "\uff1b".join(parts) + "\u3002"


def _summary_rule(
    memory: MemoryStore,
    sample: dict[str, Any],
    diagnosis: dict[str, Any],
    control: dict[str, Any],
    history_limit: int,
) -> str:
    recent = memory.recent_context(limit=max(1, history_limit))
    trend = diagnosis.get("trend_power_60s", 0.0)
    trend_text = "\u4e0a\u5347" if trend > 2 else "\u4e0b\u964d" if trend < -2 else "\u57fa\u672c\u7a33\u5b9a"
    recent_text = "\uff1b".join(recent[-min(3, len(recent)):]) if recent else "\u6682\u65e0\u5386\u53f2\u8bb0\u5f55"
    return (
        f"\u5f53\u524d\u7b49\u7ea7 {diagnosis['level']}\uff0c\u6545\u969c\u7c7b\u578b {diagnosis['fault_type']}\u3002"
        f"\u5149\u4f0f\u529f\u7387 {sample['pv_power']} W\uff0cSOC {round(sample['estimated_soc'] * 100)}%\uff0c"
        f"\u6e29\u5ea6 {sample['temperature']} C\uff0c\u529f\u7387\u8d8b\u52bf {trend_text}\u3002"
        f"\u5f53\u524d\u7b56\u7565\u201c{control['last_action']}\u201d\uff0c\u6700\u8fd1\u8bb0\u5f55\uff1a{recent_text}\u3002"
    )


def _direct_explain_answer(
    question: str,
    sample: dict[str, Any],
    diagnosis: dict[str, Any],
    control: dict[str, Any],
    config: AIConfig,
) -> str | None:
    if any(k in question for k in _KW_MODEL):
        return f"\u5f53\u524d\u89e3\u91ca\u6a21\u578b\u4e3a {config.model}\uff0c\u63a8\u7406\u540e\u7aef\u4e3a {config.provider}\u3002"
    if any(k in question for k in _KW_WHITELIST):
        return "\u767d\u540d\u5355\u63a7\u5236\u4ec5\u652f\u6301\uff1a\u5207\u6362\u81ea\u52a8\u6a21\u5f0f\u3001\u5207\u6362\u8282\u80fd\u6a21\u5f0f\u3001\u5207\u6362\u5173\u95ed\u6a21\u5f0f\u3001\u67e5\u8be2\u5f53\u524d\u72b6\u6001\u3001\u67e5\u770b\u6700\u8fd1\u5386\u53f2\u3002"
    if any(k in question for k in _KW_RECOMMEND):
        return "\u63a8\u8350\u63d0\u95ee\uff1a\u4e3a\u4ec0\u4e48\u5f53\u524d\u529f\u7387\u504f\u4f4e\uff0c\u8bf7\u89e3\u91ca\u5f53\u524d\u72b6\u6001\u5e76\u7ed9\u51fa\u5efa\u8bae\uff0c\u8bf7\u603b\u7ed3\u6700\u8fd1\u8fd0\u884c\u60c5\u51b5\uff0c\u5f53\u524d\u5f02\u5e38\u5206\u6570\u4ee3\u8868\u4ec0\u4e48\u3002"
    if any(k in question for k in _KW_STATUS):
        return _quick_diagnosis(sample, diagnosis, control)
    if any(k in question for k in _KW_SCORE):
        score = float(diagnosis.get("abnormal_score", 0.0))
        return (
            f"\u5f53\u524d\u5f02\u5e38\u5206\u6570\u4e3a {score:.2f}\u3002"
            f"\u5b83\u8868\u793a\u7cfb\u7edf\u504f\u79bb\u6b63\u5e38\u5de5\u51b5\u7684\u7a0b\u5ea6\uff0c\u8d8a\u63a5\u8fd1 1 \u98ce\u9669\u8d8a\u9ad8\uff1b"
            f"\u5f53\u524d\u7b49\u7ea7\u4e3a {diagnosis['level']}\uff0c\u5efa\u8bae\u7ed3\u5408\u6545\u969c\u7c7b\u578b {diagnosis['fault_type']} \u4e00\u8d77\u5224\u65ad\u3002"
        )
    return None


def _prefer_rule_answer(question: str, diagnosis: dict[str, Any]) -> bool:
    if diagnosis.get("fault_type") == "normal":
        return any(k in question for k in _KW_RULE_NORMAL)
    return len(question) <= 24 and any(k in question for k in _KW_RULE_FAULT)


def _out_of_domain_answer(question: str) -> str | None:
    if any(k in question for k in _KW_DOMAIN):
        return None
    if re.fullmatch(r"\s*\d+\s*[\+\-\*/xX\u00d7\u00f7]\s*\d+\s*[==\uff1f?]?\s*", question):
        return _domain_only_message()
    if any(k in question for k in _KW_OFF_TOPIC):
        return _domain_only_message()
    if any(k in question for k in ("\u4e00\u52a0\u4e00", "\u4e8c\u52a0\u4e8c", "\u4e09\u52a0\u4e09", "\u591a\u5c11", "\u7b54\u6848\u662f\u4ec0\u4e48")):
        return _domain_only_message()
    return None


def _domain_only_message() -> str:
    return (
        "\u8fd9\u4e2a\u95ee\u7b54\u5165\u53e3\u53ea\u9762\u5411\u5149\u4f0f\u50a8\u80fd\u8fd0\u7ef4\u573a\u666f\uff0c"
        "\u4e0d\u5904\u7406\u901a\u7528\u77e5\u8bc6\u9898\u3002"
        "\u8bf7\u6539\u95ee\u8bbe\u5907\u72b6\u6001\u3001\u529f\u7387\u3001SOC\u3001\u6e29\u5ea6\u3001\u5f02\u5e38\u539f\u56e0\u6216\u8fd0\u7ef4\u5efa\u8bae\u3002"
    )


def _rule_explain(sample: dict[str, Any], diagnosis: dict[str, Any], control: dict[str, Any]) -> str:
    if diagnosis["fault_type"] != "normal":
        return (
            f"\u5f53\u524d\u7cfb\u7edf\u5904\u4e8e {diagnosis['level']} \u72b6\u6001\uff0c\u4e3b\u8981\u5f02\u5e38\u4e3a {diagnosis['fault_type']}\u3002"
            f"\u539f\u56e0\u5224\u65ad\uff1a{diagnosis['reason']}\u3002"
            f"\u5efa\u8bae\u5148\u6267\u884c\u201c{control['last_action']}\u201d\uff0c\u5e76\u91cd\u70b9\u68c0\u67e5\u529f\u7387 {sample['pv_power']} W\u3001"
            f"SOC {round(sample['estimated_soc'] * 100)}% \u4e0e\u6e29\u5ea6 {sample['temperature']} C\u3002"
        )
    return (
        f"\u5f53\u524d\u7cfb\u7edf\u8fd0\u884c\u6b63\u5e38\uff0c\u5149\u4f0f\u529f\u7387 {sample['pv_power']} W\uff0c"
        f"SOC {round(sample['estimated_soc'] * 100)}%\uff0c\u8fd0\u884c\u6a21\u5f0f\u4e3a {control['mode']}\u3002"
        f"\u5efa\u8bae\u7ee7\u7eed\u4fdd\u6301\u201c{control['last_action']}\u201d\uff0c\u91cd\u70b9\u89c2\u5bdf\u540e\u7eed\u529f\u7387\u8d8b\u52bf\u3002"
    )


def _build_explain_prompt(
    question: str,
    sample: dict[str, Any],
    diagnosis: dict[str, Any],
    control: dict[str, Any],
    memory: MemoryStore,
    config: AIConfig,
) -> str:
    similar = memory.similar_qas(question, limit=max(0, config.similar_qa_limit))
    recent = memory.recent_context(limit=max(0, config.prompt_history_limit))
    state_text = (
        f"\u6a21\u578b {config.model}\uff1b"
        f"\u5149\u4f0f\u529f\u7387 {round(float(sample['pv_power']), 1)}W\uff0c"
        f"\u5149\u4f0f\u7535\u538b {round(float(sample['pv_voltage']), 1)}V\uff0c"
        f"\u5149\u4f0f\u7535\u6d41 {round(float(sample['pv_current']), 2)}A\uff1b"
        f"SOC {round(float(sample['estimated_soc']) * 100)}%\uff0c"
        f"\u6e29\u5ea6 {round(float(sample['temperature']), 1)}C\uff0c"
        f"\u8d1f\u8f7d\u529f\u7387 {round(float(sample['load_power']), 1)}W\uff1b"
        f"\u8bca\u65ad\u7b49\u7ea7 {diagnosis['level']}\uff0c"
        f"\u6545\u969c {diagnosis['fault_type']}\uff0c"
        f"\u539f\u56e0 {diagnosis['reason']}\uff0c"
        f"\u529f\u7387\u8d8b\u52bf {diagnosis['trend_power_60s']}W/min\uff1b"
        f"\u6a21\u5f0f {control['mode']}\uff0c"
        f"\u5f53\u524d\u52a8\u4f5c {control['last_action']}\u3002"
    )
    recent_text = "\uff1b".join(recent) if recent else "\u65e0"
    similar_text = (
        "\uff1b".join(
            f"Q:{item['question'][:24]} A:{item['answer'][:40]} L:{item['level']} F:{item['fault_type']}"
            for item in similar
        )
        if similar
        else "\u65e0"
    )
    return (
        "\u6240\u6709\u5fc5\u8981\u72b6\u6001\u5df2\u63d0\u4f9b\uff0c\u7981\u6b62\u7d22\u8981\u8bbe\u5907\u578b\u53f7\u3001IP \u6216\u5176\u4ed6\u989d\u5916\u80cc\u666f\u3002"
        "\u53ea\u9700\u6839\u636e\u5f53\u524d\u72b6\u6001\u56de\u7b54\u3002"
        "\u8f93\u51fa\u683c\u5f0f\uff1a2\u53e5\u5224\u65ad + 1\u53e5\u5efa\u8bae\uff0c\u4e0d\u8981\u601d\u7ef4\u94fe\uff0c\u4e0d\u8981<think>\u3002"
        "\u4e0d\u8981\u7f16\u53f7\uff0c\u4e0d\u8981\u5217\u70b9\uff0c\u4e0d\u8981\u590d\u8ff0\u95ee\u9898\uff0c\u4e0d\u8981\u8bf7\u6c42\u7528\u6237\u8865\u5145\u4fe1\u606f\u3002\n"
        f"\u5f53\u524d\u72b6\u6001\uff1a{state_text}\n"
        f"\u6700\u8fd1\u89c2\u6d4b\uff1a{recent_text}\n"
        f"\u76f8\u4f3c\u95ee\u7b54\uff1a{similar_text}\n"
        f"\u7528\u6237\u95ee\u9898={question}\n\u56de\u7b54="
    )


def _call_ollama(
    prompt: str,
    config: AIConfig,
    prompt_tokens: int,
    max_output_tokens: int,
) -> tuple[str, dict[str, Any]]:
    url = f"{config.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": config.model,
        "messages": [
            {
                "role": "system",
                "content": "\u4f60\u662f\u5149\u4f0f\u50a8\u80fd\u8fb9\u7f18\u8fd0\u7ef4\u52a9\u624b\u3002\u72b6\u6001\u5df2\u7ecf\u63d0\u4f9b\u5b8c\u6574\uff0c\u7981\u6b62\u518d\u7d22\u8981\u578b\u53f7\u3001IP \u6216\u989d\u5916\u80cc\u666f\u3002\u76f4\u63a5\u7ed9\u7ed3\u8bba\uff0c\u4e0d\u8981<think>\uff0c\u4e0d\u8981\u7f16\u53f7\uff0c\u4e0d\u8981\u5217\u70b9\uff0c\u4e0d\u8981\u8bf7\u6c42\u8865\u5145\u4fe1\u606f\u3002",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": max_output_tokens,
            "num_ctx": 256,
            "top_k": 16,
            "top_p": 0.8,
            "repeat_penalty": 1.05,
        },
    }
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    started = time.time()
    try:
        with urlopen(req, timeout=config.llm_timeout_sec) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except URLError as exc:
        raise RuntimeError(f"ollama request failed: {exc}") from exc
    total_s = max(time.time() - started, 0.001)
    response = _finalize_answer(str(result.get("message", {}).get("content", "")).strip())
    if not response:
        raise RuntimeError("empty ollama response")
    if _response_looks_unusable(response):
        raise RuntimeError("unusable ollama response")
    completion_tokens = _estimate_output_tokens(response)
    metrics = _base_metrics(config, route="llm_ollama", prompt_tokens=prompt_tokens)
    metrics.update(
        {
            "completion_tokens_est": completion_tokens,
            "ttft_ms": int(total_s * 1000),
            "tokens_per_sec_est": round(completion_tokens / total_s, 2),
            "total_ms": int(total_s * 1000),
        }
    )
    return response, metrics


def warmup_provider(config: AIConfig) -> None:
    global _WARMED_UP
    if config.provider != "ollama":
        return
    with _WARMUP_LOCK:
        if _WARMED_UP:
            return
        _WARMED_UP = True
    try:
        _call_ollama("\u8bf7\u56de\u590d\uff1aok", config, prompt_tokens=4, max_output_tokens=8)
    except Exception:
        pass


def _call_llama_cpp(
    prompt: str,
    config: AIConfig,
    prompt_tokens: int,
    max_output_tokens: int,
) -> tuple[str, dict[str, Any]]:
    url = f"{config.llama_cpp_base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "messages": [
            {"role": "system", "content": "\u76f4\u63a5\u56de\u7b54\uff0c\u4e0d\u8981\u601d\u7ef4\u94fe\uff0c\u4e0d\u8981<think>\uff0c\u6700\u591a2\u53e5\u5224\u65ad+1\u53e5\u5efa\u8bae\u3002"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "top_p": 0.8,
        "max_tokens": max_output_tokens,
        "stream": True,
        "stop": ["</think>"],
    }
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    started = time.time()
    first_token_time: float | None = None
    parts: list[str] = []
    try:
        with urlopen(req, timeout=config.llm_timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data: "):
                    continue
                payload_line = line[6:].strip()
                if payload_line == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_line)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                content = str(delta.get("content", ""))
                if not content:
                    continue
                if first_token_time is None:
                    first_token_time = time.time()
                parts.append(content)
                if _should_stop_early("".join(parts)):
                    break
    except URLError as exc:
        raise RuntimeError(f"llama.cpp request failed: {exc}") from exc
    total_s = max(time.time() - started, 0.001)
    response = _finalize_answer("".join(parts).strip())
    if not response:
        raise RuntimeError("empty llama.cpp response")
    if _response_looks_unusable(response):
        raise RuntimeError("unusable llama.cpp response")
    ttft_s = (first_token_time - started) if first_token_time is not None else total_s
    generation_s = max(total_s - ttft_s, 0.001)
    completion_tokens = _estimate_output_tokens(response)
    metrics = _base_metrics(config, route="llm_llama_cpp", prompt_tokens=prompt_tokens)
    metrics.update(
        {
            "completion_tokens_est": completion_tokens,
            "ttft_ms": int(ttft_s * 1000),
            "tokens_per_sec_est": round(completion_tokens / generation_s, 2),
            "total_ms": int(total_s * 1000),
        }
    )
    return response, metrics


def _should_stop_early(response: str) -> bool:
    cleaned = _strip_thinking(response)
    if len(cleaned) < 24:
        return False
    return _sentence_count(cleaned) >= 3


def _finalize_answer(response: str) -> str:
    text = _strip_thinking(response)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    text = re.sub(r"^\s*\d+[.)、]\s*", "", text)
    return _trim_sentences(text, 3)


def _strip_thinking(response: str) -> str:
    if "</think>" in response:
        response = response.split("</think>", 1)[1].strip()
    response = re.sub(r"<think>.*", "", response, flags=re.DOTALL).strip()
    return re.sub(r"^\s*[\r\n]+", "", response).strip()


def _trim_sentences(text: str, limit: int) -> str:
    chunks = re.split(r"(?<=[\u3002\uff01\uff1f!?])", text)
    cleaned = [chunk.strip() for chunk in chunks if chunk.strip()]
    if len(cleaned) <= limit:
        return "".join(cleaned)
    return "".join(cleaned[:limit]).strip()


def _sentence_count(text: str) -> int:
    return len(re.findall(r"[\u3002\uff01\uff1f!?]", text))


def _build_cache_key(
    question: str,
    sample: dict[str, Any],
    diagnosis: dict[str, Any],
    control: dict[str, Any],
    config: AIConfig,
    max_output_tokens: int,
) -> str:
    payload = {
        "q": question,
        "f": diagnosis.get("fault_type", ""),
        "l": diagnosis.get("level", ""),
        "p": round(float(sample.get("pv_power", 0.0)), 1),
        "soc": round(float(sample.get("estimated_soc", 0.0)) * 100),
        "m": control.get("mode", ""),
        "model": config.model,
        "provider": config.provider,
        "mx": max_output_tokens,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _cache_get(key: str) -> tuple[str, dict[str, Any]] | None:
    with _CACHE_LOCK:
        item = _LLM_CACHE.get(key)
        if item is None:
            return None
        _LLM_CACHE.move_to_end(key)
        answer, metrics = item
        return answer, dict(metrics)


def _cache_put(key: str, answer: str, metrics: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        _LLM_CACHE[key] = (answer, dict(metrics))
        _LLM_CACHE.move_to_end(key)
        while len(_LLM_CACHE) > _CACHE_LIMIT:
            _LLM_CACHE.popitem(last=False)


def _base_metrics(config: AIConfig, route: str, prompt_tokens: int | None = None) -> dict[str, Any]:
    return {
        "model": config.model,
        "provider": config.provider,
        "route": route,
        "cache_hit": False,
        "prompt_tokens_est": prompt_tokens,
        "ttft_ms": None,
        "tokens_per_sec_est": None,
        "completion_tokens_est": None,
        "total_ms": None,
    }


def _estimate_output_tokens(text: str) -> int:
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin_parts = re.findall(r"[A-Za-z0-9_]+", text)
    latin_est = sum(max(1, ceil(len(part) / 4)) for part in latin_parts)
    punctuation_est = len(re.findall(r"[,.!?;:，。！？；：]", text)) // 2
    return max(1, cjk_count + latin_est + punctuation_est)


def _decide_max_output_tokens(question: str, config: AIConfig) -> int:
    ceiling = max(16, config.max_output_tokens)
    if any(k in question for k in ("\u4e3a\u4ec0\u4e48", "\u539f\u56e0", "\u89e3\u91ca", "\u5efa\u8bae")):
        return min(ceiling, 48)
    if any(k in question for k in ("\u603b\u7ed3", "\u6982\u51b5", "\u72b6\u6001", "\u8bf4\u660e")):
        return min(ceiling, 40)
    return min(ceiling, 32)


def _response_looks_unusable(text: str) -> bool:
    stripped = text.strip()
    lowered = text.lower()
    if "\u8bf7\u63d0\u4f9b" in text or "\u65e0\u6cd5\u786e\u5b9a" in text:
        return True
    if stripped.startswith("{"):
        return True
    if re.search(r"(^|\n)\d+[.)、]", stripped):
        return True
    if len(text) < 18:
        return True
    if "\n" in text and _sentence_count(text) == 0:
        return True
    if _sentence_count(text) == 0 and len(text) < 50:
        return True
    return lowered.endswith(("information", "details", "\u4fe1\u606f")) and _sentence_count(text) == 0
