from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .memory import MemoryStore
from .state import RuntimeState


SAFE_ACTIONS = {"query_status", "query_history", "set_mode"}
MODE_MAP = {
    "自动": "auto",
    "auto": "auto",
    "节能": "eco",
    "省电": "eco",
    "eco": "eco",
    "关闭": "manual_off",
    "停止": "manual_off",
    "关机": "manual_off",
    "manual_off": "manual_off",
}

MODE_TRIGGER_WORDS = ("模式", "切换", "改成", "设置", "设为", "mode", "switch", "set")
HISTORY_WORDS = ("历史", "最近", "记录", "history", "recent", "log")
STATUS_WORDS = ("状态", "当前", "现在", "概况", "概要", "status", "state", "summary")


@dataclass
class AgentResult:
    handled: bool
    answer: str
    source: str
    action: str = ""
    action_payload: dict[str, Any] | None = None


def handle_agent_command(question: str, state: RuntimeState, memory: MemoryStore) -> AgentResult:
    normalized = _normalize(question)

    mode = _extract_mode(normalized)
    if mode:
        control = state.set_mode(mode)
        return AgentResult(
            handled=True,
            answer=f"已切换到 {mode} 模式。",
            source="agent",
            action="set_mode",
            action_payload=control.to_dict(),
        )

    if _contains_any(normalized, HISTORY_WORDS):
        recent = memory.recent_context(limit=5)
        if recent:
            return AgentResult(
                handled=True,
                answer="最近记录: " + " | ".join(recent[-5:]),
                source="agent",
                action="query_history",
            )
        return AgentResult(handled=True, answer="当前还没有历史记录。", source="agent", action="query_history")

    if _contains_any(normalized, STATUS_WORDS):
        snapshot = state.snapshot()
        sample = snapshot.get("sample") or {}
        diagnosis = snapshot.get("diagnosis") or {}
        control = snapshot.get("control") or {}
        if sample and diagnosis and control:
            answer = (
                f"功率 {sample.get('pv_power', '--')}W，"
                f"SOC {round(float(sample.get('estimated_soc', 0)) * 100)}%，"
                f"等级 {diagnosis.get('level', '--')}，"
                f"模式 {control.get('mode', '--')}。"
            )
        else:
            answer = "系统正在采集数据，请稍后再查。"
        return AgentResult(handled=True, answer=answer, source="agent", action="query_status")

    return AgentResult(handled=False, answer="", source="none")


def build_agent_hint() -> str:
    return json.dumps(
        {
            "safe_actions": sorted(SAFE_ACTIONS),
            "supported_modes": MODE_MAP,
            "policy": "Only allow whitelist actions. Never control relay, fan, or buzzer directly from free-form text.",
        },
        ensure_ascii=False,
    )


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def _contains_any(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _extract_mode(text: str) -> str | None:
    if not _contains_any(text, MODE_TRIGGER_WORDS):
        return None
    for key, value in MODE_MAP.items():
        if key in text:
            return value
    return None
