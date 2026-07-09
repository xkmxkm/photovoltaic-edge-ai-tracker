from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

from .agent import handle_agent_command
from .config import AIConfig, ServerConfig
from .memory import MemoryStore
from .qa import answer_question
from .state import RuntimeState


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>光储智枢 Demo</title>
  <style>
    :root {
      --bg: #eef3ea;
      --panel: #ffffff;
      --ink: #17241b;
      --accent: #1f4f39;
      --soft: #d9e5db;
      --gold: #9d6b11;
      --danger: #b42318;
      --ok: #166534;
    }
    body { margin: 0; font-family: "Segoe UI", "PingFang SC", sans-serif; background: radial-gradient(circle at top, #f8fbf7, var(--bg)); color: var(--ink); }
    header { padding: 24px 28px; background: linear-gradient(120deg, #183528, #2a5a40); color: #fff; }
    h1 { margin: 0; font-size: 24px; }
    main { padding: 20px; display: grid; grid-template-columns: repeat(3, minmax(220px, 1fr)); gap: 16px; }
    section { background: var(--panel); border: 1px solid var(--soft); border-radius: 12px; padding: 16px; box-shadow: 0 8px 24px rgba(0,0,0,0.04); }
    h2 { margin: 0 0 10px; font-size: 14px; text-transform: uppercase; color: #476151; letter-spacing: 0.04em; }
    .value { font-size: 28px; font-weight: 700; }
    .detail { color: #66756a; font-size: 13px; margin-top: 6px; }
    .full { grid-column: 1 / -1; }
    .toolbar { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    button, select { padding: 9px 14px; border: 1px solid var(--accent); border-radius: 8px; background: #fff; color: var(--ink); }
    button { background: var(--accent); color: #fff; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    input { width: min(700px, 100%); padding: 10px 12px; border: 1px solid #c6d2c4; border-radius: 8px; }
    pre { margin: 0; white-space: pre-wrap; word-break: break-word; background: #f4f7f2; border-radius: 8px; padding: 12px; min-height: 64px; }
    .normal { color: var(--ok); }
    .warning { color: var(--gold); }
    .critical { color: var(--danger); }
    .grid-three { display: grid; grid-template-columns: repeat(3, minmax(220px, 1fr)); gap: 16px; }
    .hint { font-size: 12px; color: #6b7c70; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .chip { padding: 6px 10px; border-radius: 999px; background: #eef6ef; border: 1px solid #c9d9cb; cursor: pointer; font-size: 12px; }
    ul { margin: 8px 0 0; padding-left: 20px; }
    li { margin: 4px 0; }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
      .grid-three { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header><h1>光储智枢：光伏储能边缘智能运维终端</h1></header>
  <main>
    <section><h2>光伏输入</h2><div class="value" id="pvPower">-- W</div><div class="detail" id="pvDetail">--</div></section>
    <section><h2>储能状态</h2><div class="value" id="soc">--%</div><div class="detail" id="batteryDetail">--</div></section>
    <section><h2>AI 诊断</h2><div class="value" id="level">--</div><div class="detail" id="score">--</div></section>

    <section><h2>执行状态</h2><div class="detail" id="control">--</div></section>
    <section><h2>运行模式</h2><div class="toolbar"><button onclick="cmd('auto')">自动</button><button onclick="cmd('eco')">节能</button><button onclick="cmd('manual_off')">关闭</button></div></section>
    <section><h2>功率趋势</h2><div class="value" id="trend">-- W/min</div><div class="detail">近 60 秒趋势</div></section>

    <section class="full"><h2>AI 解释</h2><pre id="reason">等待数据...</pre></section>

    <section class="full">
      <h2>智能运维入口</h2>
      <div class="grid-three">
        <section>
          <h2>快速诊断</h2>
          <div class="hint">毫秒级返回，适合现场稳定演示</div>
          <div class="toolbar">
            <button onclick="runPreset('quick_diagnosis', '请给出快速诊断')">执行</button>
          </div>
          <div class="chips">
            <span class="chip" onclick="runPreset('quick_diagnosis', '当前系统有没有异常')">当前系统有没有异常</span>
            <span class="chip" onclick="runPreset('quick_diagnosis', '当前故障类型是什么')">当前故障类型是什么</span>
          </div>
          <pre id="quickAnswer">等待执行...</pre>
          <div class="detail" id="quickStatus">就绪</div>
        </section>
        <section>
          <h2>AI 深度解释</h2>
          <div class="hint">优先走规则路由，必须进 LLM 时再走短上下文与短输出</div>
          <div class="toolbar">
            <input id="deepQuestion" value="为什么当前功率偏低？">
            <button onclick="runDeepExplain()">提问</button>
          </div>
          <div class="chips">
            <span class="chip" onclick="setDeepQuestion('为什么当前功率偏低？')">为什么当前功率偏低</span>
            <span class="chip" onclick="setDeepQuestion('请解释当前状态并给出一条建议')">解释当前状态并给建议</span>
            <span class="chip" onclick="setDeepQuestion('当前异常分数代表什么')">当前异常分数代表什么</span>
          </div>
          <pre id="deepAnswer">等待提问...</pre>
          <div class="detail" id="deepStatus">就绪</div>
          <div class="detail" id="deepMetrics">模型: -- / 后端: -- / 路由: -- / 输入Tokens: -- / TTFT: -- / Tokens/s: -- / 输出Tokens: --</div>
        </section>
        <section>
          <h2>AI 运维总结</h2>
          <div class="hint">总结最近运行状态与执行策略</div>
          <div class="toolbar">
            <button onclick="runPreset('ai_summary', '请总结最近运行情况')">执行</button>
          </div>
          <div class="chips">
            <span class="chip" onclick="runPreset('ai_summary', '总结最近一分钟状态变化')">总结最近一分钟状态变化</span>
            <span class="chip" onclick="runPreset('ai_summary', '给出当前运维摘要')">给出当前运维摘要</span>
          </div>
          <pre id="summaryAnswer">等待执行...</pre>
          <div class="detail" id="summaryStatus">就绪</div>
        </section>
      </div>
    </section>

    <section class="full">
      <h2>控制类 Agent</h2>
      <div class="toolbar">
        <input id="controlQuestion" value="切换到节能模式">
        <button onclick="runControl()">执行</button>
      </div>
      <div class="chips">
        <span class="chip" onclick="setControlQuestion('切换到自动模式')">切换到自动模式</span>
        <span class="chip" onclick="setControlQuestion('切换到节能模式')">切换到节能模式</span>
        <span class="chip" onclick="setControlQuestion('切换到关闭模式')">切换到关闭模式</span>
        <span class="chip" onclick="setControlQuestion('查询当前状态')">查询当前状态</span>
        <span class="chip" onclick="setControlQuestion('查看最近历史')">查看最近历史</span>
      </div>
      <pre id="controlAnswer">等待控制指令...</pre>
      <div class="detail" id="controlStatus">就绪</div>
    </section>

    <section class="full">
      <h2>白名单指令与推荐提问</h2>
      <div class="grid-three">
        <section>
          <h2>白名单指令</h2>
          <ul>
            <li>切换到自动模式</li>
            <li>切换到节能模式</li>
            <li>切换到关闭模式</li>
            <li>查询当前状态</li>
            <li>查看最近历史</li>
          </ul>
        </section>
        <section>
          <h2>推荐深度解释问题</h2>
          <ul>
            <li>为什么当前功率偏低</li>
            <li>请解释当前状态并给出一条建议</li>
            <li>当前异常分数代表什么</li>
          </ul>
        </section>
        <section>
          <h2>说明</h2>
          <ul>
            <li>控制类 Agent 只执行白名单动作</li>
            <li>AI 深度解释优先服务于光伏运维场景</li>
            <li>泛聊天问题会被引导回设备状态、异常和运维建议</li>
          </ul>
        </section>
      </div>
    </section>
  </main>
  <script>
    async function refresh() {
      const res = await fetch('/api/status');
      const data = await res.json();
      if (!data.sample) return;
      const s = data.sample, d = data.diagnosis, c = data.control;
      pvPower.textContent = s.pv_power.toFixed(1) + ' W';
      pvDetail.textContent = `${s.pv_voltage} V / ${s.pv_current} A`;
      soc.textContent = Math.round(s.estimated_soc * 100) + '%';
      batteryDetail.textContent = `${s.battery_voltage} V / ${s.temperature} C`;
      level.textContent = d.level;
      level.className = 'value ' + d.level;
      score.textContent = `异常评分 ${d.abnormal_score}`;
      trend.textContent = d.trend_power_60s.toFixed(1) + ' W/min';
      control.textContent = `继电器 ${c.relay_on ? '开' : '关'} / 风扇 ${c.fan_on ? '开' : '关'} / 蜂鸣器 ${c.buzzer_on ? '开' : '关'} / 模式 ${c.mode}`;
      reason.textContent = `${d.fault_type}: ${d.reason}\n动作: ${c.last_action}\n运行时长: ${data.uptime_sec}s`;
    }

    async function cmd(mode) {
      await fetch('/api/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      });
      refresh();
    }

    async function ask(question, mode, answerId, statusId, metricsId=null) {
      const answer = document.getElementById(answerId);
      const status = document.getElementById(statusId);
      const metrics = metricsId ? document.getElementById(metricsId) : null;
      if (!question.trim()) {
        answer.textContent = '请输入问题。';
        return;
      }
      status.textContent = '处理中...';
      answer.textContent = '正在生成结果...';
      try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 25000);
        const res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question, mode }),
          signal: controller.signal,
        });
        clearTimeout(timer);
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = await res.json();
        answer.textContent = data.answer || '没有返回内容';
        status.textContent = `完成，来源 ${data.source || 'unknown'}，耗时 ${data.elapsed_ms || 0} ms`;
        if (metrics && data.metrics) {
          metrics.textContent =
            `模型: ${data.metrics.model || '--'} / 后端: ${data.metrics.provider || '--'} / 路由: ${data.metrics.route || '--'} / ` +
            `输入Tokens: ${data.metrics.prompt_tokens_est ?? '--'} / TTFT: ${data.metrics.ttft_ms ?? '--'} ms / Tokens/s: ${data.metrics.tokens_per_sec_est ?? '--'} / ` +
            `输出Tokens: ${data.metrics.completion_tokens_est ?? '--'}`;
        }
      } catch (err) {
        answer.textContent = '请求超时或失败。';
        status.textContent = `错误: ${err.message || err}`;
        if (metrics) {
          metrics.textContent = '模型: -- / 后端: -- / 路由: -- / 输入Tokens: -- / TTFT: -- / Tokens/s: -- / 输出Tokens: --';
        }
      }
    }

    function setDeepQuestion(question) {
      document.getElementById('deepQuestion').value = question;
    }

    function setControlQuestion(question) {
      document.getElementById('controlQuestion').value = question;
    }

    function runPreset(mode, question) {
      if (mode === 'quick_diagnosis') {
        ask(question, mode, 'quickAnswer', 'quickStatus');
      } else if (mode === 'ai_summary') {
        ask(question, mode, 'summaryAnswer', 'summaryStatus');
      }
    }

    function runDeepExplain() {
      const question = document.getElementById('deepQuestion').value.trim();
      ask(question, 'ai_explain', 'deepAnswer', 'deepStatus', 'deepMetrics');
    }

    function runControl() {
      const question = document.getElementById('controlQuestion').value.trim();
      ask(question, 'control', 'controlAnswer', 'controlStatus');
    }

    refresh();
    setInterval(refresh, 1500);
  </script>
</body>
</html>
"""


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class DemoServer:
    def __init__(self, config: ServerConfig, ai_config: AIConfig, state: RuntimeState, memory: MemoryStore) -> None:
        self._config = config
        self._ai_config = ai_config
        self._state = state
        self._memory = memory
        self._httpd: ThreadingHTTPServer | None = None

    def start(self) -> None:
        state = self._state
        ai_config = self._ai_config
        memory = self._memory

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/":
                    self._send_text(HTML, "text/html; charset=utf-8")
                elif self.path == "/healthz":
                    snapshot = state.snapshot()
                    payload = {
                        "status": "ok" if snapshot.get("sample") else "starting",
                        "uptime_sec": snapshot.get("uptime_sec", 0.0),
                        "has_sample": snapshot.get("sample") is not None,
                        "has_diagnosis": snapshot.get("diagnosis") is not None,
                    }
                    self._send_json(payload)
                elif self.path == "/api/status":
                    self._send_json(state.snapshot())
                elif self.path == "/api/history":
                    self._send_json(state.history())
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                if self.path == "/api/command":
                    self._handle_command()
                    return
                if self.path == "/api/ask":
                    self._handle_ask()
                    return
                self.send_error(404)

            def _handle_command(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length else "{}"
                payload = json.loads(body)
                mode = str(payload.get("mode", "auto"))
                if mode not in {"auto", "eco", "manual_off"}:
                    self.send_error(400, "mode must be auto, eco, or manual_off")
                    return
                self._send_json(state.set_mode(mode).to_dict())

            def _handle_ask(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length else "{}"
                payload = json.loads(body)
                question = str(payload.get("question", "")).strip()
                mode = str(payload.get("mode", "")).strip().lower()
                if not question:
                    self.send_error(400, "question is required")
                    return
                if mode not in {"quick_diagnosis", "ai_explain", "ai_summary", "control"}:
                    self.send_error(400, "mode is invalid")
                    return

                started = time.time()
                snapshot = state.snapshot()
                diagnosis = snapshot.get("diagnosis") or {}

                if mode == "control":
                    agent_result = handle_agent_command(question, state, memory)
                    elapsed_ms = int((time.time() - started) * 1000)
                    if agent_result.handled:
                        answer = agent_result.answer
                        source = agent_result.source
                        success = 1
                    else:
                        answer = "控制类仅支持安全白名单动作：切换模式、查询状态、查询历史。"
                        source = "agent_reject"
                        success = 0
                    memory.add_qa(
                        ts=snapshot.get("uptime_sec", 0.0),
                        question=question,
                        answer=answer,
                        fault_type=str(diagnosis.get("fault_type", "")),
                        level=str(diagnosis.get("level", "")),
                        success=success,
                    )
                    response = {
                        "answer": answer,
                        "qa_count": memory.count_qa(),
                        "elapsed_ms": elapsed_ms,
                        "source": source,
                        "mode": mode,
                    }
                    if agent_result.handled:
                        response["action"] = agent_result.action
                        response["action_payload"] = agent_result.action_payload or {}
                    self._send_json(response)
                    return

                answer, source, metrics = answer_question(question, snapshot, ai_config, memory, mode=mode)
                elapsed_ms = int((time.time() - started) * 1000)
                memory.add_qa(
                    ts=snapshot.get("uptime_sec", 0.0),
                    question=question,
                    answer=answer,
                    fault_type=str(diagnosis.get("fault_type", "")),
                    level=str(diagnosis.get("level", "")),
                    success=1,
                )
                self._send_json(
                    {
                        "answer": answer,
                        "qa_count": memory.count_qa(),
                        "elapsed_ms": elapsed_ms,
                        "source": source,
                        "mode": mode,
                        "metrics": metrics,
                    }
                )

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, payload: Any) -> None:
                self._send_text(json.dumps(payload, ensure_ascii=False), "application/json; charset=utf-8")

            def _send_text(self, text: str, content_type: str) -> None:
                body = text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ReusableThreadingHTTPServer((self._config.host, self._config.port), Handler)
        Thread(target=self._httpd.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
