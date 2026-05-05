"""
Evaluate Code API Server - 生产环境 HTTP 接口

启动方式：
  cd src/evaluate_code
  uvicorn api_server:app --host 0.0.0.0 --port 8001 --reload

接口说明：
  POST /evaluate          同步评估（等待全部完成后返回 JSON）
  POST /evaluate/stream   流式评估（SSE 实时推送执行事件）
  GET  /health            健康检查

请求体（两个接口通用）：
  {
    "remote_folder":    "/tmp/my_kernel",   # 必填
    "source_code":      "...",              # 必填：核心 Kernel 实现
    "extension_code":   "...",              # 可选：扩展绑定代码
    "setup_code":       "...",              # 可选：构建脚本
    "ut_code":          "...",              # 可选：单元测试代码

    "source_filename":    "kernel.py",      # 可选，默认值
    "extension_filename": "extension.py",
    "setup_filename":     "setup.py",
    "ut_filename":        "test_kernel.py",

    "build_command":  null,                 # 可选，null = Agent 自动探测
    "test_command":   null,
    "bench_command":  null,

    "extra": {}                             # 可选，预留扩展字段
  }

同步接口响应：
  {
    "status": "success",
    "report": { ... },
    "performance_metrics": { "latency_ms": 1.23, "tflops": 45.6 }
  }

流式接口（SSE 事件）：
  event: flow_started       评估开始
  event: agent_started      Agent 开始执行
  event: thinking           Agent 正在思考
  event: tool_started       工具调用开始
  event: tool_completed     工具调用完成
  event: tool_error         工具调用出错
  event: task_completed     任务完成
  event: completed          最终结果（含 report / performance_metrics）
  event: error              执行出错
  event: done               流结束标记
"""
import os
import json
import asyncio
from datetime import datetime
from typing import AsyncGenerator, Optional
from queue import Queue, Empty
from threading import Thread

# ============================================================================
# 代理设置：内网 LLM API 不走代理
# ============================================================================
_original_proxies = {
    "http_proxy":  os.environ.get("http_proxy"),
    "https_proxy": os.environ.get("https_proxy"),
    "HTTP_PROXY":  os.environ.get("HTTP_PROXY"),
    "HTTPS_PROXY": os.environ.get("HTTPS_PROXY"),
}


def _disable_proxy():
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(key, None)


_disable_proxy()

import sys
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

# crewAI 事件系统
try:
    from crewai.utilities.events import (
        crewai_event_bus,
        CrewKickoffStartedEvent,
        CrewKickoffCompletedEvent,
        CrewKickoffFailedEvent,
        TaskStartedEvent,
        TaskCompletedEvent,
        TaskFailedEvent,
        ToolUsageStartedEvent,
        ToolUsageFinishedEvent,
        ToolUsageErrorEvent,
        LLMCallStartedEvent,
        LLMCallCompletedEvent,
        LLMStreamChunkEvent,
        AgentExecutionStartedEvent,
        AgentExecutionCompletedEvent,
    )
    _HAS_CREWAI_EVENTS = True
except ImportError:
    _HAS_CREWAI_EVENTS = False

from evaluate_code.main import run_evaluation
from evaluate_code.utils.payload import CodePayload

app = FastAPI(
    title="Evaluate Code API",
    description="Kernel 代码自动评估 API（编译 → UT → Benchmark）",
    version="1.0.0",
)


# ============================================================================
# 请求 / 响应模型
# ============================================================================

class RemoteConfig(BaseModel):
    """SSH 远端连接配置"""
    host: str
    user: str
    password: Optional[str] = None
    folder: Optional[str] = None      # 远端工作目录（可覆盖 remote_folder）
    ut_path: Optional[str] = None     # 远端 UT 文件完整路径


class MetaConfig(BaseModel):
    """优化迭代元信息"""
    method_name: Optional[str] = None
    current_iter: Optional[int] = None
    main_opt_round: Optional[int] = None


class CodeBundle(BaseModel):
    """嵌套代码包（code 字段），字段优先级高于顶层同名字段"""
    source_code: Optional[str] = None
    extension_code: Optional[str] = None
    setup_code: Optional[str] = None
    ut_code: Optional[str] = None
    final_ut_code: Optional[str] = None   # 最终版 UT（如有则优先于 ut_code）
    source_filename: Optional[str] = None
    extension_filename: Optional[str] = None
    setup_filename: Optional[str] = None
    ut_filename: Optional[str] = None


class LimitsConfig(BaseModel):
    """执行限制配置"""
    max_repair_try: Optional[int] = None


class EvaluateRequest(BaseModel):
    """代码评估请求体，对应 CodePayload 的全部字段"""
    # 必填
    remote_folder: str
    source_code: str

    # 可选代码部分（顶层平铺）
    extension_code: Optional[str] = None
    setup_code: Optional[str] = None
    ut_code: Optional[str] = None

    # 文件名覆盖
    source_filename: str = "kernel.py"
    extension_filename: str = "extension.py"
    setup_filename: str = "setup.py"
    ut_filename: str = "test_kernel.py"

    # 命令覆盖
    build_command: Optional[str] = None
    test_command: Optional[str] = None
    bench_command: Optional[str] = None

    # 扩展预留
    extra: Optional[dict] = None

    # ── 新增字段 ──────────────────────────────────────────────────────
    # 嵌套代码包（code 字段优先级高于顶层同名字段）
    code: Optional[CodeBundle] = None
    # SSH 远端连接配置
    remote: Optional[RemoteConfig] = None
    # 优化迭代元信息
    meta: Optional[MetaConfig] = None
    # 执行限制
    limits: Optional[LimitsConfig] = None

    def to_payload(self) -> CodePayload:
        # code bundle 中的字段优先于顶层同名字段
        cb = self.code or CodeBundle()

        # 代码内容：code bundle 优先，final_ut_code 再优先于 ut_code
        src   = cb.source_code    or self.source_code
        ext   = cb.extension_code or self.extension_code
        setup = cb.setup_code     or self.setup_code
        ut    = cb.final_ut_code  or cb.ut_code or self.ut_code

        # 文件名：code bundle 优先
        src_fn  = cb.source_filename    or self.source_filename
        ext_fn  = cb.extension_filename or self.extension_filename
        set_fn  = cb.setup_filename     or self.setup_filename
        ut_fn   = cb.ut_filename        or self.ut_filename

        # remote.folder 可覆盖顶层 remote_folder
        folder = (self.remote.folder if self.remote and self.remote.folder
                  else self.remote_folder)

        return CodePayload(
            remote_folder=folder,
            source_code=src,
            extension_code=ext,
            setup_code=setup,
            ut_code=ut,
            source_filename=src_fn,
            extension_filename=ext_fn,
            setup_filename=set_fn,
            ut_filename=ut_fn,
            build_command=self.build_command,
            test_command=self.test_command,
            bench_command=self.bench_command,
            extra=self.extra or {},
            remote=self.remote.model_dump() if self.remote else None,
            meta=self.meta.model_dump() if self.meta else None,
            limits=self.limits.model_dump() if self.limits else None,
        )


# ============================================================================
# crewAI 事件处理器（流式输出用）
# ============================================================================

class StreamingEventHandler:
    """订阅 crewAI 事件总线，将事件推入队列"""

    def __init__(self, queue: Queue):
        self._q = queue
        if _HAS_CREWAI_EVENTS:
            self._setup()

    def _setup(self):
        crewai_event_bus.on(CrewKickoffStartedEvent)(self._on_crew_started)
        crewai_event_bus.on(CrewKickoffCompletedEvent)(self._on_crew_completed)
        crewai_event_bus.on(CrewKickoffFailedEvent)(self._on_crew_failed)
        crewai_event_bus.on(TaskStartedEvent)(self._on_task_started)
        crewai_event_bus.on(TaskCompletedEvent)(self._on_task_completed)
        crewai_event_bus.on(TaskFailedEvent)(self._on_task_failed)
        crewai_event_bus.on(ToolUsageStartedEvent)(self._on_tool_started)
        crewai_event_bus.on(ToolUsageFinishedEvent)(self._on_tool_completed)
        crewai_event_bus.on(ToolUsageErrorEvent)(self._on_tool_error)
        crewai_event_bus.on(LLMCallStartedEvent)(self._on_llm_started)
        crewai_event_bus.on(LLMCallCompletedEvent)(self._on_llm_completed)
        crewai_event_bus.on(LLMStreamChunkEvent)(self._on_llm_chunk)
        crewai_event_bus.on(AgentExecutionStartedEvent)(self._on_agent_started)
        crewai_event_bus.on(AgentExecutionCompletedEvent)(self._on_agent_completed)

    def _emit(self, event_type: str, data: dict):
        self._q.put({"event": event_type, "data": data})

    def _on_crew_started(self, source, event):
        self._emit("crew_started", {"message": "Crew 开始执行"})

    def _on_crew_completed(self, source, event):
        output = str(getattr(event, "output", ""))[:2000]
        self._emit("crew_completed", {"output": output, "message": "Crew 执行完成"})

    def _on_crew_failed(self, source, event):
        self._emit("crew_failed", {
            "error": str(getattr(event, "error", event)),
            "message": "Crew 执行失败"
        })

    def _on_task_started(self, source, event):
        desc = ""
        if hasattr(event, "task") and hasattr(event.task, "description"):
            desc = str(event.task.description)[:200]
        self._emit("task_started", {"task": desc, "message": "任务开始"})

    def _on_task_completed(self, source, event):
        self._emit("task_completed", {
            "output": str(getattr(event, "output", ""))[:500],
            "message": "任务完成"
        })

    def _on_task_failed(self, source, event):
        self._emit("task_failed", {
            "error": str(getattr(event, "error", event)),
            "message": "任务失败"
        })

    def _on_tool_started(self, source, event):
        name = getattr(event, "tool_name", None) or getattr(event, "name", "") or ""
        args = str(getattr(event, "tool_args", None) or getattr(event, "arguments", ""))[:200]
        self._emit("tool_started", {"tool": name, "args": args, "message": f"调用工具: {name}"})

    def _on_tool_completed(self, source, event):
        name = getattr(event, "tool_name", None) or getattr(event, "name", "") or ""
        out = str(getattr(event, "tool_output", None) or getattr(event, "output", ""))[:500]
        self._emit("tool_completed", {"tool": name, "result": out, "message": f"工具完成: {name}"})

    def _on_tool_error(self, source, event):
        name = getattr(event, "tool_name", None) or getattr(event, "name", "") or ""
        self._emit("tool_error", {
            "tool": name,
            "error": str(getattr(event, "error", event)),
            "message": "工具执行错误"
        })

    def _on_llm_started(self, source, event):
        self._emit("thinking", {"message": "Agent 正在思考..."})

    def _on_llm_completed(self, source, event):
        self._emit("thought", {
            "content": str(getattr(event, "response", ""))[:1000],
            "message": "Agent 思考完成"
        })

    def _on_llm_chunk(self, source, event):
        chunk = str(getattr(event, "chunk", None) or getattr(event, "content", ""))
        if chunk:
            self._emit("llm_chunk", {"chunk": chunk})

    def _on_agent_started(self, source, event):
        role = ""
        if hasattr(event, "agent") and hasattr(event.agent, "role"):
            role = event.agent.role
        self._emit("agent_started", {"agent": role, "message": "Agent 开始执行"})

    def _on_agent_completed(self, source, event):
        role = ""
        if hasattr(event, "agent") and hasattr(event.agent, "role"):
            role = event.agent.role
        self._emit("agent_completed", {
            "agent": role,
            "output": str(getattr(event, "output", ""))[:1000],
            "message": "Agent 执行完成"
        })


# ============================================================================
# 后台线程：运行 Crew 并把事件推入队列
# ============================================================================

def _run_crew_in_thread(payload: CodePayload, queue: Queue) -> None:
    """在独立线程中执行 Crew，将过程事件和最终结果推入 queue。"""
    from evaluate_code.tools.evaluate_tools import (
        register_tool_callback, _agent_memory
    )

    # 工具事件回调 → 推入队列
    def _tool_cb(event_type: str, tool_name: str, data: dict):
        if event_type == "call":
            queue.put({"event": "tool_started", "data": {
                "tool": tool_name,
                "args": str(data.get("args", {}))[:200],
                "message": f"调用工具: {tool_name}"
            }})
        elif event_type == "result":
            queue.put({"event": "tool_completed", "data": {
                "tool": tool_name,
                "result": str(data.get("result", ""))[:500],
                "success": data.get("success", True),
                "message": f"工具完成: {tool_name}"
            }})
        elif event_type == "error":
            queue.put({"event": "tool_error", "data": {
                "tool": tool_name,
                "error": str(data.get("error", "")),
                "message": f"工具错误: {tool_name}"
            }})

    # 注册工具事件回调
    try:
        from evaluate_code.tools.evaluate_tools import register_tool_callback
        register_tool_callback(_tool_cb)
    except Exception:
        pass

    try:
        # 装载 crewAI 事件处理器
        _handler = StreamingEventHandler(queue)

        # 推送开始事件
        queue.put({"event": "flow_started", "data": {
            "message": "代码评估流程开始",
            "remote_folder": payload.remote_folder,
            "parts_present": [
                k for k in ("source_code", "extension_code", "setup_code", "ut_code")
                if getattr(payload, k) is not None
            ],
        }})

        # 运行 Crew
        from evaluate_code.crews.evaluate_crew import EvaluateCodeCrew
        result = EvaluateCodeCrew().run(payload)

        # 推送最终结果
        queue.put({"event": "completed", "data": {
            "status":              result.get("status"),
            "report":              result.get("report"),
            "performance_metrics": result.get("performance_metrics", {}),
            "message": "评估完成",
        }})

    except Exception as e:
        queue.put({"event": "error", "data": {"error": str(e), "message": "执行出错"}})

    finally:
        try:
            from evaluate_code.tools.evaluate_tools import unregister_tool_callback
            unregister_tool_callback(_tool_cb)
        except Exception:
            pass
        # 推送结束标记
        queue.put(None)


# ============================================================================
# SSE 异步生成器
# ============================================================================

async def _sse_generator(queue: Queue) -> AsyncGenerator[str, None]:
    while True:
        await asyncio.sleep(0.05)
        while True:
            try:
                item = queue.get_nowait()
            except Empty:
                break
            if item is None:
                yield f"event: done\ndata: {json.dumps({'message': 'Stream ended'}, ensure_ascii=False)}\n\n"
                return
            etype = item.get("event", "message")
            edata = json.dumps(item.get("data", {}), ensure_ascii=False)
            yield f"event: {etype}\ndata: {edata}\n\n"


# ============================================================================
# 接口定义
# ============================================================================

@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.post("/evaluate")
async def evaluate(req: EvaluateRequest):
    """
    同步代码评估接口。
    等待 Agent 执行完毕后一次性返回完整结果。

    适合：脚本调用、批量任务、不需要实时进度的场景。
    """
    payload = req.to_payload()
    try:
        payload.validate()
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    from evaluate_code.crews.evaluate_crew import EvaluateCodeCrew
    result = EvaluateCodeCrew().run(payload)

    return {
        "status":              result.get("status"),
        "report":              result.get("report"),
        "performance_metrics": result.get("performance_metrics", {}),
    }


@app.post("/evaluate/stream")
async def evaluate_stream(req: EvaluateRequest):
    """
    流式代码评估接口（Server-Sent Events）。
    实时推送 Agent 执行过程中的每个事件，最终推送完整报告。

    适合：前端实时展示进度、长时间运行的评估任务。

    SSE 事件类型：
      flow_started    - 评估开始，含载体概要
      agent_started   - Agent 开始执行
      thinking        - Agent 正在思考（LLM 调用中）
      llm_chunk       - LLM 流式输出 chunk
      tool_started    - 工具调用开始
      tool_completed  - 工具调用完成
      tool_error      - 工具调用出错
      task_started    - 任务开始
      task_completed  - 任务完成
      completed       - 最终结果（status / report / performance_metrics）
      error           - 执行出错
      done            - 流结束标记

    Python 客户端示例：
      import requests
      with requests.post(
          "http://localhost:8001/evaluate/stream",
          json={
              "remote_folder": "/tmp/kernel",
              "source_code": "...",
              "ut_code": "...",
          },
          stream=True,
          headers={"Accept": "text/event-stream"},
      ) as resp:
          for line in resp.iter_lines():
              if line:
                  print(line.decode())
    """
    payload = req.to_payload()
    try:
        payload.validate()
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    queue: Queue = Queue()

    # 在后台线程中运行 Crew
    thread = Thread(target=_run_crew_in_thread, args=(payload, queue), daemon=True)
    thread.start()

    return StreamingResponse(
        _sse_generator(queue),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ============================================================================
# 直接运行
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8001,
        reload=False,
    )
