"""
Evaluate Code Crew - 确定性 Python 流水线

接收结构化 Kernel 代码载体（CodePayload），通过确定性流水线完成：
  1. 代码写入远端目录（source_code / extension_code / setup_code / ut_code）
  2. 编译（失败则调用 LLM 修复，最多 MAX_FIX_ATTEMPTS 次）
  3. 单元测试（失败则调用 LLM 修复，最多 MAX_FIX_ATTEMPTS 次）
  4. 性能 Benchmark（无脚本时让 LLM 生成再运行）
  5. 返回结构化性能数据

设计原则：
  - 编译/测试/bench 流程由 Python 代码直接驱动，不依赖 LLM 决策
  - LLM 仅在出现错误时被调用，且每次只处理一个专注任务（分析+修复）
  - 保留 @agent/@task/@crew 装饰器以维持 CrewAI 导入兼容性，但 run() 不使用它们
"""
import sys
import os
import re
import json
from typing import Any, Dict, List, Optional, Tuple

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if root_path not in sys.path:
    sys.path.append(root_path)

# ============================================================================
# 代理管理：内网 LLM API 不走代理
# ============================================================================
LLM_API_HOST = "10.54.34.78"


def setup_proxy_for_llm():
    """确保内网 LLM API 地址不走代理"""
    no_proxy = os.environ.get("no_proxy", "") or os.environ.get("NO_PROXY", "")
    no_proxy_list = [x.strip() for x in no_proxy.split(",") if x.strip()]
    for addr in (LLM_API_HOST, "localhost", "127.0.0.1"):
        if addr not in no_proxy_list:
            no_proxy_list.append(addr)
    new_no_proxy = ",".join(no_proxy_list)
    os.environ["no_proxy"] = new_no_proxy
    os.environ["NO_PROXY"] = new_no_proxy


setup_proxy_for_llm()

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from evaluate_code.tools.chatopenai import CrewAICustomLLM, strip_model_special_tokens
from evaluate_code.tools.evaluate_tools import (
    ALL_EVALUATE_TOOLS,
    _agent_memory,
    MAX_FIX_ATTEMPTS,
    write_code_payload as _write_code_payload_tool,
    compile_code as _compile_code_tool,
    run_unit_tests as _run_unit_tests_tool,
    analyze_test_failure as _analyze_test_failure_tool,
    apply_code_fix as _apply_code_fix_tool,
    generate_bench_script as _generate_bench_script_tool,
    run_performance_benchmark as _run_performance_benchmark_tool,
    run_perf_stat as _run_perf_stat_tool,
    get_environment_info as _get_environment_info_tool,
    store_final_report as _store_final_report_tool,
)
from evaluate_code.utils.payload import CodePayload

# crewai @tool objects are not directly callable — extract the underlying Python functions
write_code_payload = _write_code_payload_tool.func
compile_code = _compile_code_tool.func
run_unit_tests = _run_unit_tests_tool.func
analyze_test_failure = _analyze_test_failure_tool.func
apply_code_fix = _apply_code_fix_tool.func
generate_bench_script = _generate_bench_script_tool.func
run_performance_benchmark = _run_performance_benchmark_tool.func
run_perf_stat = _run_perf_stat_tool.func
get_environment_info = _get_environment_info_tool.func
store_final_report = _store_final_report_tool.func


@CrewBase
class EvaluateCodeCrew:
    """
    Evaluate Code Crew

    使用确定性 Python 流水线驱动 compile → UT → bench 各阶段，
    仅在出现错误时调用 LLM 进行代码修复。
    """
    agents_config = "../config/evaluate_agents.yaml"
    tasks_config = "../config/evaluate_tasks.yaml"

    llm = CrewAICustomLLM(
        model="local-model",
        base_url=f"http://{LLM_API_HOST}:30000/v1",
        api_key="empty",
        temperature=0.2,   # 代码修复场景用低温度，确保输出确定
        verbose=True,
        stream=True,
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    # ------------------------------------------------------------------
    # CrewAI 兼容结构（保留以避免破坏 api_server.py 等处的导入）
    # ------------------------------------------------------------------

    @agent
    def evaluate_code_agent(self) -> Agent:
        """代码评估 Agent（兼容性保留，run() 流水线不使用此 agent）"""
        return Agent(
            config=self.agents_config["evaluate_code_agent"],
            tools=ALL_EVALUATE_TOOLS,
            llm=self.llm,
            verbose=True,
            allow_delegation=False,
        )

    @task
    def evaluate_code_task(self) -> Task:
        """代码评估任务（兼容性保留）"""
        return Task(
            config=self.tasks_config["evaluate_code_task"],
            agent=self.evaluate_code_agent(),
        )

    @crew
    def crew(self) -> Crew:
        """Evaluate Crew（兼容性保留）"""
        return Crew(
            agents=[self.evaluate_code_agent()],
            tasks=[self.evaluate_code_task()],
            process=Process.sequential,
            verbose=True,
        )

    # ------------------------------------------------------------------
    # 公开入口：确定性流水线
    # ------------------------------------------------------------------

    def run(self, payload: "CodePayload") -> dict:
        """
        执行代码评估流水线，返回结构化评测结果。

        流程：
          1. 写入代码文件
          2. 编译（最多 MAX_FIX_ATTEMPTS 次 LLM 修复）
          3. 单元测试（最多 MAX_FIX_ATTEMPTS 次 LLM 修复）
          4. 性能 Benchmark（自动生成 bench 脚本）

        返回格式：
          {
            "result": str,               # 摘要文本
            "report": dict,              # 完整结构化报告
            "status": str,               # success / compile_failed / ut_failed / write_failed
            "performance_metrics": dict, # 直接提取的性能指标
          }
        """
        payload.validate()
        self._load_payload_to_context(payload)
        self._reset_state()
        remote_folder = payload.remote_folder

        # ── 步骤 0：获取环境信息（仅日志用途）────────────────────────────
        try:
            env_info = json.loads(get_environment_info())
            print(f"\n[Pipeline] Python={sys.version.split()[0]}  cwd={env_info.get('cwd')}")
        except Exception:
            pass

        # ── 步骤 1：写入所有代码文件 ────────────────────────────────────
        print(f"\n[Pipeline] === 步骤 1: 写入代码文件 → {remote_folder} ===")
        write_result = json.loads(write_code_payload(remote_folder))
        if not write_result.get("success"):
            report = self._make_report(
                "write_failed",
                error=write_result.get("error", "写入代码文件失败"),
            )
            return self._wrap_report(report)
        print(f"[Pipeline] 已写入 {len(write_result.get('written_files', []))} 个文件")

        # ── 步骤 2：编译（带 LLM 修复重试）──────────────────────────────
        print(f"\n[Pipeline] === 步骤 2: 编译 ===")
        compile_result, compile_attempts = self._compile_with_retry(remote_folder, payload)
        if not compile_result.get("success"):
            report = self._make_report(
                "compile_failed",
                compile={
                    "success": False,
                    "attempts": compile_attempts,
                    "command": compile_result.get("command"),
                    "error": (
                        compile_result.get("error_summary")
                        or compile_result.get("stderr", "")
                    )[:1500],
                },
            )
            return self._wrap_report(report)
        print(f"[Pipeline] 编译成功（共尝试 {compile_attempts} 次）")

        # ── 步骤 3：单元测试（带 LLM 修复重试）──────────────────────────
        print(f"\n[Pipeline] === 步骤 3: 单元测试 ===")
        ut_info: Optional[Dict[str, Any]] = None
        if payload.ut_code:
            ut_result, ut_attempts = self._ut_with_retry(remote_folder, payload)
            if not ut_result.get("success"):
                report = self._make_report(
                    "ut_failed",
                    compile={
                        "success": True,
                        "attempts": compile_attempts,
                        "command": compile_result.get("command"),
                    },
                    unit_tests={
                        "success": False,
                        "attempts": ut_attempts,
                        "passed": ut_result.get("passed", 0),
                        "failed": ut_result.get("failed", 0) + ut_result.get("errors", 0),
                        "error": ut_result.get("failure_summary", "")[:1500],
                    },
                )
                return self._wrap_report(report)
            ut_info = {
                "success": True,
                "attempts": ut_attempts,
                "passed": ut_result.get("passed", 0),
                "failed": 0,
            }
            print(f"[Pipeline] 单元测试通过（共尝试 {ut_attempts} 次，passed={ut_info['passed']}）")
        else:
            print("[Pipeline] 无 ut_code，跳过单元测试")

        # ── 步骤 4：性能 Benchmark ────────────────────────────────────
        print(f"\n[Pipeline] === 步骤 4: 性能 Benchmark ===")
        bench_info = self._run_benchmark_with_fallback(remote_folder, payload)
        metrics_keys = list(bench_info.get("metrics", {}).keys())
        print(f"[Pipeline] Benchmark: success={bench_info.get('success')}, metrics={metrics_keys}")

        # ── 步骤 5：perf stat 硬件性能计数器（可选，perf 不可用时跳过）────
        print(f"\n[Pipeline] === 步骤 5: perf stat ===")
        perf_stat_info = self._run_perf_stat_step(remote_folder)
        if perf_stat_info.get("perf_available"):
            bench_info["metrics"].update(perf_stat_info.get("metrics", {}))
            bench_info["perf_interpretation"] = perf_stat_info.get("interpretation", [])

        # ── 步骤 6：生成性能分析摘要 ─────────────────────────────────
        analysis = self._interpret_metrics(bench_info.get("metrics", {}))
        print(f"[Pipeline] 性能分析: {len(analysis)} 条诊断")

        # ── 构建并存储最终报告 ────────────────────────────────────────
        report = self._make_report(
            "success",
            compile={
                "success": True,
                "attempts": compile_attempts,
                "command": compile_result.get("command"),
            },
            unit_tests=ut_info,
            performance=bench_info,
            analysis=analysis,
        )
        store_final_report(json.dumps(report))
        return self._wrap_report(report)

    # ------------------------------------------------------------------
    # 内部：编译重试循环
    # ------------------------------------------------------------------

    def _compile_with_retry(
        self, remote_folder: str, payload: "CodePayload"
    ) -> Tuple[dict, int]:
        """
        运行编译，失败时让 LLM 分析错误并应用修复，最多重试 MAX_FIX_ATTEMPTS 次。
        返回: (compile_result_dict, total_attempts)
        """
        result: dict = {}
        for attempt in range(MAX_FIX_ATTEMPTS + 1):
            result = json.loads(compile_code(remote_folder, payload.build_command))
            if result.get("success"):
                return result, attempt + 1
            if attempt >= MAX_FIX_ATTEMPTS:
                break

            print(f"[Pipeline] 编译失败（第 {attempt + 1} 次），调用 LLM 修复...")
            fixes = self._llm_fix_compile_error(result, remote_folder)
            if not fixes:
                print("[Pipeline] LLM 未能提供有效修复，停止重试")
                break
            for file_path, fixed_code in fixes.items():
                apply_code_fix(file_path, fixed_code)
                print(f"[Pipeline]   ↳ 已修复: {os.path.basename(file_path)}")

        return result, MAX_FIX_ATTEMPTS + 1

    # ------------------------------------------------------------------
    # 内部：单元测试重试循环
    # ------------------------------------------------------------------

    def _ut_with_retry(
        self, remote_folder: str, payload: "CodePayload"
    ) -> Tuple[dict, int]:
        """
        运行单元测试，失败时分析原因并通过 LLM 修复，最多重试 MAX_FIX_ATTEMPTS 次。
        返回: (ut_result_dict, total_attempts)
        """
        result: dict = {}
        for attempt in range(MAX_FIX_ATTEMPTS + 1):
            result = json.loads(run_unit_tests(remote_folder, payload.test_command))
            if result.get("success"):
                return result, attempt + 1
            if attempt >= MAX_FIX_ATTEMPTS:
                break

            print(f"[Pipeline] 单元测试失败（第 {attempt + 1} 次），分析错误...")
            combined_output = (
                result.get("stdout", "") + result.get("stderr", "")
            )
            analysis = json.loads(analyze_test_failure(
                test_output=combined_output,
                source_filename=payload.source_filename or "kernel.py",
                ut_filename=payload.ut_filename or "test_kernel.py",
            ))
            fix_priority = analysis.get("fix_priority", "investigate")
            print(
                f"[Pipeline]   诊断: fix_priority={fix_priority}  "
                f"{analysis.get('overall_recommendation', '')[:80]}"
            )

            # ImportError → 重新编译，不需要 LLM
            if fix_priority == "recompile":
                print("[Pipeline]   → 重新编译...")
                recompile = json.loads(compile_code(remote_folder, payload.build_command))
                if not recompile.get("success"):
                    print("[Pipeline]   重新编译失败，停止 UT 重试")
                    break
                continue

            # LLM 修复
            fixes = self._llm_fix_ut_error(result, analysis, remote_folder, payload)
            if not fixes:
                print("[Pipeline]   LLM 未能提供有效修复，停止重试")
                break

            needs_recompile = False
            ut_filename = os.path.basename(payload.ut_filename or "test_kernel.py")
            for file_path, fixed_code in fixes.items():
                apply_code_fix(file_path, fixed_code)
                print(f"[Pipeline]   ↳ 已修复: {os.path.basename(file_path)}")
                if not file_path.endswith(ut_filename):
                    needs_recompile = True

            if needs_recompile:
                print("[Pipeline]   → source_code 已修复，重新编译...")
                recompile = json.loads(compile_code(remote_folder, payload.build_command))
                if not recompile.get("success"):
                    print("[Pipeline]   重新编译失败，停止 UT 重试")
                    break

        return result, MAX_FIX_ATTEMPTS + 1

    # ------------------------------------------------------------------
    # 内部：Benchmark 流程（含自动生成 bench 脚本）
    # ------------------------------------------------------------------

    def _run_benchmark_with_fallback(
        self, remote_folder: str, payload: "CodePayload"
    ) -> dict:
        """
        运行 benchmark。
        - 若找到脚本且成功 → 直接返回指标
        - 若未找到脚本，或找到脚本但失败 → LLM 生成/修复，最多重试 2 次（共 3 次）
        返回: {success, metrics, error}
        """
        bench_result = json.loads(
            run_performance_benchmark(remote_folder, bench_command=payload.bench_command)
        )

        # 找到了脚本且成功 → 直接返回
        if bench_result.get("success") and not bench_result.get("bench_not_found"):
            return {
                "success": True,
                "metrics": bench_result.get("metrics", {}),
                "error": None,
            }

        # 收集初始错误（若有脚本但失败）
        if bench_result.get("bench_not_found"):
            prev_error: Optional[str] = None
            print("[Pipeline] 未找到 bench 脚本，调用 LLM 生成...")
        else:
            prev_error = (
                bench_result.get("stderr", "") + bench_result.get("stdout", "")
            )[-1000:].strip()
            print(f"[Pipeline] bench 脚本运行失败，调用 LLM 修复... ({prev_error[:80]})")

        # LLM 生成/修复循环（最多 3 次）
        for attempt in range(3):
            bench_params = self._llm_generate_bench_params(
                remote_folder, payload, prev_error=prev_error
            )
            if not bench_params:
                print("[Pipeline] LLM 未能生成 bench 参数，跳过 benchmark")
                break

            generate_bench_script(
                remote_folder=remote_folder,
                bench_init_code=bench_params["bench_init_code"],
                bench_call=bench_params["bench_call"],
                warmup_runs=bench_params.get("warmup_runs", 20),
                bench_runs=bench_params.get("bench_runs", 200),
                num_bytes=bench_params.get("num_bytes", 0),
                elem_count=bench_params.get("elem_count", 0),
            )
            bench_result = json.loads(run_performance_benchmark(remote_folder))
            print(
                f"[Pipeline] LLM bench 脚本运行 (尝试{attempt+1}): "
                f"success={bench_result.get('success')}  "
                f"num_bytes={bench_params.get('num_bytes',0)}  "
                f"elem_count={bench_params.get('elem_count',0)}"
            )
            if bench_result.get("success"):
                return {
                    "success": True,
                    "metrics": bench_result.get("metrics", {}),
                    "error": None,
                }
            prev_error = (
                bench_result.get("stderr", "") + bench_result.get("stdout", "")
            )[-1000:].strip()
            if not prev_error:
                break

        return {
            "success": False,
            "metrics": {},
            "error": prev_error or "Benchmark failed after LLM retries",
        }

    # ------------------------------------------------------------------
    # 内部：perf stat 硬件计数器
    # ------------------------------------------------------------------

    def _run_perf_stat_step(self, remote_folder: str) -> dict:
        """
        尝试运行 perf stat。
        - 若 perf 不可用（容器/虚拟机环境），静默跳过，返回 {perf_available: False}
        - 若可用，返回 {perf_available: True, metrics, interpretation}
        """
        try:
            result = json.loads(run_perf_stat(remote_folder))
        except Exception as e:
            print(f"[Pipeline] perf stat 异常: {e}")
            return {"perf_available": False}

        if not result.get("perf_available", True):
            print("[Pipeline] perf 不可用，跳过硬件计数器")
            return {"perf_available": False}

        metrics = result.get("metrics", {})
        interpretation = result.get("interpretation", [])
        profiler = result.get("profiler", "unknown")
        note = result.get("note", "")
        print(f"[Pipeline] perf stat 完成 (profiler={profiler}): {list(metrics.keys())}")
        if note:
            print(f"[Pipeline]   注: {note}")
        if interpretation:
            for line in interpretation:
                print(f"[Pipeline]   → {line}")
        return {
            "perf_available": True,
            "profiler": profiler,
            "metrics": metrics,
            "interpretation": interpretation,
        }

    # ------------------------------------------------------------------
    # 内部：性能指标解读
    # ------------------------------------------------------------------

    def _interpret_metrics(self, metrics: dict) -> List[str]:
        """
        根据采集到的所有性能指标生成文字诊断列表，供报告消费方直接展示。
        覆盖维度：延迟稳定性、内存带宽、吞吐量、内存分配、OS 抢占、计算效率。
        """
        diag: List[str] = []
        m = metrics  # shorthand

        # ── 延迟稳定性 ─────────────────────────────────────────────────
        cv = m.get("cv_pct")
        if cv is not None:
            if cv > 15:
                diag.append(
                    f"⚠ cv_pct={cv:.1f}% 过高（>15%）→ 测量噪声大，可能有内存分配抖动或 OS 抢占"
                )
            elif cv > 10:
                diag.append(
                    f"! cv_pct={cv:.1f}%（>10%）→ 存在测量抖动，建议增加 warmup 次数或绑核"
                )
            else:
                diag.append(f"✓ cv_pct={cv:.1f}%（<10%）→ 测量稳定")

        # ── OS 抢占 ────────────────────────────────────────────────────
        ctx = m.get("involuntary_ctx_switches")
        if ctx is not None and ctx > 5:
            diag.append(
                f"! involuntary_ctx_switches={int(ctx)} → OS 频繁抢占，是延迟抖动的来源"
            )

        # ── 内存分配（page faults）────────────────────────────────────
        minor = m.get("minor_page_faults")
        major = m.get("major_page_faults")
        if minor is not None and minor > 100:
            diag.append(
                f"! minor_page_faults={int(minor)} 偏高 → bench 循环内有意外内存分配（临时 buffer 未复用）"
            )
        if major is not None and major > 0:
            diag.append(
                f"⚠ major_page_faults={int(major)} > 0 → 触及磁盘 I/O，数据集过大或内存不足"
            )

        # ── 内存带宽 ───────────────────────────────────────────────────
        bw = m.get("bandwidth_gb_s")
        if bw is not None:
            diag.append(f"✓ bandwidth_gb_s={bw:.2f} GB/s")

        # ── 算术强度 & Roofline ────────────────────────────────────────
        ai = m.get("arithmetic_intensity_flops_per_byte")
        if ai is not None:
            # 典型 CPU ridge point ≈ 10~30 FLOP/byte（取决于 SIMD / cache 带宽）
            ridge = 15.0
            if ai < ridge:
                diag.append(
                    f"! arithmetic_intensity={ai:.2f} FLOP/byte < ridge({ridge}) → memory-bound"
                    "，优化方向：减少内存访问量、提高数据复用、tiling"
                )
            else:
                diag.append(
                    f"✓ arithmetic_intensity={ai:.2f} FLOP/byte ≥ ridge({ridge}) → compute-bound"
                    "，优化方向：SIMD 向量化、循环展开"
                )

        # ── 计算吞吐 ───────────────────────────────────────────────────
        gflops = m.get("gflops_per_sec")
        if gflops is not None:
            diag.append(f"✓ gflops_per_sec={gflops:.3f}")

        # ── 元素处理速率 ────────────────────────────────────────────────
        eps = m.get("elements_per_sec")
        if eps is not None:
            diag.append(f"✓ elements_per_sec={eps:.2e}")

        # ── 吞吐量 ─────────────────────────────────────────────────────
        cps = m.get("calls_per_sec")
        if cps is not None:
            diag.append(f"✓ calls_per_sec={cps:.0f}")

        # ── 硬件计数器（来自 perf stat）───────────────────────────────
        llc_miss = m.get("cache_miss_rate_pct")
        if llc_miss is not None:
            if llc_miss > 20:
                diag.append(
                    f"⚠ LLC miss={llc_miss:.1f}% 偏高 → 数据频繁访问 DRAM，memory-bound 强信号"
                )
            elif llc_miss > 5:
                diag.append(f"! LLC miss={llc_miss:.1f}% 中等 → 存在 cache 压力")
            else:
                diag.append(f"✓ LLC miss={llc_miss:.1f}% 良好")

        l1_miss = m.get("l1_cache_miss_rate_pct")
        if l1_miss is not None and l1_miss > 5:
            diag.append(f"! L1 miss={l1_miss:.1f}% 偏高 → 数据局部性差")

        ipc = m.get("ipc")
        if ipc is not None:
            if ipc < 0.5:
                diag.append(
                    f"⚠ IPC={ipc:.2f} 极低 → pipeline 严重 stall（load-store 依赖或 cache miss）"
                )
            elif ipc < 1.5:
                diag.append(f"! IPC={ipc:.2f} 偏低 → 存在 pipeline 停顿")
            else:
                diag.append(f"✓ IPC={ipc:.2f} 良好")

        branch_miss = m.get("branch_miss_rate_pct")
        if branch_miss is not None and branch_miss > 5:
            diag.append(
                f"! branch_miss={branch_miss:.1f}% 偏高 → 考虑 branchless 写法"
            )

        tlb_miss = m.get("tlb_miss_rate_pct")
        if tlb_miss is not None and tlb_miss > 2:
            diag.append(
                f"! tlb_miss={tlb_miss:.1f}% 偏高 → 访存模式随机，考虑数据局部性优化或 hugepages"
            )

        return diag

    # ------------------------------------------------------------------
    # LLM 调用：修复编译错误
    # ------------------------------------------------------------------

    def _llm_fix_compile_error(
        self, compile_result: dict, remote_folder: str
    ) -> Optional[Dict[str, str]]:
        """
        给 LLM 提供编译错误 + 源文件，要求返回修复后的文件内容。
        返回: {absolute_file_path: fixed_code_content} 或 None
        """
        error = (
            compile_result.get("error_summary")
            or compile_result.get("stderr", "")
        )
        if not error:
            return None

        source_content = self._read_all_source_files(remote_folder)

        prompt = (
            "You are a C++/Python code repair expert. A compilation error occurred.\n\n"
            f"Compile error:\n{error[:2000]}\n\n"
            f"Source files in the project:\n{source_content[:4000]}\n\n"
            "Instructions:\n"
            "1. Identify which file(s) need to be fixed.\n"
            "2. Return ONLY the complete fixed file content in this exact format:\n\n"
            "FILE: <filename>\n"
            "```\n"
            "<complete fixed file content>\n"
            "```\n\n"
            "Do not explain. Return only the FILE blocks."
        )

        response = self.llm.call([{"role": "user", "content": prompt}])
        if isinstance(response, str):
            response = strip_model_special_tokens(response)
        return self._parse_llm_fix_response(response, remote_folder)

    # ------------------------------------------------------------------
    # LLM 调用：修复 UT 错误
    # ------------------------------------------------------------------

    def _llm_fix_ut_error(
        self,
        ut_result: dict,
        analysis: dict,
        remote_folder: str,
        payload: "CodePayload",
    ) -> Optional[Dict[str, str]]:
        """
        给 LLM 提供 UT 失败输出 + 分析结论 + 源文件，要求返回修复后的文件。
        返回: {absolute_file_path: fixed_code_content} 或 None
        """
        failure_summary = (
            ut_result.get("failure_summary")
            or ut_result.get("stdout", "")
        )[-2000:]
        fix_priority = analysis.get("fix_priority", "investigate")
        recommendation = analysis.get("overall_recommendation", "")

        source_content = self._read_all_source_files(remote_folder)
        target = "unit test code" if fix_priority == "ut_code" else "kernel/source code"

        prompt = (
            "You are a C++/Python code repair expert. Unit tests are failing.\n\n"
            f"Test failure output:\n{failure_summary}\n\n"
            f"Analysis: {recommendation}\n"
            f"Fix priority: {fix_priority} -> fix the {target}\n\n"
            f"Source files in the project:\n{source_content[:4000]}\n\n"
            "Instructions:\n"
            f"1. Fix the {target} to make the tests pass.\n"
            "2. Return ONLY the complete fixed file content in this exact format:\n\n"
            "FILE: <filename>\n"
            "```\n"
            "<complete fixed file content>\n"
            "```\n\n"
            "Do not explain. Return only the FILE blocks."
        )

        response = self.llm.call([{"role": "user", "content": prompt}])
        if isinstance(response, str):
            response = strip_model_special_tokens(response)
        return self._parse_llm_fix_response(response, remote_folder)

    # ------------------------------------------------------------------
    # LLM 调用：生成 bench 脚本参数
    # ------------------------------------------------------------------

    def _llm_generate_bench_params(
        self, remote_folder: str, payload: "CodePayload",
        prev_error: Optional[str] = None,
    ) -> Optional[dict]:
        """
        根据 source_code 和 ut_code 推断 bench_init_code 和 bench_call。
        若 prev_error 不为 None，则把上次运行的错误一并交给 LLM 修复。
        返回: {bench_init_code, bench_call, warmup_runs, bench_runs} 或 None
        """
        source_code = _agent_memory.get("source_code", "")
        ut_code = _agent_memory.get("ut_code", "")

        error_section = (
            f"\nThe previous benchmark script failed with this error:\n{prev_error}\n"
            "Fix the bench_init_code / bench_call to avoid this error.\n"
            if prev_error else ""
        )

        prompt = (
            "You are a Python performance benchmark expert.\n\n"
            f"Kernel source code:\n{source_code[:3000]}\n\n"
            f"Unit test code (shows how to call the kernel):\n{ut_code[:2000]}\n"
            f"{error_section}\n"
            "Generate a minimal Python benchmark for this kernel.\n"
            "Return ONLY these four blocks (all required):\n\n"
            "BENCH_INIT:\n"
            "<Python code to import the kernel module and create test inputs>\n\n"
            "BENCH_CALL:\n"
            "<Single expression that calls the kernel once, e.g.: result = my_func(a, b)>\n\n"
            "BENCH_BYTES:\n"
            "<Integer: total bytes read+written per call = sum of nbytes of all input and output tensors.\n"
            " For integer-only kernels with no float math, set this to the total tensor bytes.\n"
            " Example: 4096*4 + 4096*4 + 4096*4 = 49152>\n\n"
            "BENCH_ELEM_COUNT:\n"
            "<Integer: number of elements produced/processed per call, e.g. output tensor numel()>\n\n"
            "Rules:\n"
            "- Do NOT use numpy.random.choice with replace=False if sample size > population.\n"
            "- Use torch.randint instead of np.random.choice for integer sampling.\n"
            "- The BENCH_INIT block must set up all inputs needed by BENCH_CALL.\n"
            "- The BENCH_CALL block must be a single callable expression.\n"
            "- BENCH_BYTES and BENCH_ELEM_COUNT must be plain integer expressions (no code, no variables)."
        )

        response = self.llm.call([{"role": "user", "content": prompt}])
        if isinstance(response, str):
            response = strip_model_special_tokens(response)
        return self._parse_llm_bench_params(response)

    # ------------------------------------------------------------------
    # 响应解析
    # ------------------------------------------------------------------

    def _parse_llm_fix_response(
        self, response: str, remote_folder: str
    ) -> Optional[Dict[str, str]]:
        """
        解析 LLM 返回的 FILE: <name>\\n```\\n<code>\\n``` 格式。
        返回: {absolute_file_path: code_content} 或 None（无有效块时）
        """
        if not response:
            return None
        fixes: Dict[str, str] = {}
        # 匹配 FILE: <filename>\n```(lang)?\n<code>\n```
        pattern = r'FILE:\s*(\S+)\s*\n```(?:\w+)?\n(.*?)```'
        for m in re.finditer(pattern, response, re.DOTALL):
            filename = m.group(1).strip()
            code = m.group(2).strip()
            if code and filename:
                # 只取文件名部分，拼接到 remote_folder
                file_path = os.path.join(remote_folder, os.path.basename(filename))
                fixes[file_path] = code
        return fixes if fixes else None

    def _parse_llm_bench_params(self, response: str) -> Optional[dict]:
        """
        解析 LLM 返回的 BENCH_INIT / BENCH_CALL / BENCH_BYTES / BENCH_ELEM_COUNT 块。
        支持有无 code fence 两种格式。
        返回: {bench_init_code, bench_call, num_bytes, elem_count, warmup_runs, bench_runs} 或 None
        """
        if not response:
            return None

        def _extract_block(label: str, stop_labels) -> Optional[str]:
            """提取 LABEL: 到下一个 LABEL: 或文件末尾之间的内容，支持有无 code fence。"""
            # 方式 1：有 code fence
            m = re.search(
                label + r'\s*:\s*[\r\n]+\s*```(?:python)?\s*[\r\n]+(.*?)```',
                response, re.DOTALL | re.IGNORECASE,
            )
            if m:
                return m.group(1).strip()
            # 方式 2：无 code fence — 到下一个标签或末尾
            stop_pat = '|'.join(re.escape(s) + r'\s*:' for s in stop_labels)
            m = re.search(
                label + r'\s*:\s*[\r\n]+(.*?)(?=' + stop_pat + r'|\Z)',
                response, re.DOTALL | re.IGNORECASE,
            )
            if m:
                text = m.group(1).strip()
                # 去掉可能残留的 code fence
                text = re.sub(r'^```(?:\w+)?\s*', '', text)
                text = re.sub(r'\s*```\s*$', '', text).strip()
                return text or None
            return None

        bench_init = _extract_block('BENCH_INIT', ['BENCH_CALL', 'BENCH_BYTES', 'BENCH_ELEM_COUNT'])
        bench_call = _extract_block('BENCH_CALL', ['BENCH_INIT', 'BENCH_BYTES', 'BENCH_ELEM_COUNT'])

        if not bench_init or not bench_call:
            return None

        # 解析可选的计算规模估算值（整数表达式）
        def _parse_int_block(label: str) -> int:
            text = _extract_block(label, ['BENCH_INIT', 'BENCH_CALL', 'BENCH_BYTES', 'BENCH_ELEM_COUNT'])
            if not text:
                return 0
            # 取第一个整数或简单算术表达式求值
            try:
                # 只允许数字和基本算术
                safe = re.sub(r'[^0-9+\-*/(). ]', '', text.split('\n')[0])
                return max(0, int(eval(safe))) if safe.strip() else 0  # noqa: S307
            except Exception:
                return 0

        num_bytes  = _parse_int_block('BENCH_BYTES')
        elem_count = _parse_int_block('BENCH_ELEM_COUNT')

        return {
            "bench_init_code": bench_init,
            "bench_call": bench_call,
            "num_bytes": num_bytes,
            "elem_count": elem_count,
            "warmup_runs": 20,
            "bench_runs": 200,
        }

    # ------------------------------------------------------------------
    # 文件读取辅助
    # ------------------------------------------------------------------

    def _read_all_source_files(self, remote_folder: str) -> str:
        """
        读取 remote_folder 中所有源代码文件，以 ### filename\\n<content> 格式拼接返回。
        跳过 .bak 备份文件。
        """
        SOURCE_EXTS = {".py", ".cpp", ".cc", ".cu", ".c", ".h", ".hpp", ".toml"}
        parts: List[str] = []
        try:
            for fname in sorted(os.listdir(remote_folder)):
                ext = os.path.splitext(fname)[1]
                if ext in SOURCE_EXTS and not fname.endswith(".bak"):
                    fpath = os.path.join(remote_folder, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            content = f.read()
                        parts.append(f"### {fname}\n{content}")
                    except Exception:
                        pass
        except Exception:
            pass
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # 报告构建
    # ------------------------------------------------------------------

    def _make_report(
        self,
        status: str,
        compile: Optional[dict] = None,
        unit_tests: Optional[dict] = None,
        performance: Optional[dict] = None,
        analysis: Optional[List[str]] = None,
        error: Optional[str] = None,
    ) -> dict:
        conclusions = {
            "success": "Pipeline completed successfully.",
            "write_failed": f"Failed to write code files: {error}",
            "compile_failed": "Code failed to compile after all fix attempts.",
            "ut_failed": "Unit tests failed after all fix attempts.",
        }
        return {
            "status": status,
            "compile": compile or {"success": False, "error": error},
            "unit_tests": unit_tests,
            "performance": performance or {"success": False, "metrics": {}, "error": None},
            "performance_analysis": analysis or [],
            "conclusion": conclusions.get(status, status),
        }

    def _wrap_report(self, report: dict) -> dict:
        """将内部报告包装为公开 run() 的返回格式，兼容旧调用方。"""
        return {
            "result": report.get("conclusion", ""),
            "report": report,
            "status": report.get("status", "unknown"),
            "performance_metrics": (
                report.get("performance") or {}
            ).get("metrics", {}),
        }

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _load_payload_to_context(self, payload: "CodePayload") -> None:
        """将 CodePayload 的所有字段展开写入 _agent_memory"""
        for key, value in payload.to_context_dict().items():
            _agent_memory[key] = value

    def _reset_state(self) -> None:
        """重置修复计数器和上一轮报告"""
        for phase in ("compile", "ut"):
            _agent_memory.pop(f"fix_attempts_{phase}", None)
        _agent_memory.pop("final_report", None)


# ------------------------------------------------------------------
# 工厂函数：快速调用（无需手动构建 CodePayload）
# ------------------------------------------------------------------

def run_evaluation(
    remote_folder: str,
    source_code: str,
    extension_code: str = None,
    setup_code: str = None,
    ut_code: str = None,
    source_filename: str = "kernel.py",
    extension_filename: str = "extension.py",
    setup_filename: str = "setup.py",
    ut_filename: str = "test_kernel.py",
    build_command: str = None,
    test_command: str = None,
    bench_command: str = None,
    extra: dict = None,
) -> dict:
    """
    快速评估入口（无需手动构建 CodePayload）。

    参数：
      remote_folder   工作目录（必填）
      source_code     核心 Kernel 实现代码（必填）
      extension_code  扩展绑定代码（可选）
      setup_code      构建脚本内容（可选）
      ut_code         单元测试代码（可选）
      source_filename / extension_filename / setup_filename / ut_filename
                      各部分写入的文件名（可选，有默认值）
      build_command / test_command / bench_command
                      命令覆盖（可选，None 则自动探测）
      extra           任意附加配置（预留，可选）

    返回：
      {"result", "report", "status", "performance_metrics"}
    """
    payload = CodePayload(
        remote_folder=remote_folder,
        source_code=source_code,
        extension_code=extension_code,
        setup_code=setup_code,
        ut_code=ut_code,
        source_filename=source_filename,
        extension_filename=extension_filename,
        setup_filename=setup_filename,
        ut_filename=ut_filename,
        build_command=build_command,
        test_command=test_command,
        bench_command=bench_command,
        extra=extra or {},
    )
    crew = EvaluateCodeCrew()
    return crew.run(payload)


# ------------------------------------------------------------------
# 辅助：报告解析（向后兼容）
# ------------------------------------------------------------------

def _parse_report(raw: str) -> dict:
    """尝试将原始报告解析为 dict，失败则返回原始字符串"""
    if isinstance(raw, dict):
        return raw
    try:
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        if m:
            return json.loads(m.group())
    except Exception:
        pass
    return raw
