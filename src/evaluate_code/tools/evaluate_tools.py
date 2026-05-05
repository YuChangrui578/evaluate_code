"""
Evaluate Agent Tools - Agent 可用的所有工具集

工具集功能：
- 结构化代码载体写入（source_code / extension_code / setup_code / ut_code）
- 代码写入远端目录
- 编译代码
- 运行 UT（单元测试）
- 编译/UT 失败自动修复（patch 或整文件替换）
- 性能 Benchmark 获取
- Agent 上下文管理（跨步骤信息传递）
"""
import json
import os
import sys
import subprocess
import shutil
import functools
from datetime import datetime
from typing import Optional, Dict, Any, List, Callable

from crewai.tools import tool

# ============================================================================
# 工具事件系统
# ============================================================================
_tool_event_callbacks: List[Callable[[str, str, Dict], None]] = []


def register_tool_callback(callback: Callable[[str, str, Dict], None]):
    if callback not in _tool_event_callbacks:
        _tool_event_callbacks.append(callback)


def unregister_tool_callback(callback: Callable):
    if callback in _tool_event_callbacks:
        _tool_event_callbacks.remove(callback)


def _emit_tool_event(event_type: str, tool_name: str, data: Dict):
    for callback in _tool_event_callbacks:
        try:
            callback(event_type, tool_name, data)
        except Exception as e:
            print(f"[ToolEvent] Callback error: {e}", file=sys.stderr)


def _default_console_callback(event_type: str, tool_name: str, data: Dict):
    RESET = "\033[0m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    DIM = "\033[2m"
    timestamp = datetime.now().strftime("%H:%M:%S")
    if event_type == "call":
        args_str = ""
        if data.get("args"):
            args = data["args"]
            if isinstance(args, dict):
                parts = [f"{k}={str(v)[:30]}..." if len(str(v)) > 30 else f"{k}={v}"
                         for k, v in list(args.items())[:3]]
                args_str = ", ".join(parts)
            else:
                args_str = str(args)[:50]
        print(f"{DIM}[{timestamp}]{RESET} {CYAN}🔧 调用工具: {tool_name}{RESET}")
        if args_str:
            print(f"   {DIM}参数: {args_str}{RESET}")
    elif event_type == "result":
        success = data.get("success", True)
        result_preview = str(data.get("result", ""))[:100]
        icon = "✓" if success else "✗"
        color = GREEN if success else RED
        print(f"{DIM}[{timestamp}]{RESET} {color}{icon} {tool_name} 完成{RESET}")
        if result_preview:
            print(f"   {DIM}结果: {result_preview}{'...' if len(str(data.get('result', ''))) > 100 else ''}{RESET}")
    elif event_type == "error":
        error = data.get("error", "Unknown error")
        print(f"{DIM}[{timestamp}]{RESET} {RED}✗ {tool_name} 错误: {error}{RESET}")
    sys.stdout.flush()


register_tool_callback(_default_console_callback)


def emit_tool_call(tool_name: str, args: Dict = None):
    _emit_tool_event("call", tool_name, {"args": args or {}})


def emit_tool_result(tool_name: str, result: str, success: bool = True):
    _emit_tool_event("result", tool_name, {"result": result, "success": success})


def emit_tool_error(tool_name: str, error: str):
    _emit_tool_event("error", tool_name, {"error": error})


# ============================================================================
# Agent 上下文管理（跨步骤传递信息）
# ============================================================================
_agent_memory: Dict[str, Any] = {}

# 最大自动修复尝试次数
MAX_FIX_ATTEMPTS = 3

# ============================================================================
# 构建环境常量
# ============================================================================
TORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"


def _get_venv_pip() -> str:
    """
    返回当前 Python 环境对应的 pip 可执行路径。
    优先返回 <venv>/bin/pip；若不存在则回退到 sys.executable -m pip。
    """
    pip_path = os.path.join(os.path.dirname(sys.executable), "pip")
    if os.path.exists(pip_path):
        return pip_path
    return f'"{sys.executable}" -m pip'


def _get_torch_info_from_venv() -> dict:
    """
    从当前运行环境动态检测 torch 版本。
    - 优先 import torch（同进程，已激活 venv）
    - 回退：子进程调用 sys.executable

    返回:
        {"version": "2.9.0+cpu", "is_cpu": True, "error": None}
        或
        {"version": None, "is_cpu": False, "error": "<原因>"}
    """
    try:
        import torch as _torch
        version = _torch.__version__
    except ImportError:
        try:
            r = subprocess.run(
                [sys.executable, "-c", "import torch; print(torch.__version__)"],
                capture_output=True, text=True, timeout=15,
            )
            if r.returncode != 0:
                return {
                    "version": None, "is_cpu": False,
                    "error": f"torch 未安装或不可导入: {r.stderr.strip() or r.stdout.strip()}",
                }
            version = r.stdout.strip()
        except Exception as exc:
            return {"version": None, "is_cpu": False, "error": str(exc)}

    if "+cpu" not in version.lower():
        return {
            "version": version, "is_cpu": False,
            "error": (
                f"检测到非 CPU 版本的 torch: {version}。"
                "当前构建环境仅支持 CPU 版本（如 2.9.0+cpu）。"
            ),
        }
    return {"version": version, "is_cpu": True, "error": None}


def _make_pyproject_toml_content(torch_version: str) -> str:
    """生成包含动态 torch 版本的 pyproject.toml 内容"""
    return (
        '[build-system]\n'
        f'requires = ["setuptools", "wheel", "torch=={torch_version}", "numpy"]\n'
        'build-backend = "setuptools.build_meta"\n'
    )


def _ensure_pyproject_toml(remote_folder: str) -> dict:
    """
    确保 remote_folder 中存在正确的 pyproject.toml。
    - 若已存在则不覆盖，直接返回成功。
    - 若不存在，则动态检测 torch 版本（验证 CPU 变体）并自动生成。

    返回:
        {"success": bool, "torch_version": str|None, "generated": bool, "error": str|None}
    """
    toml_path = os.path.join(remote_folder, "pyproject.toml")
    if os.path.exists(toml_path):
        return {"success": True, "torch_version": None, "generated": False, "error": None}

    torch_info = _get_torch_info_from_venv()
    if not torch_info["is_cpu"]:
        return {
            "success": False, "torch_version": None,
            "generated": False, "error": torch_info["error"],
        }

    content = _make_pyproject_toml_content(torch_info["version"])
    with open(toml_path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return {
        "success": True, "torch_version": torch_info["version"],
        "generated": True, "error": None,
    }


# ============================================================================
# 1. 上下文管理工具
# ============================================================================

@tool("store_context")
def store_context(key: str, value: str) -> str:
    """
    将信息存入 Agent 上下文，供后续步骤读取。
    - key: 上下文 key
    - value: 要存储的字符串值
    返回 JSON: {success, key}
    """
    emit_tool_call("store_context", {"key": key})
    _agent_memory[key] = value
    result = json.dumps({"success": True, "key": key})
    emit_tool_result("store_context", result)
    return result


@tool("retrieve_context")
def retrieve_context(key: str) -> str:
    """
    从 Agent 上下文读取信息。
    - key: 上下文 key
    返回存储的值（字符串），若不存在返回空字符串
    """
    emit_tool_call("retrieve_context", {"key": key})
    value = _agent_memory.get(key, "")
    emit_tool_result("retrieve_context", str(value)[:100])
    return value


@tool("get_fix_attempt_count")
def get_fix_attempt_count(phase: str) -> str:
    """
    获取指定阶段的修复尝试次数。
    - phase: "compile" 或 "ut"
    返回 JSON: {phase, count, max_attempts, can_retry}
    """
    key = f"fix_attempts_{phase}"
    count = int(_agent_memory.get(key, 0))
    return json.dumps({
        "phase": phase,
        "count": count,
        "max_attempts": MAX_FIX_ATTEMPTS,
        "can_retry": count < MAX_FIX_ATTEMPTS
    })


@tool("increment_fix_attempt")
def increment_fix_attempt(phase: str) -> str:
    """
    增加指定阶段的修复尝试次数计数器。
    - phase: "compile" 或 "ut"
    返回 JSON: {phase, count, max_attempts, can_retry}
    """
    key = f"fix_attempts_{phase}"
    count = int(_agent_memory.get(key, 0)) + 1
    _agent_memory[key] = count
    return json.dumps({
        "phase": phase,
        "count": count,
        "max_attempts": MAX_FIX_ATTEMPTS,
        "can_retry": count < MAX_FIX_ATTEMPTS
    })


@tool("reset_fix_attempts")
def reset_fix_attempts(phase: str) -> str:
    """
    重置指定阶段的修复尝试次数。
    - phase: "compile", "ut", 或 "all"（重置所有）
    返回 JSON: {success}
    """
    if phase == "all":
        for p in ("compile", "ut"):
            _agent_memory.pop(f"fix_attempts_{p}", None)
    else:
        _agent_memory.pop(f"fix_attempts_{phase}", None)
    return json.dumps({"success": True, "phase": phase})


# ============================================================================
# 2. 代码写入工具
# ============================================================================

@tool("write_code_to_folder")
def write_code_to_folder(remote_folder: str, filename: str, code_content: str) -> str:
    """
    将代码内容写入远端（本地文件系统）指定目录的文件。
    如果目录不存在则自动创建。
    - remote_folder: 目标目录路径（绝对路径或相对路径）
    - filename: 文件名，如 "kernel.py" 或 "src/ops.cpp"
    - code_content: 代码内容字符串
    返回 JSON: {success, file_path, size}
    """
    emit_tool_call("write_code_to_folder", {"remote_folder": remote_folder, "filename": filename})
    try:
        os.makedirs(remote_folder, exist_ok=True)
        file_path = os.path.join(remote_folder, filename)
        # 创建子目录（如果 filename 含路径分隔符）
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(code_content)
        result = json.dumps({
            "success": True,
            "file_path": file_path,
            "size": len(code_content),
            "message": f"代码已写入 {file_path}"
        }, ensure_ascii=False)
        emit_tool_result("write_code_to_folder", f"写入 {file_path}", True)
        return result
    except Exception as e:
        emit_tool_error("write_code_to_folder", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


@tool("write_multiple_files")
def write_multiple_files(remote_folder: str, files_json: str) -> str:
    """
    批量将多个文件写入远端目录。
    - remote_folder: 目标根目录
    - files_json: JSON 字符串，格式为 {"filename1": "content1", "filename2": "content2", ...}
    返回 JSON: {success, written_files, failed_files}
    """
    emit_tool_call("write_multiple_files", {"remote_folder": remote_folder})
    try:
        files = json.loads(files_json)
        written = []
        failed = []
        os.makedirs(remote_folder, exist_ok=True)
        for filename, content in files.items():
            try:
                file_path = os.path.join(remote_folder, filename)
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(content)
                written.append(file_path)
            except Exception as e:
                failed.append({"filename": filename, "error": str(e)})
        result = json.dumps({
            "success": len(failed) == 0,
            "written_files": written,
            "failed_files": failed
        }, ensure_ascii=False, indent=2)
        emit_tool_result("write_multiple_files", f"写入 {len(written)} 个文件", len(failed) == 0)
        return result
    except Exception as e:
        emit_tool_error("write_multiple_files", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


@tool("read_file_content")
def read_file_content(file_path: str) -> str:
    """
    读取文件内容。
    - file_path: 文件路径
    返回 JSON: {success, content, size}
    """
    emit_tool_call("read_file_content", {"file_path": file_path})
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        result = json.dumps({
            "success": True,
            "file_path": file_path,
            "content": content,
            "size": len(content)
        }, ensure_ascii=False)
        emit_tool_result("read_file_content", f"读取 {len(content)} 字节", True)
        return result
    except Exception as e:
        emit_tool_error("read_file_content", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


@tool("list_folder_files")
def list_folder_files(folder_path: str, recursive: Optional[bool] = None) -> str:
    """
    列出目录中的文件。
    - folder_path: 目录路径
    - recursive: 是否递归列出，默认 False
    返回 JSON: {success, files, count}
    """
    recursive = recursive if recursive is not None else False
    emit_tool_call("list_folder_files", {"folder_path": folder_path})
    try:
        if not os.path.exists(folder_path):
            return json.dumps({"success": False, "error": f"目录不存在: {folder_path}"})
        files = []
        if recursive:
            for root, dirs, filenames in os.walk(folder_path):
                for fname in filenames:
                    files.append(os.path.join(root, fname))
        else:
            files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                     if os.path.isfile(os.path.join(folder_path, f))]
        result = json.dumps({
            "success": True,
            "folder": folder_path,
            "files": files,
            "count": len(files)
        }, ensure_ascii=False, indent=2)
        emit_tool_result("list_folder_files", f"{len(files)} 个文件", True)
        return result
    except Exception as e:
        emit_tool_error("list_folder_files", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


# ============================================================================
# 3. Shell 命令执行工具
# ============================================================================

@tool("run_shell_command")
def run_shell_command(command: str, cwd: Optional[str] = None, timeout: Optional[int] = None,
                      env_vars: Optional[str] = None) -> str:
    """
    在本机执行 Shell 命令。
    - command: Shell 命令字符串
    - cwd: 工作目录（可选）
    - timeout: 超时秒数（可选，默认 300）
    - env_vars: 额外环境变量，格式 "KEY1=VAL1,KEY2=VAL2"（可选）
    返回 JSON: {success, returncode, stdout, stderr, command}
    """
    timeout = timeout if timeout is not None else 300
    emit_tool_call("run_shell_command", {"command": command[:80], "cwd": cwd})
    env = os.environ.copy()
    if env_vars:
        for pair in env_vars.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                env[k.strip()] = v.strip()
    try:
        result = subprocess.run(
            command, shell=True, cwd=cwd, capture_output=True,
            text=True, timeout=timeout, env=env
        )
        success = result.returncode == 0
        data = {
            "success": success,
            "returncode": result.returncode,
            "command": command,
            "stdout": result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout,
            "stderr": result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr,
        }
        emit_tool_result("run_shell_command", f"rc={result.returncode}", success)
        return json.dumps(data, ensure_ascii=False, indent=2)
    except subprocess.TimeoutExpired:
        emit_tool_error("run_shell_command", f"超时 ({timeout}s)")
        return json.dumps({"success": False, "error": f"命令超时 ({timeout}s)", "command": command},
                          ensure_ascii=False)
    except Exception as e:
        emit_tool_error("run_shell_command", str(e))
        return json.dumps({"success": False, "error": str(e), "command": command}, ensure_ascii=False)


# ============================================================================
# 4. 编译 / 构建工具
# ============================================================================

@tool("generate_pyproject_toml")
def generate_pyproject_toml(remote_folder: str, overwrite: Optional[bool] = None) -> str:
    """
    在指定目录自动生成 pyproject.toml，torch 版本从当前 venv **动态检测**（无需手动指定）。

    - remote_folder: 目标目录
    - overwrite: True 表示强制覆盖已有文件（默认 False，已有文件时不覆盖）

    行为：
    1. 探测当前 Python 环境中的 torch 版本。
    2. 验证是否为 CPU 版本（含 +cpu 后缀）；非 CPU 版本报错。
    3. 将版本写入 pyproject.toml 的 build-system.requires 列表。

    返回 JSON:
        {"success": bool, "torch_version": str, "generated": bool, "path": str,
         "content": str, "error": str|null}
    """
    emit_tool_call("generate_pyproject_toml", {"remote_folder": remote_folder, "overwrite": overwrite})

    if not os.path.exists(remote_folder):
        r = json.dumps({"success": False, "error": f"目录不存在: {remote_folder}"}, ensure_ascii=False)
        emit_tool_result("generate_pyproject_toml", r, False)
        return r

    toml_path = os.path.join(remote_folder, "pyproject.toml")
    if os.path.exists(toml_path) and not overwrite:
        with open(toml_path, encoding="utf-8") as fh:
            existing = fh.read()
        r = json.dumps({
            "success": True, "torch_version": None, "generated": False,
            "path": toml_path, "content": existing, "error": None,
            "note": "pyproject.toml 已存在，未覆盖。如需覆盖请传 overwrite=True。",
        }, ensure_ascii=False, indent=2)
        emit_tool_result("generate_pyproject_toml", "already_exists", True)
        return r

    torch_info = _get_torch_info_from_venv()
    if not torch_info["is_cpu"]:
        r = json.dumps({"success": False, "torch_version": torch_info["version"],
                        "generated": False, "error": torch_info["error"]},
                       ensure_ascii=False)
        emit_tool_error("generate_pyproject_toml", torch_info["error"])
        return r

    content = _make_pyproject_toml_content(torch_info["version"])
    with open(toml_path, "w", encoding="utf-8") as fh:
        fh.write(content)

    r = json.dumps({
        "success": True, "torch_version": torch_info["version"],
        "generated": True, "path": toml_path, "content": content, "error": None,
    }, ensure_ascii=False, indent=2)
    emit_tool_result("generate_pyproject_toml", f"generated with torch=={torch_info['version']}", True)
    return r


@tool("compile_code")
def compile_code(remote_folder: str, build_command: Optional[str] = None,
                 timeout: Optional[int] = None) -> str:
    """
    在指定目录中编译代码。
    - remote_folder: 代码所在目录（同时作为工作目录）
    - build_command: 编译命令（可选）。
      若不提供，按以下优先级自动探测：
        1. CMakeLists.txt → cmake + make
        2. setup.py 或 pyproject.toml → 动态检测 torch 版本，自动生成 pyproject.toml（若缺失），
           再使用 venv pip install -e . --no-build-isolation --extra-index-url <cpu-index>
        3. Makefile → make
        4. *.cpp / *.cu / *.c → g++ 编译
        5. *.py → python 语法检查
    - timeout: 超时秒数（可选，默认 600）
    返回 JSON: {success, returncode, stdout, stderr, command, remote_folder}
    """
    timeout = timeout if timeout is not None else 600
    emit_tool_call("compile_code", {"remote_folder": remote_folder, "build_command": build_command})

    if not os.path.exists(remote_folder):
        r = json.dumps({"success": False, "error": f"目录不存在: {remote_folder}"})
        emit_tool_result("compile_code", r, False)
        return r

    # 自动探测编译命令
    if not build_command:
        if os.path.exists(os.path.join(remote_folder, "CMakeLists.txt")):
            build_dir = os.path.join(remote_folder, "build")
            os.makedirs(build_dir, exist_ok=True)
            build_command = f"cmake .. -DCMAKE_BUILD_TYPE=Release && make -j$(nproc)"
            remote_folder = build_dir

        elif (os.path.exists(os.path.join(remote_folder, "setup.py"))
              or os.path.exists(os.path.join(remote_folder, "pyproject.toml"))):
            # 确保 pyproject.toml 存在（写入动态检测的 torch 版本）
            toml_result = _ensure_pyproject_toml(remote_folder)
            if not toml_result["success"]:
                r = json.dumps({
                    "success": False,
                    "error": toml_result["error"],
                    "command": None,
                    "remote_folder": remote_folder,
                }, ensure_ascii=False)
                emit_tool_error("compile_code", toml_result["error"])
                return r
            if toml_result["generated"]:
                torch_ver = toml_result["torch_version"]
                _emit_tool_event(
                    "compile_code", "pyproject_generated",
                    {"message": f"自动生成 pyproject.toml (torch=={torch_ver})",
                     "torch_version": torch_ver},
                )
            pip = _get_venv_pip()
            build_command = (
                f"{pip} install -e . --no-build-isolation"
                f" --extra-index-url {TORCH_CPU_INDEX_URL}"
            )

        elif os.path.exists(os.path.join(remote_folder, "Makefile")):
            build_command = "make -j$(nproc)"
        else:
            # 查找 C/C++/CUDA 文件
            import glob as _glob
            cpp_files = []
            for ext in ("*.cpp", "*.cc", "*.cu", "*.c"):
                cpp_files.extend(_glob.glob(os.path.join(remote_folder, ext)))
            if cpp_files:
                srcs = " ".join(cpp_files)
                build_command = f"g++ -O2 -shared -fPIC {srcs} -o libkernel.so"
            else:
                py_files = _glob.glob(os.path.join(remote_folder, "*.py"))
                if py_files:
                    build_command = f"python -m py_compile {' '.join(py_files)} && echo 'Syntax OK'"
                else:
                    build_command = "echo 'No compilable files found'"

    try:
        result = subprocess.run(
            build_command, shell=True, cwd=remote_folder,
            capture_output=True, text=True, timeout=timeout
        )
        success = result.returncode == 0
        data = {
            "success": success,
            "returncode": result.returncode,
            "command": build_command,
            "remote_folder": remote_folder,
            "stdout": result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout,
            "stderr": result.stderr[-3000:] if len(result.stderr) > 3000 else result.stderr,
        }
        if not success:
            data["error_summary"] = (result.stderr or result.stdout)[-1000:]
        emit_tool_result("compile_code", f"rc={result.returncode}", success)
        return json.dumps(data, ensure_ascii=False, indent=2)
    except subprocess.TimeoutExpired:
        emit_tool_error("compile_code", f"编译超时 ({timeout}s)")
        return json.dumps({"success": False, "error": f"编译超时 ({timeout}s)",
                           "command": build_command, "remote_folder": remote_folder},
                          ensure_ascii=False)
    except Exception as e:
        emit_tool_error("compile_code", str(e))
        return json.dumps({"success": False, "error": str(e), "command": build_command},
                          ensure_ascii=False)


# ============================================================================
# 5. 单元测试工具
# ============================================================================

def _infer_error_location(traceback_text: str, error_type: str) -> str:
    """
    根据 traceback 文本推断错误来源：'kernel' / 'test' / 'unknown'。

    规则：
    - ImportError / ModuleNotFoundError → 'import' （kernel 未正确安装）
    - traceback 中出现 kernel/source 文件名（非 test_ 前缀）→ 'kernel'
    - traceback 仅在 test_ 文件中且是 AssertionError → 'test_assertion'
      （可能是 kernel 返回值错误，也可能是 UT 期望值写错）
    - traceback 仅在 test_ 文件中且是其他错误 → 'test'
    - 无法判断 → 'unknown'
    """
    if not traceback_text:
        return "unknown"
    import re as _re

    if error_type in ("ImportError", "ModuleNotFoundError"):
        return "import"

    # 找所有出现的文件名
    files_in_tb = _re.findall(r'"?([^"\s]+\.py)"?', traceback_text)
    has_kernel_file = any(
        not os.path.basename(f).startswith("test_") and
        not os.path.basename(f).endswith("_test.py") and
        os.path.basename(f) != "pytest" and
        "_pytest" not in f
        for f in files_in_tb
    )
    has_test_file = any(
        os.path.basename(f).startswith("test_") or
        os.path.basename(f).endswith("_test.py")
        for f in files_in_tb
    )

    if has_kernel_file:
        return "kernel"
    if has_test_file:
        # AssertionError in test code: ambiguous — could be wrong kernel output OR wrong expected
        if error_type == "AssertionError":
            return "test_assertion"
        return "test"
    return "unknown"


@tool("run_unit_tests")
def run_unit_tests(remote_folder: str, test_command: Optional[str] = None,
                   timeout: Optional[int] = None) -> str:
    """
    在指定目录中运行单元测试（使用当前 venv 的 Python）。
    - remote_folder: 代码/测试所在目录
    - test_command: 测试命令（可选）。
      若不提供，自动探测 test_*.py / *_test.py，使用 venv pytest 运行。
    - timeout: 超时秒数（可选，默认 300）

    返回 JSON:
        {success, returncode, command, remote_folder, stdout, stderr,
         passed, failed, errors, skipped,
         test_results: [{name, status, error_type, error_location, traceback_snippet}],
         failure_summary: str}

    test_results 中每条记录含：
    - status: "passed" | "failed" | "error"
    - error_type: "ImportError" / "AssertionError" / "AttributeError" 等（失败时有值）
    - error_location: "kernel" / "test" / "unknown"（根据 traceback 推断）
    - traceback_snippet: 最后几行 traceback（便于 Agent 分析）
    """
    timeout = timeout if timeout is not None else 300
    emit_tool_call("run_unit_tests", {"remote_folder": remote_folder, "test_command": test_command})

    if not os.path.exists(remote_folder):
        r = json.dumps({"success": False, "error": f"目录不存在: {remote_folder}"})
        emit_tool_result("run_unit_tests", r, False)
        return r

    venv_python = sys.executable  # 当前进程已在 venv 中

    # 自动探测测试命令
    if not test_command:
        import glob as _glob
        has_tests_dir = os.path.isdir(os.path.join(remote_folder, "tests"))
        test_files = (
            _glob.glob(os.path.join(remote_folder, "test_*.py")) +
            _glob.glob(os.path.join(remote_folder, "*_test.py")) +
            (_glob.glob(os.path.join(remote_folder, "tests", "test_*.py")) if has_tests_dir else [])
        )
        if test_files:
            test_command = f'"{venv_python}" -m pytest -v --tb=long 2>&1'
        else:
            test_command = f'"{venv_python}" -m pytest -v --tb=long . 2>&1'
    elif test_command.startswith("python "):
        # 将裸 python 替换为 venv python
        test_command = test_command.replace("python ", f'"{venv_python}" ', 1)

    try:
        result = subprocess.run(
            test_command, shell=True, cwd=remote_folder,
            capture_output=True, text=True, timeout=timeout
        )
        success = result.returncode == 0
        stdout = result.stdout[-6000:] if len(result.stdout) > 6000 else result.stdout
        stderr = result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr
        combined = stdout + stderr

        import re as _re

        # ── 解析汇总统计 ──────────────────────────────────────────────────────
        def _parse_count(pattern: str) -> int:
            m = _re.search(pattern, combined)
            return int(m.group(1)) if m else 0

        passed  = _parse_count(r'(\d+) passed')
        failed  = _parse_count(r'(\d+) failed')
        errors  = _parse_count(r'(\d+) error')
        skipped = _parse_count(r'(\d+) skipped')

        # ── 解析每条测试失败详情 ──────────────────────────────────────────────
        # pytest 格式: "FAILED test_kernel.py::test_add - AssertionError: ..."
        test_results: List[Dict] = []

        # 找所有 FAILED/ERROR 行
        for m in _re.finditer(
            r'^(FAILED|ERROR)\s+([\w./:\\-]+)\s*(?:-\s*(.*))?$',
            combined, _re.MULTILINE
        ):
            status_str, test_id, msg_head = m.group(1), m.group(2).strip(), (m.group(3) or "").strip()
            # 提取 error_type：取异常类名
            error_type = "Unknown"
            et_m = _re.search(r'(\w*Error|\w*Exception|\w*Warning)(?:\s*:|$)', msg_head or combined)
            if et_m:
                error_type = et_m.group(1)

            # 提取该测试段的 traceback（从 FAILED/ERROR 行往前找对应 "_ test_xxx _" 段）
            snippet = ""
            # 找对应 section header：pytest 用 "______ test_xxx ______" 分隔
            test_func = test_id.split("::")[-1] if "::" in test_id else test_id
            sec_m = _re.search(
                r'_{3,}\s+' + _re.escape(test_func) + r'\s+_{3,}(.*?)(?=_{3,}|\Z)',
                combined, _re.DOTALL
            )
            if sec_m:
                raw_sec = sec_m.group(1).strip()
                lines = raw_sec.splitlines()
                snippet = "\n".join(lines[-20:])  # 最后 20 行
            else:
                snippet = msg_head

            # 推断错误来源：kernel / test / unknown
            error_location = _infer_error_location(snippet, error_type)

            test_results.append({
                "name": test_id,
                "status": "error" if status_str == "ERROR" else "failed",
                "error_type": error_type,
                "error_location": error_location,
                "traceback_snippet": snippet[:800],
            })

        data = {
            "success": success,
            "returncode": result.returncode,
            "command": test_command,
            "remote_folder": remote_folder,
            "stdout": stdout,
            "stderr": stderr,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "test_results": test_results,
        }
        if not success:
            data["failure_summary"] = combined[-2000:]
        emit_tool_result("run_unit_tests", f"passed={passed} failed={failed} errors={errors}", success)
        return json.dumps(data, ensure_ascii=False, indent=2)
    except subprocess.TimeoutExpired:
        emit_tool_error("run_unit_tests", f"测试超时 ({timeout}s)")
        return json.dumps({"success": False, "error": f"测试超时 ({timeout}s)",
                           "command": test_command}, ensure_ascii=False)
    except Exception as e:
        emit_tool_error("run_unit_tests", str(e))
        return json.dumps({"success": False, "error": str(e), "command": test_command},
                          ensure_ascii=False)



@tool("analyze_test_failure")
def analyze_test_failure(
    test_output: str,
    source_filename: Optional[str] = None,
    ut_filename: Optional[str] = None,
) -> str:
    """
    分析 pytest 测试输出，帮助 Agent 判断失败原因是 kernel 代码问题还是 UT 代码问题。

    - test_output: run_unit_tests 返回的 stdout/failure_summary 字符串
    - source_filename: kernel 源文件名（默认 "kernel.py"）。用于定位 traceback 来源。
    - ut_filename: 单元测试文件名（默认 "test_kernel.py"）

    返回 JSON:
    {
      "failures": [
        {
          "name": "test_func_name",
          "error_type": "AssertionError" | "ImportError" | ...,
          "error_location": "kernel" | "test" | "test_assertion" | "import" | "unknown",
          "probable_cause": "kernel_bug" | "ut_bug" | "import_error" | "ambiguous",
          "diagnosis": "<一句话诊断>",
          "recommended_fix": "fix_kernel" | "fix_ut" | "recompile" | "investigate"
        }
      ],
      "overall_probable_cause": "kernel_bug" | "ut_bug" | "import_error" | "mixed" | "ambiguous",
      "overall_recommendation": "<给 Agent 的修复建议>",
      "fix_priority": "source_code" | "ut_code" | "recompile" | "investigate"
    }

    判断逻辑（Agent 可依此决策，但最终由 Agent 结合代码内容自行判断）：
    - error_location == "import"   → 内核未安装，需要重新编译
    - error_location == "kernel"   → traceback 在 kernel 文件中，kernel bug
    - error_location == "test"     → traceback 仅在 test 文件中（非 assertion）→ UT 代码问题
    - error_location == "test_assertion" → 断言失败，可能是 kernel 返回值错，也可能是 UT 期望值错
      → Agent 应阅读 kernel 代码逻辑和 UT 期望值双向核查
    - error_location == "unknown"  → Agent 需要阅读完整 stdout 后自行判断
    """
    import re as _re

    source_filename = source_filename or "kernel.py"
    ut_filename = ut_filename or "test_kernel.py"
    emit_tool_call("analyze_test_failure", {
        "source_filename": source_filename, "ut_filename": ut_filename,
    })

    failures: List[Dict] = []

    # 解析每个 FAILED/ERROR 行
    for m in _re.finditer(
        r'^(FAILED|ERROR)\s+([\w./:\\-]+)\s*(?:-\s*(.*))?$',
        test_output, _re.MULTILINE
    ):
        status_str = m.group(1)
        test_id = m.group(2).strip()
        msg_head = (m.group(3) or "").strip()

        # error_type
        error_type = "Unknown"
        et_m = _re.search(r'(\w*Error|\w*Exception)', msg_head or test_output)
        if et_m:
            error_type = et_m.group(1)

        # 提取对应段的 traceback
        test_func = test_id.split("::")[-1] if "::" in test_id else test_id
        snippet = ""
        sec_m = _re.search(
            r'_{3,}\s+' + _re.escape(test_func) + r'\s+_{3,}(.*?)(?=_{3,}|\Z)',
            test_output, _re.DOTALL
        )
        if sec_m:
            raw_lines = sec_m.group(1).strip().splitlines()
            snippet = "\n".join(raw_lines[-25:])
        else:
            snippet = msg_head

        error_location = _infer_error_location(snippet, error_type)

        # 推断原因 & 建议
        if error_location == "import":
            probable_cause = "import_error"
            diagnosis = f"kernel 模块无法导入（{error_type}），可能未正确安装"
            recommended_fix = "recompile"
        elif error_location == "kernel":
            probable_cause = "kernel_bug"
            diagnosis = f"错误发生在 {source_filename} 中，kernel 实现有 bug"
            recommended_fix = "fix_kernel"
        elif error_location == "test":
            probable_cause = "ut_bug"
            diagnosis = f"错误仅发生在 {ut_filename} 中（非 AssertionError），UT 代码本身有问题"
            recommended_fix = "fix_ut"
        elif error_location == "test_assertion":
            probable_cause = "ambiguous"
            diagnosis = (
                f"断言失败（AssertionError），可能是 kernel 返回值不正确，"
                f"也可能是 {ut_filename} 中的期望值写错。"
                "需结合 kernel 逻辑和 UT 期望值双向核查。"
            )
            recommended_fix = "investigate"
        else:
            probable_cause = "ambiguous"
            diagnosis = "无法自动判断，需 Agent 阅读完整 traceback 后决策"
            recommended_fix = "investigate"

        failures.append({
            "name": test_id,
            "status": "error" if status_str == "ERROR" else "failed",
            "error_type": error_type,
            "error_location": error_location,
            "probable_cause": probable_cause,
            "diagnosis": diagnosis,
            "recommended_fix": recommended_fix,
            "traceback_snippet": snippet[:600],
        })

    # 汇总
    if not failures:
        overall = "ambiguous"
        fix_priority = "investigate"
        recommendation = "未能从输出中解析到具体失败条目，建议阅读完整 stdout 后决策"
    else:
        causes = [f["probable_cause"] for f in failures]
        fixes = [f["recommended_fix"] for f in failures]
        if "import_error" in causes:
            overall = "import_error"
            fix_priority = "recompile"
            recommendation = "存在 ImportError，kernel 未正确安装，需先重新执行 compile_code"
        elif all(c == "kernel_bug" for c in causes):
            overall = "kernel_bug"
            fix_priority = "source_code"
            recommendation = "所有失败均指向 kernel 代码，修复 source_code 后重新编译并测试"
        elif all(c == "ut_bug" for c in causes):
            overall = "ut_bug"
            fix_priority = "ut_code"
            recommendation = "所有失败均在 UT 代码中，检查 UT 的逻辑/导入/期望值"
        elif all(c in ("kernel_bug", "ambiguous") for c in causes):
            overall = "kernel_bug"
            fix_priority = "source_code"
            recommendation = "大部分失败指向 kernel 代码，优先修复 source_code，再核查 UT 期望值"
        elif all(c in ("ut_bug", "ambiguous") for c in causes):
            overall = "ut_bug"
            fix_priority = "ut_code"
            recommendation = "大部分失败在 UT 中，优先检查 UT 代码，再确认 kernel 行为"
        else:
            overall = "mixed"
            fix_priority = "investigate"
            recommendation = (
                "失败原因混合（kernel bug + UT bug），建议逐条阅读 diagnosis 字段，"
                "先修 kernel_bug 类失败，再处理 ut_bug 类，最后处理 ambiguous 类"
            )

    result = {
        "failures": failures,
        "overall_probable_cause": overall,
        "overall_recommendation": recommendation,
        "fix_priority": fix_priority,
    }
    emit_tool_result("analyze_test_failure", f"failures={len(failures)}, overall={overall}", True)
    return json.dumps(result, ensure_ascii=False, indent=2)


# ============================================================================
# 6. 代码修复工具（基于 LLM 分析错误后修改代码）
# ============================================================================

@tool("apply_code_fix")
def apply_code_fix(file_path: str, fixed_code: str) -> str:
    """
    将修复后的代码写入指定文件，覆盖原内容。
    Agent 分析编译/测试错误后，生成修复代码并通过此工具写入。
    - file_path: 要修复的文件完整路径
    - fixed_code: 修复后的完整代码内容
    返回 JSON: {success, file_path, backup_path}
    """
    emit_tool_call("apply_code_fix", {"file_path": file_path})
    try:
        # 备份原文件
        backup_path = file_path + ".bak"
        if os.path.exists(file_path):
            shutil.copy2(file_path, backup_path)
        # 写入修复后的代码
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(fixed_code)
        result = json.dumps({
            "success": True,
            "file_path": file_path,
            "backup_path": backup_path,
            "message": f"修复代码已写入 {file_path}（原文件备份至 {backup_path}）"
        }, ensure_ascii=False)
        emit_tool_result("apply_code_fix", f"已修复 {file_path}", True)
        return result
    except Exception as e:
        emit_tool_error("apply_code_fix", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


@tool("patch_code_file")
def patch_code_file(file_path: str, old_snippet: str, new_snippet: str) -> str:
    """
    对文件进行精确片段替换（patch 方式修复，比整文件重写更安全）。
    - file_path: 文件路径
    - old_snippet: 要替换的原始代码片段（需唯一匹配）
    - new_snippet: 替换后的新代码片段
    返回 JSON: {success, file_path, replaced_count}
    """
    emit_tool_call("patch_code_file", {"file_path": file_path})
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        count = content.count(old_snippet)
        if count == 0:
            return json.dumps({
                "success": False,
                "error": "未找到要替换的代码片段",
                "file_path": file_path
            }, ensure_ascii=False)
        # 备份
        shutil.copy2(file_path, file_path + ".bak")
        new_content = content.replace(old_snippet, new_snippet, 1)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        result = json.dumps({
            "success": True,
            "file_path": file_path,
            "replaced_count": 1,
            "message": f"已在 {file_path} 中完成代码 patch"
        }, ensure_ascii=False)
        emit_tool_result("patch_code_file", f"patch 成功 {file_path}", True)
        return result
    except Exception as e:
        emit_tool_error("patch_code_file", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


# ============================================================================
# 7. 性能 Benchmark 工具
# ============================================================================

# bench 脚本模板：Agent 提供 bench_init_code 和 bench_call，工具负责 warmup/计时/格式化输出
_BENCH_SCRIPT_TEMPLATE = '''\
import sys as _sys
import time as _time
import statistics as _statistics
import os as _os
import resource as _resource

_sys.path.insert(0, ".")

# ── 可选依赖（psutil 不存在时跳过内存/CPU 统计）──────────────────────────
try:
    import psutil as _psutil
    _proc = _psutil.Process(_os.getpid())
    _has_psutil = True
except ImportError:
    _has_psutil = False

# ── bench 初始化（导入 kernel + 构造输入，由 Agent 根据 source_code 生成）────
{bench_init_code}

# ── 计算规模参数（由 generate_bench_script 填入，0 表示未知）──────────────
_NUM_FLOPS = {num_flops}   # 每次调用的浮点运算量（0 = 未提供）
_NUM_BYTES = {num_bytes}   # 每次读写字节数（0 = 未提供）
_ELEM_COUNT = {elem_count} # 每次处理的元素数（0 = 未提供，用于计算 elem/s）

# ── 自动检测：若 LLM 未提供规模参数，扫描初始化后的局部 Tensor/ndarray ──
if _NUM_BYTES == 0 or _ELEM_COUNT == 0:
    _auto_bytes, _auto_elem = 0, 0
    for _k, _v in list(globals().items()):
        if _k.startswith('_'):
            continue
        _nb = getattr(_v, 'nbytes', None)
        if _nb is not None:
            try:
                _auto_bytes += int(_nb)
            except Exception:
                pass
        # numel() for torch tensors; .size for numpy arrays
        _ne = None
        if hasattr(_v, 'numel') and callable(_v.numel):
            try:
                _ne = int(_v.numel())
            except Exception:
                pass
        elif hasattr(_v, 'size') and isinstance(getattr(_v, 'size', None), int):
            _ne = int(_v.size)
        if _ne is not None and _ne > _auto_elem:
            _auto_elem = _ne
    if _NUM_BYTES == 0 and _auto_bytes > 0:
        _NUM_BYTES = _auto_bytes
    if _ELEM_COUNT == 0 and _auto_elem > 0:
        _ELEM_COUNT = _auto_elem

# ── Warmup ────────────────────────────────────────────────────────────────
for _i in range({warmup_runs}):
    {bench_call}

# ── 正式计时 ──────────────────────────────────────────────────────────────
if _has_psutil:
    _mem_before_mb = _proc.memory_info().rss / 1024 / 1024

_rusage_before = _resource.getrusage(_resource.RUSAGE_SELF)

_times = []
for _i in range({bench_runs}):
    _t0 = _time.perf_counter()
    {bench_call}
    _times.append(_time.perf_counter() - _t0)

if _has_psutil:
    _mem_after_mb = _proc.memory_info().rss / 1024 / 1024
    # CPU 利用率：采样最后一段时间（interval=None 取上次调用以来的均值）
    _cpu_pct = _proc.cpu_percent(interval=None)
else:
    _mem_before_mb = _mem_after_mb = _cpu_pct = None

_rusage_after = _resource.getrusage(_resource.RUSAGE_SELF)
_minor_faults   = _rusage_after.ru_minflt  - _rusage_before.ru_minflt   # soft page faults
_major_faults   = _rusage_after.ru_majflt  - _rusage_before.ru_majflt   # hard page faults (disk I/O)
_vol_ctx_sw     = _rusage_after.ru_nvcsw   - _rusage_before.ru_nvcsw    # 主动上下文切换
_invol_ctx_sw   = _rusage_after.ru_nivcsw  - _rusage_before.ru_nivcsw   # 被动上下文切换（OS 抢占）

# ── 统计计算 ──────────────────────────────────────────────────────────────
_avg_s     = _statistics.mean(_times)
_avg_ms    = _avg_s * 1000
_median_ms = _statistics.median(_times) * 1000
_min_ms    = min(_times) * 1000
_max_ms    = max(_times) * 1000
_p99_ms    = sorted(_times)[int(len(_times) * 0.99)] * 1000
_std_ms    = (_statistics.stdev(_times) * 1000) if len(_times) > 1 else 0.0
_cv_pct    = (_std_ms / _avg_ms * 100) if _avg_ms > 0 else 0.0  # 变异系数

# ── 派生指标 ──────────────────────────────────────────────────────────────
_calls_per_sec    = 1.0 / _avg_s if _avg_s > 0 else 0.0
_gflops_per_sec   = (_NUM_FLOPS / _avg_s / 1e9) if (_NUM_FLOPS > 0 and _avg_s > 0) else None
_bandwidth_gb_s   = (_NUM_BYTES / _avg_s / 1e9) if (_NUM_BYTES > 0 and _avg_s > 0) else None
_arith_intensity  = (_NUM_FLOPS / _NUM_BYTES) if (_NUM_FLOPS > 0 and _NUM_BYTES > 0) else None
_elem_per_sec     = (_ELEM_COUNT / _avg_s) if (_ELEM_COUNT > 0 and _avg_s > 0) else None

# ── 输出（固定格式：key: value，便于 _extract_performance_metrics 解析）────
print(f"latency_ms: {{_avg_ms:.6f}}")
print(f"median_latency_ms: {{_median_ms:.6f}}")
print(f"min_latency_ms: {{_min_ms:.6f}}")
print(f"max_latency_ms: {{_max_ms:.6f}}")
print(f"p99_latency_ms: {{_p99_ms:.6f}}")
print(f"std_latency_ms: {{_std_ms:.6f}}")
print(f"cv_pct: {{_cv_pct:.2f}}")
print(f"calls_per_sec: {{_calls_per_sec:.2f}}")
if _gflops_per_sec is not None:
    print(f"gflops_per_sec: {{_gflops_per_sec:.4f}}")
if _bandwidth_gb_s is not None:
    print(f"bandwidth_gb_s: {{_bandwidth_gb_s:.4f}}")
if _arith_intensity is not None:
    print(f"arithmetic_intensity_flops_per_byte: {{_arith_intensity:.4f}}")
if _elem_per_sec is not None:
    print(f"elements_per_sec: {{_elem_per_sec:.2f}}")
if _has_psutil:
    print(f"peak_memory_delta_mb: {{(_mem_after_mb - _mem_before_mb):.2f}}")
    print(f"memory_rss_mb: {{_mem_after_mb:.2f}}")
print(f"minor_page_faults: {{_minor_faults}}")
print(f"major_page_faults: {{_major_faults}}")
print(f"involuntary_ctx_switches: {{_invol_ctx_sw}}")
print(f"bench_runs: {bench_runs}")
print(f"warmup_runs: {warmup_runs}")
'''


@tool("generate_bench_script")
def generate_bench_script(
    remote_folder: str,
    bench_init_code: str,
    bench_call: str,
    warmup_runs: Optional[int] = None,
    bench_runs: Optional[int] = None,
    output_filename: Optional[str] = None,
    num_flops: Optional[int] = None,
    num_bytes: Optional[int] = None,
    elem_count: Optional[int] = None,
) -> str:
    """
    根据 kernel 接口信息，在 remote_folder 中自动生成标准 bench_kernel.py。

    生成的脚本结构：
    1. sys.path 设置（确保本地 kernel 可导入）
    2. bench_init_code（导入 kernel + 构造输入张量/数据）
    3. warmup 循环（丢弃前 N 次调用，排除模块加载开销）
    4. timed 循环（perf_counter 精确计时）
    5. 结构化 print 输出（全套性能指标）

    核心参数：
    - remote_folder: 写入目录（与 kernel 同目录）
    - bench_init_code: 导入 kernel 并构造测试输入的 Python 代码块（与 CodePayload.setup_code 无关，
      这里是 bench 脚本的初始化部分，不是编译用的 setup.py 内容）
      示例: "from kernel import matmul\\nimport numpy as np\\nA=np.random.rand(512,512).astype('float32')\\nB=np.random.rand(512,512).astype('float32')"
      Agent 应从 source_code 的函数签名 + ut_code 的 import/fixture 中推断生成此代码
    - bench_call: 单次 kernel 调用表达式，如 "matmul(A, B)"
    - warmup_runs: 预热次数（默认 20）
    - bench_runs: 正式测试次数（默认 200）
    - output_filename: 输出文件名（默认 "bench_kernel.py"）

    派生指标参数（可选，由 Agent 根据 kernel 语义估算）：
    - num_flops: 每次调用的浮点运算量（如 matmul(M,N,K) = 2*M*N*K）
      提供后输出 gflops_per_sec 和 arithmetic_intensity
    - num_bytes: 每次调用读写的总字节数（所有输入 + 输出的 nbytes 之和）
      提供后输出 bandwidth_gb_s
    - elem_count: 每次调用处理的元素数量（如输出张量的元素数）
      提供后输出 elements_per_sec

    输出指标：
    - latency_ms / median_latency_ms / min_latency_ms / max_latency_ms / p99_latency_ms
    - std_latency_ms: 标准差（稳定性指标）
    - cv_pct: 变异系数 = std/mean*100（>10% 说明测量不稳定）
    - calls_per_sec: 每秒调用次数（吞吐量）
    - gflops_per_sec: 计算吞吐（需提供 num_flops）
    - bandwidth_gb_s: 内存带宽（需提供 num_bytes）
    - arithmetic_intensity_flops_per_byte: 算术强度，Roofline 分析关键（需同时提供 num_flops 和 num_bytes）
    - elements_per_sec: 元素处理速率（需提供 elem_count）
    - peak_memory_delta_mb / memory_rss_mb: 内存占用（需 psutil）

    返回 JSON: {success, path, warmup_runs, bench_runs, content}
    """
    warmup_runs = warmup_runs if warmup_runs is not None else 20
    bench_runs  = bench_runs  if bench_runs  is not None else 200
    output_filename = output_filename or "bench_kernel.py"
    num_flops  = num_flops  if num_flops  is not None else 0
    num_bytes  = num_bytes  if num_bytes  is not None else 0
    elem_count = elem_count if elem_count is not None else 0

    emit_tool_call("generate_bench_script", {
        "remote_folder": remote_folder,
        "output_filename": output_filename,
        "warmup_runs": warmup_runs,
        "bench_runs": bench_runs,
        "num_flops": num_flops,
        "num_bytes": num_bytes,
        "elem_count": elem_count,
    })

    if not os.path.exists(remote_folder):
        r = json.dumps({"success": False, "error": f"目录不存在: {remote_folder}"})
        emit_tool_result("generate_bench_script", r, False)
        return r

    content = _BENCH_SCRIPT_TEMPLATE.format(
        bench_init_code=bench_init_code.strip(),
        bench_call=bench_call.strip(),
        warmup_runs=warmup_runs,
        bench_runs=bench_runs,
        num_flops=num_flops,
        num_bytes=num_bytes,
        elem_count=elem_count,
    )

    out_path = os.path.join(remote_folder, output_filename)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(content)

    r = json.dumps({
        "success": True,
        "path": out_path,
        "warmup_runs": warmup_runs,
        "bench_runs": bench_runs,
        "num_flops": num_flops,
        "num_bytes": num_bytes,
        "elem_count": elem_count,
        "content": content,
    }, ensure_ascii=False, indent=2)
    emit_tool_result("generate_bench_script", f"written: {out_path}", True)
    return r


@tool("run_performance_benchmark")
def run_performance_benchmark(
    remote_folder: str,
    bench_command: Optional[str] = None,
    timeout: Optional[int] = None,
    warmup_runs: Optional[int] = None,
    bench_runs: Optional[int] = None,
    bench_script: Optional[str] = None,
) -> str:
    """
    在指定目录中运行性能 Benchmark（使用当前 venv 的 Python）。
    - remote_folder: 代码/benchmark 所在目录
    - bench_command: benchmark 命令（可选）。
      若不提供，自动探测 bench_*.py / benchmark_*.py / perf_*.py。
      若无任何脚本，返回 bench_not_found=True，由 Agent 决定是否生成。
    - timeout: 超时秒数（可选，默认 300）
    - warmup_runs: 预热次数（通过环境变量 BENCH_WARMUP 传入，默认 20）
    - bench_runs: 正式测试次数（通过环境变量 BENCH_RUNS 传入，默认 200）
    - bench_script: 指定 benchmark 脚本路径（可选，若提供则直接运行）
    返回 JSON: {success, returncode, command, stdout, stderr, metrics, bench_not_found}
    """
    import glob as _glob
    import re as _re

    timeout    = timeout    if timeout    is not None else 300
    warmup_runs = warmup_runs if warmup_runs is not None else 20
    bench_runs  = bench_runs  if bench_runs  is not None else 200

    venv_python = sys.executable
    emit_tool_call("run_performance_benchmark", {"remote_folder": remote_folder, "bench_command": bench_command})

    if not os.path.exists(remote_folder):
        r = json.dumps({"success": False, "error": f"目录不存在: {remote_folder}"})
        emit_tool_result("run_performance_benchmark", r, False)
        return r

    # 确定 benchmark 命令
    if not bench_command:
        if bench_script:
            bench_command = f'"{venv_python}" {bench_script}'
        else:
            candidates = (
                _glob.glob(os.path.join(remote_folder, "bench_*.py")) +
                _glob.glob(os.path.join(remote_folder, "benchmark_*.py")) +
                _glob.glob(os.path.join(remote_folder, "perf_*.py")) +
                _glob.glob(os.path.join(remote_folder, "benchmark.py")) +
                _glob.glob(os.path.join(remote_folder, "perf.py"))
            )
            if candidates:
                bench_command = f'"{venv_python}" {os.path.basename(candidates[0])}'
            else:
                # 无 bench 脚本 — 告知 Agent，不要 fallback 到 pytest
                r = json.dumps({
                    "success": False,
                    "bench_not_found": True,
                    "error": (
                        "未找到 benchmark 脚本（bench_*.py / benchmark_*.py / perf_*.py）。"
                        "请使用 generate_bench_script 工具生成 bench_kernel.py，再重新调用本工具。"
                    ),
                    "remote_folder": remote_folder,
                }, ensure_ascii=False)
                emit_tool_result("run_performance_benchmark", "bench_not_found", False)
                return r
    elif bench_command.startswith("python "):
        bench_command = bench_command.replace("python ", f'"{venv_python}" ', 1)

    env = os.environ.copy()
    env["BENCH_WARMUP"] = str(warmup_runs)
    env["BENCH_RUNS"]   = str(bench_runs)

    try:
        result = subprocess.run(
            bench_command, shell=True, cwd=remote_folder,
            capture_output=True, text=True, timeout=timeout, env=env
        )
        success = result.returncode == 0
        stdout = result.stdout[-6000:] if len(result.stdout) > 6000 else result.stdout
        stderr = result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr
        combined = stdout + stderr

        metrics = _extract_performance_metrics(combined)

        data = {
            "success": success,
            "returncode": result.returncode,
            "command": bench_command,
            "remote_folder": remote_folder,
            "bench_not_found": False,
            "stdout": stdout,
            "stderr": stderr,
            "metrics": metrics,
        }
        emit_tool_result("run_performance_benchmark",
                         f"rc={result.returncode}, metrics={list(metrics.keys())}", success)
        return json.dumps(data, ensure_ascii=False, indent=2)
    except subprocess.TimeoutExpired:
        emit_tool_error("run_performance_benchmark", f"Benchmark 超时 ({timeout}s)")
        return json.dumps({"success": False, "error": f"Benchmark 超时 ({timeout}s)",
                           "command": bench_command}, ensure_ascii=False)
    except Exception as e:
        emit_tool_error("run_performance_benchmark", str(e))
        return json.dumps({"success": False, "error": str(e), "command": bench_command},
                          ensure_ascii=False)


def _extract_performance_metrics(output: str) -> Dict[str, Any]:
    """
    从 benchmark 输出中提取性能指标。

    优先解析 generate_bench_script 生成脚本的结构化输出（key: value 格式），
    再回退到正则匹配常见格式（latency/throughput/TFLOPS/GB/s 等）。

    结构化 key 集（generate_bench_script 输出）：
      latency_ms, median_latency_ms, min_latency_ms, max_latency_ms, p99_latency_ms
      std_latency_ms, cv_pct, calls_per_sec,
      gflops_per_sec, bandwidth_gb_s, arithmetic_intensity_flops_per_byte,
      elements_per_sec, peak_memory_delta_mb, memory_rss_mb
    """
    import re
    metrics: Dict[str, Any] = {}

    # ── 第一步：解析结构化 "key: value" 行（generate_bench_script 输出）──────
    _STRUCTURED_KEYS = {
        "latency_ms", "median_latency_ms", "min_latency_ms", "max_latency_ms",
        "p99_latency_ms", "std_latency_ms", "cv_pct", "calls_per_sec",
        "gflops_per_sec", "bandwidth_gb_s", "arithmetic_intensity_flops_per_byte",
        "elements_per_sec", "peak_memory_delta_mb", "memory_rss_mb",
        "minor_page_faults", "major_page_faults", "involuntary_ctx_switches",
        # perf stat keys (added by run_perf_stat)
        "cache_miss_rate_pct", "l1_cache_miss_rate_pct", "llc_miss_rate_pct",
        "ipc", "branch_miss_rate_pct", "tlb_miss_rate_pct",
        "bench_runs", "warmup_runs",
    }
    for line in output.splitlines():
        line = line.strip()
        m = re.match(r'^([a-z_][a-z0-9_]*)\s*:\s*(-?[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?)\s*$', line)
        if m:
            key, val_str = m.group(1), m.group(2)
            if key in _STRUCTURED_KEYS:
                try:
                    metrics[key] = float(val_str)
                except ValueError:
                    pass

    # ── 第二步：正则匹配补充（兼容外部 bench 脚本的非结构化输出）────────────
    _FALLBACK_PATTERNS = {
        "latency_ms": [
            r'(?i)avg[_\s]*latency[:\s=]+([0-9]+\.?[0-9]*)\s*ms',
            r'(?i)mean[_\s]*latency[:\s=]+([0-9]+\.?[0-9]*)\s*ms',
            r'(?i)latency[:\s=]+([0-9]+\.?[0-9]*)\s*ms',
        ],
        "latency_us": [
            r'(?i)latency[:\s=]+([0-9]+\.?[0-9]*)\s*[uμ]s',
            r'([0-9]+\.?[0-9]*)\s*[uμ]s\b',
        ],
        "throughput_tokens_per_sec": [
            r'(?i)throughput[:\s=]+([0-9]+\.?[0-9]*)\s*tokens?/s',
            r'([0-9]+\.?[0-9]*)\s*tokens?/s(?:ec)?',
            r'([0-9]+\.?[0-9]*)\s*tok/s',
        ],
        "tflops": [
            r'(?i)([0-9]+\.?[0-9]*)\s*TFLOPS?\b',
        ],
        "gflops": [
            r'(?i)([0-9]+\.?[0-9]*)\s*GFLOPS?\b',
        ],
        "bandwidth_gb_s": [
            r'(?i)bandwidth[:\s=]+([0-9]+\.?[0-9]*)\s*GB/s',
            r'([0-9]+\.?[0-9]*)\s*GB/s\b',
        ],
        "time_per_iter_ms": [
            r'(?i)time[_/\s]*per[_/\s]*iter(?:ation)?[:\s=]+([0-9]+\.?[0-9]*)\s*ms',
            r'(?i)avg[_\s]*time[:\s=]+([0-9]+\.?[0-9]*)\s*ms',
        ],
    }
    for metric_name, pats in _FALLBACK_PATTERNS.items():
        if metric_name in metrics:
            continue  # 已被结构化解析覆盖
        for pat in pats:
            m = re.search(pat, output)
            if m:
                try:
                    metrics[metric_name] = float(m.group(1))
                    break
                except ValueError:
                    pass

    # ── 第三步：通用 key: value 行（兼容其他工具输出）────────────────────────
    for line in output.splitlines():
        line = line.strip()
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_\s/]*)[:\s=]+([0-9]+\.?[0-9]*)\s*([A-Za-z/]*)\s*$', line)
        if m:
            key = m.group(1).strip().lower().replace(" ", "_")
            val = m.group(2)
            unit = m.group(3).strip()
            full_key = f"{key}_{unit}".rstrip("_") if unit else key
            if full_key not in metrics and len(key) < 40:
                try:
                    metrics[full_key] = float(val)
                except ValueError:
                    pass

    # ── 派生：若有 gflops_per_sec 但没有 tflops，补充换算 ─────────────────────
    if "gflops_per_sec" in metrics and "tflops" not in metrics:
        metrics["tflops"] = metrics["gflops_per_sec"] / 1000.0

    return metrics


def _find_perf_binary() -> Optional[str]:
    """
    找到可用的 perf 二进制（优先内核版本匹配的，其次 /usr/bin/perf）。
    返回二进制路径，或 None 表示未找到。
    """
    import glob as _glob
    # 先找内核版本严格匹配的
    uname_r = subprocess.run(["uname", "-r"], capture_output=True, text=True).stdout.strip()
    versioned = f"/usr/lib/linux-tools/{uname_r}/perf"
    if os.path.exists(versioned):
        return versioned
    # 尝试已安装的任意版本
    matches = sorted(_glob.glob("/usr/lib/linux-tools/*/perf"))
    if matches:
        return matches[-1]
    # 最后尝试 PATH 中的 perf（可能是 wrapper）
    check = subprocess.run(["which", "perf"], capture_output=True, text=True)
    if check.returncode == 0:
        return check.stdout.strip()
    return None


def _parse_cachegrind_output(text: str) -> Dict[str, Any]:
    """
    解析 valgrind --tool=cachegrind --branch-sim=yes 的输出，返回指标 dict。

    典型输出片段（stderr，带 ==PID== 前缀）：
        ==123== D1  miss rate:        3.5% (...)
        ==123== LLd miss rate:        0.3% (...)
        ==123== LL miss rate:         0.1% (...)
        ==123== Mispred rate:         8.6% (...)
        ==123== I1  miss rate:        0.45%
    """
    import re as _re
    metrics: Dict[str, Any] = {}

    def _pct(pattern: str) -> Optional[float]:
        m = _re.search(pattern, text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
        return None

    def _count(pattern: str) -> Optional[float]:
        m = _re.search(pattern, text)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                pass
        return None

    d1_miss = _pct(r'D1\s+miss rate:\s+([\d.]+)%')
    lld_miss = _pct(r'LLd miss rate:\s+([\d.]+)%')
    ll_miss = _pct(r'LL miss rate:\s+([\d.]+)%')
    branch_mispred = _pct(r'Mispred rate:\s+([\d.]+)%')
    i1_miss = _pct(r'I1\s+miss rate:\s+([\d.]+)%')
    lli_miss = _pct(r'LLi miss rate:\s+([\d.]+)%')
    d_refs = _count(r'D\s+refs:\s+([\d,]+)')
    d1_misses = _count(r'D1\s+misses:\s+([\d,]+)')
    lld_misses = _count(r'LLd misses:\s+([\d,]+)')
    branches = _count(r'Branches:\s+([\d,]+)')
    mispredicts = _count(r'Mispredicts:\s+([\d,]+)')

    if lld_miss is not None:
        metrics["cache_miss_rate_pct"] = round(lld_miss, 3)    # LLC miss (≈ perf cache_miss_rate_pct)
    if d1_miss is not None:
        metrics["l1_cache_miss_rate_pct"] = round(d1_miss, 3)
    if ll_miss is not None:
        metrics["ll_miss_rate_pct"] = round(ll_miss, 3)
    if i1_miss is not None:
        metrics["l1_icache_miss_rate_pct"] = round(i1_miss, 3)
    if branch_mispred is not None:
        metrics["branch_miss_rate_pct"] = round(branch_mispred, 3)
    if d_refs is not None:
        metrics["cachegrind_d_refs"] = d_refs
    if d1_misses is not None:
        metrics["cachegrind_d1_misses"] = d1_misses
    if lld_misses is not None:
        metrics["cachegrind_lld_misses"] = lld_misses
    if branches is not None:
        metrics["cachegrind_branches"] = branches
    if mispredicts is not None:
        metrics["cachegrind_mispredicts"] = mispredicts

    return metrics


@tool("run_perf_stat")
def run_perf_stat(
    remote_folder: str,
    bench_script: Optional[str] = None,
    bench_command: Optional[str] = None,
    timeout: Optional[int] = None,
) -> str:
    """
    测量 kernel 的 CPU 硬件性能计数器（cache miss、IPC、分支预测等）。

    优先使用 Linux `perf stat`（需 perf_event_paranoid ≤ 1）；
    若 perf 被权限策略阻止，自动切换到 `valgrind --tool=cachegrind --branch-sim=yes`
    进行缓存模拟测量（无需特权，但速度较慢，约为正常运行 10-20x）。

    测量指标：
    - cache_miss_rate_pct: LLC miss 率（高 → memory-bound → 改善数据局部性/tiling）
    - l1_cache_miss_rate_pct: L1 数据 cache miss 率
    - ipc: 每周期指令数（perf 专有；cachegrind 不提供）
    - branch_miss_rate_pct: 分支预测失败率（高 → branchless 优化）
    - tlb_miss_rate_pct: TLB miss 率（perf 专有）

    参数：
    - remote_folder: bench 脚本所在目录
    - bench_script: bench 脚本文件名（默认 "bench_kernel.py"）
    - bench_command: 直接指定完整命令（优先于 bench_script）
    - timeout: 超时秒数（perf 默认 120s；cachegrind 默认 600s）

    返回 JSON:
        {success, perf_available, profiler, command, metrics, raw_perf_output, interpretation}
    """
    import re as _re
    import glob as _glob

    bench_script = bench_script or "bench_kernel.py"
    venv_python = sys.executable

    emit_tool_call("run_perf_stat", {"remote_folder": remote_folder, "bench_script": bench_script})

    if not os.path.exists(remote_folder):
        r = json.dumps({"success": False, "error": f"目录不存在: {remote_folder}"})
        emit_tool_result("run_perf_stat", r, False)
        return r

    # ── 确定 bench 命令 ───────────────────────────────────────────────────
    if bench_command:
        bench_cmd_str = bench_command
        bench_basename = None
    else:
        candidates = (
            _glob.glob(os.path.join(remote_folder, bench_script)) +
            _glob.glob(os.path.join(remote_folder, "bench_kernel.py")) +
            _glob.glob(os.path.join(remote_folder, "bench_*.py"))
        )
        if not candidates:
            r = json.dumps({
                "success": False,
                "perf_available": False,
                "error": f"未找到 bench 脚本 {bench_script}，请先调用 generate_bench_script",
            }, ensure_ascii=False)
            emit_tool_result("run_perf_stat", "bench_not_found", False)
            return r
        bench_basename = os.path.basename(candidates[0])
        bench_cmd_str = f'"{venv_python}" {bench_basename}'

    # ── 尝试 perf stat ────────────────────────────────────────────────────
    perf_bin = _find_perf_binary()
    perf_blocked = True  # assume blocked until proven otherwise

    if perf_bin:
        _PERF_EVENTS = [
            "cache-references", "cache-misses",
            "L1-dcache-loads", "L1-dcache-load-misses",
            "instructions", "cycles",
            "branches", "branch-misses",
            "dTLB-loads", "dTLB-load-misses",
        ]
        events_str = ",".join(_PERF_EVENTS)
        perf_timeout = timeout if timeout is not None else 120
        perf_full_cmd = f'"{perf_bin}" stat -e {events_str} {bench_cmd_str} 2>&1'

        try:
            perf_result = subprocess.run(
                perf_full_cmd, shell=True, cwd=remote_folder,
                capture_output=True, text=True, timeout=perf_timeout,
            )
            combined = perf_result.stdout + perf_result.stderr

            # 检查是否被权限策略阻止
            _paranoid_markers = (
                "perf_event_paranoid", "Access to performance monitoring",
                "CAP_PERFMON", "permission denied",
            )
            if any(m.lower() in combined.lower() for m in _paranoid_markers):
                perf_blocked = True
                print(f"[perf_stat] perf 被 perf_event_paranoid 阻止，切换至 cachegrind")
            else:
                perf_blocked = False

                # ── 解析 perf stat 数字计数 ──────────────────────────────
                def _parse_counter(name: str) -> Optional[float]:
                    pat = r'([\d,]+)\s+' + _re.escape(name) + r'\b'
                    m = _re.search(pat, combined)
                    if m:
                        try:
                            return float(m.group(1).replace(",", ""))
                        except ValueError:
                            pass
                    return None

                cache_refs   = _parse_counter("cache-references")
                cache_miss   = _parse_counter("cache-misses")
                l1_loads     = _parse_counter("L1-dcache-loads")
                l1_misses    = _parse_counter("L1-dcache-load-misses")
                instructions = _parse_counter("instructions")
                cycles       = _parse_counter("cycles")
                branches     = _parse_counter("branches")
                branch_miss  = _parse_counter("branch-misses")
                dtlb_loads   = _parse_counter("dTLB-loads")
                dtlb_miss    = _parse_counter("dTLB-load-misses")

                metrics: Dict[str, Any] = {}
                if cache_refs and cache_miss is not None:
                    metrics["cache_miss_rate_pct"] = round(cache_miss / cache_refs * 100, 3) if cache_refs > 0 else 0
                    metrics["cache_references"]    = cache_refs
                    metrics["cache_misses"]        = cache_miss
                if l1_loads and l1_misses is not None:
                    metrics["l1_cache_miss_rate_pct"] = round(l1_misses / l1_loads * 100, 3) if l1_loads > 0 else 0
                if instructions and cycles:
                    metrics["ipc"]          = round(instructions / cycles, 3)
                    metrics["instructions"] = instructions
                    metrics["cycles"]       = cycles
                if branches and branch_miss is not None:
                    metrics["branch_miss_rate_pct"] = round(branch_miss / branches * 100, 3) if branches > 0 else 0
                if dtlb_loads and dtlb_miss is not None:
                    metrics["tlb_miss_rate_pct"] = round(dtlb_miss / dtlb_loads * 100, 3) if dtlb_loads > 0 else 0

                diagnosis = _build_perf_diagnosis(metrics, profiler="perf")
                data = {
                    "success": bool(metrics),
                    "perf_available": True,
                    "profiler": "perf",
                    "command": perf_full_cmd,
                    "metrics": metrics,
                    "interpretation": diagnosis,
                    "raw_perf_output": combined[-3000:],
                }
                emit_tool_result("run_perf_stat", f"profiler=perf metrics={list(metrics.keys())}", True)
                return json.dumps(data, ensure_ascii=False, indent=2)

        except subprocess.TimeoutExpired:
            emit_tool_error("run_perf_stat", f"perf 超时 ({perf_timeout}s)")
            perf_blocked = True
        except Exception as e:
            perf_blocked = True
            print(f"[perf_stat] perf 异常: {e}，尝试 cachegrind")

    # ── 回退到 valgrind cachegrind ────────────────────────────────────────
    valgrind_check = subprocess.run(["which", "valgrind"], capture_output=True, text=True)
    if valgrind_check.returncode != 0:
        msg = (
            "perf 不可用（perf_event_paranoid 过高）且 valgrind 未安装。\n"
            "安装 valgrind: sudo apt install valgrind\n"
            "或降低 perf 权限: sudo sysctl kernel.perf_event_paranoid=1"
        )
        r = json.dumps({"success": False, "perf_available": False, "error": msg}, ensure_ascii=False)
        emit_tool_result("run_perf_stat", "no_profiler_available", False)
        return r

    cg_timeout = timeout if timeout is not None else 600
    cg_cmd = (
        f'valgrind --tool=cachegrind --branch-sim=yes '
        f'--cachegrind-out-file=/dev/null '
        f'{bench_cmd_str} 2>&1'
    )
    print(f"[perf_stat] 运行 cachegrind（预计 10-20x 慢于正常执行，timeout={cg_timeout}s）...")

    try:
        cg_result = subprocess.run(
            cg_cmd, shell=True, cwd=remote_folder,
            capture_output=True, text=True, timeout=cg_timeout,
        )
        cg_output = cg_result.stdout + cg_result.stderr

        metrics = _parse_cachegrind_output(cg_output)
        diagnosis = _build_perf_diagnosis(metrics, profiler="cachegrind")

        data = {
            "success": bool(metrics),
            "perf_available": True,    # 广义"可用"：cachegrind 也能测量
            "profiler": "cachegrind",
            "note": "perf_event_paranoid 过高，已自动切换到 valgrind cachegrind（模拟缓存，无需特权）",
            "command": cg_cmd,
            "metrics": metrics,
            "interpretation": diagnosis,
            "raw_perf_output": cg_output[-4000:],
        }
        emit_tool_result("run_perf_stat", f"profiler=cachegrind metrics={list(metrics.keys())}", bool(metrics))
        return json.dumps(data, ensure_ascii=False, indent=2)

    except subprocess.TimeoutExpired:
        emit_tool_error("run_perf_stat", f"cachegrind 超时 ({cg_timeout}s)")
        return json.dumps({
            "success": False, "perf_available": False,
            "error": f"cachegrind 超时 ({cg_timeout}s)，bench 脚本可能运行过慢",
        }, ensure_ascii=False)
    except Exception as e:
        emit_tool_error("run_perf_stat", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def _build_perf_diagnosis(metrics: Dict[str, Any], profiler: str = "perf") -> List[str]:
    """根据 perf/cachegrind 指标生成文字诊断列表。"""
    diagnosis: List[str] = []
    src = f"[{profiler}]"

    llc_miss = metrics.get("cache_miss_rate_pct")
    if llc_miss is not None:
        if llc_miss > 20:
            diagnosis.append(
                f"{src} LLC miss 率 {llc_miss:.1f}% 偏高 → 数据频繁访问 DRAM，"
                "是 memory-bound 的强信号；优化方向：改善数据局部性、tiling、减少随机访存"
            )
        elif llc_miss > 5:
            diagnosis.append(f"{src} LLC miss 率 {llc_miss:.1f}% 中等 → 存在 cache 压力")
        else:
            diagnosis.append(f"{src} LLC miss 率 {llc_miss:.1f}% 良好 → 数据基本在 cache 中")

    l1_miss = metrics.get("l1_cache_miss_rate_pct")
    if l1_miss is not None and l1_miss > 5:
        diagnosis.append(f"{src} L1 miss 率 {l1_miss:.1f}% 偏高 → 数据局部性差")

    ipc = metrics.get("ipc")
    if ipc is not None:
        if ipc < 0.5:
            diagnosis.append(f"{src} IPC={ipc:.2f} 极低 → pipeline 严重 stall，可能是 load-store 依赖或长延迟 cache miss")
        elif ipc < 1.5:
            diagnosis.append(f"{src} IPC={ipc:.2f} 偏低 → 存在 pipeline 停顿，结合 cache miss 率判断瓶颈")
        else:
            diagnosis.append(f"{src} IPC={ipc:.2f} 良好")

    branch_miss = metrics.get("branch_miss_rate_pct")
    if branch_miss is not None:
        if branch_miss > 10:
            diagnosis.append(f"{src} 分支预测失败率 {branch_miss:.1f}% 偏高 → 考虑 branchless 写法或减少循环内 if")
        elif branch_miss > 5:
            diagnosis.append(f"{src} 分支预测失败率 {branch_miss:.1f}% 中等")

    tlb_miss = metrics.get("tlb_miss_rate_pct")
    if tlb_miss is not None and tlb_miss > 2:
        diagnosis.append(f"{src} TLB miss 率 {tlb_miss:.1f}% 偏高 → 内存访问跨大地址空间，考虑数据排布优化或 hugepages")

    if profiler == "cachegrind" and not diagnosis:
        diagnosis.append(f"{src} cachegrind 运行成功但未解析到有效指标，请查看 raw_perf_output")

    return diagnosis


# ============================================================================
# 8. 环境探测工具
# ============================================================================

@tool("get_environment_info")
def get_environment_info() -> str:
    """
    获取当前执行环境信息：Python 版本、GPU、编译器、可用命令等。
    Agent 可用此了解运行环境，决定使用哪种编译/测试策略。
    返回 JSON: {python_version, gpu, compilers, available_commands, cwd}
    """
    emit_tool_call("get_environment_info", {})
    info: Dict[str, Any] = {
        "cwd": os.getcwd(),
        "python_version": sys.version,
        "available_commands": {},
        "compilers": {},
        "gpu": None,
    }

    # 检查关键命令
    for cmd in ["python", "python3", "pip", "gcc", "g++", "nvcc", "make", "cmake",
                "pytest", "ninja", "cargo", "go"]:
        try:
            r = subprocess.run(["which", cmd], capture_output=True, text=True, timeout=3)
            info["available_commands"][cmd] = r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            info["available_commands"][cmd] = None

    # 获取编译器版本
    for compiler, flag in [("gcc", "--version"), ("g++", "--version"), ("nvcc", "--version")]:
        if info["available_commands"].get(compiler):
            try:
                r = subprocess.run([compiler, flag], capture_output=True, text=True, timeout=5)
                info["compilers"][compiler] = r.stdout.split("\n")[0] if r.returncode == 0 else None
            except Exception:
                pass

    # GPU 信息
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if r.returncode == 0:
            info["gpu"] = r.stdout.strip().split("\n")
    except Exception:
        info["gpu"] = None

    result = json.dumps(info, ensure_ascii=False, indent=2)
    emit_tool_result("get_environment_info", f"python={sys.version.split()[0]}", True)
    return result


@tool("store_final_report")
def store_final_report(report_json: str) -> str:
    """
    将最终报告存入 Agent 上下文，供 Crew 主程序读取。
    - report_json: JSON 格式的最终报告（包含性能数据、编译/测试结果等）
    返回 JSON: {success}
    """
    emit_tool_call("store_final_report", {})
    _agent_memory["final_report"] = report_json
    emit_tool_result("store_final_report", "报告已存储", True)
    return json.dumps({"success": True, "message": "最终报告已存入上下文"})


# ============================================================================
# 9. 结构化代码载体写入工具
# ============================================================================

@tool("write_code_payload")
def write_code_payload(remote_folder: str) -> str:
    """
    将 Agent 上下文中存储的结构化代码载体（source_code / extension_code /
    setup_code / ut_code）一次性写入 remote_folder。

    文件名从上下文读取（source_filename / extension_filename /
    setup_filename / ut_filename），若上下文中不存在则使用默认值。

    调用此工具前，Crew 主程序已将各字段写入 _agent_memory（上下文），
    Agent 直接调用即可，无需手动传入代码内容。

    - remote_folder: 目标目录（通常与上下文中的 remote_folder 一致）
    返回 JSON: {success, written_files, skipped_parts, remote_folder}
    """
    emit_tool_call("write_code_payload", {"remote_folder": remote_folder})

    PART_KEYS = [
        ("source_code",    "source_filename",    "kernel.py"),
        ("extension_code", "extension_filename", "extension.py"),
        ("setup_code",     "setup_filename",     "setup.py"),
        ("ut_code",        "ut_filename",        "test_kernel.py"),
    ]

    try:
        os.makedirs(remote_folder, exist_ok=True)
        written: list = []
        skipped: list = []

        for content_key, filename_key, default_name in PART_KEYS:
            content = _agent_memory.get(content_key)
            if content is None:
                skipped.append(content_key)
                continue
            filename = _agent_memory.get(filename_key, default_name)
            file_path = os.path.join(remote_folder, filename)
            # 支持子目录（如 src/kernel.cu）
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            written.append({"part": content_key, "file": file_path})

        result = json.dumps({
            "success": True,
            "remote_folder": remote_folder,
            "written_files": written,
            "skipped_parts": skipped,
            "message": f"已写入 {len(written)} 个代码部分，跳过 {len(skipped)} 个空部分",
        }, ensure_ascii=False, indent=2)
        emit_tool_result("write_code_payload", f"写入 {len(written)} 个文件", True)
        return result
    except Exception as e:
        emit_tool_error("write_code_payload", str(e))
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


@tool("get_payload_summary")
def get_payload_summary() -> str:
    """
    返回当前上下文中代码载体的概要信息（各部分是否存在、文件名、代码行数等）。
    Agent 可用此确认载体已正确加载后再开始写入。
    返回 JSON: {parts: [...], remote_folder, commands}
    """
    emit_tool_call("get_payload_summary", {})

    PARTS = [
        ("source_code",    "source_filename",    "kernel.py"),
        ("extension_code", "extension_filename", "extension.py"),
        ("setup_code",     "setup_filename",     "setup.py"),
        ("ut_code",        "ut_filename",        "test_kernel.py"),
    ]
    parts_info = []
    for content_key, filename_key, default_name in PARTS:
        content = _agent_memory.get(content_key)
        parts_info.append({
            "part":     content_key,
            "filename": _agent_memory.get(filename_key, default_name),
            "present":  content is not None,
            "lines":    len(content.splitlines()) if content else 0,
        })

    summary = {
        "remote_folder": _agent_memory.get("remote_folder", ""),
        "parts": parts_info,
        "commands": {
            "build_command": _agent_memory.get("build_command"),
            "test_command":  _agent_memory.get("test_command"),
            "bench_command": _agent_memory.get("bench_command"),
        },
    }
    result = json.dumps(summary, ensure_ascii=False, indent=2)
    emit_tool_result("get_payload_summary", f"{sum(p['present'] for p in parts_info)} 个部分已加载", True)
    return result


# ============================================================================
# 工具列表 - 供 Crew 直接使用
# ============================================================================
ALL_EVALUATE_TOOLS = [
    # 上下文管理
    store_context,
    retrieve_context,
    get_fix_attempt_count,
    increment_fix_attempt,
    reset_fix_attempts,
    # 载体工具（新）
    write_code_payload,
    get_payload_summary,
    # 文件操作
    write_code_to_folder,
    write_multiple_files,
    read_file_content,
    list_folder_files,
    # 命令执行
    run_shell_command,
    # 编译 / 构建
    generate_pyproject_toml,
    compile_code,
    # 测试 / 分析 / 修复
    run_unit_tests,
    analyze_test_failure,
    apply_code_fix,
    patch_code_file,
    # Benchmark
    generate_bench_script,
    run_performance_benchmark,
    run_perf_stat,
    # 环境 / 报告
    get_environment_info,
    store_final_report,
]
