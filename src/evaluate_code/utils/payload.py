"""
CodePayload - 代码评估输入载体

定义传入远端 Agent 的标准数据结构。
设计原则：字段可扩展，每个部分独立可选，便于后续增加新的评测维度。

当前字段：
  source_code     核心 Kernel 实现代码（必填）
  extension_code  Python/C++ 扩展绑定代码（如 pybind11、torch.utils.cpp_extension）
  setup_code      构建脚本内容（如 setup.py、CMakeLists.txt）
  ut_code         单元测试代码（pytest / unittest）
  remote_folder   代码写入和执行的目录路径（必填）

可选覆盖（文件名）：
  source_filename     默认 "kernel.py"
  extension_filename  默认 "extension.py"
  setup_filename      默认 "setup.py"
  ut_filename         默认 "test_kernel.py"

可选覆盖（命令）：
  build_command   编译命令（None 则 Agent 自动探测）
  test_command    测试命令（None 则 Agent 自动探测）
  bench_command   Benchmark 命令（None 则 Agent 自动探测）

扩展预留（未来）：
  correctness_config  正确性测试配置（如指定参考模型路径、数据集等）
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any
import json


# ============================================================================
# 默认文件名映射
# ============================================================================
DEFAULT_FILENAMES = {
    "source":    "kernel.py",
    "extension": "extension.py",
    "setup":     "setup.py",
    "ut":        "test_kernel.py",
}


@dataclass
class CodePayload:
    """
    传入远端 Evaluate Agent 的标准输入载体。

    必填字段：
      remote_folder  工作目录
      source_code    核心 Kernel 实现代码

    可选字段（代码内容）：
      extension_code  扩展绑定代码
      setup_code      构建脚本内容
      ut_code         单元测试代码

    可选字段（文件名覆盖）：
      source_filename / extension_filename / setup_filename / ut_filename

    可选字段（命令覆盖）：
      build_command / test_command / bench_command

    扩展字段：
      extra  任意附加配置，供未来扩展使用
    """
    # ── 必填 ──
    remote_folder: str
    source_code: str

    # ── 可选代码部分 ──
    extension_code: Optional[str] = None
    setup_code: Optional[str] = None
    ut_code: Optional[str] = None

    # ── 文件名覆盖 ──
    source_filename: str = DEFAULT_FILENAMES["source"]
    extension_filename: str = DEFAULT_FILENAMES["extension"]
    setup_filename: str = DEFAULT_FILENAMES["setup"]
    ut_filename: str = DEFAULT_FILENAMES["ut"]

    # ── 命令覆盖 ──
    build_command: Optional[str] = None
    test_command: Optional[str] = None
    bench_command: Optional[str] = None

    # ── 扩展预留 ──
    extra: Dict[str, Any] = field(default_factory=dict)

    # ── 新增字段 ──
    # SSH 远端连接配置（host / user / password / folder / ut_path）
    remote: Optional[Dict[str, Any]] = None
    # 优化迭代元信息（method_name / current_iter / main_opt_round）
    meta: Optional[Dict[str, Any]] = None
    # 执行限制（max_repair_try 等）
    limits: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # 便捷方法
    # ------------------------------------------------------------------

    def to_files_dict(self) -> Dict[str, str]:
        """
        将所有非空代码部分组装成 {filename: content} 字典，
        供 write_multiple_files 工具直接使用。
        """
        files: Dict[str, str] = {}
        files[self.source_filename] = self.source_code
        if self.extension_code is not None:
            files[self.extension_filename] = self.extension_code
        if self.setup_code is not None:
            files[self.setup_filename] = self.setup_code
        if self.ut_code is not None:
            files[self.ut_filename] = self.ut_code
        return files

    def to_context_dict(self) -> Dict[str, str]:
        """
        将 Payload 展开为 Agent 上下文 key-value 字典，
        供 EvaluateCodeCrew._load_payload_to_context() 使用。
        """
        ctx: Dict[str, str] = {
            "remote_folder":      self.remote_folder,
            "source_code":        self.source_code,
            "source_filename":    self.source_filename,
            "extension_filename": self.extension_filename,
            "setup_filename":     self.setup_filename,
            "ut_filename":        self.ut_filename,
            # 所有文件打包为 JSON，供 write_multiple_files 调用
            "code_files_json":    json.dumps(self.to_files_dict(), ensure_ascii=False),
        }
        # 可选代码部分
        if self.extension_code is not None:
            ctx["extension_code"] = self.extension_code
        if self.setup_code is not None:
            ctx["setup_code"] = self.setup_code
        if self.ut_code is not None:
            ctx["ut_code"] = self.ut_code
        # 命令覆盖
        if self.build_command:
            ctx["build_command"] = self.build_command
        if self.test_command:
            ctx["test_command"] = self.test_command
        if self.bench_command:
            ctx["bench_command"] = self.bench_command
        # 扩展字段
        if self.extra:
            ctx["extra"] = json.dumps(self.extra, ensure_ascii=False)
        # 远端配置
        if self.remote:
            ctx["remote"] = json.dumps(self.remote, ensure_ascii=False)
            # SSH 连接信息单独暴露为顶层 key，便于 Agent 首接使用
            ctx["remote_host"]    = str(self.remote.get("host", ""))
            ctx["remote_user"]    = str(self.remote.get("user", ""))
            ctx["remote_ut_path"] = str(self.remote.get("ut_path", ""))
        # 元信息
        if self.meta:
            ctx["meta"] = json.dumps(self.meta, ensure_ascii=False)
            ctx["method_name"]    = str(self.meta.get("method_name", ""))
            ctx["current_iter"]   = str(self.meta.get("current_iter", ""))
        # 执行限制
        if self.limits:
            ctx["limits"] = json.dumps(self.limits, ensure_ascii=False)
            ctx["max_repair_try"] = str(self.limits.get("max_repair_try", ""))
        return ctx

    def to_json(self) -> str:
        """序列化为 JSON 字符串"""
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, data: str) -> "CodePayload":
        """从 JSON 字符串反序列化"""
        d = json.loads(data)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_dict(cls, d: dict) -> "CodePayload":
        """从 dict 构建，忽略未知字段"""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def validate(self) -> None:
        """基本校验，不满足则抛出 ValueError"""
        if not self.remote_folder:
            raise ValueError("remote_folder 不能为空")
        if not self.source_code:
            raise ValueError("source_code 不能为空")
