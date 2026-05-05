"""
test_api_server.py - API Server 功能测试脚本

测试模式：
  1. 直接导入测试（无需启动 HTTP 服务）：
       python3 test_api_server.py --mode direct

  2. HTTP 同步接口测试（需先启动 api_server）：
       python3 test_api_server.py --mode http

  3. HTTP 流式接口测试（SSE）：
       python3 test_api_server.py --mode stream

  4. 全部模式：
       python3 test_api_server.py --mode all

启动 api_server 命令（另开终端）：
  cd /home/sdp/changrui/evaluate_code/src
  source /home/sdp/changrui/.venv/bin/activate
  uvicorn evaluate_code.api_server:app --host 0.0.0.0 --port 8001 --reload
"""

import sys
import os
import json
import argparse
import time
from datetime import datetime

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__)))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# ============================================================================
# 测试载荷（来自对话中的真实输入）
# ============================================================================

SOURCE_CODE = r"""#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

/**
 * intel_create_flashinfer_kv_indices_kernel.cpp
 *
 * Implementation of the scatter-gather kernel for FlashInfer KV indices.
 * Uses at::parallel_for to distribute work across CPU cores.
 * Optimized for Intel architectures using vectorized access patterns via ATen.
 */

template <typename idx_t>
void create_flashinfer_kv_indices_kernel_impl(
    const idx_t* __restrict__ req_to_token_ptr,
    const int32_t* __restrict__ req_pool_indices_ptr,
    const int32_t* __restrict__ page_kernel_lens_ptr,
    const int64_t* __restrict__ kv_indptr,
    idx_t* __restrict__ kv_indices_ptr,
    int64_t batch_size,
    int64_t max_context_len) {

    at::parallel_for(0, batch_size, 0, [&](int64_t begin, int64_t end) {
        for (int64_t pid = begin; pid < end; ++pid) {
            int32_t req_pool_index = req_pool_indices_ptr[pid];
            int64_t kv_indices_offset = kv_indptr[pid];
            int32_t page_len = page_kernel_lens_ptr[pid];

            int32_t kv_start = 0;
            int32_t kv_end = kv_start + page_len;

            const int64_t req_stride = max_context_len;
            const int64_t input_base_offset = (int64_t)req_pool_index * req_stride;

            for (int32_t i = 0; i < page_len; ++i) {
                int64_t src_idx = input_base_offset + kv_start + i;
                int64_t dst_idx = kv_indices_offset + i;
                kv_indices_ptr[dst_idx] = (idx_t)req_to_token_ptr[src_idx];
            }
        }
    });
}
"""

EXTENSION_CODE = r"""#include <torch/extension.h>
#include <ATen/ATen.h>

template <typename idx_t>
void create_flashinfer_kv_indices_kernel_impl(
    const idx_t* __restrict__ req_to_token_ptr,
    const int32_t* __restrict__ req_pool_indices_ptr,
    const int32_t* __restrict__ page_kernel_lens_ptr,
    const int64_t* __restrict__ kv_indptr,
    idx_t* __restrict__ kv_indices_ptr,
    int64_t batch_size,
    int64_t max_context_len);

void create_flashinfer_kv_indices(
    at::Tensor req_to_token_ptr,
    at::Tensor req_pool_indices_ptr,
    at::Tensor page_kernel_lens_ptr,
    at::Tensor kv_indptr,
    at::Tensor kv_indices_ptr,
    int64_t max_context_len) {

    TORCH_CHECK(req_to_token_ptr.device().is_cpu(), "req_to_token_ptr must be on CPU");
    TORCH_CHECK(req_pool_indices_ptr.device().is_cpu(), "req_pool_indices_ptr must be on CPU");
    TORCH_CHECK(page_kernel_lens_ptr.device().is_cpu(), "page_kernel_lens_ptr must be on CPU");
    TORCH_CHECK(kv_indptr.device().is_cpu(), "kv_indptr must be on CPU");
    TORCH_CHECK(kv_indices_ptr.device().is_cpu(), "kv_indices_ptr must be on CPU");

    int64_t batch_size = req_pool_indices_ptr.size(0);

    AT_DISPATCH_INDEX_TYPES(req_to_token_ptr.scalar_type(), "create_flashinfer_kv_indices_kernel", ([&] {
        create_flashinfer_kv_indices_kernel_impl<scalar_t>(
            req_to_token_ptr.data_ptr<scalar_t>(),
            req_pool_indices_ptr.data_ptr<int32_t>(),
            page_kernel_lens_ptr.data_ptr<int32_t>(),
            kv_indptr.data_ptr<int64_t>(),
            kv_indices_ptr.data_ptr<scalar_t>(),
            batch_size,
            max_context_len
        );
    }));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("create_flashinfer_kv_indices", &create_flashinfer_kv_indices,
          "Create FlashInfer KV indices (Intel CPU implementation)");
}
"""

SETUP_CODE = r"""from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension
import os

extension_name = "intel_create_flashinfer_kv_indices"

setup(
    name=extension_name,
    ext_modules=[
        CppExtension(
            name=extension_name,
            sources=[
                "intel_create_flashinfer_kv_indices_kernel.cpp",
                "create_flashinfer_kv_indices_extension.cpp",
            ],
            extra_compile_args=[
                "-O3",
                "-mavx2",
                "-mfma",
                "-fopenmp",
                "-march=native",
            ],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    install_requires=["torch"],
    zip_safe=False,
)
"""

UT_CODE = r"""import unittest

import numpy as np
import torch

from intel_create_flashinfer_kv_indices import create_flashinfer_kv_indices
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=7, suite="stage-b-test-1-gpu-small")
register_amd_ci(est_time=10, suite="stage-b-test-1-gpu-small-amd")


class TestCreateKvIndices(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_default_device(get_device())

    def _run_test(self, batch, max_batch, max_context_len):
        device = get_device()
        req_to_token = torch.arange(
            max_batch * max_context_len, dtype=torch.int32, device=device
        ).reshape((max_batch, max_context_len))
        req_pool_indices = torch.tensor(
            torch.from_numpy(
                np.random.choice(range(max_batch), size=batch, replace=False)
            ),
            dtype=torch.int32,
            device=device,
        )
        paged_kernel_lens = torch.tensor(
            torch.from_numpy(
                np.random.choice(range(1, max_context_len + 1), size=batch, replace=False)
            ),
            dtype=torch.int32,
            device=device,
        )

        kv_indptr = torch.zeros((batch + 1,), dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        req_pool_indices_cpu = req_pool_indices.cpu().numpy()
        paged_kernel_lens_cpu = paged_kernel_lens.cpu().numpy()
        req_to_token_cpu = req_to_token.cpu().numpy()

        kv_indices_ref = torch.cat(
            [
                torch.from_numpy(req_to_token_cpu[req_pool_indices_cpu[i], : paged_kernel_lens_cpu[i]])
                for i in range(batch)
            ],
            dim=0,
        ).to(device).contiguous()

        kv_indices_intel = torch.empty(
            kv_indptr[-1].item(), dtype=torch.int32, device=device
        )

        create_flashinfer_kv_indices(
            req_to_token.cpu(),
            req_pool_indices.cpu(),
            paged_kernel_lens.cpu(),
            kv_indptr.cpu(),
            kv_indices_intel.cpu(),
            max_context_len,
        )
        kv_indices_intel = kv_indices_intel.to(device)

        self.assertTrue(torch.equal(kv_indices_ref, kv_indices_intel))

    def test_create_kvindices(self):
        BATCH = [1, 37, 1786]
        MAX_BATCH = 4096
        MAX_CONTEXT_LEN = 4096
        for batch in BATCH:
            self._run_test(batch, MAX_BATCH, MAX_CONTEXT_LEN)


if __name__ == "__main__":
    unittest.main()
"""

# ============================================================================
# 完整请求体（与对话中输入完全一致）
# ============================================================================

TEST_REQUEST = {
    "remote_folder": "/home/yuchangrui/intel_create_flashinfer_kv_indices",
    "source_code": SOURCE_CODE,
    "extension_code": EXTENSION_CODE,
    "setup_code": SETUP_CODE,
    "ut_code": UT_CODE,
    "source_filename": "intel_create_flashinfer_kv_indices_kernel.cpp",
    "extension_filename": "create_flashinfer_kv_indices_extension.cpp",
    "setup_filename": "setup.py",
    "ut_filename": "test_create_kvindices_new.py",
    "build_command": None,
    "test_command": None,
    "bench_command": None,
    "extra": None,
    "meta": {
        "method_name": "create_flashinfer_kv_indices",
        "current_iter": 2,
        "main_opt_round": 0,
    },
    "remote": {
        "host": "10.239.60.71",
        "user": "yuchangrui",
        "password": "Ycr2wy1314",
        "folder": "/home/yuchangrui/intel_create_flashinfer_kv_indices",
        "ut_path": "/home/yuchangrui/intel_create_flashinfer_kv_indices/test_create_kvindices_new.py",
    },
    "code": {
        "source_code": SOURCE_CODE,
        "extension_code": EXTENSION_CODE,
        "setup_code": SETUP_CODE,
        "ut_code": UT_CODE,
        "final_ut_code": UT_CODE,
        "source_filename": "intel_create_flashinfer_kv_indices_kernel.cpp",
        "extension_filename": "create_flashinfer_kv_indices_extension.cpp",
        "setup_filename": "setup.py",
        "ut_filename": "test_create_kvindices_new.py",
    },
    "limits": {
        "max_repair_try": 3,
    },
}

# ============================================================================
# ANSI 颜色
# ============================================================================
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
DIM    = "\033[2m"


def _ts():
    return datetime.now().strftime("%H:%M:%S")


def _ok(msg):
    print(f"{GREEN}[{_ts()}] ✓ {msg}{RESET}")


def _fail(msg):
    print(f"{RED}[{_ts()}] ✗ {msg}{RESET}")


def _info(msg):
    print(f"{DIM}[{_ts()}] {msg}{RESET}")


def _header(msg):
    print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
    print(f"{BOLD}{CYAN}  {msg}{RESET}")
    print(f"{BOLD}{CYAN}{'─'*60}{RESET}")


# ============================================================================
# 模式 1：直接导入测试（不启动 HTTP 服务）
# ============================================================================

def test_direct():
    """验证 EvaluateRequest → CodePayload 的字段映射，不依赖 HTTP 服务"""
    _header("直接导入测试 (direct)")

    from evaluate_code.api_server import EvaluateRequest

    # ── 1. 构造请求对象 ──
    req = EvaluateRequest(**TEST_REQUEST)
    _ok("EvaluateRequest 构造成功")

    # ── 2. 转换为 CodePayload ──
    payload = req.to_payload()
    _ok("to_payload() 转换成功")

    # ── 3. 字段验证 ──
    checks = [
        ("remote_folder",
         payload.remote_folder == "/home/yuchangrui/intel_create_flashinfer_kv_indices",
         payload.remote_folder),
        ("source_filename",
         payload.source_filename == "intel_create_flashinfer_kv_indices_kernel.cpp",
         payload.source_filename),
        ("extension_filename",
         payload.extension_filename == "create_flashinfer_kv_indices_extension.cpp",
         payload.extension_filename),
        ("ut_filename",
         payload.ut_filename == "test_create_kvindices_new.py",
         payload.ut_filename),
        ("source_code 非空",
         bool(payload.source_code),
         f"{len(payload.source_code)} chars"),
        ("extension_code 非空",
         bool(payload.extension_code),
         f"{len(payload.extension_code)} chars"),
        ("setup_code 非空",
         bool(payload.setup_code),
         f"{len(payload.setup_code)} chars"),
        ("ut_code 非空",
         bool(payload.ut_code),
         f"{len(payload.ut_code)} chars"),
        ("remote.host",
         payload.remote and payload.remote.get("host") == "10.239.60.71",
         payload.remote),
        ("meta.method_name",
         payload.meta and payload.meta.get("method_name") == "create_flashinfer_kv_indices",
         payload.meta),
        ("limits.max_repair_try",
         payload.limits and payload.limits.get("max_repair_try") == 3,
         payload.limits),
    ]

    all_pass = True
    for name, ok, detail in checks:
        if ok:
            _ok(f"{name}: {detail}")
        else:
            _fail(f"{name}: {detail}")
            all_pass = False

    # ── 4. to_context_dict 验证 ──
    ctx = payload.to_context_dict()
    expected_keys = [
        "remote_folder", "source_code", "code_files_json",
        "remote", "remote_host", "remote_user", "remote_ut_path",
        "meta", "method_name", "current_iter",
        "limits", "max_repair_try",
    ]
    _info("检查 to_context_dict() 键...")
    for key in expected_keys:
        if key in ctx:
            _ok(f"  ctx['{key}'] = {str(ctx[key])[:60]}")
        else:
            _fail(f"  ctx 中缺少 '{key}'")
            all_pass = False

    # ── 5. 检查 code_files_json 包含全部文件 ──
    files_dict = json.loads(ctx["code_files_json"])
    expected_files = [
        "intel_create_flashinfer_kv_indices_kernel.cpp",
        "create_flashinfer_kv_indices_extension.cpp",
        "setup.py",
        "test_create_kvindices_new.py",
    ]
    _info("检查 code_files_json 内容...")
    for fname in expected_files:
        if fname in files_dict:
            _ok(f"  文件存在: {fname} ({len(files_dict[fname])} chars)")
        else:
            _fail(f"  文件缺失: {fname}")
            all_pass = False

    # ── 6. validate() 不抛异常 ──
    try:
        payload.validate()
        _ok("payload.validate() 通过")
    except ValueError as e:
        _fail(f"payload.validate() 失败: {e}")
        all_pass = False

    print()
    if all_pass:
        _ok("【直接导入测试】全部通过")
    else:
        _fail("【直接导入测试】存在失败项")
    return all_pass


# ============================================================================
# 模式 2：HTTP 同步接口测试
# ============================================================================

def test_http(base_url: str = "http://localhost:8001"):
    """通过 HTTP POST /evaluate 测试同步接口"""
    _header(f"HTTP 同步接口测试 (POST {base_url}/evaluate)")

    try:
        import requests
    except ImportError:
        _fail("requests 未安装: pip install requests")
        return False

    # ── 健康检查 ──
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
        _ok(f"健康检查通过: {r.json()}")
    except Exception as e:
        _fail(f"健康检查失败（服务未启动？）: {e}")
        return False

    # ── 发送评估请求 ──
    _info(f"发送 POST /evaluate ...")
    start = time.time()
    try:
        r = requests.post(
            f"{base_url}/evaluate",
            json=TEST_REQUEST,
            timeout=300,
        )
        elapsed = time.time() - start
        _info(f"响应耗时: {elapsed:.1f}s, 状态码: {r.status_code}")

        if r.status_code == 200:
            result = r.json()
            _ok(f"status: {result.get('status')}")
            _info(f"report keys: {list((result.get('report') or {}).keys())}")
            _info(f"performance_metrics: {result.get('performance_metrics')}")
            print(f"\n{DIM}完整响应（前 1000 字符）:{RESET}")
            print(json.dumps(result, ensure_ascii=False, indent=2)[:1000])
            return True
        else:
            _fail(f"HTTP {r.status_code}: {r.text[:500]}")
            return False

    except Exception as e:
        _fail(f"请求异常: {e}")
        return False


# ============================================================================
# 模式 3：HTTP 流式接口测试（SSE）
# ============================================================================

def test_stream(base_url: str = "http://localhost:8001"):
    """通过 HTTP POST /evaluate/stream 测试流式 SSE 接口"""
    _header(f"HTTP 流式接口测试 (POST {base_url}/evaluate/stream)")

    try:
        import requests
    except ImportError:
        _fail("requests 未安装: pip install requests")
        return False

    # ── 健康检查 ──
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
        _ok(f"健康检查通过: {r.json()}")
    except Exception as e:
        _fail(f"健康检查失败（服务未启动？）: {e}")
        return False

    # ── 流式请求 ──
    _info("发送 POST /evaluate/stream (SSE)...")
    event_count = 0
    final_result = None
    start = time.time()

    try:
        with requests.post(
            f"{base_url}/evaluate/stream",
            json=TEST_REQUEST,
            stream=True,
            timeout=600,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            resp.raise_for_status()
            current_event = None
            for line in resp.iter_lines():
                if not line:
                    continue
                decoded = line.decode("utf-8") if isinstance(line, bytes) else line

                if decoded.startswith("event:"):
                    current_event = decoded[len("event:"):].strip()
                elif decoded.startswith("data:"):
                    raw = decoded[len("data:"):].strip()
                    try:
                        data = json.loads(raw)
                    except Exception:
                        data = raw

                    event_count += 1
                    elapsed = time.time() - start

                    if current_event == "done":
                        _ok(f"[{elapsed:.1f}s] 流结束 (共 {event_count} 个事件)")
                        break
                    elif current_event == "completed":
                        final_result = data
                        _ok(f"[{elapsed:.1f}s] completed: status={data.get('status')}")
                    elif current_event == "error":
                        _fail(f"[{elapsed:.1f}s] error: {data.get('error')}")
                    elif current_event in ("tool_started", "tool_completed", "tool_error"):
                        tool = data.get("tool", "?")
                        msg = data.get("message", "")
                        _info(f"[{elapsed:.1f}s] {current_event}: {tool} — {msg}")
                    elif current_event == "thinking":
                        _info(f"[{elapsed:.1f}s] 🤔 {data.get('message', '')}")
                    elif current_event == "flow_started":
                        _ok(f"[{elapsed:.1f}s] flow_started: {data.get('message')}")
                    else:
                        _info(f"[{elapsed:.1f}s] {current_event}: {str(data)[:120]}")

        if final_result:
            print(f"\n{DIM}最终报告（前 800 字符）:{RESET}")
            print(json.dumps(final_result, ensure_ascii=False, indent=2)[:800])
        return final_result is not None

    except Exception as e:
        _fail(f"流式请求异常: {e}")
        return False


# ============================================================================
# 入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="evaluate_code API Server 测试脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
模式说明:
  direct  — 直接导入测试，无需启动 HTTP 服务，仅验证字段映射
  http    — HTTP 同步接口 POST /evaluate
  stream  — HTTP 流式接口 POST /evaluate/stream (SSE)
  all     — 依次运行全部模式
""",
    )
    parser.add_argument(
        "--mode",
        choices=["direct", "http", "stream", "all"],
        default="direct",
        help="测试模式 (默认: direct)",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8001",
        help="API Server 地址 (默认: http://localhost:8001)",
    )
    args = parser.parse_args()

    results = {}

    if args.mode in ("direct", "all"):
        results["direct"] = test_direct()

    if args.mode in ("http", "all"):
        results["http"] = test_http(args.url)

    if args.mode in ("stream", "all"):
        results["stream"] = test_stream(args.url)

    # 汇总
    print(f"\n{BOLD}{'═'*60}{RESET}")
    print(f"{BOLD}测试汇总{RESET}")
    all_pass = True
    for name, ok in results.items():
        status = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"  {name:10s}: {status}")
        if not ok:
            all_pass = False
    print(f"{BOLD}{'═'*60}{RESET}\n")

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
