"""
Evaluate Code - 快速本地测试入口

本文件用于本地开发调试：直接在下方 TEST_PAYLOAD 中填写测试数据，
然后 `python main.py` 即可运行，无需传入任何命令行参数。

生产环境请使用 api_server.py（FastAPI），通过 HTTP 请求传入 CodePayload。
"""
import sys
import os
import json

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# ============================================================================
# ✏️  在此处填写测试数据，直接运行 `python main.py` 即可触发评测
# ============================================================================

TEST_PAYLOAD = {
    # ── 必填 ──────────────────────────────────────────────────────────────
    "remote_folder": "/home/sdp/changrui/test",

    # source_code：核心 Kernel 实现
    "source_code": """
// Filename: intel_create_flashinfer_kv_indices_kernel.cpp
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include <c10/util/Exception.h>

template <typename scalar_t>
void create_flashinfer_kv_indices_kernel_impl(
    const scalar_t* __restrict__ req_to_token_ptr,
    const scalar_t* __restrict__ req_pool_indices_ptr,
    const scalar_t* __restrict__ page_kernel_lens_ptr,
    const scalar_t* __restrict__ kv_indptr,
    const scalar_t* __restrict__ kv_start_idx,
    scalar_t* __restrict__ kv_indices_ptr,
    int64_t req_to_token_stride,
    int64_t batch_size) {
  
  // Parallelize over the batch dimension
  at::parallel_for(0, batch_size, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      // 1. Determine the source row in req_to_token
      int64_t req_pool_index = req_pool_indices_ptr[i];

      // 2. Calculate write offset in kv_indices
      int64_t kv_indices_offset = kv_indptr[i];

      // 3. Calculate read start offset (optional)
      int64_t kv_start = 0;
      if (kv_start_idx) {
        kv_start = kv_start_idx[i];
      }

      // 4. Determine the number of elements to copy (length)
      int64_t kv_len = page_kernel_lens_ptr[i];

      // 5. Calculate base pointers
      const scalar_t* src_base = req_to_token_ptr + req_pool_index * req_to_token_stride + kv_start;
      scalar_t* dst_base = kv_indices_ptr + kv_indices_offset;

      // 6. Simple copy loop
      for (int64_t j = 0; j < kv_len; ++j) {
        dst_base[j] = src_base[j];
      }
    }
  });
}

void create_flashinfer_kv_indices_cpu_kernel(
    at::Tensor req_to_token,
    at::Tensor req_pool_indices,
    at::Tensor page_kernel_lens,
    at::Tensor kv_indptr,
    at::Tensor kv_start_idx, // Optional tensor
    at::Tensor kv_indices,
    int64_t req_to_token_stride) {

  int64_t batch_size = req_pool_indices.size(0);

  AT_DISPATCH_INTEGRAL_TYPES(req_to_token.scalar_type(), "create_flashinfer_kv_indices_cpu_kernel", ([&] {
    const scalar_t* req_to_token_ptr = req_to_token.data_ptr<scalar_t>();
    const scalar_t* req_pool_indices_ptr = req_pool_indices.data_ptr<scalar_t>();
    const scalar_t* page_kernel_lens_ptr = page_kernel_lens.data_ptr<scalar_t>();
    const scalar_t* kv_indptr_ptr = kv_indptr.data_ptr<scalar_t>();
    
    const scalar_t* kv_start_idx_ptr = nullptr;
    if (kv_start_idx.defined()) {
        kv_start_idx_ptr = kv_start_idx.data_ptr<scalar_t>();
    }

    scalar_t* kv_indices_ptr = kv_indices.data_ptr<scalar_t>();

    create_flashinfer_kv_indices_kernel_impl<scalar_t>(
        req_to_token_ptr,
        req_pool_indices_ptr,
        page_kernel_lens_ptr,
        kv_indptr_ptr,
        kv_start_idx_ptr,
        kv_indices_ptr,
        req_to_token_stride,
        batch_size
    );
  }));
}
""",

    # ── 可选代码部分 ────────────────────────────────────────────────────────
    # extension_code：pybind11 / torch.utils.cpp_extension 绑定代码
    "extension_code": """// Filename: create_flashinfer_kv_indices_extension.cpp
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <torch/library.h>

// Declare the kernel implementation
void create_flashinfer_kv_indices_cpu_kernel(
    at::Tensor req_to_token,
    at::Tensor req_pool_indices,
    at::Tensor page_kernel_lens,
    at::Tensor kv_indptr,
    at::Tensor kv_start_idx,
    at::Tensor kv_indices,
    int64_t req_to_token_stride);

// Binding definition
at::Tensor create_flashinfer_kv_indices(
    at::Tensor req_to_token,
    at::Tensor req_pool_indices,
    at::Tensor page_kernel_lens,
    at::Tensor kv_indptr,
    c10::optional<at::Tensor> kv_start_idx_opt,
    at::Tensor kv_indices,
    int64_t req_to_token_stride) {

  // Handle optional tensor
  at::Tensor kv_start_idx;
  if (kv_start_idx_opt.has_value()) {
      kv_start_idx = kv_start_idx_opt.value();
  } else {
      // Create a dummy undefined tensor or empty tensor to pass None logic
      kv_start_idx = at::Tensor(); 
  }

  // Input checks
  TORCH_CHECK(req_to_token.is_cpu(), "req_to_token must be on CPU");
  TORCH_CHECK(req_pool_indices.is_cpu(), "req_pool_indices must be on CPU");
  TORCH_CHECK(page_kernel_lens.is_cpu(), "page_kernel_lens must be on CPU");
  TORCH_CHECK(kv_indptr.is_cpu(), "kv_indptr must be on CPU");
  TORCH_CHECK(kv_indices.is_cpu(), "kv_indices must be on CPU");
  
  TORCH_CHECK(req_to_token.scalar_type() == at::kInt, "req_to_token must be int32");
  TORCH_CHECK(req_pool_indices.scalar_type() == at::kInt, "req_pool_indices must be int32");
  TORCH_CHECK(page_kernel_lens.scalar_type() == at::kInt, "page_kernel_lens must be int32");
  TORCH_CHECK(kv_indptr.scalar_type() == at::kInt, "kv_indptr must be int32");
  TORCH_CHECK(kv_indices.scalar_type() == at::kInt, "kv_indices must be int32");

  // Check tensor dimensions
  TORCH_CHECK(req_to_token.dim() >= 1, "req_to_token must have at least 1 dimension");
  TORCH_CHECK(req_pool_indices.size(0) == page_kernel_lens.size(0), 
              "req_pool_indices and page_kernel_lens must have the same batch size");
  TORCH_CHECK(req_pool_indices.size(0) <= kv_indptr.size(0), 
              "kv_indptr must have at least batch_size elements");
  
  // Check if kv_indices has enough space
  int64_t total_kv_len = kv_indptr[req_pool_indices.size(0)].item<int64_t>();
  TORCH_CHECK(kv_indices.numel() >= total_kv_len, 
              "kv_indices must have enough space for all KV indices");

  // Call the kernel
  create_flashinfer_kv_indices_cpu_kernel(
      req_to_token,
      req_pool_indices,
      page_kernel_lens,
      kv_indptr,
      kv_start_idx,
      kv_indices,
      req_to_token_stride
  );

  return kv_indices;
}

// Register the operator
TORCH_LIBRARY_FRAGMENT(intel_create_flashinfer_kv_indices, m) {
  m.def("create_flashinfer_kv_indices(Tensor req_to_token, Tensor req_pool_indices, Tensor page_kernel_lens, Tensor kv_indptr, Tensor? kv_start_idx, Tensor kv_indices, int req_to_token_stride) -> Tensor");
}

// Register the implementation
TORCH_LIBRARY_IMPL(intel_create_flashinfer_kv_indices, CPU, m) {
  m.impl("create_flashinfer_kv_indices", &create_flashinfer_kv_indices);
}

// Python binding helper for pybind11 (if direct pybind11 is used, but Torch Library API is preferred for modern pytorch)
// However, to ensure it acts like a standard python extension, we define the module:
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("create_flashinfer_kv_indices", &create_flashinfer_kv_indices, "create_flashinfer_kv_indices CPU Implementation");
}""",

    # setup_code：构建脚本内容（如 setup.py / CMakeLists.txt）
    "setup_code": """# Filename: setup.py
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='intel_create_flashinfer_kv_indices',
    ext_modules=[
        CppExtension(
            name='intel_create_flashinfer_kv_indices',
            sources=['create_flashinfer_kv_indices_extension.cpp', 'intel_create_flashinfer_kv_indices_kernel.cpp'],
            extra_compile_args=[
                '-O3', 
                '-march=native', 
                '-mavx2', 
                '-ffast-math',
                '-funroll-loops',
                '-fno-semantic-interposition',
                '-flto',
                '-fopenmp'
            ],
            language='c++'
        )
    ],
    cmdclass={'build_ext': BuildExtension}, 
    zip_safe=False,
)""",

    # ut_code：单元测试代码（pytest 格式）
    "ut_code": """# Filename: test_create_kvindices.py
import unittest
import numpy as np
import torch

from intel_create_flashinfer_kv_indices import create_flashinfer_kv_indices


class TestCreateKvIndices(unittest.TestCase):

    def _run_test(self, batch, max_batch, max_context_len):
        device = torch.device('cpu')
        np.random.seed(42)

        req_to_token = torch.arange(
            max_batch * max_context_len, dtype=torch.int32, device=device
        ).reshape((max_batch, max_context_len))

        req_pool_indices = torch.tensor(
            np.random.choice(range(max_batch), size=batch, replace=False),
            dtype=torch.int32,
            device=device,
        )
        paged_kernel_lens = torch.tensor(
            np.random.choice(range(1, max_context_len + 1), size=batch, replace=False),
            dtype=torch.int32,
            device=device,
        )

        kv_indptr = torch.zeros((batch + 1,), dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        # Reference: build expected kv_indices by slicing req_to_token
        req_pool_indices_np = req_pool_indices.numpy()
        paged_kernel_lens_np = paged_kernel_lens.numpy()
        kv_indices_ref = torch.cat(
            [
                req_to_token[req_pool_indices_np[i], :paged_kernel_lens_np[i]]
                for i in range(batch)
            ],
            dim=0,
        ).contiguous()

        # CPU kernel output
        kv_indices_out = torch.zeros(kv_indptr[-1].item(), dtype=torch.int32, device=device)
        create_flashinfer_kv_indices(
            req_to_token,
            req_pool_indices,
            paged_kernel_lens,
            kv_indptr,
            None,               # kv_start_idx (optional)
            kv_indices_out,
            req_to_token.size(1),  # req_to_token_stride
        )

        self.assertTrue(
            torch.equal(kv_indices_ref, kv_indices_out),
            f"batch={batch}: expected {kv_indices_ref[:10].tolist()}, "
            f"got {kv_indices_out[:10].tolist()}"
        )

    def test_create_kvindices(self):
        for batch in [1, 37, 64]:
            self._run_test(batch, 256, 128)


if __name__ == "__main__":
    unittest.main()
""",

    # ── 文件名覆盖（可选）───────────────────────────────────────────────────
    "source_filename":    "intel_create_flashinfer_kv_indices_kernel.cpp",
    "extension_filename": "create_flashinfer_kv_indices_extension.cpp",
    "setup_filename":     "setup.py",
    "ut_filename":        "test_create_kvindices.py",

    # ── 命令覆盖（None = Agent 自动探测）────────────────────────────────────
    "build_command": None,
    "test_command":  None,
    "bench_command": None,

    # ── 扩展预留 ────────────────────────────────────────────────────────────
    "extra": {},
}

# ============================================================================
# 公共工厂函数（供 api_server.py 和外部模块调用）
# ============================================================================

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
    运行完整的代码评估流程，返回评测结果。
    此函数被 api_server.py 的接口处理器调用，也可直接 import 使用。

    返回 dict：
      {
        "result":              str,   # Crew 原始输出
        "report":              dict,  # 完整结构化报告
        "status":              str,   # success / compile_failed / ut_failed / bench_failed
        "performance_metrics": dict,  # 直接提取的性能指标
      }
    """
    from evaluate_code.crews.evaluate_crew import run_evaluation as _run
    return _run(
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


# ============================================================================
# 本地测试运行入口
# ============================================================================

def _print_result(result: dict) -> None:
    print("\n" + "=" * 60)
    print("评测完成")
    print("=" * 60)
    print(f"状态: {result['status']}")
    if result.get("performance_metrics"):
        print("性能指标:")
        for k, v in result["performance_metrics"].items():
            print(f"  {k}: {v}")
    report = result.get("report", {})
    analysis = report.get("performance_analysis", []) if isinstance(report, dict) else []
    if analysis:
        print("\n性能分析:")
        for line in analysis:
            print(f"  {line}")
    print("=" * 60)
    print("\n完整报告:")
    if isinstance(report, dict):
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(report)


if __name__ == "__main__":
    result = run_evaluation(**TEST_PAYLOAD)
    _print_result(result)
    sys.exit(0 if result["status"] == "success" else 1)
