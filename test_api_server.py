import requests
import json

# 直接复制 main.py 的 TEST_PAYLOAD
TEST_PAYLOAD = {
    "remote_folder": "/home/sdp/changrui/test",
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
  
  at::parallel_for(0, batch_size, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      int64_t req_pool_index = req_pool_indices_ptr[i];
      int64_t kv_indices_offset = kv_indptr[i];
      int64_t kv_start = 0;
      if (kv_start_idx) {
        kv_start = kv_start_idx[i];
      }
      int64_t kv_len = page_kernel_lens_ptr[i];
      const scalar_t* src_base = req_to_token_ptr + req_pool_index * req_to_token_stride + kv_start;
      scalar_t* dst_base = kv_indices_ptr + kv_indices_offset;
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
    at::Tensor kv_start_idx,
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
    "extension_code": "...省略，见 main.py ...",
    "setup_code": "...省略，见 main.py ...",
    "ut_code": "...省略，见 main.py ...",
    "source_filename": "intel_create_flashinfer_kv_indices_kernel.cpp",
    "extension_filename": "create_flashinfer_kv_indices_extension.cpp",
    "setup_filename": "setup.py",
    "ut_filename": "test_create_kvindices.py",
    "build_command": None,
    "test_command": None,
    "bench_command": None,
    "extra": {},
}


TEST_PAYLOAD["extension_code"] = """// Filename: create_flashinfer_kv_indices_extension.cpp\n#include <torch/extension.h>\n#include <ATen/ATen.h>\n#include <ATen/Dispatch.h>\n#include <torch/library.h>\n\n// Declare the kernel implementation\nvoid create_flashinfer_kv_indices_cpu_kernel(\n    at::Tensor req_to_token,\n    at::Tensor req_pool_indices,\n    at::Tensor page_kernel_lens,\n    at::Tensor kv_indptr,\n    at::Tensor kv_start_idx,\n    at::Tensor kv_indices,\n    int64_t req_to_token_stride);\n\n// Binding definition\nat::Tensor create_flashinfer_kv_indices(\n    at::Tensor req_to_token,\n    at::Tensor req_pool_indices,\n    at::Tensor page_kernel_lens,\n    at::Tensor kv_indptr,\n    c10::optional<at::Tensor> kv_start_idx_opt,\n    at::Tensor kv_indices,\n    int64_t req_to_token_stride) {\n\n  at::Tensor kv_start_idx;\n  if (kv_start_idx_opt.has_value()) {\n      kv_start_idx = kv_start_idx_opt.value();\n  } else {\n      kv_start_idx = at::Tensor(); \n  }\n\n  TORCH_CHECK(req_to_token.is_cpu(), \"req_to_token must be on CPU\");\n  TORCH_CHECK(req_pool_indices.is_cpu(), \"req_pool_indices must be on CPU\");\n  TORCH_CHECK(page_kernel_lens.is_cpu(), \"page_kernel_lens must be on CPU\");\n  TORCH_CHECK(kv_indptr.is_cpu(), \"kv_indptr must be on CPU\");\n  TORCH_CHECK(kv_indices.is_cpu(), \"kv_indices must be on CPU\");\n  \n  TORCH_CHECK(req_to_token.scalar_type() == at::kInt, \"req_to_token must be int32\");\n  TORCH_CHECK(req_pool_indices.scalar_type() == at::kInt, \"req_pool_indices must be int32\");\n  TORCH_CHECK(page_kernel_lens.scalar_type() == at::kInt, \"page_kernel_lens must be int32\");\n  TORCH_CHECK(kv_indptr.scalar_type() == at::kInt, \"kv_indptr must be int32\");\n  TORCH_CHECK(kv_indices.scalar_type() == at::kInt, \"kv_indices must be int32\");\n\n  TORCH_CHECK(req_to_token.dim() >= 1, \"req_to_token must have at least 1 dimension\");\n  TORCH_CHECK(req_pool_indices.size(0) == page_kernel_lens.size(0), \n              \"req_pool_indices and page_kernel_lens must have the same batch size\");\n  TORCH_CHECK(req_pool_indices.size(0) <= kv_indptr.size(0), \n              \"kv_indptr must have at least batch_size elements\");\n  \n  int64_t total_kv_len = kv_indptr[req_pool_indices.size(0)].item<int64_t>();\n  TORCH_CHECK(kv_indices.numel() >= total_kv_len, \n              \"kv_indices must have enough space for all KV indices\");\n\n  create_flashinfer_kv_indices_cpu_kernel(\n      req_to_token,\n      req_pool_indices,\n      page_kernel_lens,\n      kv_indptr,\n      kv_start_idx,\n      kv_indices,\n      req_to_token_stride\n  );\n\n  return kv_indices;\n}\n\nTORCH_LIBRARY_FRAGMENT(intel_create_flashinfer_kv_indices, m) {\n  m.def(\"create_flashinfer_kv_indices(Tensor req_to_token, Tensor req_pool_indices, Tensor page_kernel_lens, Tensor kv_indptr, Tensor? kv_start_idx, Tensor kv_indices, int req_to_token_stride) -> Tensor\");\n}\n\nTORCH_LIBRARY_IMPL(intel_create_flashinfer_kv_indices, CPU, m) {\n  m.impl(\"create_flashinfer_kv_indices\", &create_flashinfer_kv_indices);\n}\n\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n  m.def(\"create_flashinfer_kv_indices\", &create_flashinfer_kv_indices, \"create_flashinfer_kv_indices CPU Implementation\");\n}\n"""
TEST_PAYLOAD["setup_code"] = """# Filename: setup.py\nfrom setuptools import setup\nfrom torch.utils.cpp_extension import BuildExtension, CppExtension\n\nsetup(\n    name='intel_create_flashinfer_kv_indices',\n    ext_modules=[\n        CppExtension(\n            name='intel_create_flashinfer_kv_indices',\n            sources=['create_flashinfer_kv_indices_extension.cpp', 'intel_create_flashinfer_kv_indices_kernel.cpp'],\n            extra_compile_args=[\n                '-O3', \n                '-march=native', \n                '-mavx2', \n                '-ffast-math',\n                '-funroll-loops',\n                '-fno-semantic-interposition',\n                '-flto',\n                '-fopenmp'\n            ],\n            language='c++'\n        )\n    ],\n    cmdclass={'build_ext': BuildExtension}, \n    zip_safe=False,\n)\n"""
TEST_PAYLOAD["ut_code"] = """# Filename: test_create_kvindices.py\nimport unittest\nimport numpy as np\nimport torch\n\nfrom intel_create_flashinfer_kv_indices import create_flashinfer_kv_indices\n\nclass TestCreateKvIndices(unittest.TestCase):\n\n    def _run_test(self, batch, max_batch, max_context_len):\n        device = torch.device('cpu')\n        np.random.seed(42)\n\n        req_to_token = torch.arange(\n            max_batch * max_context_len, dtype=torch.int32, device=device\n        ).reshape((max_batch, max_context_len))\n\n        req_pool_indices = torch.tensor(\n            np.random.choice(range(max_batch), size=batch, replace=False),\n            dtype=torch.int32,\n            device=device,\n        )\n        paged_kernel_lens = torch.tensor(\n            np.random.choice(range(1, max_context_len + 1), size=batch, replace=False),\n            dtype=torch.int32,\n            device=device,\n        )\n\n        kv_indptr = torch.zeros((batch + 1,), dtype=torch.int32, device=device)\n        kv_indptr[1:] = torch.cumsum(paged_kernel_lens, dim=0)\n\n        req_pool_indices_np = req_pool_indices.numpy()\n        paged_kernel_lens_np = paged_kernel_lens.numpy()\n        kv_indices_ref = torch.cat(\n            [\n                req_to_token[req_pool_indices_np[i], :paged_kernel_lens_np[i]]\n                for i in range(batch)\n            ],\n            dim=0,\n        ).contiguous()\n\n        kv_indices_out = torch.zeros(kv_indptr[-1].item(), dtype=torch.int32, device=device)\n        create_flashinfer_kv_indices(\n            req_to_token,\n            req_pool_indices,\n            paged_kernel_lens,\n            kv_indptr,\n            None,               # kv_start_idx (optional)\n            kv_indices_out,\n            req_to_token.size(1),  # req_to_token_stride\n        )\n\n        self.assertTrue(\n            torch.equal(kv_indices_ref, kv_indices_out),\n            f\"batch={batch}: expected {kv_indices_ref[:10].tolist()}, \"\n            f\"got {kv_indices_out[:10].tolist()}\"\n        )\n\n    def test_create_kvindices(self):\n        for batch in [1, 37, 64]:\n            self._run_test(batch, 256, 128)\n\nif __name__ == "__main__":\n    unittest.main()\n"""

if __name__ == "__main__":
    url = "http://localhost:8001/evaluate"
    resp = requests.post(url, json=TEST_PAYLOAD)
    print("Status:", resp.status_code)
    try:
        print(json.dumps(resp.json(), ensure_ascii=False, indent=2))
    except Exception:
        print(resp.text)
