# Dependency Versions

Pinned versions for this build environment.

| Dependency       | Version        | Notes                                    |
|------------------|----------------|------------------------------------------|
| CUDA Toolkit     | 12.6           | System install                           |
| NVIDIA Driver    | 561.17         | CUDA 12.6 compatible                     |
| TensorRT         | 10.16.0.72     | Installed at C:\TensorRT-10.16.0.72      |
| cuDNN            | 9.x            | Bundled with TensorRT 10.x              |
| GPU              | RTX 3070       | Compute capability 8.6 (Ampere)          |
| Windows SDK      | 10.0.19041+    | D3D11, DXGI, User32                      |
| Dear ImGui       | 1.91.8         | Vendored in third_party/imgui/           |
| nlohmann/json    | 3.11.3         | Vendored in third_party/nlohmann/        |
| CMake            | 3.28+          | Required minimum                         |
