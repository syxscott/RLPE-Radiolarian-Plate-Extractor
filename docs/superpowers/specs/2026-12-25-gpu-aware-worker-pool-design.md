# 单机 GPU 感知 Worker 池专项优化设计

- 日期：2026-12-25
- 状态：已确认架构，待实施
- 目标：让 RLPE 在多核 CPU、多 GPU 与大内存 Ubuntu 主机上自动、安全地利用硬件
- 目标服务器：
  - CPU：2 × Intel Xeon Gold 5418Y，48 物理核 / 96 逻辑线程
  - 内存：251 GiB RAM，57 GiB swap
  - GPU：4 × NVIDIA GeForce RTX 4090，每卡 24564 MiB
  - NVIDIA 驱动：570.195.03，驱动支持 CUDA 12.8
  - CUDA Toolkit：12.4.131
  - 带外显示：ASPEED，不参与计算

## 1. 问题陈述

当前项目已经具备 PDF 级并行、子进程隔离、GPU 自动检测和内存 worker 上限，但存在以下限制：

1. `num_workers` 是固定配置，不根据 CPU 核数、GPU 数量或内存自动调整。
2. CLI/GUI 默认子进程隔离，但 API 未显式配置时走进程内线程池；内存 guard 只覆盖子进程模式。
3. 多 GPU 没有调度层：SAM2 写死 `device="cuda"`，OCR 只有 GPU/CPU 开关，YOLO 只选单卡且推理串行。
4. Gemma 的 `device_map="auto"` 可能跨卡，但其他 GPU 模型不会主动分配卡。
5. 大内存没有被用于扩大解码缓存或提高安全并发；`run_streaming()` 仍保留完整 rows 聚合。
6. 锁文件默认是 CPU 版 PyTorch，GPU 部署需要额外安装匹配的 CUDA wheel。

本项目不引入 Redis/Celery，也不把 SAM2/YOLO 强行模型并行。核心方案是：**在单机内用 GPU 感知的 PDF 子进程 worker 池，每个 worker 绑定一张 GPU，CPU 线程和内存按硬件自动配平。**

## 2. 目标与非目标

### 2.1 目标

- 自动探测 CPU、内存、GPU、显存和 cgroup 限制。
- 在 4 × RTX 4090 服务器上默认启动 4 个 PDF worker，每 worker 独占一张卡。
- 支持 `workers_per_gpu > 1`，但通过每卡信号量限制同卡并发。
- 无 GPU 时自动回退到 CPU worker 池。
- 让 torch、OpenCV、OpenMP、MKL、OpenBLAS 的线程数可预测，避免线程爆炸。
- 根据 RAM 扩大图片解码缓存，同时保留硬上限。
- 保持现有公开 API、配置文件和 CLI 参数兼容。
- 提供 Ubuntu systemd 模板、硬件自检命令和服务器验收 benchmark。
- 所有新增逻辑可在无 GPU 的 CI 环境中通过伪造硬件 profile 测试。

### 2.2 非目标

- 不引入 Redis、Celery、Kubernetes 或跨机器调度。
- 不把 SAM2、YOLO、OCR 拆成模型级多卡并行。
- 不在本轮重写 `run_output.json` 为真正 out-of-core 流式写出。
- 不在本轮连接目标服务器或执行远端部署；交付代码、测试和部署配置。
- 不保证任意 CUDA Toolkit/PyTorch 组合可用；部署检查只给明确诊断。

## 3. 架构总览

```text
CLI / API / GUI
      |
      v
HardwareProfileResolver
  - CPU affinity / physical cores
  - RAM / cgroup memory limit
  - nvidia-smi GPU inventory
  - CUDA/driver compatibility hints
      |
      v
ResolvedRuntimeProfile
  - num_workers
  - workers_per_gpu
  - torch_threads / cv2_threads
  - decode_cache_mb
  - batch_worker_memory_mb
  - llm_global_max_concurrent
      |
      v
BatchScheduler
  - any-free GPU slot assignment with round-robin preference
  - per-GPU semaphore
  - subprocess-only for multi-GPU
  - spawn staggering
      |
      +--> worker GPU 0: CUDA_VISIBLE_DEVICES=0
      +--> worker GPU 1: CUDA_VISIBLE_DEVICES=1
      +--> worker GPU 2: CUDA_VISIBLE_DEVICES=2
      +--> worker GPU 3: CUDA_VISIBLE_DEVICES=3

每个 worker：
  - 独立 Python 进程
  - 独立 OCR / SAM2 / YOLO / Gemma 实例
  - 独立解码缓存
  - 独立 CUDA context
  - 输出 rows + LLM usage + artifacts sidecar
```

## 4. 硬件探测模块

新增 `src/rlpe/hardware.py`，公开接口：

```python
@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    memory_total_mb: int
    driver_version: str | None = None

@dataclass(frozen=True)
class HardwareProfile:
    logical_cpus: int
    physical_cpus: int
    available_cpus: int
    total_memory_mb: int
    memory_limit_mb: int | None
    gpus: tuple[GpuDevice, ...]
    cuda_toolkit_version: str | None
    source: str

@dataclass(frozen=True)
class RuntimeProfile:
    mode: str  # "gpu" | "cpu" | "off"
    num_workers: int
    workers_per_gpu: int
    torch_threads: int
    cv2_threads: int
    decode_cache_mb: int
    batch_worker_memory_mb: int
    llm_global_max_concurrent: int
    gpu_ids: tuple[int, ...]

def detect_hardware() -> HardwareProfile: ...
def resolve_runtime_profile(
    hardware: HardwareProfile,
    *,
    mode: str = "auto",
    num_workers: int | None = None,
    workers_per_gpu: int = 1,
    torch_threads: int | None = None,
    decode_cache_mb: int | None = None,
) -> RuntimeProfile: ...
```

### 4.1 探测规则

- CPU：
  - 可用逻辑 CPU 优先使用 `len(os.sched_getaffinity(0))`。
  - 物理核优先解析 `/proc/cpuinfo` 的 `physical id` + `core id`；失败时用 `logical_cpus // 2`。
  - 尊重 cgroup CPU quota，避免容器内把宿主机核数当成可用核数。
- 内存：
  - POSIX 使用 `sysconf(SC_PHYS_PAGES)`，Windows 保留现有 `GlobalMemoryStatusEx`。
  - 若存在 cgroup memory limit，取物理内存与 cgroup 限制的较小值。
- GPU：
  - 优先调用 `nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits`。
  - `nvidia-smi` 不存在或失败时，不强制导入 torch；返回空 GPU 列表并记录诊断。
  - 可通过 `RLPE_GPU_IDS=0,2` 显式限制参与调度的 GPU。
- CUDA：
  - 调用 `nvcc --version` 获取 Toolkit 版本，仅作诊断信息。
  - 明确区分“驱动支持版本”和“PyTorch wheel 编译版本”，不把两者混为一谈。

### 4.2 推荐配置算法

目标服务器（48 物理核、251 GiB、4 GPU）的默认结果：

| 配置 | GPU 模式 | CPU 模式 |
|---|---:|---:|
| `num_workers` | 4 | 24 |
| `workers_per_gpu` | 1 | 不适用 |
| `torch_threads` | 4 | 2 |
| `cv2_threads` | 2 | 2 |
| `decode_cache_mb` | 1024 | 约 335 |
| `batch_worker_memory_mb` | 4096 | 4096 |
| `llm_global_max_concurrent` | 32 | 32 |

计算规则：

- GPU 模式：
  - `gpu_workers = min(len(gpus), max(1, physical_cpus // 8))`
  - `num_workers = gpu_workers * workers_per_gpu`
  - `torch_threads = clamp(physical_cpus // (gpu_workers * 3), 2, 8)`
- CPU 模式：
  - `num_workers = clamp(physical_cpus // 2, 4, 32)`
  - `torch_threads = 2`
- 内存上限：
  - 继续使用 `effective_workers = min(num_workers, 0.8 * memory_limit_mb / batch_worker_memory_mb)`
- 解码缓存：
  - `decode_cache_mb = clamp(total_memory_mb // (num_workers * 32), 256, 1024)`
- 配置优先级为：显式 CLI/API/配置文件值 > 环境变量 > 自动推荐值；显式 `0` 值必须保留。默认示例配置的自动字段写为 `null`，CLI 只合并原始 JSON 中非空的显式字段，避免 `_coerce(None)` 回退默认值后遮蔽环境变量。

## 5. 配置与 CLI

新增配置键：

- `hardware_profile: "auto" | "gpu" | "cpu" | "off"`
- `gpu_workers: int | None`
- `workers_per_gpu: int`
- `torch_threads: int | None`
- `cv2_threads: int | None`

新增 CLI 参数：

- `--hardware-profile {auto,gpu,cpu,off}`
- `--gpu-workers N`
- `--workers-per-gpu N`
- `--torch-threads N`
- `--cv2-threads N`

兼容性规则：

- 不传新参数时，现有 `num_workers` 配置仍然有效。
- `hardware_profile="auto"` 只在用户没有显式指定 `num_workers` 时应用推荐值。
- `hardware_profile="off"` 恢复当前固定默认行为。
- API `JobOptions` 增加同名可选字段，并继续限制 `num_workers` 为 1..32。

## 6. GPU 感知调度

### 6.1 子进程隔离

- 多 GPU 模式默认使用 `batch_isolation="subprocess"`；当 API/调用方没有显式传入隔离模式时自动切换。
- 只有用户显式要求 `inprocess` 且 `gpu_workers > 1` 时，启动时才给出明确错误。
- 单 GPU 模式允许 `inprocess`，但仍建议子进程隔离。

### 6.2 GPU 分配

- 调度器维护物理 GPU 槽位：`[0, 1, 2, 3]`。
- 每张卡有 `workers_per_gpu` 个并发槽位。
- 任务提交时按轮询顺序选择**任一空闲 GPU**；只有全部槽位占用时才等待，避免某张卡空闲却被队头阻塞。
- 子进程环境设置：
  - `CUDA_VISIBLE_DEVICES=<physical_gpu_id>`
  - `OMP_NUM_THREADS=<torch_threads>`
  - `MKL_NUM_THREADS=<torch_threads>`
  - `OPENBLAS_NUM_THREADS=<torch_threads>`
  - `RLPE_GPU_ID=<physical_gpu_id>`
  - `RLPE_HARDWARE_PROFILE=gpu`
- 因为每个子进程只看到一张卡，SAM2 的 `cuda`、OCR 的 `gpu`、Gemma 的 `device_map="auto"` 都会落到该卡。
- YOLO worker 配置规范化为 `yolo_device="0"`，表示掩码环境中的唯一可见卡。

### 6.3 模型设备路径

- SAM2：
  - 新增 `sam2_device` 配置，默认 `"auto"`。
  - `auto` 在有 CUDA 时使用 `cuda`，否则使用 `cpu`。
  - 不再硬编码 `device="cuda"`。
- YOLO：
  - 继续使用现有 `yolo_device`。
  - GPU worker 中统一使用掩码后的本地设备 `0`。
- OCR：
  - 继续使用 `use_gpu` 布尔值；设备由 `CUDA_VISIBLE_DEVICES` 决定。
- Gemma：
  - 继续使用 `device_map="auto"` 和 4-bit 量化。
  - 在单卡掩码环境中只使用该卡显存。

### 6.4 启动错峰

- 保留 `batch_spawn_stagger_sec`。
- 4 卡服务器默认初始 wave 错峰 2 秒，避免同时导入 torch、加载 OCR/SAM2 造成 RAM 和 CPU 尖峰。
- 取消任务时唤醒正在等待 GPU 槽位的线程、释放已获取槽位，并终止对应子进程；取消后不得再启动新 worker。

## 7. 内存策略

- 每个 worker 的图片解码缓存默认 1024 MiB，4 worker 总计约 4 GiB。
- 解码缓存继续保持线程安全 LRU 和硬上限。
- worker 数同时受 GPU 数量和 RAM 上限约束。
- 每个 PDF 子进程退出后释放 SAM2/OCR/YOLO/Gemma，并执行 `gc.collect()` 与 `torch.cuda.empty_cache()`。
- API 的 `stream_rows` 路径保持现有语义；本轮不宣称其降低峰值 RSS。
- 真正 out-of-core 的 `run_output.json` 写出作为后续独立优化，不在本设计范围内。

## 8. 部署配置

新增：

- `deploy/ubuntu/rlpe.service`
- `deploy/ubuntu/rlpe-hardware.env.example`
- `scripts/ops/check_hardware.py` 或 `python -m rlpe.hardware --check`

systemd 模板默认环境：

```ini
Environment="RLPE_HARDWARE_PROFILE=auto"
Environment="RLPE_NUM_WORKERS=4"
Environment="RLPE_WORKERS_PER_GPU=1"
Environment="RLPE_TORCH_THREADS=4"
Environment="RLPE_CV2_THREADS=2"
Environment="RLPE_DECODE_CACHE_MB=1024"
Environment="RLPE_BATCH_WORKER_MEMORY_MB=4096"
Environment="RLPE_LLM_GLOBAL_MAX_CONCURRENT=32"
```

部署检查：

- 确认 `nvidia-smi` 可见 4 张 GPU。
- 确认每卡显存约 24564 MiB。
- 确认 Python 进程可见 4 张卡。
- 检查 PyTorch 是否为 CUDA build：`torch.cuda.is_available()`、`torch.version.cuda`。
- 检查 PyTorch wheel 的 CUDA 版本与已安装驱动兼容；Toolkit 12.4 不直接决定预编译 wheel 是否可用。
- 如果使用 `requirements-lock.txt`，提示当前固定的是 CPU 版 torch，需要替换为匹配的 CUDA wheel。

## 9. 测试策略

### 9.1 单元测试

- 伪造 `/proc/cpuinfo`、`nvidia-smi` 输出和 cgroup 文件，测试探测解析。
- 目标硬件 profile：48 物理核、96 逻辑核、251 GiB、4 × 4090。
- CPU-only profile：24 workers、2 torch threads。
- GPU profile：4 workers、4 torch threads、1024 MiB cache。
- 显式覆盖优先级。
- 非法 `workers_per_gpu`、`gpu_workers`、线程数校验。
- CUDA_VISIBLE_DEVICES 过滤、GPU 槽位轮询偏好、任一空闲卡复用和取消唤醒。
- 每卡信号量在 `workers_per_gpu=2` 时限制同卡并发。
- 无 GPU、nvidia-smi 缺失、CUDA 不可用时的回退。

### 9.2 回归测试

- 现有 CLI 默认值和帮助文本。
- API JobOptions 校验与转发。
- 子进程 worker 的 config/rows/usage/artifacts sidecar。
- 现有批处理取消、超时、resume、内存 guard。
- SAM2 CPU 回退和 YOLO 单卡设备选择。

### 9.3 服务器验收命令

```bash
python -m rlpe.hardware --check
python -m rlpe.hardware --json

nvidia-smi
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv

python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())
PY
```

基准测试：

- 选择同一组 PDF，分别跑 CPU profile 和 GPU profile。
- 记录总耗时、每秒 PDF 数、每秒行数、峰值 RAM、每卡峰值显存。
- 确认 4 个 worker 分别落在 4 张卡，没有两张卡争抢同一个 CUDA context。
- 确认取消和 worker 崩溃后 GPU 槽位被释放。

## 10. 验收标准

1. 目标硬件被正确识别为 48 物理核、96 逻辑核、251 GiB、4 张 GPU。
2. GPU 自动 profile 推荐 4 workers、4 torch threads、1024 MiB decode cache。
3. 4 个 PDF 子进程分别设置 `CUDA_VISIBLE_DEVICES=0,1,2,3`。
4. `workers_per_gpu=1` 时同一张 GPU 不会同时运行两个 PDF worker。
5. CPU-only 自动 profile 推荐 24 workers、2 torch threads。
6. 现有测试、ruff、mypy 全绿。
7. 新增系统服务模板和硬件自检命令可用。
8. 不创建 GitHub Release，不重写已发布历史。

## 11. 实施顺序

1. 新增硬件探测与推荐配置模块及单元测试。
2. 接入 CLI/API/GUI 配置优先级。
3. 实现 GPU 槽位调度、子进程环境和每卡信号量。
4. 修正 SAM2 设备选择，规范 YOLO/OCR/Gemma 的单卡环境。
5. 增加线程数、解码缓存和内存保护配置。
6. 增加 Ubuntu systemd 模板、硬件自检和 benchmark 文档。
7. 全量回归、覆盖率、静态检查。
8. 提交代码并提供服务器部署/验收步骤。

## 12. 风险与缓解

- **4090 24GB 显存不足**：默认每卡 1 worker；重模型顺序加载并及时 unload；允许降低 Gemma 量化或关闭 SAM2。
- **驱动 570 / Toolkit 12.4 / PyTorch CUDA wheel 不匹配**：部署检查分别报告驱动、Toolkit、PyTorch 编译版本，不给出虚假兼容结论。
- **nvidia-smi 不可用**：回退 CPU profile 并给出警告，不静默失败。
- **API 多 uvicorn worker 的进程内状态**：本轮不改变 API 部署模型；多进程 API 需要额外共享状态设计，列入非目标。
- **线程超售**：每个 worker 的 torch/OpenCV 线程数显式设置，总线程数受 CPU 核数约束。
- **并行会话改动**：实施时只暂存本任务文件，不触碰 annotation 功能改动。
