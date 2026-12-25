# RLPE GPU 加速指南（4 × RTX 4090）

本文档面向 Ubuntu 22.04 / 24.04 LTS 上的 **4 × NVIDIA GeForce RTX 4090** 服务器。目标是由一个 RLPE API 进程统一调度四个 PDF worker，同时避免多个进程重复抢占同一张 GPU。

## 1. 目标硬件与预期自动值

目标机器的硬件档案如下：

| 项目 | 预期值 |
|---|---|
| CPU | 48 物理核 / 96 逻辑核，`available_cpus=96` |
| 内存 | 257024 MiB（约 251 GiB），无 cgroup 限制 |
| GPU | 4 × NVIDIA GeForce RTX 4090，编号 0–3 |
| 显存 | 每卡 24564 MiB |
| NVIDIA 驱动 | 570.195.03（支持 CUDA 12.8） |
| CUDA Toolkit | 12.4（`nvcc` 报告 12.4.131） |

在没有环境变量覆盖、且 `RLPE_GPU_IDS` 未限制编号时，`python -m rlpe.hardware --check` 应推荐：

| Runtime 字段 | 预期值 |
|---|---|
| `mode` | `gpu` |
| `num_workers` | `4` |
| `workers_per_gpu` | `1` |
| `torch_threads` | `4` |
| `cv2_threads` | `2` |
| `decode_cache_mb` | `1024` |
| `batch_worker_memory_mb` | `4096` |
| `llm_global_max_concurrent` | `32` |
| `gpu_ids` | `[0, 1, 2, 3]` |

如果机器运行在容器或 CPU affinity 受限的进程中，逻辑核数、可用核数和自动 worker 数可能不同；以 CLI 的实际输出为准。显式设置环境变量后，CLI 显示的是覆盖后的配置，不再是纯自动推荐值。

`auto` 档解析为 GPU 时会同时启用 GPU 版 OCR（`use_gpu=True`），不会只把 SAM2/YOLO 放到卡上而让 OCR 留在 CPU；`cpu` 档则把 OCR、YOLO、SAM2 全部压回 CPU。若宿主设置了 `CUDA_VISIBLE_DEVICES`，硬件检测只统计掩码里可见的卡（空串表示完全禁用 GPU），`RLPE_GPU_IDS` 在此基础上再取一次交集。

## 2. CUDA 驱动、Toolkit 与 PyTorch wheel 不是同一件事

- **NVIDIA 驱动**运行在内核态，由 Ubuntu 驱动包或系统安装器管理。`nvidia-smi` 报告的就是驱动版本；目标机器的 570.195.03 支持 CUDA 12.8。
- **CUDA Toolkit** 是开发工具，包含 `nvcc`、头文件和示例程序。目标机器安装的是 12.4.131。使用预编译 PyTorch wheel 时，不要求本机 Toolkit 与 wheel 的 CUDA 版本完全相同。
- **PyTorch wheel** 自带它编译时对应的 CUDA runtime 和内核。`torch.version.cuda` 必须非空，且 wheel 所需 CUDA 版本不能高于驱动支持的最高版本。驱动 570.195.03 可以运行兼容的 CUDA 12.4 或 12.8 wheel。

选择 wheel 时以 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 为准，使用 Linux、Python 3.11 对应的构建。不要只看包名里有没有 `cuda`，也不要同时混用 CPU wheel 和 CUDA wheel。

验证当前环境：

```bash
conda activate rlpe
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    print(index, props.name, f"{props.total_memory / 1024**2:.0f} MiB")
PY
```

预期 `torch.version.cuda` 类似 `12.4` 或 `12.8`，`cuda available` 为 `True`，`device count` 为 4。

## 3. systemd 模板与进程模型

模板位于 `deploy/ubuntu/rlpe.service`，环境示例位于 `deploy/ubuntu/rlpe-hardware.env.example`。安装时不要覆盖已经人工调整过的 `/etc/rlpe-hardware.env`：

```bash
cd /opt/rlpe
sudo install -m 0644 deploy/ubuntu/rlpe.service /etc/systemd/system/rlpe.service
if [ ! -e /etc/rlpe-hardware.env ]; then
    sudo install -m 0644 deploy/ubuntu/rlpe-hardware.env.example /etc/rlpe-hardware.env
else
    echo "保留现有 /etc/rlpe-hardware.env"
fi
sudo systemctl daemon-reload
sudo systemctl enable --now rlpe
```

GPU 感知模板固定使用 **1 个 uvicorn API 进程 + 4 个内部 PDF worker**。`--workers 1` 是故意的：GPU 调度器和作业状态由这个 API 进程持有；不要把它改成 `--workers 4`，也不要启动多个 API 进程分担 GPU。四个内部 PDF worker 各自使用不同的 GPU 槽位，默认每卡一个 worker。

`inprocess` GPU 执行仅允许“本次运行只分配到物理 GPU 0”的安全边界；分配到多张卡或非零物理编号必须使用 `subprocess`，以便用 `CUDA_VISIBLE_DEVICES` 精确掩码设备。判定依据是**本次分配的卡**而不是主机上的卡总数——4 卡机上用 `--gpu-workers 1` 只跑物理 GPU 0 时，`inprocess` 仍然允许。传统 `deploy_ubuntu.sh` 分支固定为 `RLPE_HARDWARE_PROFILE=cpu` 且单个 uvicorn 进程，避免产生多个进程本地 GPU 注册表。

修改 `/etc/rlpe-hardware.env` 后执行：

```bash
sudo systemctl restart rlpe
sudo systemctl status rlpe
sudo journalctl -u rlpe -n 100 --no-pager
```

## 4. 硬件检查 CLI

在项目根目录和 `rlpe` conda 环境中运行：

```bash
cd /opt/rlpe
conda activate rlpe
python -m rlpe.hardware --check
python -m rlpe.hardware --json
```

`--check` 输出 CPU、内存、GPU、CUDA Toolkit 和推荐 runtime；不带参数时也是这份人类可读输出。`--json` 输出 `hardware` 与 `runtime` 两个对象，便于脚本存档和排障。两个入口都遵循以下环境覆盖：

| 环境变量 | 含义 |
|---|---|
| `RLPE_HARDWARE_PROFILE` | `auto`、`gpu`、`cpu` 或 `off` |
| `RLPE_NUM_WORKERS` | PDF worker 总数 |
| `RLPE_GPU_WORKERS` | 参与 GPU 调度的 GPU 数 |
| `RLPE_WORKERS_PER_GPU` | 每张 GPU 允许的并发 worker 数，必须 ≥ 1 |
| `RLPE_TORCH_THREADS` | 每个 worker 的 PyTorch CPU 线程数 |
| `RLPE_CV2_THREADS` | 每个 worker 的 OpenCV 线程数 |
| `RLPE_DECODE_CACHE_MB` | 图像解码缓存上限，单位为 MiB |
| `CUDA_VISIBLE_DEVICES` | 标准 CUDA 掩码；硬件检测只统计其中可见的卡，空串表示禁用 GPU |

例如检查“只用前两张卡、每卡一个 worker”的配置：

```bash
RLPE_GPU_IDS=0,1 RLPE_GPU_WORKERS=2 RLPE_NUM_WORKERS=2 \
  python -m rlpe.hardware --check
```

`RLPE_WORKERS_PER_GPU=0` 是无效配置，CLI 会抛出包含 `workers_per_gpu` 的 `ValueError`，不会静默回退到 1。

参数越界（`--num-workers 64`、`--torch-threads 999`、`--cv2-threads 999` 等）现在按**用法错误**处理：退出码 2 + 单行提示，不再静默夹紧到合法区间；`python -m rlpe.hardware` 在档位非法或请求了 `gpu` 但机器上没有 NVIDIA 卡时同样以退出码 2 报错。

## 5. nvidia-smi 验证

先确认系统和当前 shell 都能看到四张卡：

```bash
command -v nvidia-smi
nvidia-smi
nvidia-smi -L
nvidia-smi --query-gpu=index,name,memory.total,driver_version \
  --format=csv,noheader,nounits
```

最后一条命令应返回四行 `NVIDIA GeForce RTX 4090`，显存约 24564 MiB，驱动为 570.195.03。跑一批 PDF 时可持续观察：

```bash
watch -n 1 nvidia-smi
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
  --format=csv,noheader,nounits
```

正常情况下应看到最多四个 RLPE worker 分别使用四张卡，而不是多个进程同时挤在同一张卡上。容器部署还需要 NVIDIA Container Toolkit，并在启动容器时使用 `--gpus all`；仅安装 CUDA Toolkit 不会把 GPU 暴露给容器。

## 6. CPU-only 回退

没有 GPU、驱动异常或需要先验证结果正确性时，显式使用 CPU profile。硬件检查命令：

```bash
RLPE_HARDWARE_PROFILE=cpu python -m rlpe.hardware --check
```

前台启动 CPU API：

```bash
RLPE_HARDWARE_PROFILE=cpu python -m uvicorn rlpe.api.app:app \
  --host 127.0.0.1 --port 8000 --workers 1
```

systemd 部署则把 `/etc/rlpe-hardware.env` 中的 `RLPE_HARDWARE_PROFILE` 改为 `cpu` 并重启服务。CPU 模式会忽略检测到的 GPU，并使用 CPU worker 数；线程数、缓存等仍按环境变量或默认值解析，请按实际内存调整 `RLPE_NUM_WORKERS` 和 `RLPE_DECODE_CACHE_MB`。CPU worker 会设置 `CUDA_VISIBLE_DEVICES=""`，不继承父进程的 GPU 可见性。

`auto` 模式还会惰性检查 PyTorch CUDA：即使 `nvidia-smi` 能看到 GPU，只要 `torch.cuda.is_available()` 为 False，就回退 CPU；显式 `gpu` 模式则报错。硬件检测本身仍只使用 Python 标准库和厂商命令。

## 7. CPU vs GPU benchmark 流程

1. 选择同一组、同一顺序的 PDF，准备两个独立输出目录，避免缓存和结果目录相互污染。
2. 确认当前没有其他 RLPE API、CLI 或 GPU 作业在运行；CPU 与 GPU 测试不要并行执行。
3. 安装 `time`（`sudo apt install -y time`），先分别用 `--check` 保存 CPU/GPU runtime 配置。
4. 先跑 CPU，再跑 GPU，记录总耗时、最大 RSS、每份 PDF 耗时、失败数和输出差异。GPU 监控用于确认四张卡都被使用。
5. 重复至少三次，使用中位数比较；首次运行包含模型冷启动，可额外记录但不与后续热启动混比。

```bash
cd /opt/rlpe
conda activate rlpe

# Save separate CPU and GPU runtime evidence before the benchmark.
RLPE_HARDWARE_PROFILE=cpu python -m rlpe.hardware --check
RLPE_HARDWARE_PROFILE=cpu python -m rlpe.hardware --json
RLPE_HARDWARE_PROFILE=gpu python -m rlpe.hardware --check
RLPE_HARDWARE_PROFILE=gpu python -m rlpe.hardware --json
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

python - <<'PY'
import torch

print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("available", torch.cuda.is_available())
print("devices", torch.cuda.device_count())
PY

# CPU baseline
/usr/bin/time -v python -m rlpe \
  --pdf-dir /data/pdfs --work-dir /data/rlpe-cpu --hardware-profile cpu

# In another terminal, before starting the GPU benchmark, run:
# watch -n 1 nvidia-smi
# Keep it running while the four PDF workers are in flight.
# GPU profile
/usr/bin/time -v python -m rlpe \
  --pdf-dir /data/pdfs --work-dir /data/rlpe-gpu --hardware-profile gpu \
  --gpu-workers 4 --workers-per-gpu 1 --torch-threads 4 --cv2-threads 2
```

以下判据仍需在目标 Ubuntu / 4×RTX 4090 主机上实测；本地单测或模拟硬件检查不能替代真实 GPU 验收。服务器验收需逐项确认：

- 硬件检查报告 48 物理 / 96 逻辑 CPU、约 251 GiB 内存和四张 GPU。
- GPU profile 解析为 4 个 worker、4 个 torch 线程、1024 MiB 解码缓存；CPU profile 解析为 24 个 worker、2 个 torch 线程。
- 四个并发 PDF 的 worker 日志分别包含 `worker placement: physical_gpu_id=0 CUDA_VISIBLE_DEVICES='0'`（1–3 同理）；`workers_per_gpu=1` 时没有两个 PDF worker 占用同一张卡。
- GPU profile 下 OCR 也跑在卡上（worker 配置中 `use_gpu` 为 true，而不是只有 SAM2/YOLO 上卡）；CPU profile 下 OCR/YOLO/SAM2 全部在 CPU。
- 子进程环境含 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，把 CUDA 枚举序与 nvidia-smi 的 PCI 序对齐，避免调度器以为分到物理卡 2、实际却与另一张卡重合。
- 取消作业和 worker 崩溃后，对应 GPU 槽位均被释放，后续 PDF 可以继续调度。
- 两个 profile 的 PDF 页数、抽取字段、失败清单和关键计数一致。

验收时不要只看速度。GPU 变慢时先看 `nvidia-smi` 利用率；若长期空闲，通常是在等待 CPU 解码、GROBID 或外部 API，而不是 GPU 调度器容量不足。

## 8. 故障排查

### 8.1 CUDA OOM / 显存不足

先停止新任务并查看 `nvidia-smi`，确认是否有多余进程占卡。将并发降为每卡一个 worker，必要时只用两张卡，并降低解码缓存：

```ini
RLPE_HARDWARE_PROFILE=gpu
RLPE_GPU_IDS=0,1
RLPE_GPU_WORKERS=2
RLPE_NUM_WORKERS=2
RLPE_WORKERS_PER_GPU=1
RLPE_DECODE_CACHE_MB=512
```

修改后重启 API，让旧 worker 和显存真正释放。若单份 PDF 仍 OOM，记录页数和模型阶段，临时用 `RLPE_HARDWARE_PROFILE=cpu` 回退；不要通过增加 uvicorn 进程数解决显存问题。

### 8.2 找不到 nvidia-smi

`command -v nvidia-smi` 无输出时，CLI 会按 CPU 路径检测。先检查 NVIDIA 驱动是否安装、PATH 是否包含驱动工具目录；在容器中检查 NVIDIA Container Toolkit 和 `--gpus all`。CUDA Toolkit 的 `nvcc` 不能替代 `nvidia-smi`，安装 Toolkit 也不等于安装驱动。

### 8.3 PyTorch CUDA build 不正确

若 `torch.version.cuda` 为 `None`，或 `torch.cuda.is_available()` 为 `False`，常见原因是装了 CPU-only wheel、wheel 与 Python/平台不匹配，或驱动不可用。用官方安装页选择 Linux + Python 3.11 的 CUDA wheel，并在 `rlpe` 环境中重装；目标驱动下可使用 CUDA 12.4 wheel 作为兼容示例：

```bash
conda activate rlpe
python -m pip install --upgrade --force-reinstall torch \
  --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

重装后重启 API。若 `torch.cuda.is_available()` 仍为 `False`，转查驱动和 `nvidia-smi`，不要继续叠加 CUDA 包。

### 8.4 多个进程抢占同一张 GPU

RLPE 的 per-GPU 调度是**进程内**协调，不知道其他进程占用了哪张卡。用下面的命令找出同卡进程：

```bash
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
  --format=csv,noheader,nounits
```

停止多余的 RLPE API/CLI 或测试进程，确认 systemd 单元只有 `--workers 1`。必须与其他作业共享机器时，用 `RLPE_GPU_IDS` 给各作业分配互不重叠的 GPU 编号，或改为串行运行；不要把多个 RLPE API 进程当成横向扩容方案。宿主已设 `CUDA_VISIBLE_DEVICES` 时，硬件检测会尊重该掩码，调度器也不会越过掩码派发任务。
