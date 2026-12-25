# RLPE 在 Ubuntu 上的部署指南

本文档面向把 RLPE 部署到 **Ubuntu 22.04 / 24.04 LTS** 服务器的场景。

---

## 0. 硬件要求

| 配置 | 最低 | 推荐 |
|---|---|---|
| CPU | 2 核 | 4 核+ |
| RAM | 8 GB | 16 GB+ |
| 磁盘 | 20 GB | 50 GB+（cache 文件可能很大）|
| GPU | 无 | 可选（加速 OCR）；无 GPU 也能跑 |
| 网络 | 出网能访问 `api.minimaxi.com` | 同左 |

> **不需要独立显卡**——LLM 走 MiniMax M3 云端 API，OCR/分割都自动降级到 CPU。

---

## 1. 系统依赖

```bash
# 1.1 更新 apt
sudo apt update && sudo apt upgrade -y

# 1.2 安装基础工具
sudo apt install -y curl wget git build-essential ca-certificates

# 1.3 安装 Java 11+ (GROBID 依赖)
sudo apt install -y openjdk-17-jdk
java -version

# 1.4 (可选) 安装 Docker (用于跑 GROBID)
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# 重新登录以生效
```

---

## 2. 安装 Miniconda

```bash
# 推荐 miniconda（轻量）
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda init bash
# 重新登录
```

---

## 3. 部署项目

```bash
# 3.1 把项目复制到目标机器（用 git / scp / rsync 任意方式）
# 假设放到 /opt/rlpe
sudo mkdir -p /opt/rlpe
sudo chown $USER:$USER /opt/rlpe
cd /opt/rlpe
# rsync -avz user@source:/path/to/RLPE-Radiolarian-Plate-Extractor/ .

# 3.2 创建 conda 环境（自动装所有依赖）
conda env create -f environment.yml
# 如果环境名冲突或想重建：
# conda env remove -n rlpe && conda env create -f environment.yml

# 3.3 激活
conda activate rlpe
```

> 装完后所有依赖都在 `rlpe` 环境里。**不需要单独 `pip install`**。

---

## 4. 配置 API Key

```bash
# 4.1 复制模板
cp .env.example .env

# 4.2 编辑 .env，填入真实的 MiniMax Token Plan Key
nano .env
# 把 ANTHROPIC_API_KEY= 改成 ANTHROPIC_API_KEY=eyJhbGciOiJ...

# 4.3 验证 .env 没被误传到 git
cat .env
# 应该看到真实的 key，且首行不是 .gitignore 注释
```

---

## 5. 启动 GROBID（PDF 解析必需）

### 选项 A: Docker（推荐）

```bash
docker run -d \
    --name grobid \
    --restart unless-stopped \
    -p 8070:8070 \
    lfoppiano/grobid:0.8.0
# 等 30s，验证
curl http://localhost:8070/api/isalive
# 应该返回 true
```

### 选项 B: 直接跑 JAR

```bash
# 下载
wget https://github.com/kermitt2/grobid/releases/download/0.8.0/grobid-0.8.0.zip
unzip grobid-0.8.0.zip -d tools/
cd tools/grobid-0.8.0
./gradlew run  # 首次会下载大量依赖
```

---

## 6. 启动 RLPE 后端

```bash
# 6.1 启动 (开发模式，前台运行)
bash bin/start_dev.sh web
# → 浏览器访问 http://localhost:8000

# 6.2 启动 (生产模式，GPU 感知 worker 池)
bash bin/start_dev.sh api
# → 监听 0.0.0.0:8000
# → 日志输出到 stdout
```

GPU 服务器请先阅读 [GPU 加速指南](GPU_ACCELERATION.md)。GPU 感知 systemd 模板使用 **1 个 uvicorn API 进程 + 4 个内部 PDF worker**：API 进程负责持有 GPU 调度器和作业状态，四个 PDF worker 默认分别使用 GPU 0–3。不要增加 uvicorn 的 `--workers`，也不要启动多个 API 进程来做“横向扩容”。

### 6.3 用 systemd 管理（生产推荐）

使用仓库中的 GPU 感知模板；它默认项目目录为 `/opt/rlpe`、conda 环境为 `/root/miniconda3/envs/rlpe`、服务用户为 `root`，与 `bin/deploy_ubuntu.sh` 的默认安装方式一致。若实际路径不同，请先修改模板中的 `WorkingDirectory` 和 `ExecStart`。

```bash
cd /opt/rlpe
sudo install -m 0644 deploy/ubuntu/rlpe.service /etc/systemd/system/rlpe.service
if [ ! -e /etc/rlpe-hardware.env ]; then
    sudo install -m 0644 deploy/ubuntu/rlpe-hardware.env.example /etc/rlpe-hardware.env
else
    echo "保留现有 /etc/rlpe-hardware.env"
fi

# 按服务器情况编辑 /etc/rlpe-hardware.env；目标 4 × RTX 4090 默认：
# RLPE_HARDWARE_PROFILE=auto
# RLPE_GPU_IDS=0,1,2,3
# RLPE_NUM_WORKERS=4
# RLPE_WORKERS_PER_GPU=1

sudo systemctl daemon-reload
sudo systemctl enable --now rlpe
sudo systemctl status rlpe
# 应该看到 active (running)
```

验证硬件和运行配置：

```bash
conda activate rlpe
python -m rlpe.hardware --check
python -m rlpe.hardware --json
sudo journalctl -u rlpe -n 100 --no-pager
```

无 GPU 或需要 CPU 回退时，把 `/etc/rlpe-hardware.env` 中的 `RLPE_HARDWARE_PROFILE` 改为 `cpu`，然后执行 `sudo systemctl restart rlpe`。更多驱动、PyTorch wheel、`nvidia-smi` 和 benchmark 排障步骤见 [GPU 加速指南](GPU_ACCELERATION.md)。

---

## 7. 防火墙

```bash
# 7.1 开放 8000 端口（仅 web 访问）
sudo ufw allow 8000/tcp
sudo ufw reload

# 7.2 (可选) 限制访问来源
sudo ufw allow from 192.168.1.0/24 to any port 8000
```

---

## 8. 反向代理 (Nginx, 可选)

如果想用 80/443 端口 + HTTPS，加 Nginx：

```bash
sudo apt install -y nginx
```

`/etc/nginx/sites-available/rlpe`：

```nginx
server {
    listen 80;
    server_name rlpe.example.com;
    
    client_max_body_size 256M;  # PDF 上传限制
    
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 600s;  # 长任务支持
    }
}
```

启用：

```bash
sudo ln -s /etc/nginx/sites-available/rlpe /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

---

## 9. 验证

```bash
# 9.1 健康检查
curl http://localhost:8000/health
# → {"status":"ok"}

# 9.2 GROBID
curl http://localhost:8070/api/isalive
# → true

# 9.3 MiniMax API
curl -X POST http://localhost:8000/admin/cache/clear \
  -H "Content-Type: application/json" \
  -d '{"scope":"all","delete_files":true}'

# 9.4 上传 PDF 测试
# → 浏览器 http://localhost:8000
# → 拖一个 PDF → 配置 MiniMax → 提交
# → 应该看到任务在处理
```

---

## 10. 常见 Ubuntu 部署坑

| 现象 | 原因 | 修复 |
|---|---|---|
| `paddlepaddle` 安装失败 | Linux ARM / 缺依赖 | 换 conda-forge：`conda install -c conda-forge paddlepaddle` |
| `libGL.so.1: cannot open` | OpenCV 缺系统库 | `sudo apt install -y libgl1 libglib2.0-0` |
| `pymupdf` 报 Illegal instruction | 旧 CPU 不支持 AVX2 | `pip install pymupdf==1.24.0`（更老版本）|
| GROBID 502 / 超时 | 启动慢，模型加载 | 启动后等 30s 再用 |
| Anthropic SDK SSL 错 | ca-certificates 旧 | `sudo apt install -y ca-certificates && sudo update-ca-certificates` |
| 8000 端口被占 | 别的服务 | `sudo lsof -i :8000` 查看 |
| conda activate 失败 | 没 init | `conda init bash` 然后重新登录 |

---

## 11. 性能调优（可选）

```bash
# 11.1 OCR CPU 模式跑多线程
export OMP_NUM_THREADS=4

# 11.2 限制单 PDF 处理时间
# 在 web UI 上传时配置 --num-workers 2 (默认 4，CPU 笔记本降到 2)

# 11.3 定期清理缓存（避免磁盘满）
# 添加 cron job
(crontab -l 2>/dev/null; echo "0 3 * * 0 curl -X POST http://localhost:8000/admin/cache/clear -H 'Content-Type: application/json' -d '{\"scope\":\"completed\",\"older_than_hours\":168,\"delete_files\":true}'") | crontab -
# 每周日凌晨 3 点清理 7 天前的已完成任务
```

---

## 12. 升级

```bash
cd /opt/rlpe
git pull  # 或者重新 rsync
conda activate rlpe
conda env update -f environment.yml --prune
sudo systemctl restart rlpe  # 如果用 systemd
```

---

## 13. GBDB 离线参照索引（2026-10-25 新增，可选）

GBDB（Geobiodiversity Database，南古所）是 PBDB 的中文文献互补数据源。RLPE 以
**本地 SQLite 索引**方式接入（无网络依赖）：官方 Zenodo 快照（CC BY 4.0，
doi:10.5281/zenodo.4245604，5-Nov-2020 版）→ 42 万化石行 + 76 万剖面行 →
6,837 个规范化组名。

### 13.1 构建索引（一次性，约 22 秒）

1. 从 Zenodo 下载 `GBDB fossils and sections.zip`（174MB，md5
   `d8ab936d309bb9bdeacb029deade1f11`），解压出两个 xlsx，用任意表格工具把
   `T_Fossil` 工作表导出为 `fossils.csv`、`GBDB_all sections.xlsx` 导出为
   `sections.csv`（UTF-8）。
2. 构建：

```bash
conda activate rlpe
python -m rlpe.gbdb build \
    --fossils /path/fossils.csv --sections /path/sections.csv \
    --out ~/.cache/rlpe/gbdb/gbdb.sqlite3
```

### 13.2 启用

```bash
# CLI
python main.py <pdf目录> --use-gbdb            # 索引在默认路径时
python main.py <pdf目录> --use-gbdb --gbdb-db-path /path/gbdb.sqlite3

# Web/API 的 JobOptions 同样接受 use_gbdb / gbdb_db_path / gbdb_max_occurrences
```

增强只附加不改写：每行的 `metadata["gbdb"]` 携带分类汇总、中国产地记录和
CC BY 4.0 署名串；生产 CSV/XLSX 的 `GBDB参考(gbdb)` 列输出紧凑摘要。
索引缺失时自动降级为警告，行数据不受影响。

与 `--use-paleodb` 互补可同时开启（PBDB：国际+中新生代；GBDB：中文文献+
古生代华南）。

## 14. Paddle 升级前健康探针（2026-11-01 新增，W5 D4）

paddle 2.6.x 落后两个大版本，3 个 flaky 原生崩溃测试（`RLPE_SKIP_NATIVE_E2E`）
与之相关。升级前/后各跑一次探针，退出码即健康状态：

```bash
conda run -n RLPE python scripts/ops/paddle_health.py
# 0=健康（含一次真实 OCR 往返）；1=初始化/推理失败；2=导入缺失
```

升级步骤建议（在 GPU 机器上）：
1. 探针记录升级前基线（版本 + 退出码）；
2. `pip install 'paddlepaddle>=3.0,<4' 'paddleocr>=3.0,<4'`（requirements.txt 上界内需先放宽——C1 一致性测试会拦，属预期）；
3. 探针复跑；4) `RLPE_SKIP_NATIVE_E2E` 三个测试类去掉开关跑全量；
5. 3.x 返回结构不同（rec_texts/dt_polys）——`src/rlpe/ocr.py` 的 Phase 38 双结构分支已兼容，探针的 `n_texts` 字段验证。

## 15. 发布链（2026-11-24 新增）：上传包只能从这里出

**变化**：`gbdb_export.py` 现在默认只收验证层放行（`emit_band == auto_accept`）
的行。`run_gbdb_pipeline.sh` 不再从未验证的 `matches_v1_final_gated.jsonl` 导出——
找不到发布链的 `accepted.jsonl` 就直接退出。旧数据重导可用
`gbdb_export.py ... --allow-unverified`，它写出的 README 会标明"未经独立验证"。

### 15.1 全流程（一条命令，任何一步失败即停）

```bash
cd /home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor
PY=/home/user/anaconda3/envs/RLPE/bin/python

# 表格型论文的 occurrence 行（有 range chart 的批次才需要）
$PY production/export/emit_table_occurrences.py \
    /home/user/shenyaxuan/Radiolaria_Production/work/run_output.json \
    --out /home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches_table_occ.jsonl

$PY production/ops/run_release.py \
    /home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches.jsonl \
    --table-occ /home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches_table_occ.jsonl \
    --policy strict \
    --profile-b "<第二供应商在 ~/.rlpe/llm_api.json 里的名字>" \
    --prep-dir /home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep \
    --out-dir work/release
```

步骤：verify → consensus（第二模型复读）→ verify → canary → split → gbdb_export。
产出在 `work/release/`：`04_band/accepted.jsonl`、`04_band/quarantine.jsonl`、
`GBDB_上传包/`、`release_manifest.json`（每一步的命令、退出码、行数、输出哈希）、
`logs/`。第二模型中途崩了：加 `--resume-from consensus`（或之后任一步）续跑。

前置条件（缺一个链条就停，这是设计）：
- `matches.jsonl` 是**带 `--use-paleodb` 的新批次**：authority 通道没有 PBDB 载荷就
  永远 unknown，`strict` 下零放行。旧批次（11 月之前的）没有这些载荷。
- 批次里含金丝雀论文（`data/gold_manual/` 那 9 篇），且放行行里至少 73 条计分
  ——零错误时 Wilson 下界是 n/(n+3.84)，不到 73 条到不了 0.95。
- `~/.rlpe/llm_api.json` 里配好第二供应商的 profile。

### 15.2 第一次启用：先测触发率

```bash
$PY production/dataset/verify_matches.py \
    /home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches.jsonl \
    --policy annotate --out work/annotate_baseline.jsonl
```

看输出里的 `identity_confirmed_rate` / `hard_confirmed_rate` /
`consensus_eligible_rate`：`hard_confirmed_rate` 就是值得花第二模型调用的比例，
它接近 0 说明这批数据没有 PBDB/GBDB 富化，或 readback 戳记缺失。在拿到这个
数字之前，不要把任何批次当成"可发布"。

### 15.3 核查工作簿与逐格判定

```bash
# 默认全部行入表（人工复核用）；备注列有「门控:」注明每行是否已被自动放行
$PY production/export/export_stage_format.py \
    /home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches.jsonl \
    "/home/user/shenyaxuan/Radiolaria_Export_20260928/放射虫提取数据库.xlsx" \
    --prep-dir /home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep
# 只要自动放行的行（上传底稿）：加 --band auto_accept

# 逐格判定落账（按备注里的 KEY 定位；定位不到一律拒写并记台账）
$PY production/personal/apply_personal_verdicts.py
```

判定文件（`work/personal_verify/verdicts/*.json`）格式与动词见
`production/personal/personal_ledger.py` 的文件头。**请如实写 `reader.kind`**（`"ai"` 或
`"human"`）：备注会照实写"AI阅读"或"人工"。11-17 及之前落账的行，备注一律写着
"本人逐页读PDF"，而判定来自 AI 会话读页面；工作簿在工作机之外时可用
`--relabel 旧串 新串` 更正（两种旧格式各一条）：

```bash
# 批1:  "亲验批1(2026-11-17,本人逐页读PDF核对)"
$PY production/personal/apply_personal_verdicts.py \
    --relabel "亲验批1(2026-11-17,本人逐页读PDF核对)" "核验:批1(AI阅读,2026-11-17)"
# 二三叠纪窗口战役:  "亲验:<批次>(本人逐页读PDF:<pdf> <页>)"
$PY production/personal/apply_personal_verdicts.py \
    --relabel "(本人逐页读PDF:" "(AI阅读,阅读者原文件未声明模型;PDF:"
```

环境变量 `RLPE_PROD_ROOT` / `RLPE_EXPORT_ROOT` 可覆盖脚本里的默认根路径；
`run_gbdb_pipeline.sh` 另支持 `PREP` / `REPO` / `PY` / `ACCEPTED` / `EXPORT_ROOT`。
新增依赖（`pip install xlsxwriter openpyxl rapidfuzz`，已在 requirements.txt 里）。
