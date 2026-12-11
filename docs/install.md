# 环境安装

需要本仓库的访问权限和 ModelScope 令牌。

## 机器要求

- Linux，glibc ≥ 2.35（Ubuntu 22.04 及以上）。
- NVIDIA RTX 显卡，每个采集进程占 3–6 GB 显存。
- 磁盘 60 GB 以上（环境和资源约 18 GB，其余放数据）。
- 采集主要吃处理器：每个进程约 8 核，进程总数取“可用核数 ÷ 8”，多开反而慢。

## 安装

```bash
git clone https://github.com/innovationasuna/SLA-TriMix.git
cd SLA-TriMix
export MODELSCOPE_API_TOKEN=<令牌>        # 只在当前终端生效，不要写进文件
ulimit -n 65536
bash setup.sh sim assets distractors verify --gpu 0
```

约 20–30 分钟，主要是下载。全部装在仓库目录内，可以重复运行；日志在 `.cache/setup_logs/`。最后的 `verify` 会在 0 号卡上跑 1 条按铃，不报错才算装好。

常见问题：

- 报 `optixDenoiserCreate` 失败：容器里缺显卡驱动的降噪器文件。下载与 `nvidia-smi` 显示的版本相同的驱动安装包，取出 `nvoptix.bin` 放到 `/usr/share/nvidia/`：

  ```bash
  V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  wget https://download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run
  sh NVIDIA-Linux-x86_64-$V.run --extract-only --target nvdrv
  mkdir -p /usr/share/nvidia && cp nvdrv/nvoptix.bin /usr/share/nvidia/
  ```

- 数据中心显卡（A100 / A800、H100 / H200 等）：仿真默认会换一种渲染器，腕部相机画面是黑的。`scripts/collect.sh` 已固定用 `hybrid` 渲染器；自己直接调 `run_env` 时要加 `--renderer hybrid`。
- 需要代理才能出网：先设置 `HTTPS_PROXY`、`HTTP_PROXY`。

装好后见[仿真数据采集与上传](collect.md)。
