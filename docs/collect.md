# 仿真数据采集与上传

先按[环境安装](install.md)装好环境。下面的命令都在仓库根目录运行。

## 采集

```bash
bash scripts/collect.sh start <任务> <配置> <输出目录> --host <机器名> --gpus "0 1" --per-gpu 2 --quota 900
bash scripts/collect.sh status <输出目录>     # 已存条数、速度、预计完成时间
bash scripts/collect.sh stop   <输出目录>     # 各进程跑完手上这一批后退出
```

可采的任务：

| 任务 | 配置 | 内容 |
|---|---|---|
| `click_bell` | `grid9` | 按铃 |
| `table_rearrangement` | `grid9` | 把勺子和叉子摆到盘子两侧 |
| `items_handover` | `grid9` | 右手拿笔递给左手，左手把笔放进笔筒 |
| `manipulate_pipette` | `grid9` | 右手拿起移液枪伸进烧杯，左手把按钮按到底 |
| `handle_basket` | `grid9` | 左手把牛奶盒放进篮子，右手提起篮子搬到旁边放下 |
| `sample_loading` | `grid9` | 右手拿起试管递给左手，左手把试管插进试管架 |
| `item_assembly` | `grid9` | 两只手各拿起一根柱管，把右管的盖嘴套到左管的尾嘴上，插好后握着不松 |
| `drawer_open_place` | `grid9` | 右手夹住把手拉开上层抽屉，左手把番茄放进抽屉 |
| `mixer_operating` | `grid9` | 右手把烧杯放到搅拌器台面上，左手拨开搅拌器侧面的开关 |
| `water_pouring` | `grid9` | 左手拿杯、右手拿瓶，倒水后把杯和瓶放回桌上 |

参数：

| 参数 | 含义 | 默认 |
|---|---|---|
| `--host` | 这台机器的短名字，每台机器不同，会出现在批次编号和上传路径里 | 主机名 |
| `--gpus` | 用哪几张卡 | `"0"` |
| `--per-gpu` | 每张卡开几个进程 | 2 |
| `--cores` | 每个进程绑几个核，0 表示不绑 | 8 |
| `--core-start` | 第一个进程从哪个核开始绑（共用机器时避开别人在用的核） | 0 |
| `--batch` | 每批多少条 | 20 |
| `--quota` | 这台机器一共要存多少条，到数自动停 | 900 |

说明：

- 每一批是一个独立进程，数据在 `<输出目录>/batches/<批次>/data/`，日志在同目录的 `run.log`。批次目录里有 `_READY` 才是完整可用的一批。
- 规划失败或验收不通过的回合不会保存，属于正常情况。一个进程连续 3 批一条都没存下来会自动停止，原因看那一批的 `run.log`。
- 每个输出目录第一次启动时会生成一个随机标识（`salt` 文件），和批次编号一起决定随机种子，所以不同机器、不同输出目录采到的回合不会重复；不要把一台机器的输出目录复制到另一台接着采。
- 同一个输出目录可以反复 `start` 接着采。每台机器用自己的输出目录，不要删改里面的 `ledger/`，各位置的均衡摆放靠它。
- 不要修改配置和代码，否则数据无法合并。

进度和预计完成时间：

```text
$ bash scripts/collect.sh status <输出目录>
2026-11-12 04:15:30 saved 240/900 episodes | batches done 12, empty 0 | running workers 6 | 40 episodes/hour per worker, 240 in total | about 2.8 h left, done around 11-12 07:03
```

- 第一批采完（默认 20 条，约半小时）之后才有估计；速度按已完成批次的实际用时算，失败和空批次的时间也算在内，采得越久越准。
- 每采完一批，同样的一行会追加到 `<输出目录>/logs/progress.log`，可以用 `tail -f` 盯着。开采半小时到一小时后把这一行发回来，两边对完成时间都有数。

想看采到的画面：`<输出目录>/batches/<批次>/data/*/videos/` 下是三路相机的 mp4。

## 上传

```bash
export MODELSCOPE_API_TOKEN=<令牌>
.tools/msvenv/bin/python scripts/upload_batches.py --run <输出目录> --prefix <任务>/<配置>/batch01/raw/<机器名>
```

- 数据传到 ModelScope 数据集 `Innovationasuna/robosyn-sim-datasets` 的 `--prefix` 路径下，例如 `table_rearrangement/grid9/batch01/raw/lab3`。`<机器名>` 与采集时的 `--host` 一致。
- 默认每半小时检查一次，把新的 `_READY` 批次传上去，可以和采集同时开着（用 `nohup` 或 `tmux`）。加 `--once` 只传一轮就退出。
- 每个文件传完会核对大小和校验值。批次目录里出现 `_UPLOADED` 表示已传完并核对；出现 `_UPLOAD_FAILED` 就再跑一次。
- 上传不会删除本地数据。全部批次都有 `_UPLOADED` 之后，本地数据可以自行清理。
