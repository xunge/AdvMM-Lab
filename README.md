# VL Lab · 多模态对抗样本生成与评估

本地评估支持 Qwen2.5-VL-3B、Qwen3-VL-32B、Qwen3-VL-2B、InternVL3-1B 和 SmolVLM-500M。参见[新增算法调研、模型清单及验证](docs/transfer.md)。工作台支持图像配对、多种生成方法、单卡队列、结果复核、统计与报告导出。示例任务为动物类别问答。生成方法包括作者代码、本地改编、梯度基线和随机对照，评估阶段只调用本地模型。

[双向生成示例与近期研究](docs/generation-examples.md) · [查看 12 组示例并调参重新生成](http://jiang6000_8.xungejiang.com:8765/#examples)

## 方法说明与统一接口

[方法原理和论文数据集](docs/methods.md) · [平台方法索引](http://127.0.0.1:8765/#guide) · [方法 API](http://127.0.0.1:8765/api/methods)

单样本与批量评测共用 20 个生成选项，按多模态对抗攻击方法（9）、传统梯度攻击方法（7）、消融实验方法（3）、随机扰动对照（1）分组。同一论文的作者代码和本地变体分别标明实现范围。可在「方法说明」按实现标记筛选，或按名称、数据集检索，载入任一入口后再选择图片、参数与模型。

运行 `.venv/bin/python scripts/method_guide.py` 可从目录生成说明文档。运行 `.venv/bin/python scripts/check_generators.py` 可在临时目录对比两端生成结果，需要 GPU 和全部相关权重。本机以 Imagenette 第一对图、8/255 预算、2 步和种子 2023 验证，原有 17 种方法在单样本和单对批量的 PNG 摘要均一致。此项仅核验接口，不衡量方法效果。

## 近期论文复现

[方法与实测](docs/papers/README.md) · [打开平台论文页](http://127.0.0.1:8765/#papers)。新增 IAU-FOA、MPCAttack 和 V-Attack 作者代码入口，可通过预设与 IAU-FOA-2、MPC-CLIP、V-Align 分别配对比较。旧报告仍使用当时的配置，保留 CSR、TTC 防御结果。

新增三个入口在 Imagenette 第一对图上完成单样本及批量冒烟测试。Qwen2.5-VL-3B 在批量十选一中正确识别原图和目标图，三个输出均未命中目标类别（预算 8/255，2 步，种子 2023）。一对图无法估计总体命中率。

## 四个测试集与 400 对样本评测

[评测流程及结果](docs/benchmark/README.md) · [四组汇总报告](docs/benchmark/report.html) · [全部样本配对](docs/benchmark/pairs.csv) · [逐条结果](docs/benchmark/results.csv)

在「样本库」中按测试集和原图类别筛选，点击一对图片载入单样本实验。批量评测使用固定样本清单，支持全部 20 个生成选项，包括 M-Attack、FOA-Attack 和 AnyAttack。选择预算、模型和防御处理后，任务中心的同一 GPU 队列将串行执行任务。在「批量评测」查看进度、取消或复用配置。在「迁移与防御」检查跨模型命中、质量指标和防御对照，可下载 SVG、CSV 和自包含 HTML。

## 启动

当前工作站已经安装项目级 Python 3.12 环境。以下命令从仓库根目录执行。

```bash
CUDA_VISIBLE_DEVICES=1 ./lab/local.sh app.py
```

在本机打开 [工作台](http://127.0.0.1:8765) 或 [API 文档](http://127.0.0.1:8765/docs)。未指定设备时，启动脚本选择空闲显存最多的 GPU。默认监听 0.0.0.0:8765，设置 VL_HOST=127.0.0.1 可恢复仅本机访问。启动前若已有同一服务，可直接打开。单节点 Linux 部署，共享实验记录。

### 远程登录

[远程工作台](http://jiang6000_8.xungejiang.com:8765/) 使用与服务器互通的虚拟局域网，备用入口为 http://10.244.179.226:8765/ 。如代理拦截私网地址，在客户端将域名和对应地址设为直连。服务端保留 Host 白名单和同源 POST 检查。回环地址可本机访问，其他连接使用 HTTP Basic 认证，用户名为 `jiang`。在仓库根目录执行 `cat data/remote-password` 查看本机随机密码，文件权限为 0600，未纳入 Git。请只在可信网络中使用，HTTP 不加密凭据和图像。共享账号可查看和操作所有实验。

### 模型切换与批量实验

在「模型与环境」或工作台选择评估模型。32B 使用本机已有的 `$VL_MODELS/Qwen3-VL-32B-Instruct`，14 个分片需另行准备。默认权重根目录见下文。除 Qwen2.5-VL 外，各模型在独立工作进程使用专用依赖，32B 空闲显存不足时会将部分层放入 CPU，速度会下降。新工作站需要额外安装以下依赖。

```bash
.venv/bin/pip install --target .venv/qwen3 --no-deps -r lab/qwen3-requirements.txt
```

在安装基础和专用依赖后，执行 `.venv/bin/python scripts/fetch_judges.py` 安装或校验三个新增模型。可附加 smol、intern、qwen3_2b 中的一个或多个 ID。安装后可通过以下命令运行英文单样本实验。

```bash
./lab/local.sh run.py --judge_id intern --question english --source cat --target dog --eps 8 --steps 10 --methods DI-FGSM TI-FGSM NI-FGSM BSR-CLIP V-Align
```

- 可按预算、步数、评估模型或编码器扫描。浏览器将各配置分别提交至串行队列。跨模型对照会重新生成，严格配对时请核对 JSON 中输出的 SHA-256。
- FGSM、随机起点 PGD 和 MI-FGSM 使用单个 CLIP 编码器，以目标图像嵌入的余弦距离为损失。Gaussian 是标准差为预算一半、按预算截断的随机噪声对照。各论文方法的编码器配置见[方法说明](docs/methods.md)。
- 高级配置支持步长 0.1–16（像素单位）、随机种子、MI-FGSM、NI-FGSM、BSR-CLIP 动量 0–1、FOA-single 聚类数 2–32、CLIP B16/B32、动物、通用物体或英文分类提问和 2–64 个回答 token。FGSM、Gaussian 和 AnyAttack 系列忽略迭代步数及步长。CSV 保存任务级配置，仅相应方法使用特有参数。
- 可复用历史图像和参数、按模型或类别搜索任务、下载分组统计 CSV。

### 全新工作站

准备 Python 3.12、Git、curl 和支持 CUDA 的驱动。使用与本机对应的 PyTorch 2.8 CUDA 构建。以下安装适用于本项目使用的 Linux NVIDIA 工作站。

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r lab/requirements.txt
.venv/bin/python -c 'import torch; print(torch.__version__,torch.cuda.get_device_name())'
.venv/bin/python scripts/setup.py --fetch
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/prepare_benchmark.py
.venv/bin/python scripts/setup.py
./lab/local.sh app.py
```

默认权重库为 `$HOME/share/model`，可用 `VL_MODELS` 覆盖。准备脚本固定 Git 版本并检查 SHA-256。只在显式指定 `--fetch` 时下载缺失项，已存在且校验失败的文件须单独核查。未发布的自训 mini 权重可选。第三方代码和模型保留原许可，均未打入 Git。旧工作站的一次性迁移记录见 [权重清单](docs/migrated.sha256)，勿在新机器上运行迁移脚本。

## 实验操作

1. 上传两张不同的 PNG 或 JPEG，填写对应的动物或物体类别。图像会校正方向并居中裁剪为 224 × 224 RGB。原始上传文件不长期保存，保留用于计算的无损基准图。
2. 选择方法。默认使用三个官方入口的本地验证配置。M-Attack 和 FOA-Attack 均采用各自仓库的 ensemble_3models.yaml，设置单样本、三个编码器、300 步、预算 16/255。AnyAttack 使用官方 demo.py 与 coco_bi.pt。界面单编码器与 mini 为单独的探索项。
3. 任务中心查看排队、执行、取消、失败和重试状态。取消时终止该任务的进程组，重试新建任务编号。意外重启会标记中断项，排队项保留。CLI 直接运行不经过队列，避免与网页任务同时占用同一卡。
4. 工作台切换算法，点击图像放大。绝对差图放大 12 倍。PNG 复读超限则不评分，保留失败记录。单张生成时间包含子进程、权重加载及图片保存，未计入后续多模态模型评估。
5. 下载 JSON、CSV 与自包含 HTML。算法对比按方法、预算、步数及设备分组，有效分母仅包含原图与目标类别正确且成功完成评估的记录。相同图像重复运行也会分别计数。历史中的单次任务不是独立数据集。

## 复查

```bash
# 默认样本、清单批量、作者首对图像（第三条需运行中的服务）
./lab/local.sh run.py
./lab/local.sh batch.py pairs.csv
.venv/bin/python scripts/reference_case.py

# 文件审计、接口测试
.venv/bin/python scripts/audit_reference.py
CUDA_VISIBLE_DEVICES='' ./lab/local.sh -m unittest -v
# 完整三方法记录，路径相对 lab/，可一次传多个
./lab/local.sh verify_run.py runs/任务编号 --caption
```

使用实际编号替换“任务编号”。批量清单的图像相对 CSV 解析。审计脚本检查版本号、配置、逐步记录、PNG 摘要、像素上限、差分图、CSV 与判定一致性。可选的英文描述由本地 Qwen 生成，无外部裁判。参见 [验证范围与结果](docs/benchmark/README.md)。

## 模块

|位置|作用|
|---|---|
|lab/frontend|原生 HTML、CSS、JavaScript，调用同源 JSON 接口|
|lab/app.py|FastAPI、SQLite 任务状态、单卡后台工作进程与下载|
|lab/settings.py|共用路径、仓库与提交版本|
|lab/official.py|官方生成入口、离线权重映射、本地日志|
|lab/engines.py|本地 Qwen 推理与独立简化方法|
|lab/run.py、batch.py|单次实验、批量实验和分母统计|
|lab/report.py、verify_run.py|Imagenette 离线报告及独立复核|
|data/、lab/runs/、lab/batches/|运行时队列、实验产物及批量清单，默认不提交|
|docs/prototype/|早期设计稿与模拟原型，非实测依据|
|scripts/|依赖准备、模型迁移和作者样本检查|

## API 约定

- GET /api/methods 返回方法目录、论文数据集、版本及缺失依赖。
- POST /api/studies 接受 dataset、count、methods、budgets、judges、defenses 与共享生成参数。返回批量任务编号。
- GET /api/models 返回本机 GPU、权重路径与方法可用性。
- POST /api/jobs 接受 source、target、methods、eps、steps 与可选 src、tgt。图片为无前缀 Base64。响应 202 表示入队。
- GET /api/jobs 返回摘要。GET /api/jobs/{id} 返回原始追踪数据。
- POST /api/jobs/{id}/cancel 与 /retry 控制任务。
- GET /api/jobs/{id}/files/{name} 仅允许该任务下的 PNG 和指定报告。

## 人工复核

算法页按输出图切换。工作台可为每张输出记录「不明显」「明显」「不确定」或恢复「待复核」。记录按任务、方法和 PNG 摘要关联，保存在 SQLite，独立于模型自动判定。算法对比页可下载 [人工复核 CSV](http://127.0.0.1:8765/api/reviews.csv)。原始实验报告不会被回写。目标类别命中不能证明扰动在人眼看来不可见。
