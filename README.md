# AdvMM-Lab · 多模态大模型对抗实验平台

AdvMM-Lab 用于在本地生成对抗样本，观察扰动如何改变视觉语言模型的回答，并比较这些变化能否迁移到其他模型。平台还提供文生图实验，可以固定扩散模型的初始噪声，观察交换两个字母会怎样改变画面。

[快速开始](#快速开始) · [系统功能](#系统功能) · [方法与模型](#方法与模型) · [实验结果](#实验结果) · [开发与复核](#开发与复核)

**20 个生成选项 · 5 个视觉语言模型 · 4 个测试集 · 12 组双向生成示例**

![单样本实验工作台，左侧选择模型、图像对和生成方法，右侧对比原图、目标图、放大扰动与输出图](docs/screenshots/work.png)

上图是一次以猫为原类别、狗为目标类别的实验。中间的彩色图把绝对像素差放大了 12 倍，最右侧才是送入模型的扰动图。这次模型仍回答“猫”，因此记为未命中。截图中的 **VL Lab** 是当前界面名称。

## 快速开始

### 只浏览示例

在 Linux 上使用 Python 3.12。仓库已包含双向生成的图片、提示词和模型回答，浏览这些记录无需下载权重或安装 PyTorch。

```bash
git clone https://github.com/xunge/AdvMM-Lab.git
cd AdvMM-Lab
python3.12 -m venv .venv
.venv/bin/pip install fastapi==0.168.5 uvicorn==0.58.0 pillow==13.0.0
VL_HOST=127.0.0.1 ./lab/local.sh app.py
```

打开 [双向生成示例](http://127.0.0.1:8765/#examples)，切换方向和案例，点击图片查看原尺寸。也可以直接阅读[方法索引](docs/methods.md)和[已有评测报告](docs/benchmark/README.md)。新安装的任务列表为空，截图中的历史任务不随仓库分发。

### 运行本地实验

先停止预览服务。以下命令从仓库根目录执行，沿用上一步的虚拟环境。需要 Git、curl、NVIDIA GPU 和兼容 PyTorch 2.8 的 CUDA 驱动。开发环境使用 RTX PRO 6000 96 GB，实际显存需求取决于评估模型和代理编码器组合。

```bash
.venv/bin/pip install -r lab/requirements.txt
.venv/bin/pip install --target .venv/qwen3 --no-deps -r lab/qwen3-requirements.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'

# 获取指定版本的上游代码和基础权重，准备四个测试集及 LPIPS 权重
.venv/bin/python scripts/setup.py --fetch
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/prepare_benchmark.py
.venv/bin/python scripts/setup.py

VL_HOST=127.0.0.1 ./lab/local.sh app.py
```

打开[工作台](http://127.0.0.1:8765/)，先在「模型与设备」核对文件状态。第一次运行建议使用默认猫狗图像对和 Qwen2.5-VL-3B，只选 MI-FGSM，设置预算 8/255、迭代 10 步。完成后检查原图和目标图回答，再查看生成图、实际扰动和判定。

**按需安装**。权重默认放在 `$HOME/share/model`。如需改用其他目录，在下载和启动服务前设置同一个 `VL_MODELS` 环境变量。

| 需要的功能 | 额外准备 |
| --- | --- |
| Qwen3-VL-2B、InternVL3-1B、SmolVLM-500M | 运行 `.venv/bin/python scripts/fetch_judges.py`，或在命令后指定 `qwen3_2b`、`intern`、`smol` 中的一个或多个 |
| IAU-FOA、MPCAttack 五代理版本 | 另需 InternVL3-1B，运行 `.venv/bin/python scripts/fetch_judges.py intern` |
| Qwen3-VL-32B | 单独准备 `Qwen3-VL-32B-Instruct` 模型目录，包含配置、分词器和 14 个权重分片 |
| 文生图重新生成 | 运行 `.venv/bin/python scripts/setup.py --sd15-only --fetch` 下载并校验 Stable Diffusion 1.5，保留 Qwen2.5-VL-3B 用于描述生成图 |
| AnyAttack-mini | 自训权重未发布，缺少 `VL-Lab/AnyAttack-mini.pt` 时该选项不可用 |

未指定 `CUDA_VISIBLE_DEVICES` 时，启动脚本选择空闲显存最多的 GPU。服务默认监听 `0.0.0.0:8765`，上面的命令限制为仅本机访问。远程部署需核对 [Host 白名单](lab/app.py) 并配置 HTTPS。非回环连接使用 HTTP Basic 认证，默认用户名为 `jiang`，随机密码保存在 `data/remote-password`。同一实例共享任务和文件，请勿公开凭据或上传敏感图像。

## 系统功能

### 单样本生成与复核

1. **选择图像对**。从样本库载入配对，或上传两张 PNG/JPEG。平台校正方向并居中裁剪为 224 × 224 RGB，分别记录原类别和目标类别。
2. **配置实验**。选择一个或多个方法，设置扰动预算、步数、步长和种子。部分方法支持选择 CLIP 编码器、动量衰减或聚类数。可以按预算、步数、模型或编码器扫描多组参数。
3. **检查输出**。切换方法查看图像、模型回答和耗时。L∞ 表示最大像素改变量，PSNR、SSIM 和 LPIPS 从不同角度衡量图像差异。输出超出预算时保留失败记录，不参与评分。
4. **人工复核**。将扰动标记为“不明显”“明显”或“不确定”。复核意见按任务、方法和 PNG 摘要保存，独立于自动判定。可导出 CSV、JSON 和自包含 HTML 报告。

### 图生文与文生图

在「双向生成示例」选择案例，修改参数后点击 **重新生成**。页面显示当前执行阶段，支持取消、切换历史记录和下载 JSON。两种方向各有 6 组固定输入。自定义图像对请使用单样本实验。

| 方向 | 可以调整 | 如何读结果 |
| --- | --- | --- |
| 图像 → 文字 | 6 个方法，扰动上限 1–32/255，迭代方法支持 1–300 步及步长等参数 | Qwen2.5-VL-3B 对两张图独立生成英文描述，检查目标词是否新增 |
| 文字 → 图像 | 字母交换距离、候选相似度、扩散步数 5–50、CFG 1–15、种子 | Stable Diffusion 1.5 以相同初始噪声生成两张图，再比较图片和模型描述 |

![图生文实测，FOA-Attack 扰动前模型描述手中的鱼，扰动后描述一只黑狗](docs/screenshots/examples.png)

**图生文**。图中两次提问都没有给出候选类别。模型将手中的鱼描述成黑狗。此处展示的是从历史分类命中记录中选出的案例，不能据此估算总体成功率。

![文生图实测，固定随机种子后比较 penguin 与 penugin 对应的生成图像](docs/screenshots/prompt.png)

**文生图**。交换 `penguin` 中的两个字母得到 `penugin`，生成图中的企鹅消失了。平台使用字符交换基线，自动标记只匹配英文完整单词。例如模型用 `bunny` 描述兔子时，检查 `rabbit` 会漏判。详见[生成参数、近期论文和示例复查](docs/generation-examples.md)。

### 批量评测、模型迁移与防御

- **样本库**涵盖 CIFAR-10、CIFAR-100、Fashion-MNIST 和 Imagenette。每套选取 10 类、100 对固定样本。先用 1 对验证流程，再按 10、25、50 或 100 对扩大规模。
- **批量评测**在同一份配对清单上组合生成方法、扰动预算和评估模型。每组生成图可交给多个模型评估。单样本参数扫描可能重新生成图像，严格比较时应核对 SHA-256。
- **迁移与防御**展示各模型的定向命中率、跨模型条件迁移率和图像质量。可对比 JPEG、缩放、中值滤波、CSR 和 TTC。防御前后只比较两侧均通过基线的配对。
- **任务管理**使用 SQLite 记录状态，单个后台工作进程串行调度 GPU 任务。单样本任务支持取消、重试和复用配置。批量和双向生成记录在各自页面查看。

![迁移与防御页面，在 Imagenette 上按生成方法、预算与评估模型查看命中数和有效分母](docs/screenshots/analysis.png)

## 方法与模型

单样本和批量评测共用[方法目录](lab/attacks/catalog.py)与[生成接口](lab/attacks/generation.py)。20 个选项包括同一论文的不同配置。界面标注代码或权重来源，点击「详情」可查看代理模型、简化范围与论文数据集。

| 分组 | 平台选项 |
| --- | --- |
| 多模态对抗攻击（9） | M-Attack、FOA-Attack、AnyAttack、IAU-FOA、IAU-FOA-2、MPCAttack、MPC-CLIP、V-Attack、V-Align |
| 传统梯度攻击（7） | FGSM、PGD、MI-FGSM、DI-FGSM、TI-FGSM、NI-FGSM、BSR-CLIP |
| 消融实验（3） | M-single、FOA-single、AnyAttack-mini |
| 随机扰动对照（1） | Gaussian |

例如，IAU-FOA 使用五个代理，IAU-FOA-2 只使用两个 CLIP 编码器。MPC-CLIP 省略 MPCAttack 的文本分支。引用实验结果时请保留具体版本名、预算和评估条件。参见[方法与原论文数据集](docs/methods.md)、[论文实验及防御对照](docs/papers/README.md)和[模型适配记录](docs/transfer.md)。

## 实验结果

定向分类评测要求原图和目标图均被正确识别。**定向命中率 = 回答目标类别的有效配对数 ÷ 完成评估的有效配对数**。回答偏离原类别但没有回答目标类别，记为未命中。

以下数据来自仓库保存的四个测试集共 400 对样本，选取 MI-FGSM、预算 16/255、无防御的结果。截图只显示 Imagenette 子集，分母与下表不同。

| 评估模型 | 有效配对 | 回答偏离原类别 | 定向命中 | 定向命中率 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-3B | 295 | 66 | 7 | 2.37% |
| Qwen3-VL-2B | 339 | 90 | 16 | 4.72% |

两个模型都通过基线的 285 对样本中，只有 3 对同时命中目标。比较跨模型迁移时，需要直接核对同一批样本上的联合命中情况。该批实验只覆盖部分方法和模型。

[评测流程与限制](docs/benchmark/README.md) · [配对清单](docs/benchmark/pairs.csv) · [配置与提示词](docs/benchmark/configs.json) · [逐条结果](docs/benchmark/results.csv)

## 代码结构

| 目录 | 职责 |
| --- | --- |
| [lab/api](lab/api) | 按单样本、批量、双向生成和资源查询拆分路由。请求校验在 `schemas.py`，三种任务共用 `tasks.py` 中的队列 |
| [lab/core](lab/core) | 路径和模型配置、设备选择、图像预处理、文件摘要与原子写入 |
| [lab/attacks](lab/attacks) | 方法目录、生成接口、代理编码器与论文代码适配 |
| [lab/experiments](lab/experiments) | 编排单样本、批量和双向生成实验。在线文生图与离线案例共用 `prompts.py` |
| [lab/evaluation](lab/evaluation) | 模型推理、分类判定、图像质量指标、防御、报告与结果审计 |
| [lab/frontend](lab/frontend) | `shared/` 提供公共交互和方法选择器，`single/`、`studies/`、`examples/`、`reference/` 分别维护各功能页面 |
| [lab/tests](lab/tests) | API、队列、生成和评估测试 |
| [scripts](scripts) | 准备权重和数据、生成示例及文档、验证实验结果 |

`lab/app.py` 负责应用启动、认证、路由注册和静态文件服务。命令行仍可使用 `./lab/local.sh run.py --help` 等原有入口，脚本会切换到 `lab/` 并调用相应的 Python 模块。直接运行模块时使用 `cd lab` 后执行 `../.venv/bin/python -m experiments.run --help`。相对路径从 `lab/` 解析。

## 开发与复核

后端使用 FastAPI 和 SQLite，前端使用原生 HTML、CSS 和 JavaScript。启动服务后可访问 [OpenAPI 交互文档](http://127.0.0.1:8765/docs)。提交实验返回 HTTP 202 和任务编号，用编号查询进度和结果。

| 入口 | 源码 | API |
| --- | --- | --- |
| 方法、设备和模型 | [app.py](lab/app.py) · [settings.py](lab/core/settings.py) | `GET /api/methods` · `GET /api/models` |
| 单样本 | [run.py](lab/experiments/run.py) · [生成器](lab/attacks/generation.py) | `POST /api/jobs` · `GET /api/jobs/{id}` |
| 双向生成 | [demo.py](lab/experiments/demo.py) | `POST /api/demos` · `GET /api/demos/{id}` |
| 批量评测 | [study.py](lab/experiments/study.py) | `POST /api/studies` · `GET /api/studies/{id}` |

```bash
# 自动化测试使用临时队列，不需要 GPU 和模型权重
CUDA_VISIBLE_DEVICES='' ./lab/local.sh -m unittest -v

# 从方法目录更新文档
.venv/bin/python scripts/method_guide.py

# 对照单样本与批量生成结果，需要 GPU 及相关权重
.venv/bin/python scripts/check_generators.py
```

运行数据保存在 `data/` 和 `lab/runs/`，第三方代码位于 `upstream/`。模型权重、运行队列和本机凭据不随仓库提交。第三方代码、权重及数据集分别遵循各自许可。请仅在获得授权的模型和数据上进行鲁棒性研究。
