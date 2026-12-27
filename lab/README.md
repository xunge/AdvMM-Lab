# VL Lab 实验版

工作台与旧版 VL-Lab.html 演示相互独立。无需安装即可打开每个 runs 子目录里的 report.html，图像和 CSV、JSON 均已嵌入。未打包 CLIP、Qwen 或官方 AnyAttack 权重。

## 已实现与未验证的边界

- M-single 参考 [M-Attack](https://arxiv.org/abs/2503.10635)，采用单 CLIP ViT-B/32 的随机区域全局对齐。FOA-single 参考 [FOA-Attack](https://arxiv.org/abs/2505.21494)，在相同随机区域上增加视觉 token 聚类与 Sinkhorn 局部对齐。均为独立实现的单编码器简化实验，未复刻官方多代理集成、参数和打分器。
- AnyAttack-mini 仅借鉴 [AnyAttack](https://arxiv.org/abs/2410.05346) 的目标特征解码和双向对比思路。随包 mini.pt 用 32 张随机合成纹理、36 步训练，只验生成通路。未使用测试猫狗训练。不得将结果称为 AnyAttack 论文成绩。
- AnyAttack-official 使用作者 demo.py 接口。缺文件会标为未运行。未验证官方模型推理。系统不会回退到 mini。只使用可信来源的代码与权重。
- 本地模型目录对应 Qwen2.5-VL 3B 规模（实加载 3,754,622,976 参数）。未核对上游权重修订号。示例图片来自原型中的合成猫狗双图。两种方向复用同一对图片，不独立，不能估计总体 ASR。

## 启动

在工作区 lab 目录可执行 ./local.sh app.py，浏览器访问 http://127.0.0.1:8765 。脚本默认引用本机已有的 CPU 环境和模型目录，仅在原工作机存在。当前受限会话不能打开监听端口。命令行执行 ./local.sh run.py 不需要端口。

其他机器使用 Python 3.12 与 requirements.txt。先安装和驱动匹配的 PyTorch 与 torchvision，GPU 环境应确认 torch.cuda.is_available() 为真。工作台默认独占一个设备，运行期间请勿同时启动批量命令。设置两个本地 Hugging Face 权重目录后在 lab 目录执行以下命令。模型需包含 config、权重和相应处理器。

```bash
export CLIP_PATH=/path/to/clip-vit-base-patch32
export QWEN_PATH=/path/to/Qwen2.5-VL-3B-Instruct
python app.py
```

也可以单独运行下面的命令。

```bash
python run.py
python batch.py pairs.csv
python test_lab.py
```

批量清单支持相对 CSV 路径的原图、目标图和两个动物类别。批量结果保存为 batches 下的 summary.json。逐对串行加载模型，速度较慢。分母仅统计已完成且基线合格的行，排除项单列，分母为零时返回 null。为避免误读，跨方法比较先核对各方法实际纳入的样本。单任务服务不提供鉴权，只供本机使用。

## 官方 AnyAttack

按[官方仓库](https://github.com/jiamingzhang94/AnyAttack#demo)准备独立运行环境与[官方权重](https://huggingface.co/jiamingzz/anyattack/tree/main/checkpoints)。设置 ANY_ROOT 为含 demo.py 的目录，ANY_CKPT 为对应解码器权重绝对路径，ANY_PYTHON 为官方代码环境的 Python 路径。然后运行 python run.py --methods AnyAttack-official 。官方版本使用作者原生生成配置，eps 仅用于保存后校验。外部进程时间包含启动和加载，不能与内置方法计时直接比较。

## 复核

每个任务目录包括原图、目标图、各输出与差分图、逐步损失、SHA-256、实际像素差、回答、运行状态、CSV 和离线报告。图像统一居中裁剪为 224×224，参照图是预处理后的 RGB PNG。L∞ 为 8 位通道最大绝对差，PSNR 基于 RGB 均方误差，SSIM 按 RGB 三通道高斯窗平均。超过预算不评分。原图与目标图回答须分别命中输入类别，输出去除首尾空白与常见标点后须等于目标类别。此处为封闭类别问答，与论文 GPTScore 协议不同。生成秒数包含输出保存，未包含共享编码器加载和 Qwen 推理。实际 GPU 性能尚未验证。
