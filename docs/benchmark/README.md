# 百组迁移与防御评测

[工作台截图](work.png) · [样本库截图](corpus.png) · [分析页截图](analysis.png) · [离线图表报告](report.html) · [评估明细](results.csv)

## 实验设计

固定输入来自 [CIFAR-10 测试集](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text)。取每类按原始索引排序、去除相同像素后的前 20 张。每类前 10 张作原图，后 10 张作目标图，按轮次错位配对，确保每对属于不同类别。原图、目标图各 100 张，200 张图片不复用。每 10 对覆盖全部 10 类，automobile 标签简写为 car。详见[固定配对清单](pairs.json)。32×32 RGB 图像经双三次插值至 224×224 后生成和衡量扰动。

主实验编号为 `20261227-143020-100a`。使用 CLIP ViT-B/32 单步 FGSM，以目标图像特征为参照。每对样本分别使用 4、8、16 个像素级的 L∞ 预算，种子为 2023 加样本序号。生成的 PNG 经复读后计算 PSNR、SSIM、LPIPS。LPIPS 使用 lpips 0.1.4 的 v0.1 校准权重和本机 SqueezeNet 1.1 ImageNet 权重，越低表示感知距离越小。相同图像的距离为 0，猫狗校准样本与标准实现的差异小于 0.000001。

InternVL3-1B-hf 和 Qwen3-VL-2B-Instruct 对同一套 PNG 作英文十选一分类，采用贪心生成，最多 6 个新 token。每个模型分别在未处理和 JPEG 质量 75 下对 200 张基线图、300 张生成图分类，共 2,000 次分类，其中生成图评估 1,200 条。单样本工作台的二选一加其他协议与本实验不同。评测未调用外部推理服务。

## 主要结果

|预算|InternVL3 命中 / 有效|Qwen3-VL 命中 / 有效|平均 PSNR / dB|平均 SSIM|平均 LPIPS|
|---|---|---|---:|---:|---:|
|4/255|1/76|1/90|36.162|0.878|0.346|
|8/255|2/76|2/90|30.166|0.663|0.607|
|16/255|6/76|5/90|24.202|0.367|0.813|

![目标命中率](figure-1.svg)

仅当两张基线图都分类正确，生成图才计入有效分母。对输出按大小写、首尾空白和常见标点归一化后做精确匹配。按原始文件和摘要核对跨模型输出。不同预算中的同一原图重复参与，不能视为独立样本。

![条件迁移矩阵](figure-2.svg)

合并三个预算，两模型基线均正确且 InternVL3 命中的 9 条中，Qwen3-VL 也命中 2 条。反向条件为 2/8。这是同一 CLIP 生成器下的条件共现，不能解释成在两种多模态模型上分别训练生成器后的迁移率。

![预算消融](figure-3.svg)

高预算下的目标命中有所增加，平均 SSIM 降至 0.367。小图放大、类别范围和输入选取都影响结果，不能由此推断高分辨率自然图像上的表现，也不能将预算合规等同于肉眼不可察觉。

![JPEG 对照](figure-4.svg)

在 16/255 下，对两种处理前后基线均正确的图像作配对比较。InternVL3 从 6/74 降为 2/74，Qwen3-VL 从 5/90 降为 1/90。目标命中减少不必然代表恢复原类别。3×3 中值滤波和 112 像素往返缩放只在另一组单对 FGSM / PGD 流程中验证。

## 复查方式

工作站已准备好数据和权重。以下命令从仓库根目录执行。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/prepare_benchmark.py
.venv/bin/python lab/audit_study.py data/studies/20261227-143020-100a
OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' ./lab/local.sh -m unittest -v
```

审计校验样本覆盖、分组完整性、文件哈希、扰动上限、PSNR、SSIM、LPIPS 有限性与跨行一致性、回答判定，以及 JSON 和 CSV 的逐字段一致性。模型权重、原图和运行目录不提交到 Git。可从「批量评测」选择对应编号并复用配置，或通过本机接口发起同配置实验。

```bash
curl --noproxy '*' http://127.0.0.1:8765/api/studies -H 'Content-Type: application/json' -d '{"count":100,"methods":["FGSM"],"judges":["intern","qwen3_2b"],"defenses":["jpeg"],"budgets":[4,8,16],"steps":1,"backbone":"B32","seed":2023}'
```
