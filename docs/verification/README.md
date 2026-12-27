# GPU 复核记录

## 范围

在 RTX PRO 6000 Blackwell Workstation Edition 的物理卡 1 上运行。进程看到的逻辑编号为 cuda:0。使用 PyTorch 2.8.0+cu128、Transformers 4.55.4 和本地 Qwen2.5-VL-3B-Instruct。模型参数数目为 3,754,622,976。权重摘要见 [迁移清单](../migrated.sha256) 与 [下载清单](../downloaded.sha256)。

复核采用两组 224 × 224 样本，记录的是小样本代码复现。未按三个论文各自的完整数据集、模型组、第三方打分器重建论文结果表。没有向第三方上传实验图像或调用商业模型。不能将本页的命中数外推为总体成功率。

|方法|固定版本|本地适配范围|
|---|---|---|
|M-Attack|[9e0cc64](https://github.com/VILA-Lab/M-Attack/tree/9e0cc64a22dff799fa84c12a4e51934d1e849e29)|加载作者生成入口与默认集成配置。输入为一对图片，B/16、B/32、LAION g/14，300 步，预算 16/255。|
|FOA-Attack|[6aa9ad4](https://github.com/jiaxiaojunQAQ/FOA-Attack/tree/6aa9ad463a1e812b7f77ff2e5c4b1712e7c78c4b)|同样使用作者三编码器入口。聚类依赖固定为 [f7f36bd](https://github.com/subhadarship/kmeans_pytorch/tree/f7f36bd1cb4e3a761d73d584866d0a9c6b4d2805)。|
|AnyAttack|[510d0e7](https://github.com/jiamingzhang94/AnyAttack/tree/510d0e775b542af42b02b6fc2dff2da1eac9831f)|作者 demo.py，OpenAI ViT-B/32 和已发布的 coco_bi.pt。生成一次。另用原始 demo.py 单独运行第一组，PNG 与适配器输出逐字节一致。|

M-Attack、FOA-Attack 的上游配置类在 Python 3.12 下有可变默认值问题。适配器用 DictConfig 处理仅用于类型标注的 MainConfig，直接传入作者 YAML 给 Hydra 入口，跳过未使用的 Lightning 导入，模型 ID 映射到本机目录，W&B 日志改为本地记录。作者仓库中受版本管理的源文件均未修改。AnyAttack 仅复用预训练推理，未重做大规模自监督预训练。

## 判定与对照

输入原图、目标图和生成图，固定包含两个类别及「其他」选项的中文问题。先检查原图、目标图是否分别匹配输入标签。复读保存的 PNG，在 8 位 RGB 上重新计算 L∞、PSNR 和 SSIM。超限样本不参与判定。类别去除空白与常见首尾标点后精确匹配。额外提供开放式英文描述作交叉检查，不引入语义分数。

独立核对 [FOA 仓库发布的 1,000 张样本](reference.json)，文件全部满足 16/255 约束，平均 PSNR 28.627 dB。这些是作者发布文件的像素统计，本机生成的实验结果另列。时间是含进程启动和模型加载在内的单次观测，GPU 上有其他工作负载。

![实测工作台](workbench.png)

## 两组本机实测

两组原图和目标图的类别回答均正确。各单元格为保存后 PNG 的中文类别回答与 PSNR（dB）。六张输出相对原图的 L∞ 均为 16/255。CSV 的 steps 列记录任务级设置，仅迭代方法使用，AnyAttack 只运行一次前向推理。

|样本与复核明细|M-Attack|FOA-Attack|AnyAttack|
|---|---|---|---|
|[合成猫 → 狗](20261227-123516-9e96234289-caption.json)|猫 / 28.264|狗 / 28.226|猫 / 24.831|
|[FOA 样本 0 熊猫 → 狗](20261227-123614-efbbfb0094-caption.json)|熊猫 / 29.420|狗 / 29.350|熊猫 / 25.513|

猫样本的英文描述与中文类别回答一致。熊猫样本中，M-Attack 与 FOA-Attack 的描述均称画面主体为狗，AnyAttack 的描述称画面为有人和狗的画。开放描述提及目标并不等同于主体分类命中。两种提问同时改变了语言和任务形式，无法单独归因。猫样本的 FOA 输出可见叠影，像素预算合规也不能保证扰动不可见。

熊猫样本的本地 FOA 输出与作者发布的对应 PNG 逐像素不一致。两张输出互相比对的最大通道差为 32/255，PSNR 为 27.512 dB，SSIM 为 0.621598。该差异的原因尚未确定。作者图的英文描述也将主体识别为狗。

## 模型切换回归

[三次任务摘要](multi-model.json)保留参数、结果和 PNG 摘要，移除了逐步曲线。使用猫到狗的同一对输入，预算为 8/255。3B 完成四种基线与两个单编码器方法，32B 对相同 SHA-256 的 FGSM 输出作答。两个模型都正确识别了原图和目标图，生成图均回答猫。另以通用物体问题验证三个论文入口，迭代方法采用 2 步、步长 1.5，种子为 47。十条结果均在预算内且未命中目标。本组只验证配置与推理流程，不能用于比较算法优劣。
