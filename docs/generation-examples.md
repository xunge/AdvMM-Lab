# 双向生成示例

[平台回放](http://jiang6000_8.xungejiang.com:8765/#examples)默认显示原始记录，点击「重新生成」会提交独立 GPU 任务。可在「查看记录」切换原始示例和新结果，列表取最近 100 次双向生成任务中属于当前案例的记录。生成过程中可查看阶段或取消。两个方向各有六组，可下载 JSON 对照记录。

## 实时生成参数

- 图生文沿用示例的 Imagenette 原图与目标图。可选 FOA-Attack、M-Attack、IAU-FOA-2、MPC-CLIP、MI-FGSM、AnyAttack。扰动上限为 1–32/255。迭代方法可调 1–300 步、步长 0.1–16/255，含随机操作的方法还可调种子。MPC-CLIP 与 MI-FGSM 可选 CLIP B/16 或 B/32，后者还支持动量衰减。AnyAttack 仅调扰动上限。
- 文生图支持两个字母的位置距离 1–3，选择 CLIP 文本相似度最低或最高的候选。两组共享 5–50 步扩散、CFG 1–15 和随机种子。
- 通过 POST /api/demos 提交，GET /api/demos/{id} 读取状态和结果。新文件保存在 data/demos/{id}，不修改原始示例。下面的分析针对原始记录。

## 图像生成文字

[V-Attack（CVPR 2026）](https://openaccess.thecvf.com/content/CVPR2026/papers/Nie_V-Attack_Targeting_Disentangled_Value_Features_for_Controllable_Adversarial_Attacks_on_CVPR_2026_paper.pdf)利用值特征和文本引导定位局部概念，适合研究替换主体后能否保留背景。[MADA-Attack（ICML 2026）](https://proceedings.mlr.press/v306/qin26a.html)研究通用扰动与注意力分散，适合研究跨图片和跨模型迁移。二者在此页用作研究参考。

本地样本从 Imagenette 的十选一分类命中记录中选取。用 Qwen2.5-VL-3B-Instruct 重新描述图像，不向模型提供候选词。FOA-Attack 与 IAU-FOA-2 在同一张鱼图上均使描述出现 dog。另四组没有出现预设目标词。这些配对包含重复原图和筛选偏差，不能估计总体成功率。运行 `.venv/bin/python scripts/caption_demo.py` 可用已保存的图像重新生成描述。

## 文字生成图像

[Prompt suffix-attack（2025）](https://www.sciencedirect.com/science/article/abs/pii/S0925231225003315)研究提示后缀中的字符扰动。[Compact Adversarial Triggers（2026 年 12 月预印本）](https://arxiv.org/abs/2612.28092)在黑盒环境中用树搜索寻找短触发串。两种方法都可用于研究生成图像与原始语义的一致性。

本地采用可读取文本编码器的简化基线。枚举六个动物名中相邻且不同的两个字母的交换，从中选取整句 CLIP 文本向量余弦相似度最低的候选。每组以相同随机种子 2023、512 × 512、25 步和 CFG 7.5 运行 Stable Diffusion 1.5，保留默认安全检查。未实现上述两篇论文的后缀优化或树搜索。

六组中有五组的原图描述包含主体词，扰动后均不再出现。剩下一组原图描述使用 bunny 指代 rabbit，精确匹配漏判。自动描述只用于辅助查看，单个种子不足以衡量稳定性。进一步比较应加入随机换位对照、多种子和人工复核。

在项目根目录运行以下命令会校验或下载文生图模型并重新生成页面素材。权重位置为 `/home/jiang/share/model/stable-diffusion-v1-5`，支持通过 VL_MODELS 指定模型根目录。还需要平台已有的 Qwen2.5-VL-3B-Instruct。

```bash
.venv/bin/python scripts/setup.py --sd15-only --fetch
.venv/bin/python scripts/prompt_demo.py
```
