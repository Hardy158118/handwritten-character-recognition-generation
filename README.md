# 基于深度学习的交互式手写字符识别与生成系统

本项目实现了一个完整的手写字符识别与生成系统，包含字符分类、条件生成、对抗攻击演示和 Gradio 可视化界面。

项目默认使用严格清洗后的 EMNIST ByClass 数据集，去除视觉上高度相似的字符类别，例如 `0/O/o`、`1/I/i/l`、`2/Z/z`、`5/S/s` 等，最终保留 40 类字符，用于提升分类和生成任务的稳定性。

## 功能简介

- **手写字符识别**：使用 PyTorch CNN 作为主分类器。
- **条件字符生成**：支持 Conditional Diffusion 和 Conv-CVAE 两种生成模型。
- **对抗攻击演示**：支持 FGSM 和 PGD 攻击。
- **网页交互系统**：基于 Gradio，支持手写输入、生成展示和攻击可视化。
- **NumPy MLP**：用于基础神经网络原理复现，不接入网页端。

## 项目结构

```text
.
├── config.py
├── datasets/
├── models/
├── inference/
├── gradio_app/
├── scripts/
├── utils/
├── train_classifier_torch.py
├── train_classifier_numpy.py
├── train_cvae.py
├── train_diffusion.py
├── train_adv.py
├── evaluate_classifier.py
├── evaluate_cvae.py
├── evaluate_diffusion.py
├── evaluate_adv.py
└── launch_gradio.py
```

## 环境安装

建议使用 Python 3.10 或 3.11。

```bash
pip install -r requirements.txt
```

如果需要使用 GPU，请先确认已经安装 CUDA 版 PyTorch。项目训练时默认使用：

```text
cuda if available else cpu
```

即有 GPU 时会自动使用 GPU。

## 数据集说明

项目支持三种数据集模式：

```text
clean_emnist_byclass   默认，严格清洗后的 EMNIST ByClass，40 类
emnist_byclass         原始 EMNIST ByClass，62 类
mnist                  MNIST，10 类，用于快速调试
```

正式实验推荐使用：

```bash
--dataset clean_emnist_byclass
```

数据会通过 `torchvision.datasets` 自动下载到 `./data`，不需要手动下载。

可以先运行下面命令下载并检查数据：

```bash
python scripts/prepare_data.py --dataset clean_emnist_byclass --verify-loader
```

如果输出中出现：

```text
Clean classes: 40
Num classes  : 40
```

说明清洗数据加载正常。

清洗过程不会修改原始 EMNIST 文件，也不会额外生成一份图片数据集，而是在读取数据时完成类别过滤和标签重映射。

## 清洗后的类别

原始 EMNIST ByClass 包含 62 类：

```text
0-9, A-Z, a-z
```

本项目删除视觉上高度相似的类别，保留以下 40 类：

```text
0, 1, 2, 3, 4, 6, 7, 8, 9,
A, B, D, E, F, H, J, L, Q, R, T,
a, b, c, d, e, f, h, j, k, m, n, p, r, s, t, u, v, w, x, y
```

删除类别：

```text
O, o, I, i, l, Z, z, 5, S, G, g, q, C, K, M, N, P, U, V, W, X, Y
```

## 训练分类器

训练 PyTorch CNN 分类器：

```bash
python train_classifier_torch.py --dataset clean_emnist_byclass
```

常用训练命令：

```bash
python train_classifier_torch.py \
  --dataset clean_emnist_byclass \
  --epochs 50 \
  --batch-size 256
```

训练结果默认保存到：

```text
checkpoints/classifier/classifier_best.pt
```

## 训练 CVAE 生成模型

```bash
python train_cvae.py --dataset clean_emnist_byclass
```

推荐命令：

```bash
python train_cvae.py \
  --dataset clean_emnist_byclass \
  --epochs 80 \
  --batch-size 256 \
  --latent-dim 96 \
  --base-channels 64
```

模型保存到：

```text
checkpoints/cvae/cvae_latest.pt
```

## 训练条件扩散模型

```bash
python train_diffusion.py --dataset clean_emnist_byclass
```

推荐命令：

```bash
python train_diffusion.py \
  --dataset clean_emnist_byclass \
  --epochs 120 \
  --batch-size 256 \
  --base-channels 96 \
  --steps 1000 \
  --ddim-steps 80 \
  --guidance-scale 3.0
```

模型保存到：

```text
checkpoints/diffusion/diffusion_latest.pt
```

## 对抗训练与攻击评估

训练对抗鲁棒分类器：

```bash
python train_adv.py \
  --dataset clean_emnist_byclass \
  --clean-checkpoint checkpoints/classifier/classifier_best.pt
```

评估 FGSM / PGD 攻击：

```bash
python evaluate_adv.py --dataset clean_emnist_byclass
```

## 启动可视化网页

启动 Gradio 网页：

```bash
python launch_gradio.py --dataset clean_emnist_byclass
```

浏览器打开：

```text
http://127.0.0.1:7860
```

网页包含三个主要功能：

```text
1. 手写字符识别
2. 条件字符生成：Diffusion / Conv-CVAE
3. 对抗攻击演示：FGSM / PGD
```

## 快速运行流程

完整推荐流程如下：

```bash
pip install -r requirements.txt

python scripts/prepare_data.py --dataset clean_emnist_byclass --verify-loader

python train_classifier_torch.py --dataset clean_emnist_byclass --epochs 50 --batch-size 256

python train_cvae.py --dataset clean_emnist_byclass --epochs 80 --batch-size 256

python train_diffusion.py --dataset clean_emnist_byclass --epochs 120 --batch-size 256 --base-channels 96 --steps 1000 --ddim-steps 80

python launch_gradio.py --dataset clean_emnist_byclass
```

## 使用 MNIST 快速调试

如果只想快速测试代码流程，可以使用 MNIST：

```bash
python train_classifier_torch.py --dataset mnist --epochs 3
python train_cvae.py --dataset mnist --epochs 3
python train_diffusion.py --dataset mnist --epochs 3 --base-channels 32 --steps 200 --ddim-steps 20
python launch_gradio.py --dataset mnist
```

## Checkpoint 默认路径

```text
CNN 分类器：       checkpoints/classifier/classifier_best.pt
Conv-CVAE：        checkpoints/cvae/cvae_latest.pt
Diffusion：        checkpoints/diffusion/diffusion_latest.pt
对抗分类器：       checkpoints/adv/classifier_adv.pt
NumPy MLP：        checkpoints/numpy/numpy_mlp.npz
```

## 注意事项

- `data/`、`checkpoints/`、`outputs/`、`runs/` 不建议上传到 GitHub。
- `clean_emnist_byclass` 会重新映射标签，因此不同数据集模式下的 checkpoint 不能混用。
- 网页端正式调用 PyTorch CNN，不调用 NumPy MLP。
- 生成后验证和对抗攻击演示均使用 CNN 分类器。
- 如果切换数据集，需要重新训练对应的 CNN、CVAE 和 Diffusion 模型。

## 项目说明

本项目为东南大学《算法设计与分析》课程项目，主要用于手写字符识别、生成模型和对抗攻击相关算法的学习、实现与可视化展示。
