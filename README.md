# 基于深度学习的交互式手写字符识别与生成系统

本项目包含四个核心模块：

1. **PyTorch CNN 分类器**：正式主分类器，供网页端识别、生成后验证、对抗攻击演示调用。
2. **NumPy MLP 分类器**：用于原理复现和课程说明，不接入网页端。
3. **条件生成模型**：支持增强版条件扩散模型（DDPM / DDIM）和卷积版 CVAE。
4. **Gradio 可视化系统**：包含手写识别、条件生成、FGSM / PGD 对抗攻击演示。

默认训练设备为：

```bash
cuda if available else cpu
```

也就是说，有 GPU 时默认使用 GPU。

---

## 1. 项目目录

```text
.
├── config.py
├── datasets/
│   ├── data_utils.py
│   ├── emnist_dataset.py
│   ├── mnist_dataset.py
│   └── transforms.py
├── models/
│   ├── cnn_classifier.py
│   ├── numpy_mlp.py
│   ├── cvae.py
│   ├── unet_diffusion.py
│   ├── diffusion_core.py
│   └── attack.py
├── inference/
│   ├── predict.py
│   ├── generate.py
│   ├── generate_cvae.py
│   └── adversarial_demo.py
├── gradio_app/
│   ├── app.py
│   └── preprocess_canvas.py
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

---

## 2. 数据集说明

项目支持三种数据集模式：

```text
clean_emnist_byclass   默认，严格清洗后的 EMNIST ByClass
emnist_byclass         原始 EMNIST ByClass，62 类
mnist                  MNIST，10 类调试用
```

正式实验推荐使用默认：

```bash
--dataset clean_emnist_byclass
```

---

## 3. 严格清洗版 EMNIST ByClass

原始 EMNIST ByClass 包含：

```text
0-9, A-Z, a-z，共 62 类
```

本项目默认启用严格清洗版，按类别过滤掉视觉上高度相似的字符，并重新映射标签。

### 3.1 相似类别处理原则

| 相似组 | 保留 | 删除 |
|---|---|---|
| `0 / O / o` | `0` | `O`, `o` |
| `1 / I / i / l` | `1` | `I`, `i`, `l` |
| `2 / Z / z` | `2` | `Z`, `z` |
| `5 / S / s` | `s` | `5`, `S` |
| `6 / G` | `6` | `G` |
| `9 / g / q` | `9` | `g`, `q` |
| `C / c` | `c` | `C` |
| `K / k` | `k` | `K` |
| `M / m` | `m` | `M` |
| `N / n` | `n` | `N` |
| `P / p` | `p` | `P` |
| `U / u` | `u` | `U` |
| `V / v` | `v` | `V` |
| `W / w` | `w` | `W` |
| `X / x` | `x` | `X` |
| `Y / y` | `y` | `Y` |

### 3.2 删除类别

```text
O, o, I, i, l, Z, z, 5, S, G, g, q, C, K, M, N, P, U, V, W, X, Y
```

共删除 22 类。

### 3.3 最终保留类别

```text
0, 1, 2, 3, 4, 6, 7, 8, 9,
A, B, D, E, F, H, J, L, Q, R, T,
a, b, c, d, e, f, h, j, k, m, n, p, r, s, t, u, v, w, x, y
```

共保留 40 类。

说明：清洗不会修改原始 EMNIST 文件，只在读取数据时完成类别过滤和标签重映射。

---

## 4. 数据下载与清洗

### 4.1 数据会下载到哪里

默认数据目录是：

```text
./data
```

训练脚本会通过 `torchvision.datasets` 自动下载数据，不需要手动去 Kaggle 或其他网站下载。

也可以提前单独下载并检查数据：

```bash
python scripts/prepare_data.py --dataset clean_emnist_byclass
```

如果你想换数据目录：

```bash
python scripts/prepare_data.py --dataset clean_emnist_byclass --data-root ./data
```

下载完成后，目录大致是：

```text
data/
└── EMNIST/
    └── raw/
        ├── gzip.zip
        ├── emnist-byclass-train-images-idx3-ubyte
        ├── emnist-byclass-train-labels-idx1-ubyte
        ├── emnist-byclass-test-images-idx3-ubyte
        └── emnist-byclass-test-labels-idx1-ubyte
```

MNIST 调试数据同理：

```bash
python scripts/prepare_data.py --dataset mnist
```

---

### 4.2 清洗是不是生成新数据集文件

不是。

`clean_emnist_byclass` 不会修改原始 EMNIST 文件，也不会额外保存一份清洗后的图片。

它是在读取数据时动态完成三件事：

```text
1. 下载 / 读取原始 EMNIST ByClass
2. 根据保留类别白名单过滤样本
3. 把原始 62 类标签重新映射成 0 ~ 39
```

对应代码位置：

```text
utils/label_maps.py
    定义保留字符、删除字符、label 映射关系

datasets/emnist_dataset.py
    CleanEMNISTByClassDataset 执行样本过滤和标签重映射
```

---

### 4.3 清洗后的类别数

原始 EMNIST ByClass：

```text
62 类：0-9, A-Z, a-z
```

严格清洗后：

```text
40 类
```

保留类别：

```text
0, 1, 2, 3, 4, 6, 7, 8, 9,
A, B, D, E, F, H, J, L, Q, R, T,
a, b, c, d, e, f, h, j, k, m, n, p, r, s, t, u, v, w, x, y
```

删除类别：

```text
O, o, I, i, l, Z, z, 5, S, G, g, q, C, K, M, N, P, U, V, W, X, Y
```

注意：这里严格清洗版实际保留 **40 类**。如果你之前看到“37 类”，以当前 README 和 `utils/label_maps.py` 的 40 类版本为准。

---

### 4.4 如何确认清洗生效

运行：

```bash
python scripts/prepare_data.py --dataset clean_emnist_byclass --verify-loader
```

你会看到类似信息：

```text
[Raw EMNIST ByClass]
Raw classes  : 62

[Clean EMNIST ByClass policy]
Kept classes   : 40
Removed classes: 22

[After filtering]
Clean classes: 40
```

只要 `Clean classes: 40`，就说明清洗逻辑已经生效。

---

### 4.5 后续训练是否还需要手动清洗

不需要。

下面这些命令都会自动触发下载和清洗：

```bash
python train_classifier_torch.py --dataset clean_emnist_byclass
python train_cvae.py --dataset clean_emnist_byclass
python train_diffusion.py --dataset clean_emnist_byclass
python train_adv.py --dataset clean_emnist_byclass
```

只要使用：

```bash
--dataset clean_emnist_byclass
```

就会自动使用清洗后的 40 类数据。


## 5. 环境安装

建议使用 Python 3.10 或 3.11。

```bash
pip install -r requirements.txt
```

如果你已经有 CUDA 版 PyTorch，可以先安装自己的 PyTorch，再安装其他依赖：

```bash
pip install numpy pandas matplotlib scikit-learn pillow tqdm gradio torchvision
```

---

## 6. 训练顺序

推荐顺序：

```text
1. 训练 PyTorch CNN 分类器
2. 训练 Conv-CVAE
3. 训练增强版条件扩散模型
4. 可选：训练对抗鲁棒分类器
5. 启动 Gradio 网页
```

---

## 7. 训练 CNN 分类器

默认使用严格清洗版 EMNIST：

```bash
python train_classifier_torch.py
```

等价于：

```bash
python train_classifier_torch.py --dataset clean_emnist_byclass
```

常用参数：

```bash
python train_classifier_torch.py \
  --dataset clean_emnist_byclass \
  --epochs 50 \
  --batch-size 256 \
  --lr 0.001
```

输出：

```text
checkpoints/classifier/classifier_best.pt
checkpoints/classifier/classifier_latest.pt
outputs/classifier/classifier_acc_curve.png
outputs/classifier/confusion_matrix.png
outputs/classifier/classification_report.csv
```

---

## 8. 训练 NumPy MLP

NumPy MLP 只用于原理复现，不接网页端。

```bash
python train_classifier_numpy.py --dataset clean_emnist_byclass --epochs 10
```

输出：

```text
checkpoints/numpy/numpy_mlp.npz
outputs/numpy/numpy_loss_curve.png
outputs/numpy/numpy_acc_curve.png
```

---

## 9. 训练 Conv-CVAE

本项目没有直接使用参考压缩包中的全连接 CVAE，而是集成了更强的卷积版 CVAE。

```bash
python train_cvae.py --dataset clean_emnist_byclass
```

常用参数：

```bash
python train_cvae.py \
  --dataset clean_emnist_byclass \
  --epochs 80 \
  --batch-size 256 \
  --latent-dim 96 \
  --base-channels 64
```

输出：

```text
checkpoints/cvae/cvae_latest.pt
checkpoints/cvae/cvae_best.pt
outputs/cvae/cvae_samples_epoch_*.png
outputs/cvae/cvae_loss_curve.png
```

评估 CVAE 生成结果：

```bash
python evaluate_cvae.py --dataset clean_emnist_byclass --n 64
```

---

## 10. 训练增强版条件扩散模型

扩散模型已做如下增强：

1. 默认 `diffusion_steps=1000`
2. 更大的 Conditional UNet
3. Self-Attention
4. EMA 权重
5. Classifier-Free Guidance
6. 训练时不复用分类增强
7. 按数据集 mean/std 正确反归一化到 `[0,1]`，再映射到 `[-1,1]`

训练命令：

```bash
python train_diffusion.py --dataset clean_emnist_byclass
```

24G GPU 可用推荐参数：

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

输出：

```text
checkpoints/diffusion/diffusion_latest.pt
checkpoints/diffusion/diffusion_best.pt
outputs/diffusion/samples_epoch_*.png
outputs/diffusion/diffusion_loss_curve.png
```

评估扩散生成结果：

```bash
python evaluate_diffusion.py --dataset clean_emnist_byclass --n 64
```

---

## 11. 对抗训练与评估

训练对抗鲁棒分类器：

```bash
python train_adv.py \
  --dataset clean_emnist_byclass \
  --clean-checkpoint checkpoints/classifier/classifier_best.pt
```

评估 FGSM / PGD：

```bash
python evaluate_adv.py --dataset clean_emnist_byclass
```

输出：

```text
checkpoints/adv/classifier_adv.pt
outputs/adv/adv_comparison.csv
outputs/adv/fgsm_examples.png
outputs/adv/pgd_examples.png
```

---

## 12. 启动可视化网页

先至少训练好 CNN：

```text
checkpoints/classifier/classifier_best.pt
```

如果要使用生成页，还需要：

```text
checkpoints/diffusion/diffusion_latest.pt
checkpoints/cvae/cvae_latest.pt
```

启动：

```bash
python launch_gradio.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

也可以指定端口：

```bash
python launch_gradio.py --host 0.0.0.0 --port 7860
```

网页包含：

1. 手写识别
2. 条件生成
   - Diffusion
   - Conv-CVAE
3. 对抗攻击演示
   - FGSM
   - PGD

---

## 13. 一键训练 / 一键评估

一键训练：

```bash
bash scripts/run_train_all.sh
```

指定数据集：

```bash
bash scripts/run_train_all.sh clean_emnist_byclass
```

一键评估：

```bash
bash scripts/run_eval_all.sh
```

---

## 14. 使用 MNIST 调试

快速调试 CNN：

```bash
python train_classifier_torch.py --dataset mnist --epochs 3
```

快速调试 CVAE：

```bash
python train_cvae.py --dataset mnist --epochs 3
```

快速调试扩散：

```bash
python train_diffusion.py --dataset mnist --epochs 3 --base-channels 32 --steps 200 --ddim-steps 20
```

启动 MNIST 网页：

```bash
python launch_gradio.py --dataset mnist
```

---

## 15. Checkpoint 默认路径

```text
CNN 分类器：       checkpoints/classifier/classifier_best.pt
NumPy MLP：        checkpoints/numpy/numpy_mlp.npz
Conv-CVAE：        checkpoints/cvae/cvae_latest.pt
Diffusion：        checkpoints/diffusion/diffusion_latest.pt
对抗分类器：       checkpoints/adv/classifier_adv.pt
```

---

## 16. 注意事项

1. 正式网页端只调用 PyTorch CNN，不调用 NumPy MLP。
2. 生成后验证使用 CNN 分类器。
3. 扩散训练和 CVAE 训练默认关闭分类增强。
4. `clean_emnist_byclass` 会重新映射标签，因此不同数据集模式下的 checkpoint 不能混用。
5. 如果切换数据集，需要重新训练对应的 CNN / CVAE / Diffusion checkpoint。
6. 如果 CUDA 可用，所有 PyTorch 训练和推理默认使用 GPU。

---

## 17. 推荐正式运行命令汇总

```bash
pip install -r requirements.txt

python train_classifier_torch.py --dataset clean_emnist_byclass --epochs 50 --batch-size 256
python train_cvae.py --dataset clean_emnist_byclass --epochs 80 --batch-size 256
python train_diffusion.py --dataset clean_emnist_byclass --epochs 120 --batch-size 256 --base-channels 96 --steps 1000 --ddim-steps 80
python launch_gradio.py --dataset clean_emnist_byclass
```
