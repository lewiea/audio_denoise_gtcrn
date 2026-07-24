# Audio Denoise GTCRN Tutorial

本教程面向“第一次接手这个项目”的使用者，目标是带你从 0 到 1 跑通：

- 样例数据生成
- GTCRN 训练
- 断点恢复训练
- 离线推理
- 流式推理
- 日志与 TensorBoard 查看
- 如何替换成你自己的数据

项目路径：
`/home/lewiea/01_ai/audio_denoise_gtcrn`

---

## 1. 这个项目能做什么

这是一个基于 PyTorch 的轻量语音降噪工程，默认实现了 GTCRN 网络，并配好了一个最小可运行框架。

你可以把它理解成 3 层：

1. 模型层
- `src/gtcrn_framework/models/gtcrn.py`
- 定义 GTCRN 网络本体

2. 训练层
- `scripts/train.py`
- `src/gtcrn_framework/engine/trainer.py`
- `src/gtcrn_framework/losses/hybrid.py`
- 负责训练、验证、loss、日志、checkpoint、scheduler、early stopping

3. 推理层
- `scripts/infer.py`
- `scripts/stream_infer.py`
- 负责离线 wav 推理和低延迟流式分块推理

---

## 2. 项目目录速览

```text
audio_denoise_gtcrn/
├── README.md
├── TUTORIAL.md
├── pyproject.toml
├── pytest.ini
├── configs/
│   ├── train_gtcrn.yaml
│   ├── infer_gtcrn.yaml
│   └── stream_infer_gtcrn.yaml
├── scripts/
│   ├── make_sample_dataset.py
│   ├── train.py
│   ├── infer.py
│   └── stream_infer.py
├── src/gtcrn_framework/
│   ├── data/
│   ├── engine/
│   ├── evaluation/
│   ├── losses/
│   ├── models/
│   ├── streaming/
│   └── utils/
├── tests/
├── data/
├── checkpoints/
└── outputs/
```

---

## 3. 先进入项目

```bash
cd /home/lewiea/01_ai/audio_denoise_gtcrn
```

如果你还没做 editable install，可以执行：

```bash
pip install -e .
```

说明：
- 当前脚本本身已经处理了 `src/` 路径，因此不安装也通常能直接跑脚本
- 但做开发时，仍然建议 `pip install -e .`

---

## 4. 第一步：生成样例数据

项目自带一个样例数据生成脚本，用于快速验证训练/推理链路。

执行：

```bash
python scripts/make_sample_dataset.py --root data/sample
```

生成后目录大致是：

```text
data/sample/
├── train/
│   ├── clean/
│   └── noisy/
└── valid/
    ├── clean/
    └── noisy/
```

这里采用的是“成对音频”结构：
- `clean/xxx.wav`
- `noisy/xxx.wav`

同名文件自动配对。

---

## 5. 第二步：开始训练

执行：

```bash
python scripts/train.py --config configs/train_gtcrn.yaml
```

如果你有多张 GPU，可以用 `torchrun` 启动同一个训练入口：

```bash
torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/train_gtcrn_cn.yaml
```

说明：
- 训练入口已经迁移到 `lightning`，仍然保留原来的 YAML 配置格式
- 单卡 CPU/GPU 仍然直接运行 `python scripts/train.py ...`
- 多卡启动时 Lightning 会接管 DDP 进程同步
- 只有 rank 0 写日志、TensorBoard、metrics 和 `last.pt` / `best.pt` 兼容 checkpoint，避免多进程互相覆盖
- `.ckpt` 用于完整 `--resume`；旧 `.pt` 只作为模型权重 warm start

你会看到类似输出：

```text
epoch=1 train_loss=... valid_loss=... si_snr=... stft_l1=... lr=...
epoch=2 train_loss=... valid_loss=... si_snr=... stft_l1=... lr=...
```

### 训练脚本做了什么

训练脚本会自动完成：

1. 读取配置
- `configs/train_gtcrn.yaml`

2. 创建 Lightning DataModule
- `GTCRNDataModule`
- noisy / clean wav 自动配对

3. 构建 LightningModule
- `GTCRNLightningModule`
- 内部封装 `GTCRN()`

4. 构建 loss
- `HybridLoss`

5. 构建优化器与 scheduler
- 当前默认 `Adam`
- 当前示例 scheduler 是 `StepLR`

6. 交给 Lightning Trainer 执行每个 epoch
- train
- valid
- 计算基础指标
- 打印兼容日志
- 写 TensorBoard
- 写 metrics.jsonl
- 保存 `last.pt` / `best.pt` 兼容 checkpoint
- 保存 `last.ckpt` 和 valid loss 最优的若干 `candidate-*.ckpt`，用于完整恢复和候选评估

---

## 6. 训练产物在哪里

训练完成后你主要看这几个目录：

### 6.1 checkpoint

```text
checkpoints/gtcrn_baseline/
├── best.pt
├── last.pt
├── last.ckpt
└── candidate-*.ckpt
```

含义：
- `last.pt`：最新模型权重和兼容元数据，作为 warm start
- `best.pt`：验证损失最优状态
- `last.ckpt`：模型、优化器、scheduler、epoch、global step 的完整训练状态

### 6.2 日志

```text
checkpoints/gtcrn_baseline/logs/
├── train.log
├── metrics.jsonl
└── tensorboard/
```

含义：
- `train.log`：人读日志
- `metrics.jsonl`：机器可读指标流
- `tensorboard/`：可视化事件文件

---

## 7. 第三步：查看 TensorBoard

执行：

```bash
tensorboard --logdir checkpoints/gtcrn_baseline/logs/tensorboard
```

你可以看到至少这些曲线：
- `train_loss`
- `valid_loss`
- `valid_si_snr`
- `valid_stft_l1`

---

## 8. 第四步：断点恢复训练

如果训练中断，或者你想继续训练，执行：

```bash
python scripts/train.py \
  --config configs/train_gtcrn.yaml \
  --resume checkpoints/gtcrn_baseline/last.ckpt
```

当前训练脚本会：
- 恢复模型参数
- 恢复优化器状态
- 恢复 scheduler 和 global step（包括 loss curriculum）
- 恢复 epoch 位置
- 恢复 best loss 基线

日志里会写类似：

```text
Restored all states from checkpoints/gtcrn_baseline/last.ckpt
```

---

## 9. 第五步：离线推理

离线推理适合“一个完整 wav 文件 -> 一个增强 wav 文件”。

执行：

```bash
python scripts/infer.py --config configs/infer_gtcrn.yaml
```

默认配置会读取：
- `data/sample/valid/noisy/sample_000.wav`

并输出：
- `outputs/sample_000_enh.wav`

### 离线推理流程

1. 读取 wav
2. STFT
3. GTCRN 前向推理
4. ISTFT
5. 保存增强后 wav

---

## 10. 第六步：流式推理

流式推理适合“音频流分块进入、边处理边输出”。

执行：

```bash
python scripts/stream_infer.py \
  --config configs/stream_infer_gtcrn.yaml \
  --chunk-size 512
```

输出：
- `outputs/sample_000_stream_enh.wav`

### 当前流式版本的特点

当前版本已经支持：
- 分块输入
- 在 `flush()` 前持续输出已确认样本
- 输出总长度与离线结果对齐

当前版本还不是：
- 逐帧严格状态缓存的最优实时实现
- 真正最小延迟的 RNN 内核部署版

但它已经适合作为：
- 实时系统原型
- 音频流接入层
- 后续真 streaming kernel 的过渡版本

---

## 11. 配置文件怎么读

### 11.1 训练配置
文件：`configs/train_gtcrn.yaml`

关键字段：

```yaml
seed: 42
device: cpu

optimizer:
  lr: 0.001
  weight_decay: 0.0

scheduler:
  name: step
  step_size: 1
  gamma: 0.9

trainer:
  epochs: 2
  grad_clip: 5.0
  amp: false
  checkpoint_dir: checkpoints/gtcrn_baseline
  log_dir: checkpoints/gtcrn_baseline/logs
  early_stopping:
    enabled: true
    patience: 5
    min_delta: 0.0
```

你最常改的是：
- `device`
- `dataset.train/valid`
- `optimizer.lr`
- `trainer.epochs`
- `trainer.amp`
- `scheduler`
- `early_stopping`

### 11.2 离线推理配置
文件：`configs/infer_gtcrn.yaml`

你最常改的是：
- `checkpoint`
- `input_wav`
- `output_wav`

### 11.3 流式推理配置
文件：`configs/stream_infer_gtcrn.yaml`

你最常改的是：
- `checkpoint`
- `input_wav`
- `output_wav`

块大小通过命令行传：

```bash
--chunk-size 512
```

---

## 12. 用真实数据快速做 baseline

如果你已经下载了真实数据集，不想只停留在 `data/sample`，当前项目已经提供两条可直接执行的 baseline 路线。

### 12.1 英文 baseline_v1（LibriSpeech + MUSAN + DEMAND）

推荐用于先打通第一版真实训练闭环。

准备原始数据目录：
- `data/raw/librispeech`
- `data/raw/musan`
- `data/raw/demand`

一键执行：

```bash
bash scripts/make_baseline_v1.sh data
```

如果你想显式使用项目虚拟环境：

```bash
PYTHON_BIN=.venv/bin/python bash scripts/make_baseline_v1.sh data \
  --train-count 1000 \
  --valid-count 200 \
  --segment-seconds 3.0 \
  --snr-min -5 \
  --snr-max 20 \
  --seed 42
```

产物默认在：
- `data/prepared/baseline_v1/train/noisy`
- `data/prepared/baseline_v1/train/clean`
- `data/prepared/baseline_v1/valid/noisy`
- `data/prepared/baseline_v1/valid/clean`
- `data/prepared/baseline_v1/manifest.jsonl`
- `data/prepared/baseline_v1/audit.json`

当前 `configs/train_gtcrn.yaml` 已默认指向这套 `baseline_v1` 路径，所以英文 baseline 做完后，可以直接继续训练：

```bash
python scripts/train.py --config configs/train_gtcrn.yaml
```

### 12.2 中文 baseline_cn_v1（AISHELL-1 + MUSAN + DEMAND）

如果你要优先做中文语音降噪，推荐这条路线。

如果你只是先想快速验证中文配置链路，而不是先下载 AISHELL-1，也可以先生成一个轻量 sample：

```bash
bash scripts/make_sample_dataset_cn.sh data
```

它会在 `data/sample_cn/` 下生成成对 noisy/clean wav，并自动输出 `data/sample_cn/audit.json`。
适合先验证：
- 中文训练配置入口
- 数据目录结构
- dataset_audit 检查链路
- 中文 sample 推理配置：`configs/infer_gtcrn_cn_sample.yaml`
- 中文 sample 流式推理配置：`configs/stream_infer_gtcrn_cn_sample.yaml`

准备原始数据目录：
- `data/raw/aishell1`
- `data/raw/musan`
- `data/raw/demand`

一键执行：

```bash
bash scripts/make_baseline_cn_v1.sh data
```

显式使用项目虚拟环境示例：

```bash
PYTHON_BIN=.venv/bin/python bash scripts/make_baseline_cn_v1.sh data \
  --train-count 1000 \
  --valid-count 200 \
  --segment-seconds 3.0 \
  --snr-min -5 \
  --snr-max 20 \
  --seed 42
```

产物默认在：
- `data/prepared/baseline_cn_v1/train/noisy`
- `data/prepared/baseline_cn_v1/train/clean`
- `data/prepared/baseline_cn_v1/valid/noisy`
- `data/prepared/baseline_cn_v1/valid/clean`
- `data/prepared/baseline_cn_v1/manifest.jsonl`
- `data/prepared/baseline_cn_v1/audit.json`

注意：
- 中文脚本默认 clean source 是 `AISHELL-1`
- 当前默认训练配置仍指向英文 `configs/train_gtcrn.yaml`
- 如果你要训练中文 baseline，直接使用新增的 `configs/train_gtcrn_cn.yaml`
- 中文离线推理示例配置：`configs/infer_gtcrn_cn.yaml`
- 中文流式推理示例配置：`configs/stream_infer_gtcrn_cn.yaml`

---

## 13. 怎么换成你自己的数据

你自己的数据推荐整理成下面这样：

```text
data/my_dataset/
├── train/
│   ├── clean/
│   │   ├── 0001.wav
│   │   ├── 0002.wav
│   │   └── ...
│   └── noisy/
│       ├── 0001.wav
│       ├── 0002.wav
│       └── ...
└── valid/
    ├── clean/
    └── noisy/
```

要求：
- clean/noisy 文件名同名配对
- 采样率与配置一致，默认 `16000`
- 默认当前实现读 `wav`

然后修改训练配置里的路径，例如：

```yaml
dataset:
  train:
    noisy_dir: data/my_dataset/train/noisy
    clean_dir: data/my_dataset/train/clean
  valid:
    noisy_dir: data/my_dataset/valid/noisy
    clean_dir: data/my_dataset/valid/clean
```

---

## 13. 指标怎么理解

当前默认会输出这些：

### 13.1 loss
训练优化目标。
越低通常越好，但不能单独代表听感。

### 13.2 si_snr
时域信号重建质量相关指标。
通常越高越好。

### 13.3 stft_l1
频域 L1 差异。
通常越低越好。

### 13.4 stoi / pesq
当前只是接口预留，未来可接入。
适合在安装相应依赖后加入更完整评测。

---

## 14. 常见问题

### 问题 1：为什么有 STFT deprecation warning？
因为当前实现还在使用：
- `torch.stft(..., return_complex=False)`

后续 PyTorch 会更推荐 complex tensor 流程。

这不影响当前项目运行，但后面建议升级为：
- `return_complex=True`
- 再显式 `view_as_real / view_as_complex`

### 问题 2：为什么 resume 后有时没有继续输出新 epoch？
如果你当前配置：
- `epochs: 2`
而 checkpoint 已经是第 2 轮，
那么恢复后不会再跑新的 epoch，这是正常现象。

要继续训练更多轮，把：

```yaml
trainer:
  epochs: 10
```

再 resume 即可。

### 问题 3：为什么 streaming 不是严格实时内核？
因为当前版本优先保证：
- 连续输出
- 正确性
- 和离线结果接近

若要进一步做成真正部署级 streaming，需要深入改：
- STFT 帧缓存
- 模型内部状态缓存
- 逐 hop 推理
- 低延迟 overlap-add 输出

---

## 15. 当前推荐实验顺序

如果你刚接手，建议按下面顺序操作：

### 路线 A：先跑通
1. 生成样例数据
2. 跑训练
3. 跑离线推理
4. 跑流式推理
5. 看 TensorBoard

### 路线 B：接你自己的数据
1. 整理 noisy/clean 成对目录
2. 改 train config
3. 先短轮数训练
4. 用 best.pt 做离线推理试听
5. 再逐步调 lr / epochs / scheduler

### 路线 C：做研究升级
1. 替换 complex STFT 管线
2. 接 STOI / PESQ / DNSMOS
3. 做真实状态化 streaming kernel
4. 加更标准的数据集适配器

---

## 16. 一组最常用命令

```bash
cd /home/lewiea/01_ai/audio_denoise_gtcrn

pip install -e .

python scripts/make_sample_dataset.py --root data/sample

python scripts/train.py --config configs/train_gtcrn.yaml

python scripts/train.py --config configs/train_gtcrn.yaml --resume checkpoints/gtcrn_baseline/last.ckpt

python scripts/infer.py --config configs/infer_gtcrn.yaml

python scripts/stream_infer.py --config configs/stream_infer_gtcrn.yaml --chunk-size 512

tensorboard --logdir checkpoints/gtcrn_baseline/logs/tensorboard

pytest -q
```

---

## 17. 你接下来最可能要做的 3 件事

1. 用你自己的 noisy/clean 数据替换样例数据
2. 把训练轮数、学习率、scheduler 调成适合真实任务
3. 决定是否继续升级为真正状态化 streaming 内核

如果你要，我下一步还可以继续帮你补两份文档：
- `DATASET_GUIDE.md`：专门讲真实数据集接入
- `DEV_GUIDE.md`：专门讲源码结构、模块职责、二次开发入口
