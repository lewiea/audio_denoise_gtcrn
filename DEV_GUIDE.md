# Audio Denoise GTCRN Dev Guide

这份文档面向“准备读源码、改模块、扩功能”的开发者。

项目路径：
`/home/lewiea/01_ai/audio_denoise_gtcrn`

如果你只是想先跑通训练/推理，请先看：
- `README.md`
- `TUTORIAL.md`
- `DATASET_GUIDE.md`

---

## 1. 先建立一个整体心智模型

这个项目目前是一个“轻量但完整闭环”的 PyTorch 语音降噪工程。

它已经有：
- 数据读取
- GTCRN 模型
- loss
- train / valid loop
- checkpoint
- scheduler
- early stopping
- 离线推理
- 流式推理
- 单元测试

最重要的是，你可以把整个工程理解成 5 层：

1. 配置层
- `configs/*.yaml`
- 决定数据路径、训练轮数、学习率、推理输入输出等

2. 入口脚本层
- `scripts/train.py`
- `scripts/infer.py`
- `scripts/stream_infer.py`
- `scripts/make_sample_dataset.py`

3. 框架层
- `src/gtcrn_framework/data/`
- `src/gtcrn_framework/engine/`
- `src/gtcrn_framework/utils/`
- `src/gtcrn_framework/evaluation/`

4. 模型与损失层
- `src/gtcrn_framework/models/gtcrn.py`
- `src/gtcrn_framework/losses/hybrid.py`

5. 验证与回归层
- `tests/`

---

## 2. 项目目录地图

```text
audio_denoise_gtcrn/
├── README.md
├── TUTORIAL.md
├── DATASET_GUIDE.md
├── DEV_GUIDE.md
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
│   ├── __init__.py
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

建议你第一次读代码时按这个顺序看：

1. `scripts/train.py`
2. `configs/train_gtcrn.yaml`
3. `src/gtcrn_framework/data/dataset.py`
4. `src/gtcrn_framework/models/gtcrn.py`
5. `src/gtcrn_framework/losses/hybrid.py`
6. `src/gtcrn_framework/engine/trainer.py`
7. `src/gtcrn_framework/engine/checkpoint.py`
8. `scripts/infer.py`
9. `scripts/stream_infer.py`
10. `src/gtcrn_framework/streaming/processor.py`

这个顺序最容易形成“配置 -> 数据 -> 模型 -> 训练 -> 推理”的闭环理解。

---

## 3. 训练主链路怎么走

训练入口在：
- `scripts/train.py`

训练主链路可以概括为：

```text
读取 YAML 配置
-> 构建 AudioPairDataset
-> 构建 DataLoader
-> 构建 GTCRN
-> 构建 HybridLoss
-> 构建 Adam optimizer
-> 按配置构建 scheduler
-> 可选恢复 checkpoint
-> 循环 train_one_epoch / validate_one_epoch
-> 写日志 / TensorBoard / metrics.jsonl
-> 保存 last.pt / best.pt
-> 可选 early stopping
```

### 关键入口点

#### 3.1 配置读取
- `gtcrn_framework.utils.load_yaml_config()`

#### 3.2 数据集构建
- `AudioPairDataset(**dataset_cfg['train'], **audio_cfg)`
- `AudioPairDataset(**dataset_cfg['valid'], **audio_cfg)`

#### 3.3 DataLoader
- `collate_audio_batch`

#### 3.4 模型与 loss
- `GTCRN()`
- `HybridLoss(...)`

#### 3.5 训练/验证循环
- `train_one_epoch(...)`
- `validate_one_epoch(...)`

#### 3.6 工程能力
- `build_scheduler(...)`
- `EarlyStopping(...)`
- `save_checkpoint(...)`
- `load_checkpoint(...)`

---

## 4. 配置层设计

### 4.1 训练配置

主配置文件：
- `configs/train_gtcrn.yaml`

它主要分 6 块：

1. `seed`
2. `device`
3. `dataset`
4. `loader`
5. `optimizer`
6. `scheduler`
7. `trainer`

其中最常改的是：

```yaml
dataset:
  train:
    noisy_dir: ...
    clean_dir: ...
  valid:
    noisy_dir: ...
    clean_dir: ...
  sample_rate: 16000
  n_fft: 512
  hop_length: 256
  win_length: 512

loader:
  batch_size: 2
  num_workers: 0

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
  resume_from: null
  early_stopping:
    enabled: true
    patience: 5
    min_delta: 0.0
```

### 4.2 推理配置

- `configs/infer_gtcrn.yaml`
- `configs/stream_infer_gtcrn.yaml`

这两份配置都非常轻：
- `device`
- `checkpoint`
- `input_wav`
- `output_wav`
- `audio`

如果后续你想扩成 batch inference、多文件推理、目录推理，最自然的方式就是从这里向上扩配置格式。

---

## 5. 数据层怎么工作

数据层核心在：
- `src/gtcrn_framework/data/dataset.py`

### 5.1 当前数据集类

`AudioPairDataset` 的职责是：
- 扫描 noisy / clean wav
- 按 stem 同名配对
- 读音频
- 对齐长度
- 计算 STFT
- 返回训练样本字典

返回字段包括：
- `id`
- `noisy_waveform`
- `clean_waveform`
- `noisy_spec`
- `clean_spec`
- `length`

### 5.2 collate 逻辑

`collate_audio_batch()` 做了两件事：

1. waveform 级别 pad
- `pad_sequence(..., batch_first=True)`

2. spec 级别 stack
- `torch.stack([...], dim=0)`

这意味着当前默认假设 batch 内频谱张量已经能对齐堆叠。
因此从工程角度看，更适合：
- 样本长度分布不要太离散
- 训练前尽量做好数据切片与规整

### 5.3 数据层的当前边界

当前实现很适合：
- 最小可运行 demo
- 中小规模成对 wav 训练
- 研究原型验证

但还没有内建：
- 递归目录扫描
- manifest 驱动
- 动态随机裁剪
- on-the-fly augmentation
- bucket sampler
- 大规模高吞吐 IO 优化

所以如果你要把它推向更真实的训练场景，数据层通常是第一优先级改造区。

---

## 6. 音频工具层怎么工作

音频工具在：
- `src/gtcrn_framework/utils/audio.py`

核心对象：
- `AudioConfig`

字段：
- `sample_rate`
- `n_fft`
- `hop_length`
- `win_length`

### 核心函数

1. `load_audio(path, sample_rate)`
- 用 `soundfile` 读 wav
- 检查采样率
- 多声道自动平均成单声道

2. `save_audio(path, waveform, sample_rate)`
- 自动创建父目录
- 落盘增强结果

3. `stft(waveform, config)`
4. `istft(spec, config, length=None)`

一个重要细节：
- `window` 使用 `hann_window(...).pow(0.5)`

这意味着 STFT / ISTFT 的窗设计是经过成对匹配考虑的，不建议你只单边改一个地方。

如果你后续改：
- `n_fft`
- `hop_length`
- `win_length`

要确保：
- 数据层
- loss 层
- 推理层
- streaming 层
都保持一致。

---

## 7. 模型层怎么读

模型主体在：
- `src/gtcrn_framework/models/gtcrn.py`

这个文件相对长，但你不必一开始就逐行抠。建议先按模块分块理解。

### 7.1 可先忽略的目标

第一次阅读时，不要一上来就试图完全吃透：
- ERB 频带变换细节
- 每个卷积块的全部维度变化
- DPGRNN 的每一层张量重排

你第一轮只要先搞清楚：
“输入是什么，输出是什么，中间经过哪些大模块。”

### 7.2 主前向流程

`GTCRN.forward(spec)` 的主流程大致是：

```text
输入复数频谱 spec
-> 拆出 real / imag / mag 特征
-> ERB 频带映射
-> SFE 特征展开
-> Encoder
-> DPGRNN x2
-> Decoder
-> ERB 逆映射
-> 生成复数 mask
-> 对原始 spec 做掩蔽
-> 输出增强频谱
```

### 7.3 关键子模块

1. `ERB`
- 做频带映射和逆映射
- 降低高频维度，保留低频子带

2. `SFE`
- 局部展开特征

3. `Encoder`
- 卷积编码块

4. `DPGRNN`
- 双路径 GRNN 结构
- 处理时间/频率维上的上下文建模

5. `Decoder`
- 对应编码器的解码与 skip 连接回注

6. `Mask`
- 把模型输出的 mask 作用到原始复数频谱上

### 7.4 修改模型时最容易踩的坑

1. 张量维度 permute 顺序改乱
2. spec 最后一维 real/imag 约定被破坏
3. encoder / decoder skip 连接形状不匹配
4. 改了 STFT 参数后没有同步改模型假设
5. 改了频带维度后没同步更新 DPGRNN width

如果你要做架构实验，最稳妥的策略是：
- 先保持输入输出协议不变
- 只替换中间 block
- 每改一步就跑 `tests/`

---

## 8. Loss 与指标层

### 8.1 loss 层

loss 在：
- `src/gtcrn_framework/losses/hybrid.py`

训练脚本里使用：
- `HybridLoss(...)`

从项目结构上看，它承担的是“频谱增强训练目标”的统一入口。

如果你后续要扩：
- 纯频谱 loss
- waveform loss
- SI-SNR loss
- multi-resolution STFT loss
- perceptual loss

最自然的方式是继续把它们收敛到 loss 模块层，而不是把大量 loss 逻辑直接散落进 `train.py`。

### 8.2 指标层

指标在：
- `src/gtcrn_framework/evaluation/metrics.py`

当前验证阶段默认输出：
- `si_snr`
- `stft_l1`

调用位置在：
- `validate_one_epoch()`

验证流程是：
- 模型输出增强频谱
- `istft` 回波形
- 与 clean waveform 做指标计算

这意味着：
- loss 在频谱域主导
- 指标已经开始回到波形域 / 可解释层做验证

这是一个很合理的原型结构。

---

## 9. engine 层职责拆解

engine 层位于：
- `src/gtcrn_framework/engine/`

它本质上是训练框架能力层。

### 9.1 `trainer.py`

负责：
- batch 搬运到 device
- autocast 上下文
- train_one_epoch
- validate_one_epoch
- grad clip
- validation metric 聚合

这是最核心的“训练执行器”。

### 9.2 `checkpoint.py`

负责：
- 保存 checkpoint
- 读取 checkpoint

当前保存内容包括：
- model state_dict
- optimizer state_dict
- epoch
- train_metrics
- valid_metrics
- best_loss
- config

这个设计很好，因为 checkpoint 本身已经带一份配置快照，后续更利于回溯实验。

### 9.3 `scheduler.py`

负责：
- 从配置构建学习率调度器

当前支持：
- `step`
- `cosine`
- `none`

后续要扩更多 scheduler，只要继续在这里加分支即可。

### 9.4 `callbacks.py`

当前主要是：
- `EarlyStopping`

这是一个很轻量但实用的实现。

如果后续你要扩工程能力，可以考虑把下面这些也逐步往 callbacks / hooks 体系里抽：
- best metric saver
- periodic validation hooks
- NaN guard
- gradient norm logging
- custom event hooks

---

## 10. 推理层怎么工作

### 10.1 离线推理

入口：
- `scripts/infer.py`

链路：

```text
读取 config
-> 创建 AudioConfig
-> 构建 GTCRN
-> 加载 checkpoint
-> 读 input wav
-> STFT
-> model forward
-> ISTFT
-> 保存 output wav
```

这是最标准的一文件一结果推理流程。

### 10.2 流式推理

入口：
- `scripts/stream_infer.py`

核心类：
- `src/gtcrn_framework/streaming/processor.py`
- `GTCRNStreamer`

链路：

```text
读取完整 waveform
-> 按 chunk-size 切块
-> 逐块送入 streamer.process_chunk()
-> 收集可安全输出的片段
-> 最后 flush()
-> 拼接成 enhanced waveform
-> 保存到 output wav
```

### 10.3 当前 streaming 的真实含义

当前 streaming 已经不是“最后一次性全吐出”。
它会：
- 在 chunk 进入后持续重跑当前 buffer
- 根据 `emit_reserve` 保留尾部不稳定区
- 把前面“已确认稳定”的样本先输出

所以它更像：
- 低延迟块处理
- 渐进式可输出 streaming

但它还不是：
- 严格状态缓存式的真在线因果推理内核

因为当前实现仍然会对整个 buffer 重做 STFT + model + ISTFT。

如果后续你要把它做成更真实的实时系统，重点改造方向是：
- 显式缓存频谱状态
- 模型状态跨块传递
- 减少整段 buffer 重算
- 精确控制算法延迟

---

## 11. 入口脚本层设计风格

这个项目的入口脚本有一个很实用的小设计：

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
```

这带来的好处是：
- 即使你还没 `pip install -e .`
- 直接跑 `python scripts/train.py ...` 往往也能工作

这对原型开发很友好。

但如果进入多人开发或长期维护阶段，仍然建议：
- `pip install -e .`
- 保持 package import 行为稳定

---

## 12. 测试层怎么使用

测试目录：
- `tests/`

当前已经覆盖的方向包括：
- dataset
- model
- loss
- 单步训练
- train script
- scheduler / early stopping / metrics
- streaming
- 低延迟输出行为
- experiment utils

### 推荐跑法

在项目根目录执行：

```bash
cd /home/lewiea/01_ai/audio_denoise_gtcrn
pytest
```

如果你只改了某一层，建议先局部回归：

```bash
pytest tests/test_dataset.py
pytest tests/test_model.py
pytest tests/test_training_features.py
pytest tests/test_streaming.py
pytest tests/test_streaming_low_latency.py
```

### 推荐开发纪律

1. 先改最小范围
2. 先跑对应子测试
3. 再跑全量 `pytest`
4. 最后再跑一次训练/推理实链路

这样比“改很多再一次性运行”更容易定位问题。

---

## 13. 这个项目最适合怎么扩展

如果你准备继续把它做强，我建议按下面优先级扩。

### 第一优先级：数据工程化

优先改：
- `src/gtcrn_framework/data/dataset.py`

建议补：
- 递归扫描
- manifest / csv 驱动
- 随机裁剪
- 数据增强
- 长度桶采样

这是最能直接提升真实训练可用性的部分。

### 第二优先级：训练工程化

优先改：
- `scripts/train.py`
- `src/gtcrn_framework/engine/`

建议补：
- 更完整的 optimizer 选择
- warmup / cosine with warm restarts
- gradient accumulation
- 多卡训练
- 更丰富的日志
- best metric 多维保存策略

### 第三优先级：指标与评估

优先改：
- `src/gtcrn_framework/evaluation/metrics.py`

建议补：
- STOI
- PESQ
- SDR 类指标
- 按样本导出评估表
- validation case dump

### 第四优先级：推理部署化

优先改：
- `scripts/infer.py`
- `scripts/stream_infer.py`
- `src/gtcrn_framework/streaming/processor.py`

建议补：
- 目录批量推理
- manifest 推理
- ONNX / TorchScript 导出
- 真正状态式流式推理
- 延迟 / RTF 评估工具

### 第五优先级：模型实验化

优先改：
- `src/gtcrn_framework/models/gtcrn.py`
- `src/gtcrn_framework/losses/`

建议补：
- 可配置模型超参
- 可替换 block
- 多种 mask / mapping head
- 多种 loss 组合

---

## 14. 新人接手时最推荐的改代码顺序

如果你是第一次改这个项目，我建议按下面顺序动手：

1. 先只改配置，不改代码
- 换自己的数据路径
- 跑通训练和推理

2. 再改数据层
- 例如加递归扫描或 manifest

3. 再改评估层
- 加你需要的指标

4. 再改训练层
- scheduler / optimizer / hooks

5. 最后再改模型层
- 因为模型层最容易引入维度和数值问题

这个顺序最稳，也最符合“先打通工程，再做模型实验”的节奏。

---

## 15. 二次开发时的最低自检清单

每次做完改动，至少检查：

1. `pytest` 是否通过
2. `python scripts/train.py --config ...` 是否还能跑
3. `best.pt` / `last.pt` 是否还能写
4. `python scripts/infer.py --config ...` 是否还能产出 wav
5. `python scripts/stream_infer.py --config ... --chunk-size 1024` 是否还能产出 wav
6. TensorBoard 是否还能写曲线
7. metrics.jsonl 是否格式正常

如果这 7 项都过，说明你没有破坏主闭环。

---

## 16. 一句话总结

这个项目最值得用的开发心智模型是：
“把它当成一个已经跑通的最小语音降噪框架，先围绕配置、数据、训练闭环做工程化增强，再逐步推进评估、流式和模型实验。”
