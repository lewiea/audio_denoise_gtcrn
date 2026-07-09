# Audio Denoise GTCRN Dataset Guide

这份文档专门讲“如何把你自己的 noisy/clean 数据接进这个项目”。

项目路径：
`/home/lewiea/01_ai/audio_denoise_gtcrn`

---

## 1. 这个项目当前接受什么数据形态

当前训练入口使用：
- `src/gtcrn_framework/data/dataset.py`
- `AudioPairDataset`

它现在的规则非常直接：

1. 读取两个目录
- `noisy_dir`
- `clean_dir`

2. 只扫描这两个目录下的 `*.wav`
- 当前实现是 `glob('*.wav')`
- 也就是说：默认只看当前层，不递归子目录

3. 通过“文件 stem 同名”做配对
- `noisy/a.wav` 对 `clean/a.wav`
- `noisy/sample_001.wav` 对 `clean/sample_001.wav`

4. 读入后自动做长度对齐
- noisy 和 clean 长度不一致时
- 取二者较短长度 `min(len_noisy, len_clean)` 截断

5. 然后直接转 STFT
- 输出 `noisy_spec`
- 输出 `clean_spec`

所以你可以把它理解成：
“当前项目需要一份同采样率、同命名、同目录层级的成对 wav 数据集。”

---

## 2. 推荐目录结构

最推荐的目录结构如下：

```text
data/
└── myset/
    ├── train/
    │   ├── noisy/
    │   │   ├── utt_0001.wav
    │   │   ├── utt_0002.wav
    │   │   └── ...
    │   └── clean/
    │       ├── utt_0001.wav
    │       ├── utt_0002.wav
    │       └── ...
    └── valid/
        ├── noisy/
        │   ├── utt_1001.wav
        │   └── ...
        └── clean/
            ├── utt_1001.wav
            └── ...
```

最重要的约束只有 3 个：

1. 训练集和验证集分开
2. noisy / clean 分开
3. 同一个样本在 noisy 和 clean 中名字一致

例如：
- `train/noisy/spk01_0007.wav`
- `train/clean/spk01_0007.wav`

这样就能自动配对。

---

## 3. 文件名配对规则

当前配对逻辑来自：
- `AudioPairDataset._scan_pairs()`

逻辑是：
- 用 `path.stem` 建立映射
- noisy 和 clean 的交集作为最终样本集合

示例：

```text
noisy:
- a.wav
- b.wav
- c.wav

clean:
- a.wav
- c.wav
- d.wav
```

最终只会保留：
- `a`
- `c`

也就是说：
- `b.wav` 因为没有对应 clean，会被忽略
- `d.wav` 因为没有对应 noisy，也会被忽略

建议你在正式训练前先检查：
- train noisy / clean 的 stem 是否完全一致
- valid noisy / clean 的 stem 是否完全一致

---

## 4. 音频格式要求

当前 `load_audio()` 的要求是：

1. 文件格式
- 当前数据集扫描只认 `.wav`

2. 采样率必须匹配配置
- 例如配置里是 `16000`
- 如果某个 wav 实际是 `48000`
- 会直接报错：
  `Expected sample rate 16000, got 48000`

3. 多声道会自动转单声道
- 如果读到双声道 / 多声道
- 当前实现会做通道平均 `waveform.mean(axis=1)`

因此，最稳妥的准备规范是：
- wav
- 16 kHz
- 单声道
- float 范围正常

虽然多声道会被自动压成单声道，但如果你的任务本来就是单通道语音降噪，最好在进入项目之前就统一处理好。

---

## 5. 最小可运行接入步骤

假设你已经准备好了自己的数据：

```text
data/myset/
├── train/
│   ├── noisy/
│   └── clean/
└── valid/
    ├── noisy/
    └── clean/
```

### 第一步：修改训练配置

编辑：
- `configs/train_gtcrn.yaml`

把：

```yaml
dataset:
  train:
    noisy_dir: data/sample/train/noisy
    clean_dir: data/sample/train/clean
  valid:
    noisy_dir: data/sample/valid/noisy
    clean_dir: data/sample/valid/clean
```

改成：

```yaml
dataset:
  train:
    noisy_dir: data/myset/train/noisy
    clean_dir: data/myset/train/clean
  valid:
    noisy_dir: data/myset/valid/noisy
    clean_dir: data/myset/valid/clean
```

### 第二步：确认采样率和 STFT 参数

同一个配置里还要确认：

```yaml
dataset:
  sample_rate: 16000
  n_fft: 512
  hop_length: 256
  win_length: 512
```

如果你的数据就是 16k 语音，先保持默认最稳。

### 第三步：开始训练

```bash
cd /home/lewiea/01_ai/audio_denoise_gtcrn
python scripts/train.py --config configs/train_gtcrn.yaml
```

---

## 6. 推理数据怎么换

训练配置和推理配置是分开的。

### 离线推理

编辑：
- `configs/infer_gtcrn.yaml`

当前类似：

```yaml
checkpoint: checkpoints/gtcrn_baseline/best.pt
input_wav: data/sample/valid/noisy/sample_000.wav
output_wav: outputs/sample_000_enh.wav
```

替换为你自己的输入：

```yaml
checkpoint: checkpoints/gtcrn_baseline/best.pt
input_wav: data/myset/valid/noisy/utt_1001.wav
output_wav: outputs/utt_1001_enh.wav
```

运行：

```bash
python scripts/infer.py --config configs/infer_gtcrn.yaml
```

### 流式推理

编辑：
- `configs/stream_infer_gtcrn.yaml`

替换：

```yaml
checkpoint: checkpoints/gtcrn_baseline/best.pt
input_wav: data/myset/valid/noisy/utt_1001.wav
output_wav: outputs/utt_1001_stream_enh.wav
```

运行：

```bash
python scripts/stream_infer.py --config configs/stream_infer_gtcrn.yaml --chunk-size 1024
```

---

## 7. 接真实数据时最常见的 5 个坑

### 坑 1：noisy 和 clean 文件名对不上

例如：
- noisy: `001.wav`
- clean: `1.wav`

虽然你人眼觉得是同一个样本，但 stem 不一样，当前实现不会配对。

建议：
- 统一零填充
- 统一命名模板
- 接入前先跑一遍文件名核对脚本

### 坑 2：采样率不统一

训练时最常见的问题之一就是数据混有：
- 8k
- 16k
- 44.1k
- 48k

当前实现不会自动重采样，采样率不匹配会直接报错。

建议：
- 入库前统一重采样到 16k
- noisy / clean 必须保持同一采样率

### 坑 3：clean 和 noisy 长度略有偏差

当前实现会自动截断到最短长度，所以不会直接炸。

但这不代表数据是“正确的”。
如果长度差异来自：
- 对齐偏移
- 前后静音处理不一致
- 导出裁切错误

那训练效果会明显受损。

建议：
- 确保 noisy / clean 真的是时间对齐的成对语音
- 不要把“自动截断”当成数据清洗替代品

### 坑 4：递归目录不会自动扫描

如果你的数据结构是：

```text
train/noisy/spk01/a.wav
train/noisy/spk02/b.wav
```

当前实现不会读到，因为它只做当前层：
- `glob('*.wav')`

解决方法有 2 种：
1. 先把数据整理成单层目录
2. 后续改代码，把 `glob` 换成递归 `rglob`

### 坑 5：直接把长录音整段塞进去

当前实现每个样本读进来后直接做 STFT，没有做训练切片策略。

如果你把特别长的 wav 直接作为一个样本：
- 显存 / 内存开销会上升
- batch padding 浪费会变大
- 训练吞吐会下降

建议：
- 先把数据切成相对均匀的短句 / 短片段
- 例如 1~10 秒级
- 让训练集样本长度分布更可控

---

## 8. 推荐的数据准备规范

如果你准备自己做一版更稳定的语音降噪数据，建议按下面标准：

1. 采样率统一为 16k
2. 单声道
3. wav 格式
4. noisy / clean 时间严格对齐
5. 文件名一一对应
6. train / valid 严格拆分
7. 单条样本长度尽量控制在可训练范围内
8. 验证集保留代表性说话人和噪声场景

如果是研究型实验，再额外记录：
- 噪声类型
- SNR 档位
- 说话人 ID
- 数据来源
- 切片策略

这些元信息虽然当前训练代码没直接用到，但会极大提升你后续分析与复现实验的能力。

---

## 9. 如何做一次“接入前自检”

在正式训练前，建议至少完成下面检查。

### 必查项

1. train noisy 数量
2. train clean 数量
3. valid noisy 数量
4. valid clean 数量
5. stem 交集数量
6. 是否存在采样率异常文件
7. 是否存在空音频 / 极短音频
8. 是否存在异常长音频

### 最低标准

- train noisy 数量 = train clean 数量
- valid noisy 数量 = valid clean 数量
- stem 交集数 = 各自文件数
- 全部采样率一致
- 没有明显坏文件

---

## 10. 如果你要扩展数据层，优先改哪里

当前最应该扩展的地方是：
- `src/gtcrn_framework/data/dataset.py`

### 常见扩展方向

1. 支持递归扫描
- 从 `glob('*.wav')` 改为 `rglob('*.wav')`

2. 支持更多音频格式
- flac
- mp3（通常训练前还是建议转 wav）

3. 支持 manifest / csv 驱动
- 例如每行写：
  - noisy_path
  - clean_path
  - speaker
  - snr
  - noise_type

4. 支持随机裁剪训练片段
- 避免长样本直接全长训练

5. 支持数据增强
- 增益扰动
- 混响
- 噪声重混

6. 支持长度桶或更合理的 batch 采样
- 减少 padding 浪费

如果你后面要做真实工程化训练，通常最先值得补的是：
- manifest 支持
- 随机裁剪
- 递归扫描

---

## 11. 一个最保守、最稳的接入方案

如果你只想先“确认我的真实数据能跑通”，推荐最保守流程：

1. 先复制一小份真实数据
- 例如 train 20 对
- valid 4 对

2. 整理成项目当前最喜欢的目录结构
- 单层目录
- 同名配对
- 16k wav

3. 修改 `configs/train_gtcrn.yaml`

4. 先只跑 1~2 epoch

5. 确认：
- 能正常读数据
- 能正常出 loss
- 能写 checkpoint
- 能做推理

6. 再扩大到完整数据集

这个流程最能减少“花很多时间整理全量数据，最后却卡在基础格式不兼容”的风险。

---

## 12. 你现在最需要改的地方清单

如果你准备马上接自己的数据，通常只要改这几个位置：

1. `configs/train_gtcrn.yaml`
- `dataset.train.noisy_dir`
- `dataset.train.clean_dir`
- `dataset.valid.noisy_dir`
- `dataset.valid.clean_dir`
- `dataset.sample_rate`

2. `configs/infer_gtcrn.yaml`
- `checkpoint`
- `input_wav`
- `output_wav`

3. `configs/stream_infer_gtcrn.yaml`
- `checkpoint`
- `input_wav`
- `output_wav`

---

## 13. 一句话总结

当前这个项目的数据接入规则是：
“用同名 wav 的 noisy/clean 双目录做配对，采样率必须匹配配置，推荐先按单层目录结构把真实数据整理干净，再接进训练与推理配置。”
