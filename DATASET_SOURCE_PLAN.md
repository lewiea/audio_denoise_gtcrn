# Audio Denoise GTCRN Dataset Source Plan

这份文档回答两个问题：

1. 数据集怎么下
2. 下载后怎么摆进当前项目里

目标是给 `audio_denoise_gtcrn` 提供一条“低风险、先跑通、再扩展”的数据准备路线。

项目路径：
`/home/lewiea/01_ai/audio_denoise_gtcrn`

---

## 1. 当前最推荐的数据集组合

首选组合：

### clean speech
- LibriSpeech
- 可选补充：VCTK
- 中文路线可选：AISHELL-1

### noise
- MUSAN
- DEMAND
- 后续增强：DNS Challenge noise

如果你现在只想尽快做出第一版可训练数据，建议先下：

1. LibriSpeech
2. MUSAN
3. DEMAND

这是当前最稳的第一阶段组合。

---

## 2. 推荐下载优先级

### 第一优先级：先跑通 baseline

1. LibriSpeech
- 用作 clean speech
- 先下：
  - `train-clean-100`
  - `dev-clean`
  - 可选 `test-clean`

官方：
- https://www.openslr.org/12

2. MUSAN
- 用作基础噪声池
- 主要用：
  - `noise/`
  - `music/`
  - `speech/`（可选，作为干扰语音）

参考：
- https://arxiv.org/abs/1510.08484

3. DEMAND
- 用作真实环境噪声
- 用于补充咖啡馆、办公室、交通等环境背景

参考：
- https://inria.hal.science/hal-00796707/en

### 第二优先级：跑稳后增强泛化

4. DNS Challenge
- 用作更真实的设备/通话/复杂背景噪声

官方：
- https://github.com/microsoft/dns-challenge

### 第三优先级：按路线扩展

5. VCTK
- 英文多说话人 clean speech
- 适合增强说话人和口音多样性

官方：
- https://datashare.ed.ac.uk/handle/10283/2950

6. AISHELL-1
- 中文 clean speech 主数据源

官方：
- https://www.openslr.org/33

---

## 3. 推荐下载哪些子集

### 3.1 LibriSpeech

第一阶段建议下载：

- `train-clean-100`
- `dev-clean`
- `test-clean`（可选）

原因：
- `train-clean-100` 先够你做第一版 baseline
- `dev-clean` 可直接做验证 clean source
- `test-clean` 方便后续独立测试

不建议一开始就下满：
- `train-clean-360`
- `train-other-500`

因为：
- 你现在主要目标是先打通训练链路
- 不是立刻堆到最大规模

### 3.2 MUSAN

建议先完整拿下，如果你只做子集筛选，优先：
- `noise`
- `music`

说明：
- `noise` 最直接
- `music` 可以增加复杂背景
- `speech` 可以后续再用于“人声干扰”类型噪声

### 3.3 DEMAND

建议先完整拿下。

原因：
- 体量相对可控
- 场景价值高
- 对语音增强很实用

### 3.4 DNS Challenge

建议不要一开始全量硬上。

第一阶段做法：
- 先下载官方训练资源说明
- 再挑噪声相关部分进入你的 noise pool

原因：
- DNS 资源更偏真实工业训练
- 结构更复杂
- 更适合作为第二阶段增强

---

## 4. 下载后建议的原始存放目录

建议不要把原始数据直接扔进 `data/train` 这种训练成品目录。

推荐这样分层：

```text
audio_denoise_gtcrn/
└── data/
    ├── raw/
    │   ├── librispeech/
    │   ├── musan/
    │   ├── demand/
    │   ├── dns/
    │   ├── vctk/
    │   └── aishell1/
    ├── manifests/
    ├── prepared/
    │   ├── baseline_v1/
    │   │   ├── train/
    │   │   │   ├── noisy/
    │   │   │   └── clean/
    │   │   ├── valid/
    │   │   │   ├── noisy/
    │   │   │   └── clean/
    │   │   └── test/
    │   │       ├── noisy/
    │   │       └── clean/
    └── sample/
```

含义：
- `raw/`：原始下载数据，不动
- `manifests/`：记录清单、拆分、混音元信息
- `prepared/`：给当前训练脚本直接用的成品数据
- `sample/`：项目现有样例数据

这比把所有东西直接堆在一个目录里更利于长期维护。

---

## 5. 推荐的实际下载路径

建议如下：

### clean speech 原始目录

```text
data/raw/librispeech/
data/raw/vctk/
data/raw/aishell1/
```

### noise 原始目录

```text
data/raw/musan/
data/raw/demand/
data/raw/dns/
```

### 最终训练成品目录

第一版 baseline：

```text
data/prepared/baseline_v1/train/noisy/
data/prepared/baseline_v1/train/clean/
data/prepared/baseline_v1/valid/noisy/
data/prepared/baseline_v1/valid/clean/
```

然后把 `configs/train_gtcrn.yaml` 指过去。

---

## 6. 你当前项目最适合的第一版数据配方

### clean source
训练：
- LibriSpeech `train-clean-100`

验证：
- LibriSpeech `dev-clean`

测试：
- LibriSpeech `test-clean` 或从 `dev-clean` 再拆一部分

### noise source
训练噪声池：
- MUSAN 70%
- DEMAND 30%

### 后续增强版
训练噪声池：
- MUSAN 50%
- DEMAND 25%
- DNS 25%

说明：
- 这不是硬规则
- 是当前阶段比较稳妥的经验起配

---

## 7. SNR 和样本长度建议

### 7.1 SNR

第一版建议：
- 训练随机 SNR：`-5 dB ~ 20 dB`
- 主密集区：`0 dB ~ 15 dB`

验证建议固定几个档位：
- `-5`
- `0`
- `5`
- `10`
- `15`

这样便于横向比较不同模型。

### 7.2 样本长度

当前项目的数据层更适合：
- 2~8 秒左右的 wav 片段

不建议：
- 直接把特别长的整段录音拿来做第一版训练

原因：
- batch padding 浪费大
- 内存和算力开销更不稳定
- 与当前数据集实现不够匹配

---

## 8. 给当前项目的目录落地示例

如果你按首选方案走，最终建议这样：

```text
data/
├── raw/
│   ├── librispeech/
│   ├── musan/
│   └── demand/
├── manifests/
│   ├── baseline_v1_train.csv
│   ├── baseline_v1_valid.csv
│   └── baseline_v1_test.csv
└── prepared/
    └── baseline_v1/
        ├── train/
        │   ├── noisy/
        │   └── clean/
        ├── valid/
        │   ├── noisy/
        │   └── clean/
        └── test/
            ├── noisy/
            └── clean/
```

然后在训练配置里写：

```yaml
dataset:
  train:
    noisy_dir: data/prepared/baseline_v1/train/noisy
    clean_dir: data/prepared/baseline_v1/train/clean
  valid:
    noisy_dir: data/prepared/baseline_v1/valid/noisy
    clean_dir: data/prepared/baseline_v1/valid/clean
```

---

## 9. 下载方案（执行建议）

现在项目里已经附带了一个目录初始化脚本：

```bash
bash scripts/download_sources.sh data
```

它会自动创建：
- `data/raw/librispeech`
- `data/raw/musan`
- `data/raw/demand`
- `data/raw/dns`
- `data/raw/vctk`
- `data/raw/aishell1`
- `data/manifests`
- `data/prepared/baseline_v1`
- `data/SOURCES.md`

这里不强行给你假装精确的官方下载命令，因为不同数据源的分发方式不完全一致，且可能有镜像、同意条款、页面跳转。

更稳的下载动作建议是：

### 第一步：先建原始目录

```bash
cd /home/lewiea/01_ai/audio_denoise_gtcrn
bash scripts/download_sources.sh data
```

### 第二步：按优先级下载

先下载：
1. LibriSpeech
   - 官网： https://www.openslr.org/12
   - 先拿 `train-clean-100`, `dev-clean`, `test-clean`

2. MUSAN
   - 参考页： https://arxiv.org/abs/1510.08484
   - 下载后放到 `data/raw/musan/`

3. DEMAND
   - 参考页： https://inria.hal.science/hal-00796707/en
   - 下载后放到 `data/raw/demand/`

第二阶段再补：
4. DNS Challenge
   - 官方： https://github.com/microsoft/dns-challenge
   - 先看它提供的下载脚本和说明，再放到 `data/raw/dns/`

可选 clean 扩展：
5. VCTK
   - 官方： https://datashare.ed.ac.uk/handle/10283/2950
   - 放到 `data/raw/vctk/`

6. AISHELL-1
   - 官方： https://www.openslr.org/33
   - 放到 `data/raw/aishell1/`

---

## 10. 每个数据集下载后你要先检查什么

### LibriSpeech
检查：
- 是否成功解压
- 是否有 `train-clean-100`
- 文件是否可访问
- 音频是否需要统一转成你后续混音管线喜欢的格式

### MUSAN
检查：
- 是否包含 `noise`, `music`, `speech`
- 音频结构是否完整

### DEMAND
检查：
- 环境噪声目录是否完整
- 是否为你后续脚本能读取的音频格式

### DNS
检查：
- 只先抽你需要的 noise 相关资源
- 不要一上来把所有 challenge 资源都揉进第一版

### AISHELL-1 / VCTK
检查：
- 采样率
- 声道数
- 是否需要统一重采样到 16k 单声道

---

## 11. 第一版不要做太大的原因

强烈建议你第一版只做：
- 小规模 clean 子集
- 小规模 noise 子集
- 1000~5000 对 noisy-clean 样本

这样做的好处：
1. 很快验证训练链路
2. 更容易发现目录/采样率/配对问题
3. 不会在下载和整理全量数据前就陷入大工程

你当前项目更需要的是：
- 先有一个真的能训的 baseline_v1
- 然后再扩容

---

## 12. 当前最推荐的具体执行顺序

### 路线 A：英文 baseline

1. 下载 `LibriSpeech train-clean-100`
2. 下载 `dev-clean`
3. 下载 `MUSAN`
4. 下载 `DEMAND`
5. 先做一个 `baseline_v1`
6. 产出成品到：
   - `data/prepared/baseline_v1/train/{noisy,clean}`
   - `data/prepared/baseline_v1/valid/{noisy,clean}`
7. 修改 `configs/train_gtcrn.yaml`
8. 跑 1~3 epoch 验证训练闭环

### 路线 B：中文 baseline

1. 下载 `AISHELL-1`
2. 下载 `MUSAN`
3. 下载 `DEMAND`
4. 先做一个 `baseline_cn_v1`
5. 再接进当前训练配置

---

## 13. 最后给你的直接建议

如果你现在只准备开始动手，下载顺序就按这个来：

第一批必须下：
1. LibriSpeech (`train-clean-100`, `dev-clean`)
2. MUSAN
3. DEMAND

第二批再下：
4. DNS Challenge noise

如果转中文：
5. AISHELL-1

这是当前 `audio_denoise_gtcrn` 最稳、最容易落地的下载和接入路线。

---

## 14. 一句话总结

最推荐的第一版数据来源方案是：
“先下载 LibriSpeech + MUSAN + DEMAND，原始数据放 `data/raw/`，训练成品放 `data/prepared/baseline_v1/`，等 baseline 跑稳后再补 DNS 或 AISHELL-1。”
