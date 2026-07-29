# GTCRN 16 kHz 低 SNR 首阶段训练

本阶段先使用原生 16 kHz 语音训练完整的 `0--8 kHz` GTCRN 主干。前端固定为
`n_fft=512`、`win_length=320`（20 ms 数学对称 sqrt-Hann）和
`hop_length=80`（5 ms）。模型入口使用因果 complex-RMS `norm`，出口使用同一标尺
`inorm`；16 kHz Nyquist 恰好是 8 kHz，因此不会创建 24 kHz 专用的
`HighFreqLayer`。

## 数据准备

原始音频保持只读。下面的脚本只建立相对文件软链接，并生成来源、说话人、场景和
过滤结果的审计文件：

```bash
.venv/bin/python scripts/prepare_gtcrn_16k_layout.py \
  --raw-root data/raw \
  --apply
```

输出目录为：

```text
data/raw/clean_16k/{train,valid,test}
data/raw/noise_16k/{train,valid,test}
```

划分规则保持说话人和噪声源互斥：AISHELL-1 与 DiDiSpeech 优先使用官方 split，
LibriSpeech 按 speaker 稳定哈希，DNS/MUSAN 按 noise file 稳定哈希，DEMAND 按
scene 划分。MUSAN speech 不作为 noise，来源不可追溯的合成 babble 只进入 train。
空文件、近静音 noise 和超过 30 秒、会拖慢在线裁剪的 noise 会被过滤。

去混响使用可复现的 shoebox early reflections 与 Sabine 校准 diffuse tail：

```bash
.venv/bin/python scripts/generate_synthetic_rirs.py
```

默认生成 `data/raw/rir_16k/{train,valid,test}`，数量为 2000/200/200。各 split 使用
独立 seed namespace 和互斥参数 strata；`manifest.jsonl` 保存 RT60、DRR、房间尺寸、
声源/麦克风位置及文件哈希。真实部署前仍应加入实测 RIR 做域外验证。

生成无混响的锁定 additive-noise 验证集：

```bash
.venv/bin/python scripts/prepare_baseline_dataset.py \
  --clean-root data/raw/clean_16k/valid \
  --noise-root data/raw/noise_16k/valid \
  --output-root data/prepared/gtcrn_16k_low_snr \
  --sample-rate 16000 \
  --train-count 0 \
  --valid-count 3100 \
  --segment-seconds 4 \
  --snr-min -15 \
  --snr-max 15 \
  --valid-snr-step 1 \
  --resample \
  --min-source-sample-rate 16000 \
  --seed 2026
```

这会为 `-15,-14,...,15 dB` 每个桶生成 100 条。SNR 网格只隔离加性噪声；
如果输出目录已存在，准备脚本会默认拒绝覆盖；确认要重建时显式增加 `--overwrite`，
它只清理脚本拥有的 paired WAV 和清单，不触碰目录中的未知文件。

当前仓库尚未实现按 RT60/DRR 分桶的去混响 evaluator。后续应使用未见 room 的 RIR
split 单独报告去混响指标，不能把混响样本混入上述 additive-noise SNR 平均值。

## Loss

`configs/train_gtcrn_16k_low_snr.yaml` 使用：

```text
0.36 power-compressed complex/magnitude
+ 0.14 multi-resolution STFT
+ 0.13 scale-sensitive waveform
+ 0.10 stable SI-SDR
+ 0.12 target-derived spectral valley excess
+ 0.07 harmonic peak preservation
+ 0.08 wrap-safe phase/group-delay/time-phase
```

8--12 kHz loss 在本阶段严格为零。峰谷项延迟 8000 step 后渐入，phase 项延迟
3000 step 后渐入；低于约 -10 dB 的样本最高获得约 1.75 倍权重。每批另取 25%
样本做 clean identity 与 explicit additive-noise suppression，避免只追求抑制而损伤语音。
RIR 样本的 target 是对齐的 dry speech，输入是 full-RIR speech 加噪声。

## 训练、续训与验收

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py \
  --config configs/train_gtcrn_16k_low_snr.yaml
```

完整续训必须使用 Lightning checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py \
  --config configs/train_gtcrn_16k_low_snr.yaml \
  --resume checkpoints/gtcrn_16k_low_snr/last.ckpt
```

逐 SNR 桶验收：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_pesq.py \
  --config configs/train_gtcrn_16k_low_snr.yaml
```

门槛是每个整数 SNR 桶至少 50 条且 mean WB-PESQ 严格大于 2.0。该指标是实验验收
条件，不是训练前可保证的结果；尤其 `-15 dB` 需要通过真实未见噪声闭环迭代。
