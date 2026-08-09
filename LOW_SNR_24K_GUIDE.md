# GTCRN 24 kHz / -5～20 dB 训练方案

这套配置的目标是低失真单通道语音降噪，并把 `-5,-4,…,20 dB` 的锁定验证集逐 SNR 桶 WB-PESQ 均值 `> 2.0` 作为实验门槛。它不是训练前的性能保证：数据覆盖、未见噪声、说话人划分、混响定义、训练预算和 GTCRN 的容量都会决定最终结果。

## 1. 时频与模型设置

`configs/train_gtcrn_24k_low_snr.yaml` 固定为：

| 项目 | 数值 | 含义 |
|---|---:|---|
| sample rate | 24000 | 全带宽到 12 kHz |
| FFT | 512 | 保持 GTCRN 的 257 个单边频点 |
| window | 480 samples | 20 ms |
| hop | 120 samples | 5 ms 帧移，不等于 5 ms I/O chunk 或总延迟 |
| center | true | 以当前时刻为中心分析，单帧约需 10 ms future context |
| window | sqrt-Hann, `periodic=false` | 系数满足数学对称；训练、推理必须完全一致 |
| GTCRN/ERB 输入 | 0–8 kHz，共 171 个原始 bin | 只使用 16 kHz 采样率等效带宽 |
| ERB | 虚拟 16 kHz 网格上的 65 linear + 64 ERB | 保持官方 129-band 拓扑和约 2 kHz 线性区 |
| HighFreqLayer | 8–12 kHz，共 86 个 bin | 结合低频 decoder context 与本地高频复谱，预测独立 complex mask |
| norm/inorm | causal low-band complex-RMS | 仅用当前/历史 0–8 kHz 统计，逐帧恢复同一标尺 |

24 kHz / FFT512 的 8 kHz 分界不落在整数 bin：低频严格取 index `0:171`（最高 7968.75 Hz），高频取 `171:257`（最低 8015.625 Hz），没有重复或遗漏。171 个低频 bin 固定线性插值到官方 16 kHz 的 257-bin 虚拟网格后才进入 ERB；8–12 kHz 从不进入 ERB。直接把 43+86 个 ERB band 塞入 171 个低频 bin 会产生重复 ERB 中心，因此没有采用该方案。`win_length=480` 也不要改成 `n_fft=480`，后者会把 257 个频点改成 241，破坏模型形状。

`HighFreqLayer` 不是从低频盲猜高频：它同时读取 GTCRN decoder context 和 noisy 高频的 magnitude/real/imag，以轻量因果卷积输出复数 mask。最后一层恒等初始化，新模型训练前高频严格 pass-through；complex mask 保留相位旋转能力。入口 `norm` 只用当前及历史帧的 0–8 kHz 复谱累计 RMS 缩放该帧全部频点，出口 `inorm` 逐帧乘回同一 detached 标尺。这样既避免响度漂移并提升低 SNR/AMP 稳定性，又不让高频或未来帧通过 normalization 偷渡进 ERB 主干。

这里的“无损”指尽量保持语音音色、增益、谐波峰和高 SNR 透明度，不是 bit-exact。20 ms 时间孔径的真实频率分辨率约 50 Hz；低基频男声的谐波间清理已接近这个前端和小模型的能力边界。

`periodic=false` 是为了满足“窗系数数学对称”的要求，有意偏离官方 GTCRN 的 periodic sqrt-Hann。PyTorch iSTFT 会逐样点做 NOLA 归一化，当前离线链可精确重建；自写 C/C++/DSP overlap-add 也必须除以实际 window-square envelope，不能假设它恒等于 2。低频神经主干保持官方形状，但 24 kHz checkpoint 还包含新的 `HighFreqLayer`，且前端窗/hop 不同；当前脚本不会 strict-load 官方 16 kHz checkpoint，应从头训练或另写显式 backbone 迁移流程。

原模型从约 16 ms hop 改为 5 ms hop 后，每秒帧数约为 3.2 倍。若其他算子不变，官方约 33 MMAC/s 的量级会粗略升至约 106 MMAC/s；卷积 dilation 对应的物理时间范围也缩短。当前 `GTCRNStreamer` 会重算完整历史，并不是真正的逐 120-sample 有界状态部署实现；默认 CLI chunk 也不是 5 ms。上线前需单独实现/验证状态缓存、OLA envelope、算法延迟和目标硬件 RTF。

## 2. Loss 设计

总损失为：

```text
0.34 * power-compressed complex/magnitude
+ 0.13 * multi-resolution STFT
+ 0.13 * scale-sensitive waveform Charbonnier
+ 0.09 * stable SI-SDR ratio
+ 0.10 * tonal-frame spectral-valley excess
+ 0.07 * tonal-peak preservation
+ 0.08 * 8–12 kHz power-compressed reconstruction
+ 0.06 * wrap-safe phase structure
```

- `power-compressed` 保留[官方 GTCRN loss](https://github.com/Xiaobin-Rong/gtcrn/blob/main/loss.py)的核心：`p=0.3`，复谱占 0.3、幅度占 0.7。
- waveform 项只用 clean RMS 对 clean/prediction 做共同归一化，不能分别归一化，否则整体衰减不会受罚。
- SI-SDR 项去直流，并使用非负 `log1p(error_energy / projection_energy)`，静音 target 自动跳过。
- MR-STFT 使用 10/20/40 ms 三个训练期分辨率；40 ms 辅助项让谐波峰谷更容易被优化，但不增加推理时延。
- 谱谷项只在 clean target 呈现低谱平坦度、有足够能量且位于 80 Hz–12 kHz 的帧/频点开启；低/高频分别计算能量门，避免弱高频被低频基音遮掉。它只惩罚 prediction 超出 clean 谱谷约 1 dB 的部分，避免把擦音简单拉成零。
- 峰值保护项反向惩罚 clean tonal peak 被削，制衡谱谷清理造成的语音过抑制。
- 这两项是 clean 频谱平坦度和局部 max-pool 构造的启发式 tonal peak/valley 对比，不包含 F0、voicing 标签或真正的谐波倍频监督，也不等价于 comb filter。
- 峰谷两项前 10000 step 关闭，再用 10000 step 线性拉起。不要训练一开始就给它们大权重。
- 高频重建项只切 `171:257`，但继续用全带 clean RMS 归一化；不会因窄带语音的高频能量接近零而爆炸。
- phase 项不用 `atan2`/相位 L1，而是在 target-active 频点上计算平滑单位复向量的 chordal distance；同时约束绝对相位、相邻频率相位差（group delay）和相邻帧相位差。0–8 kHz 与 8–12 kHz 分带归一，DC、Nyquist 和低能量频点不参与。前 5000 step 关闭，再用 10000 step 拉起。
- loss 仍保留 `low_snr_center_db: -10` 的低 SNR 加权机制；本轮数据范围最低为 -5 dB，因此实际增权较温和，暂不在范围切换阶段调整该 loss 参数。
- 每批 25% 样本额外运行 clean→clean 与真实 additive-noise→zero 分支，分别约束透明度和纯噪声残留。启用混响后绝不能用 `noisy-clean` 充当 pure noise，因为其中含有混响语音尾巴。

PESQ 不可微，而且直接把代理 PESQ 当 loss 容易发生 metric gaming，因此只用于锁定验证集验收。

## 3. 数据要求

建议目录：

```text
data/raw/clean_24k/train/       # 训练说话人
data/raw/noise_24k/train/       # 训练噪声
data/raw/rir_24k/train/         # 训练房间脉冲响应
data/raw/clean_24k/valid/       # 未见说话人
data/raw/noise_24k/valid/       # 未见噪声
```

这些是配置模板路径，仓库不会自动下载满足带宽和授权要求的语料；必须先放入 wav 并生成下面的 paired validation，之后训练命令才可运行。

配置通过 `min_source_sample_rate: 24000` 要求 clean/noise/RIR 的原始采样率均不低于 24 kHz。把 16 kHz 音频上采样不会产生 8–12 kHz 信息，反而会教 `HighFreqLayer` 把高频全部关闭。训练/验证说话人、噪声和房间必须分离。

训练集由 `DynamicMixDataset` 在线混合，使用本项目的近似 active-speech RMS 标定 SNR：20 ms 能量帧、10 ms hop、保留距最强帧 40 dB 内的帧；noise 使用全段 RMS。这不是 ITU-T P.56。配置偏向 `-5～5 dB`，同时保留 5% clean-only。

默认 40% 样本先将 clean 与 RIR 做线性卷积，自动取最早达到峰值 -20 dB 的样点作为直达声并移到 sample 0，使用 `len(RIR)-1` pre-roll 后截取训练段；输入为 full-RIR speech，target 为同位置 dry speech。随后以 reverberant speech 的 active RMS 设置加性噪声 SNR。最终防削波增益同时作用于 noisy、dry target、reverberant speech 和显式 additive noise，关系始终满足 `noisy = speech_input + additive_noise`。这才使 phase loss 和去混响监督成立。

当前配置明确做“去噪 + 去混响”，所以 target 是 dry clean。如果目标是保留房间声，只去加性噪声，应关闭 RIR augmentation，或扩展数据集使用 early/reverberant target；不要继续使用当前 dry target。RIR 自动直达声检测适合清洁的测量/模拟 RIR，带前置噪声或有精确 direct-index 元数据的语料应先离线对齐。

## 4. 生成锁定验证集

下面生成 2600 条、按上述项目 active-RMS 定义给每个整数 SNR 精确设置 100 条的验证集。写入 PCM16 后实测值会有很小的量化偏差，manifest 保存的是目标标签；评估 JSON 同时记录重新测得的 `measured_active_snr_db`：

```bash
.venv/bin/python scripts/prepare_baseline_dataset.py \
  --clean-root data/raw/clean_24k/valid \
  --noise-root data/raw/noise_24k/valid \
  --output-root data/prepared/gtcrn_24k_low_snr \
  --sample-rate 24000 \
  --train-count 0 \
  --valid-count 2600 \
  --segment-seconds 4 \
  --snr-min -5 \
  --snr-max 20 \
  --valid-snr-step 1 \
  --resample \
  --min-source-sample-rate 24000 \
  --seed 2026
```

不要根据这个验证集反复挑噪声或删难例；另留一套完全未见的最终 test set。配置默认要求每个桶至少 50 条，缺少任一 SNR 桶会直接判失败。

## 5. 训练与验收

```bash
pip install -e .
.venv/bin/python scripts/train.py --config configs/train_gtcrn_24k_low_snr.yaml
```

训练会同时保存轻量兼容权重 `best.pt/last.pt`，以及包含 optimizer、scheduler、epoch、global step 和 loss curriculum 状态的 `last.ckpt`。完整断点恢复必须使用 `--resume checkpoints/gtcrn_24k_low_snr/last.ckpt`；传 `.pt` 只会进行权重 warm start。另保留 valid composite loss 最好的若干 `candidate-*.ckpt`。`best.pt` 由可微 valid loss 选择，并不等价于 PESQ 最优；最终仍需逐一跑下面的 PESQ gate，必要时用 `--checkpoint candidate-....ckpt` 比较候选，且不要据此反复污染锁定 test set。

安装可选 PESQ 依赖后运行硬门槛：

```bash
pip install -e '.[metrics]'
.venv/bin/python scripts/evaluate_pesq.py \
  --config configs/train_gtcrn_24k_low_snr.yaml
```

`pesq` 包含本地 C 扩展；Linux 若没有编译器或当前 Python 的开发头文件，需要先安装对应的 build-essential / python-dev 包。

验收脚本会：

1. 严格校验 manifest 与 paired wav ID 完全一致，再用目标 SNR 标签覆盖 `-5…20 dB` 26 个桶；缺失、重复、多余 ID 或实测 SNR 偏差超过 0.25 dB 都报错；
2. 将 noisy/enhanced 和 clean 用同一个确定性 resampler 转成 16 kHz；
3. 计算 WB-PESQ，并输出每桶 count、noisy/enhanced mean、median、P10；
4. 任一桶样本不足或 mean WB-PESQ 不严格大于 2.0 时以退出码 2 失败；
5. 另报 0–8 kHz / 8–12 kHz LSD，并在每个 SNR 桶对 target-active-frame 8–12 kHz complex NMSE 设硬门槛：至少 25 条有有效宽带能量的语音、均值严格优于 noisy，且每条 eligible 语音都必须 `< 0 dB`；numerator 覆盖活跃帧内整个高频带，因此删除高频或在谐波间留下残噪都不能骗过 WB-PESQ。

如果确实要求“每一条语音 PESQ 都大于 2”，把 `evaluation.min_utterance_pesq` 设为 `2.0`；这比“每个 SNR 桶均值大于 2”严格得多，通常也更难稳定达成。

上述锁定网格专门隔离并验证 additive-noise SNR，默认不含 RIR。去混响还应另建一套 speaker/noise/room 全部未见的 RIR validation，至少按 RT60/DRR 报告 PESQ、STOI 和 SI-SDR；不要把它与无混响 SNR 桶混池平均。当前仓库已实现训练期 RIR 路径，但不会虚构一套没有真实 held-out RIR 的去混响成绩。

## 6. 未过门槛时如何调

- `-5～0 dB` 桶不达标：先扩充匹配的非平稳/瞬态噪声与说话人数据，再考虑把 `low_snr_boost` 从 0.5 小幅提高到 0.75。不要先暴力增大谱谷权重。
- 高频门禁失败或声音发闷：确认所有 clean/noise/RIR 原始采样率至少 24 kHz；提高 clean-only 比例/`identity_weight`，并检查 `high_frequency_spectral`。不要用上采样 16 kHz 数据填充高频监督。
- 去混响出现重影/相位发散：先检查 RIR 直达声是否对齐、train/valid room 是否隔离，再调 phase 权重；不要先增大 phase loss 掩盖样点错位。
- 谐波间仍有稳定残线：确认 40 ms MR-STFT 已生效、训练噪声含相应窄带/谐波型干扰；若仍不足，需要 F0/comb-filter 后端或更大模型，单靠 loss 无法突破 20 ms 前端和 ERB 压缩的上限。
- 谐波峰被削：提高 `harmonic_peak`、降低 `spectral_valley`，并检查纯噪声辅助权重是否过大。
- loss 降但 PESQ 不升：以逐 SNR 报告定位，不要只看总 valid loss；同时核对 noisy/clean 是否样点对齐且共用防削波增益。

上游依据：[GTCRN 官方仓库](https://github.com/Xiaobin-Rong/gtcrn)、[ICASSP 2024 论文](https://doi.org/10.1109/ICASSP48485.2024.10448310)。原模型主要在 `-5～15 dB` 训练，作者也将低 SNR 性能列为限制，因此当前 `-5 dB PESQ > 2` 仍必须通过真实数据闭环验证。
