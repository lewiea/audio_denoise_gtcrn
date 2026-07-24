# Audio Denoise GTCRN

一个放在 `~/01_ai` 下的音频训练/推理框架，默认实现 GTCRN 语音降噪网络，并提供：

- 配置化数据集加载
- 基于 Lightning 的训练入口（保留原配置格式）
- 文件推理入口
- 低延迟流式块推理入口
- 核心单元测试
- 轻量示例数据生成脚本
- 文本日志 / TensorBoard / metrics.jsonl
- checkpoint 保存与断点恢复
- scheduler / AMP / early stopping
- 基础评估指标接口（SI-SNR / STFT-L1，STOI/PESQ 预留）

目录结构：

- `src/gtcrn_framework/`：核心框架代码
- `configs/`：训练、离线推理、流式推理配置
- `scripts/`：训练、推理、流式推理、样例数据生成
- `tests/`：TDD 测试
- `data/`：本地数据位
- `checkpoints/`：模型权重输出
- `outputs/`：增强结果输出

快速开始：

1. 安装：`pip install -e .`
2. 生成样例数据：`python scripts/make_sample_dataset.py --root data/sample`
3. 训练：`python scripts/train.py --config configs/train_gtcrn.yaml`
4. 完整断点恢复：`python scripts/train.py --config configs/train_gtcrn.yaml --resume checkpoints/gtcrn_baseline/last.ckpt`（`.pt` 仅作权重 warm start）
5. 离线推理：`python scripts/infer.py --config configs/infer_gtcrn.yaml`
6. 流式推理：`python scripts/stream_infer.py --config configs/stream_infer_gtcrn.yaml --chunk-size 1024`
7. TensorBoard：`tensorboard --logdir checkpoints/gtcrn_baseline/logs/tensorboard`
8. 完整教程：`TUTORIAL.md`
9. 数据接入指南：`DATASET_GUIDE.md`
10. 开发者源码指南：`DEV_GUIDE.md`
11. 数据源下载与落地方案：`DATASET_SOURCE_PLAN.md`
12. 数据目录初始化脚本：`bash scripts/download_sources.sh data`
13. baseline 数据混音脚本：`python scripts/prepare_baseline_dataset.py --help`
14. 数据集审计脚本：`python scripts/dataset_audit.py --help`
15. baseline 一键串联脚本：`bash scripts/make_baseline_v1.sh data`
16. 中文 baseline 一键串联脚本：`bash scripts/make_baseline_cn_v1.sh data`
17. 中文 sample 数据生成/验证入口：`bash scripts/make_sample_dataset_cn.sh data`
18. 中文训练配置：`configs/train_gtcrn_cn.yaml`
19. 中文 sample 训练配置：`configs/train_gtcrn_cn_sample.yaml`
20. 中文离线推理配置：`configs/infer_gtcrn_cn.yaml`
21. 中文流式推理配置：`configs/stream_infer_gtcrn_cn.yaml`
22. 中文 sample 离线推理配置：`configs/infer_gtcrn_cn_sample.yaml`
23. 中文 sample 流式推理配置：`configs/stream_infer_gtcrn_cn_sample.yaml`
24. 24 kHz / 5 ms hop / 20 ms 对称窗低 SNR 方案：`LOW_SNR_24K_GUIDE.md`

## 24 kHz 低 SNR 训练

针对 `-15～15 dB` 和谐波间残噪的实现位于：

- `configs/train_gtcrn_24k_low_snr.yaml`：24 kHz 低频 GTCRN/ERB + HighFreqLayer、在线分层混音/RIR 和组合 loss
- `configs/infer_gtcrn_24k_low_snr.yaml` / `configs/stream_infer_gtcrn_24k_low_snr.yaml`：参数完全一致的推理入口
- `src/gtcrn_framework/losses/low_snr.py`：低 SNR / 多分辨率 / phase / 高频重建 / target-derived tonal 峰谷目标
- `scripts/evaluate_pesq.py`：`-15,-14,…,15 dB` 逐桶 WB-PESQ `> 2.0`，并校验 WB-PESQ 看不到的 8–12 kHz
- `LOW_SNR_24K_GUIDE.md`：数据准备、训练、验收和调参说明

模型代码基于 Rong Xiaobin 的[官方 GTCRN 实现](https://github.com/Xiaobin-Rong/gtcrn)，上游 MIT 许可见 `LICENSES/GTCRN-MIT.txt`。

说明：
- 单卡训练继续使用：`python scripts/train.py --config configs/train_gtcrn.yaml`
- 训练入口已迁移到 `lightning`：核心封装在 `GTCRNLightningModule` 与 `GTCRNDataModule`，旧 YAML 配置仍可直接使用。
- 多卡/分布式训练使用 torchrun，例如：`torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/train_gtcrn_cn.yaml`
- Lightning 会接管 DDP 进程同步；当前仍保留 rank 0 写日志、metrics 和 `last.pt` / `best.pt` 的兼容产物。
- 当前 streaming 已能在 flush 前持续输出已确认样本，不再等到结尾一次性输出。
- 当前指标接口默认产出 `si_snr` 与 `stft_l1`，`stoi/pesq` 预留为后续安装可选依赖后接入。
