from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ERB(nn.Module):
    def __init__(
        self,
        erb_subband_1: int,
        erb_subband_2: int,
        nfft: int = 512,
        high_lim: float = 8000,
        fs: int = 16000,
    ) -> None:
        super().__init__()
        if high_lim > fs / 2:
            raise ValueError(f'high_lim={high_lim} exceeds Nyquist frequency {fs / 2}')
        if not 0 < erb_subband_1 < nfft // 2 + 1:
            raise ValueError('erb_subband_1 must be inside the one-sided FFT bins')
        erb_filters = self.erb_filter_banks(erb_subband_1, erb_subband_2, nfft, high_lim, fs)
        nfreqs = nfft // 2 + 1
        self.erb_subband_1 = erb_subband_1
        self.erb_fc = nn.Linear(nfreqs - erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = nn.Linear(erb_subband_2, nfreqs - erb_subband_1, bias=False)
        self.erb_fc.weight = nn.Parameter(erb_filters, requires_grad=False)
        self.ierb_fc.weight = nn.Parameter(erb_filters.T, requires_grad=False)

    @staticmethod
    def hz2erb(freq_hz: float | np.ndarray) -> float | np.ndarray:
        return 21.4 * np.log10(0.00437 * freq_hz + 1)

    @staticmethod
    def erb2hz(erb_f: float | np.ndarray) -> float | np.ndarray:
        return (10 ** (erb_f / 21.4) - 1) / 0.00437

    def erb_filter_banks(
        self,
        erb_subband_1: int,
        erb_subband_2: int,
        nfft: int = 512,
        high_lim: float = 8000,
        fs: int = 16000,
    ) -> torch.Tensor:
        low_lim = erb_subband_1 / nfft * fs
        erb_low = self.hz2erb(low_lim)
        erb_high = self.hz2erb(high_lim)
        erb_points = np.linspace(erb_low, erb_high, erb_subband_2)
        bins = np.round(self.erb2hz(erb_points) / fs * nfft).astype(np.int32)
        if np.any(np.diff(bins) <= 0):
            raise ValueError(
                'ERB bands collapse onto duplicate FFT bins; reduce erb_subband_2 '
                'or increase nfft'
            )
        erb_filters = np.zeros([erb_subband_2, nfft // 2 + 1], dtype=np.float32)

        erb_filters[0, bins[0] : bins[1]] = (bins[1] - np.arange(bins[0], bins[1]) + 1e-12) / (bins[1] - bins[0] + 1e-12)
        for i in range(erb_subband_2 - 2):
            erb_filters[i + 1, bins[i] : bins[i + 1]] = (np.arange(bins[i], bins[i + 1]) - bins[i] + 1e-12) / (bins[i + 1] - bins[i] + 1e-12)
            erb_filters[i + 1, bins[i + 1] : bins[i + 2]] = (bins[i + 2] - np.arange(bins[i + 1], bins[i + 2]) + 1e-12) / (bins[i + 2] - bins[i + 1] + 1e-12)

        erb_filters[-1, bins[-2] : bins[-1] + 1] = 1 - erb_filters[-2, bins[-2] : bins[-1] + 1]
        erb_filters = erb_filters[:, erb_subband_1:]
        return torch.from_numpy(np.abs(erb_filters))

    def bm(self, x: torch.Tensor) -> torch.Tensor:
        x_low = x[..., : self.erb_subband_1]
        x_high = self.erb_fc(x[..., self.erb_subband_1 :])
        return torch.cat([x_low, x_high], dim=-1)

    def bs(self, x_erb: torch.Tensor) -> torch.Tensor:
        x_erb_low = x_erb[..., : self.erb_subband_1]
        x_erb_high = self.ierb_fc(x_erb[..., self.erb_subband_1 :])
        return torch.cat([x_erb_low, x_erb_high], dim=-1)


class SFE(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.unfold = nn.Unfold(kernel_size=(1, kernel_size), stride=(1, stride), padding=(0, (kernel_size - 1) // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.unfold(x).reshape(x.shape[0], x.shape[1] * self.kernel_size, x.shape[2], x.shape[3])


class TRA(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.att_gru = nn.GRU(channels, channels * 2, 1, batch_first=True)
        self.att_fc = nn.Linear(channels * 2, channels)
        self.att_act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        zt = torch.mean(x.pow(2), dim=-1)
        at = self.att_gru(zt.transpose(1, 2))[0]
        at = self.att_fc(at).transpose(1, 2)
        at = self.att_act(at)
        return x * at[..., None]


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int], stride: tuple[int, int], padding: tuple[int, int], groups: int = 1, use_deconv: bool = False, is_last: bool = False):
        super().__init__()
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d
        self.conv = conv_module(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Tanh() if is_last else nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class GTConvBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: tuple[int, int], stride: tuple[int, int], padding: tuple[int, int], dilation: tuple[int, int], use_deconv: bool = False):
        super().__init__()
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d
        self.pad_size = (kernel_size[0] - 1) * dilation[0]
        self.sfe = SFE(kernel_size=3, stride=1)
        self.point_conv1 = conv_module(in_channels // 2 * 3, hidden_channels, 1)
        self.point_bn1 = nn.BatchNorm2d(hidden_channels)
        self.point_act = nn.PReLU()
        self.depth_conv = conv_module(hidden_channels, hidden_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=hidden_channels)
        self.depth_bn = nn.BatchNorm2d(hidden_channels)
        self.depth_act = nn.PReLU()
        self.point_conv2 = conv_module(hidden_channels, in_channels // 2, 1)
        self.point_bn2 = nn.BatchNorm2d(in_channels // 2)
        self.tra = TRA(in_channels // 2)

    @staticmethod
    def shuffle(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x = torch.stack([x1, x2], dim=1)
        x = x.transpose(1, 2).contiguous()
        return rearrange(x, 'b c g t f -> b (c g) t f')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.chunk(x, chunks=2, dim=1)
        x1 = self.sfe(x1)
        h1 = self.point_act(self.point_bn1(self.point_conv1(x1)))
        h1 = nn.functional.pad(h1, [0, 0, self.pad_size, 0])
        h1 = self.depth_act(self.depth_bn(self.depth_conv(h1)))
        h1 = self.point_bn2(self.point_conv2(h1))
        h1 = self.tra(h1)
        return self.shuffle(h1, x2)


class GRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, batch_first: bool = True, bidirectional: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.rnn1 = nn.GRU(input_size // 2, hidden_size // 2, num_layers, batch_first=batch_first, bidirectional=bidirectional)
        self.rnn2 = nn.GRU(input_size // 2, hidden_size // 2, num_layers, batch_first=batch_first, bidirectional=bidirectional)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if h is None:
            layers = self.num_layers * 2 if self.bidirectional else self.num_layers
            h = torch.zeros(layers, x.shape[0], self.hidden_size, device=x.device)
        x1, x2 = torch.chunk(x, chunks=2, dim=-1)
        h1, h2 = torch.chunk(h, chunks=2, dim=-1)
        y1, h1 = self.rnn1(x1, h1.contiguous())
        y2, h2 = self.rnn2(x2, h2.contiguous())
        return torch.cat([y1, y2], dim=-1), torch.cat([h1, h2], dim=-1)


class DPGRNN(nn.Module):
    def __init__(self, input_size: int, width: int, hidden_size: int):
        super().__init__()
        self.width = width
        self.hidden_size = hidden_size
        self.intra_rnn = GRNN(input_size=input_size, hidden_size=hidden_size // 2, bidirectional=True)
        self.intra_fc = nn.Linear(hidden_size, hidden_size)
        self.intra_ln = nn.LayerNorm((width, hidden_size), eps=1e-8)
        self.inter_rnn = GRNN(input_size=input_size, hidden_size=hidden_size, bidirectional=False)
        self.inter_fc = nn.Linear(hidden_size, hidden_size)
        self.inter_ln = nn.LayerNorm((width, hidden_size), eps=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        intra_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        intra_x = self.intra_rnn(intra_x)[0]
        intra_x = self.intra_fc(intra_x)
        intra_x = intra_x.reshape(x.shape[0], -1, self.width, self.hidden_size)
        intra_x = self.intra_ln(intra_x)
        intra_out = x + intra_x

        x = intra_out.permute(0, 2, 1, 3)
        inter_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        inter_x = self.inter_rnn(inter_x)[0]
        inter_x = self.inter_fc(inter_x)
        inter_x = inter_x.reshape(x.shape[0], self.width, -1, self.hidden_size)
        inter_x = inter_x.permute(0, 2, 1, 3)
        inter_x = self.inter_ln(inter_x)
        return (intra_out + inter_x).permute(0, 3, 1, 2)


class Encoder(nn.Module):
    def __init__(self, channel: int = 16):
        super().__init__()
        if channel <= 0:
            raise ValueError('channel must be positive')
        if channel % 2 != 0:
            raise ValueError('channel must be even')
        self.channel = channel
        # The input is changed to process two frames at once by concatenating
        # odd/even frames along the channel dimension. With SFE(kernel=3)
        # this produces 18 input channels to the first conv (6*3).
        self.en_convs = nn.ModuleList([
            ConvBlock(18, self.channel, (1, 5), stride=(1, 2), padding=(0, 2)),
            ConvBlock(self.channel, self.channel, (1, 5), stride=(1, 2), padding=(0, 2), groups=2),
            GTConvBlock(self.channel, self.channel, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(1, 1)),
            GTConvBlock(self.channel, self.channel, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(2, 1)),
            GTConvBlock(self.channel, self.channel, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(5, 1)),
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        outputs: list[torch.Tensor] = []
        for layer in self.en_convs:
            x = layer(x)
            outputs.append(x)
        return x, outputs


class Decoder(nn.Module):
    def __init__(self, channel: int = 16):
        super().__init__()
        if channel <= 0:
            raise ValueError('channel must be positive')
        if channel % 2 != 0:
            raise ValueError('channel must be even')
        self.channel = channel
        self.de_convs = nn.ModuleList([
            GTConvBlock(self.channel, self.channel, (3, 3), stride=(1, 1), padding=(10, 1), dilation=(5, 1), use_deconv=True),
            GTConvBlock(self.channel, self.channel, (3, 3), stride=(1, 1), padding=(4, 1), dilation=(2, 1), use_deconv=True),
            GTConvBlock(self.channel, self.channel, (3, 3), stride=(1, 1), padding=(2, 1), dilation=(1, 1), use_deconv=True),
            ConvBlock(self.channel, self.channel, (1, 5), stride=(1, 2), padding=(0, 2), groups=2, use_deconv=True),
            ConvBlock(self.channel, 2, (1, 5), stride=(1, 2), padding=(0, 2), use_deconv=True, is_last=True),
        ])

    def forward(
        self,
        x: torch.Tensor,
        en_outs: list[torch.Tensor],
        *,
        return_context: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        num_layers = len(self.de_convs)
        context: torch.Tensor | None = None
        for i in range(num_layers):
            decoder_input = x + en_outs[num_layers - 1 - i]
            if i == num_layers - 1:
                # Rich channel-channel, 65-band decoder state used by the optional
                # high-frequency head. The ordinary 16 kHz path ignores it.
                context = decoder_input
            x = self.de_convs[i](decoder_input)
        if return_context:
            if context is None:  # pragma: no cover - Decoder always has layers
                raise RuntimeError('Decoder did not produce a context tensor')
            return x, context
        return x


class Mask(nn.Module):
    def forward(self, mask: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
        s_real = spec[:, 0] * mask[:, 0] - spec[:, 1] * mask[:, 1]
        s_imag = spec[:, 1] * mask[:, 0] + spec[:, 0] * mask[:, 1]
        return torch.stack([s_real, s_imag], dim=1)


def _resize_frequency(x: torch.Tensor, output_bins: int) -> torch.Tensor:
    """Linearly resize only the last (frequency) dimension."""

    if x.shape[-1] == output_bins:
        return x
    if output_bins <= 0:
        raise ValueError('output_bins must be positive')
    batch, channels, frames, bins = x.shape
    flattened = x.permute(0, 2, 1, 3).reshape(batch * frames, channels, bins)
    resized = F.interpolate(flattened, size=output_bins, mode='linear', align_corners=True)
    return resized.reshape(batch, frames, channels, output_bins).permute(0, 2, 1, 3)


class HighFreqLayer(nn.Module):
    """Causal high-band complex-mask head conditioned on GTCRN decoder state.

    The GTCRN/ERB backbone never sees the high-band spectrum. This head combines
    its low-band speech context with local noisy high-band magnitude/real/imag
    features. The final projection is identity-initialized so a fresh model
    passes 8--12 kHz through until supervised gradients shape the mask.
    """

    def __init__(
        self,
        high_frequency_bins: int,
        context_channels: int = 16,
        hidden_channels: int = 16,
        normalization_epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        if high_frequency_bins <= 0:
            raise ValueError('high_frequency_bins must be positive')
        if hidden_channels <= 0:
            raise ValueError('hidden_channels must be positive')
        if normalization_epsilon <= 0:
            raise ValueError('normalization_epsilon must be positive')
        self.high_frequency_bins = high_frequency_bins
        self.normalization_epsilon = normalization_epsilon
        self.context_projection = nn.Conv2d(context_channels, hidden_channels, 1)
        self.spectrum_projection = nn.Conv2d(3, hidden_channels, 1)
        self.input_activation = nn.PReLU(hidden_channels)
        self.depthwise = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=(3, 3),
            groups=hidden_channels,
        )
        self.depth_activation = nn.PReLU(hidden_channels)
        self.output_projection = nn.Conv2d(hidden_channels, 2, 1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.register_buffer(
            '_identity_real_offset',
            torch.tensor(math.atanh(0.5), dtype=torch.float32),
            persistent=False,
        )

    def forward(self, context: torch.Tensor, noisy_high_spec: torch.Tensor) -> torch.Tensor:
        if context.ndim != 4 or context.shape[1] != self.context_projection.in_channels:
            raise ValueError(
                f'Expected context shaped [batch, {self.context_projection.in_channels}, frame, frequency]'
            )
        if noisy_high_spec.ndim != 4 or noisy_high_spec.shape[1] != 2:
            raise ValueError('Expected noisy_high_spec shaped [batch, 2, frame, frequency]')
        if context.shape[0] != noisy_high_spec.shape[0] or context.shape[2] != noisy_high_spec.shape[2]:
            raise ValueError('High-frequency context and spectrum batch/frame dimensions differ')
        if noisy_high_spec.shape[-1] != self.high_frequency_bins:
            raise ValueError(
                f'Expected {self.high_frequency_bins} high-frequency bins, '
                f'got {noisy_high_spec.shape[-1]}'
            )

        autocast_context = (
            torch.autocast(device_type=context.device.type, enabled=False)
            if context.device.type in {'cpu', 'cuda'}
            else contextlib.nullcontext()
        )
        # The tiny head stays FP32 under AMP. In particular, summing the
        # identity-initialized output-bias gradient over all high-band bins can
        # overflow FP16 at GradScaler's initial 65536 scale.
        with autocast_context:
            context = _resize_frequency(context.float(), self.high_frequency_bins)
            safe_spec = noisy_high_spec.float()
            power = safe_spec.square().sum(dim=1, keepdim=True)
            frame_scale = torch.sqrt(
                power.mean(dim=-1, keepdim=True) + self.normalization_epsilon**2
            )
            frame_scale = frame_scale.clamp_min(self.normalization_epsilon).detach()
            normalized_spec = safe_spec / frame_scale
            normalized_magnitude = (
                torch.sqrt(power + self.normalization_epsilon**2)
                - self.normalization_epsilon
            ) / frame_scale
            spectrum_features = torch.cat(
                [torch.log1p(normalized_magnitude), normalized_spec],
                dim=1,
            )

            hidden = self.context_projection(context) + self.spectrum_projection(spectrum_features)
            hidden = self.input_activation(hidden)
            # Frequency padding is symmetric; time padding is left-only, so
            # this layer adds no look-ahead beyond the configured STFT window.
            hidden = F.pad(hidden, (1, 1, 2, 0))
            hidden = self.depth_activation(self.depthwise(hidden))
            raw_mask = self.output_projection(hidden)
            identity_offset = self._identity_real_offset.to(dtype=raw_mask.dtype)
            real_mask = 2.0 * torch.tanh(raw_mask[:, 0] + identity_offset)
            imag_mask = 2.0 * torch.tanh(raw_mask[:, 1])
        return torch.stack([real_mask, imag_mask], dim=1)


class GTCRN(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        erb_subband_1: int = 65,
        erb_subband_2: int = 64,
        erb_high_lim: float | None = None,
        erb_input_sample_rate: int | None = None,
        highfreq_hidden_channels: int = 16,
        normalize_input: bool = False,
        normalization_epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        # Two stride-2 encoder layers and their transposed-convolution mirrors
        # are shape-compatible with the 129-band representation used upstream.
        if erb_subband_1 + erb_subband_2 != 129:
            raise ValueError('GTCRN requires erb_subband_1 + erb_subband_2 == 129')
        if sample_rate <= 0 or n_fft <= 0:
            raise ValueError('sample_rate and n_fft must be positive')
        if normalization_epsilon <= 0:
            raise ValueError('normalization_epsilon must be positive')
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.n_frequency_bins = n_fft // 2 + 1
        self.erb_input_sample_rate = int(erb_input_sample_rate or sample_rate)
        if not 0 < self.erb_input_sample_rate <= sample_rate:
            raise ValueError('erb_input_sample_rate must be in (0, sample_rate]')
        self.erb_input_bins = n_fft // 2 + 1
        input_frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        self.low_frequency_cutoff_hz = self.erb_input_sample_rate / 2.0
        self.low_frequency_bins = int(
            np.searchsorted(input_frequencies, self.low_frequency_cutoff_hz, side='right')
        )
        self.low_frequency_bins = min(self.low_frequency_bins, self.n_frequency_bins)
        self.high_frequency_bins = self.n_frequency_bins - self.low_frequency_bins
        self.normalize_input = bool(normalize_input)
        self.normalization_epsilon = normalization_epsilon
        self.erb = ERB(
            erb_subband_1,
            erb_subband_2,
            nfft=n_fft,
            high_lim=(
                erb_high_lim
                if erb_high_lim is not None
                else self.erb_input_sample_rate / 2
            ),
            fs=self.erb_input_sample_rate,
        )
        self.sfe = SFE(3, 1)
        # number of internal feature channels used by encoder/decoder/backbone
        self.channel = 16
        if self.channel % 2 != 0:
            raise ValueError('channel must be even')
        self.encoder = Encoder(self.channel)
        self.dpgrnn1 = DPGRNN(self.channel, 33, self.channel)
        self.dpgrnn2 = DPGRNN(self.channel, 33, self.channel)
        self.decoder = Decoder(self.channel)
        self.mask = Mask()
        self.high_freq_layer = (
                HighFreqLayer(
                self.high_frequency_bins,
                context_channels=self.channel,
                hidden_channels=highfreq_hidden_channels,
                normalization_epsilon=normalization_epsilon,
            )
            if self.high_frequency_bins > 0
            else None
        )

    def norm(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Causally normalize from current/past low-band complex RMS."""

        if not self.normalize_input:
            scale = spec.new_ones((spec.shape[0], 1, 1, 1))
            return spec, scale
        # ERB isolation is strict: 8--12 kHz cannot influence the scale seen by
        # the 0--8 kHz backbone. A cumulative prefix statistic also ensures a
        # future frame never changes an already emitted mask.
        safe_low_spec = spec[:, : self.low_frequency_bins].float()
        frame_power = safe_low_spec.square().mean(dim=(1, 3), keepdim=True)
        cumulative_power = frame_power.cumsum(dim=2)
        frame_count = torch.arange(
            1,
            spec.shape[2] + 1,
            device=spec.device,
            dtype=cumulative_power.dtype,
        ).view(1, 1, -1, 1)
        scale = torch.sqrt(
            cumulative_power / frame_count
            + self.normalization_epsilon**2
        )
        scale = scale.clamp_min(self.normalization_epsilon).detach().to(dtype=spec.dtype)
        return spec / scale, scale

    @staticmethod
    def inorm(spec: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Restore the exact causal per-frame scale returned by :meth:`norm`."""

        return spec * scale

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        if spec.ndim != 4 or spec.shape[-1] != 2:
            raise ValueError('Expected spec shaped [batch, frequency, frame, 2]')
        if spec.shape[1] != self.n_frequency_bins:
            raise ValueError(
                f'Expected {self.n_frequency_bins} one-sided FFT bins, got {spec.shape[1]}'
            )

        # If an odd number of frames, pad the last frame so pairs are complete.
        orig_frames = spec.shape[2]
        padded = False
        if orig_frames % 2 == 1:
            spec = torch.cat([spec, spec[..., -1:, :]], dim=2)
            padded = True

        # normalized_spec, inverse_scale = self.norm(spec)
        
        spec = spec.permute(0, 3, 2, 1).contiguous()
        high_spec_ref = spec[..., self.low_frequency_bins :] # B, C, T, F
        B, C, T, F = spec.shape
        spec_odd = spec[..., 1::2, :]
        spec_even = spec[..., 0::2, :]
        spec_odd_real = spec_odd[:, 0].permute(0, 2, 1)
        spec_odd_imag = spec_odd[:, 1].permute(0, 2, 1)
        spec_even_real = spec_even[:, 0].permute(0, 2, 1)
        spec_even_imag = spec_even[:, 1].permute(0, 2, 1)
        spec_odd_mag = torch.sqrt(spec_odd_real.square() + spec_odd_imag.square() + 1e-12)
        spec_even_mag = torch.sqrt(spec_even_real.square() + spec_even_imag.square() + 1e-12)
        feat = torch.stack([spec_odd_mag, spec_odd_real, spec_odd_imag, spec_even_mag, spec_even_real, spec_even_imag], dim=1)

        # Split into even/odd frames *before* frequency resizing so each
        # paired timestep carries both frames' features. This turns the
        # per-frame 3-channel `feat` into a 6-channel paired-feature tensor.
        high_spec_mag = spec_even_mag[..., self.low_frequency_bins :]
        feat = feat[..., : self.low_frequency_bins]

        # A 24 kHz spectrum contributes only its 0--8 kHz bins. They are
        # interpolated onto the stock 16 kHz/257-bin grid so the official
        # 65+64 ERB topology and all neural-layer tensor widths are preserved.
        # Resize frequency on the paired features and apply the ERB mapping.
        feat = self.erb.bm(feat)

        # Apply SFE and downstream network on paired frames.
        feat = self.sfe(feat)
        feat, en_outs = self.encoder(feat)
        feat = self.dpgrnn1(feat)
        feat = self.dpgrnn2(feat)
        mask_feat = self.decoder(feat, en_outs)
        low_mask = self.erb.bs(mask_feat)
        # Expand paired masks back to per-frame masks by repeating each pair
        # prediction for the two original frames.
        # low_mask_paired = _resize_frequency(self.erb.bs(mask_feat), self.low_frequency_bins)
        low_mask = low_mask.repeat_interleave(repeat=2, dim=2)[:, :, :orig_frames, :]
        # Ensure low_spec_ref matches padded frames (it was created from padded spec)
        enhanced_parts = self.mask(low_mask, spec[:, :, :orig_frames, :].permute(0, 3, 2, 1))

        if self.high_freq_layer is not None:
            # Repeat decoder context to match original per-frame temporal rate.
            spec_high = enhanced_parts[:, :, :2, :]
            spec_high_mag = torch.norm(spec_high, dim=1, keepdim=True)
            # high_context_expanded = high_context.repeat_interleave(2, dim=2)
            high_mask = self.high_freq_layer(spec_high_mag, high_spec_mag)
            high_mask = high_mask.repeat_interleave(repeat=2, dim=2)[:, :, :orig_frames, :] # B, 2, T, F
            high_spec_enhanced = high_spec_ref.permute(0, 3, 2, 1) * high_mask
            enhanced_parts = torch.cat([enhanced_parts, high_spec_enhanced], dim=-1)

        # normalized_enhanced = torch.cat(enhanced_parts, dim=-1).permute(0, 3, 2, 1)
        # enhanced = self.inorm(normalized_enhanced, inverse_scale)

        # If we padded an extra frame, remove it to restore original length.
        if padded:
            enhanced = enhanced[:, :, :orig_frames, :]
        return enhanced
