"""
Production single-stream and multi-stream batched audio runtime for FastDPDFNet.

Runtime dependencies: ONLY `numpy` and `onnxruntime` (no PyTorch, SciPy, or onnx protobuf needed).
Each active audio stream holds an independent `StreamState` (~150 KB) so streams can dynamically
join or leave any batch step without cross-talk or re-initialization.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import onnxruntime as ort

from .dsp import HalfBand2xResampler, make_vorbis_window


@dataclass
class StreamState:
    """Isolated per-stream recurrent & STFT state (~150 KB) for dynamic multi-stream batching."""

    erb_st: np.ndarray        # [32]
    spec_st: np.ndarray       # [96]
    stft_tail: np.ndarray     # [160]
    ola_tail: np.ndarray      # [160]
    erb_c0_buf: np.ndarray    # [1, 2, 32]
    df_c0_buf: np.ndarray     # [2, 2, 96]
    h_enc: np.ndarray         # [1, 256]
    h_erb: np.ndarray         # [2, 256]
    h_df: np.ndarray          # [2, 256]
    df_convp_buf: np.ndarray  # [64, 4, 96]
    mask_spec_buf: np.ndarray # [2, 161, 2]
    coefs_buf: np.ndarray     # [2, 96, 5, 2]
    df_spec_buf: np.ndarray   # [4, 161, 2]
    resampler: HalfBand2xResampler


class FastDPDFNet:
    """
    High-throughput CPU denoiser supporting:
      - `enhance(audio, sample_rate=16000)` for offline files/utterances (8 kHz or 16 kHz)
      - `process_chunk(audio, state, sample_rate=16000)` for single-stream real-time audio
      - `process_batch(chunks, states, sample_rate=16000)` for dynamic multi-stream batching
    """

    def __init__(self, model_path: str | Path, intra_op_threads: int = 1):
        self.model_path = Path(model_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_op_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.model_path), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.in_names = [i.name for i in self.sess.get_inputs()]

        meta = self.sess.get_modelmeta().custom_metadata_map
        if meta.get("fast_dpdfnet_format") != "seq_bt_v1":
            raise ValueError(
                f"{self.model_path} is not a seq_bt_v1 model. Export one first via "
                "`export_batched_baseline()` or `fast-dpdfnet optimize --mode bt`."
            )

        fixed_t_str = meta.get("fast_dpdfnet_fixed_t", "")
        self.fixed_t: int | None = int(fixed_t_str) if fixed_t_str else None
        self.sample_rate = 16000
        self.hop_length = 160
        self.n_fft = 320

        erb_bytes = base64.b64decode(meta["erb_fb_f32_b64"])
        self.erb_fb = np.frombuffer(erb_bytes, dtype="<f4").reshape(161, 32).astype(np.float32)
        self.erb_init = np.array([float(x) for x in meta["erb_norm_init"].split(",")], dtype=np.float32)
        self.spec_init = np.array([float(x) for x in meta["spec_norm_init"].split(",")], dtype=np.float32)
        self.vorbis_win = make_vorbis_window(320)

    def create_stream(self) -> StreamState:
        """Create a fresh, isolated per-stream state."""
        return StreamState(
            erb_st=self.erb_init.copy(),
            spec_st=self.spec_init.copy(),
            stft_tail=np.zeros((160,), dtype=np.float32),
            ola_tail=np.zeros((160,), dtype=np.float32),
            erb_c0_buf=np.zeros((1, 2, 32), dtype=np.float32),
            df_c0_buf=np.zeros((2, 2, 96), dtype=np.float32),
            h_enc=np.zeros((1, 256), dtype=np.float32),
            h_erb=np.zeros((2, 256), dtype=np.float32),
            h_df=np.zeros((2, 256), dtype=np.float32),
            df_convp_buf=np.zeros((64, 4, 96), dtype=np.float32),
            mask_spec_buf=np.zeros((2, 161, 2), dtype=np.float32),
            coefs_buf=np.zeros((2, 96, 5, 2), dtype=np.float32),
            df_spec_buf=np.zeros((4, 161, 2), dtype=np.float32),
            resampler=HalfBand2xResampler(batch_size=1),
        )

    def process_chunk(
        self,
        chunk: np.ndarray,
        state: StreamState,
        sample_rate: int = 16000,
        output_sample_rate: int | None = None,
    ) -> np.ndarray:
        """Process one audio chunk for a single stream (`chunk` length must be a multiple of 10ms)."""
        out_batch = self.process_batch(
            chunk[None, :], [state], sample_rate=sample_rate, output_sample_rate=output_sample_rate
        )
        return out_batch[0]

    def process_batch(
        self,
        chunks: np.ndarray | list[np.ndarray],
        states: list[StreamState],
        sample_rate: int = 16000,
        output_sample_rate: int | None = None,
    ) -> np.ndarray:
        """
        Process a dynamic batch of B concurrent audio streams in a single SIMD ONNX pass.

        Args:
            chunks: [B, N] float32 array (or list of B 1D arrays) in [-1, 1], where N is a multiple
                    of 10ms (`80` samples at 8 kHz or `160` samples at 16 kHz).
            states: List of B `StreamState` instances (mutated in-place with updated states).
            sample_rate: Input sample rate (`8000` or `16000`).
            output_sample_rate: Desired output rate (defaults to `sample_rate`).
        """
        if sample_rate not in (8000, 16000):
            raise ValueError(f"Unsupported sample_rate={sample_rate}; expected 8000 or 16000.")
        out_sr = sample_rate if output_sample_rate is None else output_sample_rate
        if out_sr not in (8000, 16000):
            raise ValueError(f"Unsupported output_sample_rate={out_sr}; expected 8000 or 16000.")

        x = np.asarray(chunks, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        B = x.shape[0]
        if len(states) != B:
            raise ValueError(f"Expected {B} StreamState objects, got {len(states)}.")

        if sample_rate == 8000:
            if x.shape[1] % 80 != 0:
                raise ValueError(f"8 kHz chunk length ({x.shape[1]}) must be a multiple of 80 samples (10ms).")
            pcm16k = np.concatenate(
                [states[b].resampler.upsample_8k_to_16k(x[b : b + 1]) for b in range(B)], axis=0
            )
        else:
            if x.shape[1] % 160 != 0:
                raise ValueError(f"16 kHz chunk length ({x.shape[1]}) must be a multiple of 160 samples (10ms).")
            pcm16k = x

        total_T = pcm16k.shape[1] // 160
        step_T = self.fixed_t if self.fixed_t is not None else total_T
        if total_T % step_T != 0:
            raise ValueError(
                f"Model requires chunks in multiples of {step_T * 10}ms (T={step_T}), got T={total_T}."
            )

        out16k_parts = []
        for pos in range(0, total_T, step_T):
            sub_pcm = pcm16k[:, pos * 160 : (pos + step_T) * 160]
            out16k_parts.append(self._step_16k_batch(sub_pcm, states))
        out16k = np.concatenate(out16k_parts, axis=1) if len(out16k_parts) > 1 else out16k_parts[0]

        if out_sr == 8000:
            return np.concatenate(
                [states[b].resampler.downsample_16k_to_8k(out16k[b : b + 1]) for b in range(B)], axis=0
            )
        return out16k

    def _step_16k_batch(self, pcm16k_bt: np.ndarray, states: list[StreamState]) -> np.ndarray:
        B = pcm16k_bt.shape[0]
        T = pcm16k_bt.shape[1] // 160

        stft_tails = np.stack([s.stft_tail for s in states], axis=0)
        buf = np.concatenate([stft_tails, pcm16k_bt], axis=1)
        for b in range(B):
            states[b].stft_tail = pcm16k_bt[b, -160:].copy()

        strides = (buf.strides[0], 160 * buf.strides[1], buf.strides[1])
        frames = np.lib.stride_tricks.as_strided(buf, shape=(B, T, 320), strides=strides) * self.vorbis_win
        fft_c = np.fft.rfft(frames, n=320, axis=-1)
        spec_bt = np.stack([fft_c.real.astype(np.float32), fft_c.imag.astype(np.float32)], axis=-1)

        spec_sc = spec_bt * np.float32(0.003125)
        pwr = np.sum(spec_sc * spec_sc, axis=-1)
        erb_raw = np.log(pwr @ self.erb_fb + np.float32(1e-10)) * np.float32(10.0 / 2.3025851249694824)
        mag_low = np.sqrt(pwr[:, :, :96])

        erb_st = np.stack([s.erb_st for s in states], axis=0)
        spec_st = np.stack([s.spec_st for s in states], axis=0)
        erb_norm_out = np.empty_like(erb_raw)
        spec_div = np.empty_like(mag_low)
        a = np.float32(0.9800000190734863)
        one_minus_a = np.float32(0.019999999552965164)

        for t in range(T):
            erb_st = erb_st * a + erb_raw[:, t] * one_minus_a
            erb_norm_out[:, t] = (erb_raw[:, t] - erb_st) * np.float32(0.025)
            spec_st = spec_st * a + mag_low[:, t] * one_minus_a
            spec_div[:, t] = np.float32(1.0) / np.sqrt(spec_st + np.float32(1e-12))

        for b in range(B):
            states[b].erb_st = erb_st[b]
            states[b].spec_st = spec_st[b]

        erb_feat = erb_norm_out[:, None, :, :]
        spec_feat = np.transpose(spec_sc[:, :, :96, :] * spec_div[..., None], (0, 3, 1, 2))

        feeds = {
            "erb_feat": erb_feat,
            "spec_feat": spec_feat,
            "spec_scaled": spec_sc,
            "erb_c0_buf": np.stack([s.erb_c0_buf for s in states], axis=0),
            "df_c0_buf": np.stack([s.df_c0_buf for s in states], axis=0),
            "h_enc": np.stack([s.h_enc for s in states], axis=1),
            "h_erb": np.stack([s.h_erb for s in states], axis=1),
            "h_df": np.stack([s.h_df for s in states], axis=1),
            "df_convp_buf": np.stack([s.df_convp_buf for s in states], axis=0),
            "mask_spec_buf": np.stack([s.mask_spec_buf for s in states], axis=0),
            "coefs_buf": np.stack([s.coefs_buf for s in states], axis=0),
            "df_spec_buf": np.stack([s.df_spec_buf for s in states], axis=0),
        }

        res = self.sess.run(None, feeds)
        spec_e = res[0]
        for b in range(B):
            states[b].erb_c0_buf = res[1][b]
            states[b].df_c0_buf = res[2][b]
            states[b].h_enc = res[3][:, b, :]
            states[b].h_erb = res[4][:, b, :]
            states[b].h_df = res[5][:, b, :]
            states[b].df_convp_buf = res[6][b]
            states[b].mask_spec_buf = res[7][b]
            states[b].coefs_buf = res[8][b]
            states[b].df_spec_buf = res[9][b]

        c_out = spec_e[..., 0] + 1j * spec_e[..., 1]
        td = np.fft.irfft(c_out, n=320, axis=-1).astype(np.float32) * self.vorbis_win
        out_pcm = np.zeros((B, (T + 1) * 160), dtype=np.float32)
        for b in range(B):
            out_pcm[b, :160] = states[b].ola_tail
        for t in range(T):
            out_pcm[:, t * 160 : t * 160 + 320] += td[:, t, :]
        for b in range(B):
            states[b].ola_tail = out_pcm[b, T * 160 :].copy()
        return out_pcm[:, : T * 160]

    def enhance(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        output_sample_rate: int | None = None,
    ) -> np.ndarray:
        """Denoise an entire 1D audio array (8 kHz or 16 kHz) with exact lookahead delay compensation."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        out_sr = sample_rate if output_sample_rate is None else output_sample_rate
        state = self.create_stream()

        if sample_rate == 8000:
            # Pad trailing samples to capture half-band filter group delay (7 samples @ 8k)
            pad8k = np.pad(x, (0, 16), mode="constant")
            rem = len(pad8k) % 80
            if rem:
                pad8k = np.pad(pad8k, (0, 80 - rem))
            pcm16k = state.resampler.upsample_8k_to_16k(pad8k[None, :])[0][14 : 14 + len(x) * 2]
        elif sample_rate == 16000:
            pcm16k = x
        else:
            raise ValueError(f"Unsupported sample_rate={sample_rate}; expected 8000 or 16000.")

        orig_16k_len = len(pcm16k)
        step_T = self.fixed_t if self.fixed_t is not None else max(1, (orig_16k_len + 640) // 160)
        step_T = min(step_T, 1875)
        padded = np.pad(pcm16k, (160, 480 + step_T * 160), mode="reflect")
        n_frames = ((len(padded) - 160) // (step_T * 160)) * step_T
        state.stft_tail = padded[:160].copy()
        stream_in = padded[160 : 160 + n_frames * 160][None, :]

        outs = []
        for pos in range(0, n_frames, step_T):
            outs.append(self._step_16k_batch(stream_in[:, pos * 160 : (pos + step_T) * 160], [state]))
        clean16k = np.concatenate(outs, axis=1)[0][320 : 320 + orig_16k_len]

        if out_sr == 8000:
            pad_dn = np.pad(clean16k, (0, 32), mode="constant")
            if len(pad_dn) % 2:
                pad_dn = np.pad(pad_dn, (0, 1))
            dn = state.resampler.downsample_16k_to_8k(pad_dn[None, :])[0]
            return dn[15 : 15 + len(x)]
        return clean16k
