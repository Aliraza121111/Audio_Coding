# -*- coding: utf-8 -*-

import torch
from encodec import EncodecModel
from encodec.utils import convert_audio


class AcousticEncoder:
    def __init__(self, device="cpu", compression_rate=6.0):
        # FORCE CPU
        self.device = "cpu"

        self.model = EncodecModel.encodec_model_24khz()
        self.model.set_target_bandwidth(compression_rate)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def forward(self, audio_np, sr=16000):
        # audio_np: float32 mono (N,) in [-1,1]
        x = torch.from_numpy(audio_np).unsqueeze(0).unsqueeze(0)  # CPU
        x = convert_audio(x, sr, 24000, 1)  # CPU resample
        x = x.to(self.device)  # stays CPU
        return self.model.encode(x)


class AcousticDecoder:
    def __init__(self, device="cpu", compression_rate=6.0):
        # FORCE CPU
        self.device = "cpu"

        self.model = EncodecModel.encodec_model_24khz()
        self.model.set_target_bandwidth(compression_rate)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def forward(self, latent_repr, sr_out=16000):
        """
        latent_repr: Encodec encoded frames
        Returns: audio tensor (CPU) resampled to sr_out (default 16k), shape [B,C,T]
        """
        # decode() requires len(encoded_frames) == 1
        if isinstance(latent_repr, list) and len(latent_repr) > 1:
            parts = []
            for fr in latent_repr:
                a24 = self.model.decode([fr])  # one frame at a time
                parts.append(a24)
            audio24 = torch.cat(parts, dim=-1)
        else:
            audio24 = self.model.decode(latent_repr)

        # Always resample on CPU
        if sr_out != 24000:
            audio = convert_audio(audio24, 24000, sr_out, 1)
            return audio
        return audio24
