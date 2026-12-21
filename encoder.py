"""Предобученные блоки PE-AV Small без неиспользуемой текстовой ветви."""
from pathlib import Path
from hashlib import file_digest
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from safetensors import safe_open
from transformers import PeAudioVideoConfig
from transformers.models.pe_audio_video.modeling_pe_audio_video import (
    PeAudioVideoEncoder, PeAudioVideoContrastiveHead
)

MODEL = "facebook/pe-av-small"
REVISION = "dd050762bb9704ae9cd996ca45532a98f81d817e"
CHECKSUM = "a8fc31329df9fab7fb3467873d4e8e40df40a486d9e6645feb9de6fa5c7b75d9"


def model_path(local=None):
    if local:
        return Path(local)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODEL, revision=REVISION,
                                  allow_patterns=["config.json", "model.safetensors"]))


class PEAV(nn.Module):
    """Тот же путь, что get_audio_video_embeds с обеими отдельными проекциями."""

    def __init__(self, local=None):
        super().__init__()
        root = model_path(local)
        with (root / "model.safetensors").open("rb") as f:
            if file_digest(f, 'sha256').hexdigest() != CHECKSUM:
                raise ValueError("Ожидались исходные веса facebook/pe-av-small указанной ревизии")
        config = PeAudioVideoConfig.from_pretrained(root, local_files_only=True)
        av = config.audio_video_config
        size = config.text_config.hidden_size
        self.encoder = PeAudioVideoEncoder(av)
        self.joint = PeAudioVideoContrastiveHead(av.hidden_size, size)
        self.audio = PeAudioVideoContrastiveHead(av.audio_config.hidden_size, size)
        self.video = PeAudioVideoContrastiveHead(av.video_config.hidden_size, size)
        # В файле общие веса хранятся по одному разу, под именами отдельных ветвей.
        aliases = {
            "audio_model.audio_encoder.": "encoder.embedder.audio_encoder.",
            "video_model.video_encoder.": "encoder.embedder.video_encoder.",
            "audio_video_encoder.": "encoder.",
            "audio_video_head.": "joint.",
            "audio_model.audio_head.": "audio.",
            "video_model.video_head.": "video.",
        }
        tensors = {}
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as f:
            for name in f.keys():
                for source, target in aliases.items():
                    if name.startswith(source):
                        tensors[target + name[len(source):]] = f.get_tensor(name)
                        break
        self.load_state_dict(tensors, strict=True)
        self.requires_grad_(False)
        self.eval()

    @torch.inference_mode()
    def forward(self, frames, sound):
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0).float()
        x = x.div(255).sub(0.5).div(0.5)
        signal = torch.from_numpy(sound).reshape(1, 1, -1).float()
        out = self.encoder(input_values=signal, pixel_values_videos=x)
        vectors = {
            "joint": self.joint(out.pooler_output),
            "audio": self.audio(out.audio_model_output.pooler_output),
            "video": self.video(out.video_model_output.pooler_output),
        }
        features = {}
        for key, vec in vectors.items():
            value = normalize(vec, dim=-1)[0].cpu().numpy()
            if not np.isfinite(value).all() or abs(np.linalg.norm(value) - 1) > 1e-5:
                raise ValueError(f"Ошибка нормировки {key}")
            features[key] = value
        return features
