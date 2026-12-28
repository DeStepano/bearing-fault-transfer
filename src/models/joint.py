"""Evaluation form of ResidualChannelMantis, with strict checkpoint loading."""
from pathlib import Path
import sys

import torch
from torch import nn

from .team import load_plus, features_plus, scaled
from .spectral import SpectralAdapter


class ResidualHead(nn.Module):
    """Match the parameter layout and eval path of mantis_ctf.ipynb cell 15."""

    def __init__(self, channels, classes, dim=512):
        super().__init__()
        self.base_classifier = nn.Linear(channels*dim, classes)
        self.projection = nn.Linear(dim,32)
        self.channel_embedding = nn.Parameter(torch.zeros(1,channels,32))
        layer = nn.TransformerEncoderLayer(32,4,64,dropout=.3,activation="gelu",batch_first=True)
        self.channel_encoder = nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.fc_out = nn.Linear(channels*32, classes)

    def forward(self, x, mask):
        if mask.dtype!=torch.bool or mask.shape!=x.shape[:2] or not mask.any(1).all():
            raise ValueError("Invalid sensor mask")
        x = x.masked_fill(~mask[...,None],0)
        base = self.base_classifier(x.flatten(1))
        h = self.channel_encoder(self.projection(x)+self.channel_embedding,src_key_padding_mask=~mask)
        return base + self.fc_out(h.masked_fill(~mask[...,None],0).flatten(1))


class JointPredictor(nn.Module):
    def __init__(self, corpus, seed=42):
        super().__init__()
        if corpus not in ("Paderborn","CWRU"):
            raise ValueError(corpus)
        self.channels,k = (3,4) if corpus=="Paderborn" else (1,3)
        sys.path.insert(0,str(next(Path("outputs/deps").glob("mantis*.whl"))))
        self.enc = load_plus(Path("outputs/team-input/plus-model.safetensors"),"cpu")
        state = torch.load(f"outputs/team/{corpus.lower()}_joint_{seed}.pt",weights_only=True,map_location="cpu")
        self.head = ResidualHead(self.channels,k)
        self.head.load_state_dict(state["model"])
        self.adapter = SpectralAdapter()
        self.adapter.load_state_dict(state["adapter"])
        for key in ("mean","std","zm","zs"):
            self.register_buffer(key,state[key])
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x, mask, baseline=False):
        if x.ndim!=3 or x.shape[1:]!=(self.channels,512) or not len(x):
            raise ValueError("Bad input dimensions")
        x = x.masked_fill(~mask[...,None],0)
        x = (x-self.mean)/(self.std+1e-8)
        adapter = None if baseline else self.adapter
        z = torch.cat([features_plus(self.enc,b,adapter)[0] for b in x.split(64)])
        z = scaled(z,self.zm,self.zs)
        if baseline:
            if not mask.any(1).all():
                raise ValueError("No available channels")
            return self.head.base_classifier(z.masked_fill(~mask[...,None],0).flatten(1))
        return self.head(z,mask)

    def predict_record(self,x,mask,baseline=False):
        return self(x,mask,baseline=baseline).softmax(1).mean(0)
