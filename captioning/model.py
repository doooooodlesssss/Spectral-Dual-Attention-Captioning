"""The captioner. Three versions share everything except the frequency steps.

plain: dual attention -> fusion on the grid                        -> pooling -> GRU
fft:   dual attention -> fusion on the grid            -> FFT layer -> pooling -> GRU
full:  dual attention -> fusion on DCT coefficients    -> FFT layer -> pooling -> GRU
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from . import config as C

PAD, START, END, UNK = 0, 1, 2, 3


def dct_matrix(n: int = C.GRID) -> torch.Tensor:
    """Orthonormal DCT-II matrix: D @ x transforms, D.T @ y inverts."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None]
    d = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2 / n)
    d[0] /= math.sqrt(2)
    return d.float()


def cover_mask(objects: torch.Tensor) -> torch.Tensor:
    """(B, K, 6) object rows -> (B, K, 100): 1 where a grid cell touches the box."""
    cx, cy, w, h, conf = objects[..., :5].unbind(-1)
    edges = torch.arange(C.GRID, device=objects.device) / C.GRID

    def touches(centre, size):
        low = (centre - size / 2).clamp(0, 1 - 1e-4)[..., None]
        high = (centre + size / 2).clamp(1e-4, 1)[..., None]
        return (edges < high) & (edges + 1 / C.GRID > low)

    mask = touches(cy, h)[..., :, None] & touches(cx, w)[..., None, :]
    return (mask & (conf > 0)[..., None, None]).flatten(-2).float()


class Attention(nn.Module):
    """Bahdanau attention: v . tanh(W_f f + W_h h)."""

    def __init__(self, dim=C.DIM, hidden=C.HIDDEN):
        super().__init__()
        self.features = nn.Linear(dim, dim)
        self.state = nn.Linear(hidden, dim, bias=False)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, features, state, mask=None, projected=None):
        if projected is None:
            projected = self.features(features)
        e = self.score(torch.tanh(projected + self.state(state)[:, None])).squeeze(-1)
        if mask is None:
            return e.softmax(-1)
        # photos with no detected object get all-zero weights
        a = e.masked_fill(~mask, -1e9).softmax(-1)
        return a * mask


class FFTLayer(nn.Module):
    """2D FFT over the grid, one learned complex weight per frequency and channel."""

    def __init__(self, dim=C.DIM):
        super().__init__()
        weight = torch.zeros(C.GRID, C.GRID // 2 + 1, dim, 2)
        weight[..., 0] = 1  # starts as "change nothing"
        self.weight = nn.Parameter(weight)

    def forward(self, grid):  # (B, 100, D)
        x = grid.reshape(-1, C.GRID, C.GRID, grid.shape[-1])
        x = torch.fft.rfft2(x, dim=(1, 2)) * torch.view_as_complex(self.weight)
        return torch.fft.irfft2(x, s=(C.GRID, C.GRID), dim=(1, 2)).reshape(grid.shape)


class DCTFusion(nn.Module):
    """scene + scene * object on DCT coefficients, keeping only the lowest ones.

    Coefficients are scaled so the lowest one is the grid mean. On grids with a
    single value everywhere, this gives exactly the same answer as plain fusion.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("dct", dct_matrix(), persistent=False)

    def forward(self, scene, objects, keep_ratio):
        k = C.kept_frequencies(keep_ratio)
        d = self.dct[:k]

        def forward_dct(x):
            x = x.reshape(-1, C.GRID, C.GRID, x.shape[-1])
            return torch.einsum("ui,vj,bijd->buvd", d, d, x) / C.GRID

        s = forward_dct(scene)
        fused = s + s * forward_dct(objects)
        return torch.einsum("ui,vj,buvd->bijd", d, d, fused).reshape(scene.shape) * C.GRID


class Captioner(nn.Module):
    def __init__(self, vocab_size: int, version: str = "full"):
        super().__init__()
        if version not in C.VERSIONS:
            raise ValueError(f"unknown version {version}")
        self.version = version
        self.keep = C.KEEP_RATIO
        self.scene_in = nn.Linear(C.PCA_DIM, C.DIM)
        self.object_in = nn.Linear(C.OBJECT_DIM - 1, C.DIM)
        self.class_in = nn.Embedding(C.NUM_CLASSES, C.DIM)
        self.scene_attention = Attention()
        self.object_attention = Attention()
        self.pool_attention = Attention()
        self.embed = nn.Embedding(vocab_size, C.DIM, padding_idx=PAD)
        self.first_state = nn.Linear(C.DIM, C.HIDDEN)
        self.gru = nn.GRUCell(2 * C.DIM, C.HIDDEN)
        self.dropout = nn.Dropout(C.DROPOUT)
        self.out = nn.Linear(C.HIDDEN + C.DIM, vocab_size)
        # Frequency parts come last and use no random numbers, so for a given
        # seed the shared layers start identical in all three versions.
        self.dct_fusion = DCTFusion() if version == "full" else None
        self.fft = FFTLayer() if version != "plain" else None

    def encode(self, scene, objects):
        s = self.scene_in(scene)
        o = self.object_in(objects[..., :5]) + self.class_in(objects[..., 5].long())
        photo = {
            "scene": s, "scene_proj": self.scene_attention.features(s),
            "objects": o, "object_proj": self.object_attention.features(o),
            "present": objects[..., 4] > 0, "cover": cover_mask(objects),
        }
        return photo, torch.tanh(self.first_state(s.mean(1)))

    def look(self, photo, state):
        """One glance at the photo: returns the context vector and pooling weights."""
        a = self.scene_attention(photo["scene"], state, projected=photo["scene_proj"])
        b = self.object_attention(photo["objects"], state, photo["present"],
                                  photo["object_proj"])
        # x100 so that even attention leaves the scene grid unchanged
        scene = photo["scene"] * a[..., None] * C.GRID ** 2
        painted = torch.einsum("bk,bkc,bkd->bcd", b, photo["cover"], photo["objects"])
        if self.dct_fusion is not None:
            grid = self.dct_fusion(scene, painted, self.keep)
        else:
            grid = scene + scene * painted
        if self.fft is not None:
            grid = self.fft(grid)
        p = self.pool_attention(grid, state)
        return torch.einsum("bc,bcd->bd", p, grid), p

    def step(self, photo, state, word):
        context, weights = self.look(photo, state)
        state = self.gru(torch.cat([self.dropout(self.embed(word)), context], -1), state)
        logits = self.out(self.dropout(torch.cat([state, context], -1)))
        return logits, state, weights

    def forward(self, scene, objects, words):
        """Teacher forcing. words is (B, T) with start and end; returns (B, T-1, V)."""
        photo, state = self.encode(scene, objects)
        logits = []
        for t in range(words.shape[1] - 1):
            out, state, _ = self.step(photo, state, words[:, t])
            logits.append(out)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def caption(self, scene, objects, width=C.BEAM_WIDTH, max_words=C.MAX_WORDS):
        """Beam search. Returns one list of word ids per photo."""
        self.eval()
        n, device = len(scene), scene.device
        photo, state = self.encode(scene, objects)
        photo = {k: v.repeat_interleave(width, 0) for k, v in photo.items()}
        state = state.repeat_interleave(width, 0)
        seqs = torch.full((n * width, 1), START, device=device)
        scores = torch.full((n, width), -1e9, device=device)
        scores[:, 0] = 0  # all beams start the same, so only the first may branch
        done = torch.zeros(n * width, dtype=torch.bool, device=device)
        offset = torch.arange(n, device=device)[:, None] * width
        for _ in range(max_words):
            logits, state, _ = self.step(photo, state, seqs[:, -1])
            logits[:, [PAD, START, UNK]] = -1e9
            logp = F.log_softmax(logits, -1)
            logp[done] = -1e9
            logp[done, PAD] = 0
            vocab = logp.shape[-1]
            total = scores[..., None] + logp.view(n, width, vocab)
            scores, pick = total.view(n, -1).topk(width)
            beam = (offset + pick // vocab).flatten()
            word = (pick % vocab).flatten()
            seqs = torch.cat([seqs[beam], word[:, None]], 1)
            state, done = state[beam], done[beam] | (word == END)
            if done.all():
                break
        lengths = ((seqs != PAD) & (seqs != START)).sum(1).view(n, width)
        best = (scores / lengths.clamp(min=1)).argmax(1) + offset[:, 0]
        return [[w for w in row if w not in (PAD, START, END)] for row in seqs[best].tolist()]
