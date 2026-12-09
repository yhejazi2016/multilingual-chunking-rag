"""Dense encoder (BGE-M3 by default) with standard and late-chunking modes.

* ``encode``      - independent embedding of each text, using the model's own
                    pooling (CLS for BGE-M3), L2-normalised.
* ``encode_late`` - run the whole article through the model (up to
                    ``max_length`` tokens per window) and mean-pool the
                    contextual token states that fall inside each chunk span.

Articles longer than one window are covered by overlapping windows; each token
takes its state from the window in which it is furthest from an edge, so every
token sees as much context as the window allows.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class DenseEncoder:
    def __init__(self, name_or_path: str, pooling: str = "cls", device: str | None = None,
                 max_length: int = 512, late_max_length: int = 8192, late_window_overlap: int = 512,
                 batch_size: int = 16, fp16: bool | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path).to(self.device).eval()
        use_fp16 = (self.device == "cuda") if fp16 is None else fp16
        if use_fp16:
            self.model.half()
        self.pooling = pooling
        self.max_length = max_length
        self.late_max_length = late_max_length
        self.late_window_overlap = late_window_overlap
        self.batch_size = batch_size

    # ------------------------------------------------------------------ standard
    @torch.inference_mode()
    def encode(self, texts: list[str], max_length: int | None = None, show_progress: bool = False,
               pooling: str | None = None) -> np.ndarray:
        max_length = max_length or self.max_length
        pooling = pooling or self.pooling
        order = np.argsort([-len(t) for t in texts])  # length-sorted batches = less padding
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        it = range(0, len(texts), self.batch_size)
        if show_progress:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="encode", leave=False)
        for b in it:
            idx = order[b:b + self.batch_size]
            enc = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                 max_length=max_length, return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state
            if pooling == "cls":
                v = h[:, 0]
            elif pooling == "mean":
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            else:
                raise ValueError(pooling)
            v = torch.nn.functional.normalize(v.float(), dim=-1)
            out[idx] = v.cpu().numpy()
        return out

    # ---------------------------------------------------------------------- late
    @torch.inference_mode()
    def token_states(self, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Contextual states for every non-special token of ``text`` and their char offsets."""
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        n = len(ids)
        inner = self.late_max_length - 2  # room for <s> and </s>
        hidden = self.model.config.hidden_size
        states = torch.zeros((n, hidden), dtype=torch.float32)
        best = torch.full((n,), -1, dtype=torch.long)  # distance to nearest window edge
        step = max(1, inner - self.late_window_overlap)
        starts = list(range(0, max(1, n - inner) + 1, step))
        if starts[-1] + inner < n:
            starts.append(n - inner)
        cls_id, sep_id = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        for s in starts:
            e = min(n, s + inner)
            window = [cls_id] + ids[s:e] + [sep_id]
            x = torch.tensor([window], device=self.device)
            h = self.model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0, 1:-1].float().cpu()
            pos = torch.arange(s, e)
            big = torch.full_like(pos, 10**9)
            # context available on each side inside this window; article boundaries are not window edges
            left = pos - s if s > 0 else big
            right = (e - 1) - pos if e < n else big
            dist = torch.minimum(left, right)
            take = dist > best[s:e]
            states[s:e][take] = h[take]
            best[s:e] = torch.where(take, dist, best[s:e])
        return states, [tuple(o) for o in offs]

    def encode_late(self, text: str, spans: list[tuple[int, int]]) -> np.ndarray:
        """One embedding per span by mean-pooling contextual token states inside the span."""
        states, offs = self.token_states(text)
        starts = np.array([o[0] for o in offs])
        ends = np.array([o[1] for o in offs])
        out = np.zeros((len(spans), states.shape[1]), dtype=np.float32)
        for k, (s, e) in enumerate(spans):
            mask = (starts < e) & (ends > s) & (ends > starts)
            if not mask.any():
                raise ValueError(f"span {(s, e)} covers no tokens")
            v = states[torch.from_numpy(mask)].mean(0)
            out[k] = (v / v.norm().clamp(min=1e-12)).numpy()
        return out
