import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TrainConfig


class MLPClassifier(nn.Module):
    """Multi-task binary classifier on pooled vector h in R^D."""
    def __init__(self, d_model: int, hidden: int = 128,
                 num_layers: int = 2, dropout: float = 0.0,
                 out_dim: int = 1):
        super().__init__()
        layers: List[nn.Module] = []
        dim = d_model
        for _ in range(max(1, num_layers) - 1):
            layers.append(nn.Linear(dim, hidden))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            dim = hidden
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)
        self.out_dim = out_dim

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y = self.net(h)  # (B,out_dim)
        if self.out_dim == 1 and y.ndim == 2:
            y = y[:, 0]
        return y

    @torch.no_grad()
    def attribute_feature_scores(self) -> Optional[np.ndarray]:
        first_linear = None
        for m in self.net:
            if isinstance(m, nn.Linear):
                first_linear = m
                break
        if first_linear is None:
            return None
        w = first_linear.weight.detach().abs().mean(dim=0)  # (D,)
        w = w / w.sum().clamp(min=1e-9)
        return w.cpu().numpy()


class ProteinBackbone(nn.Module):
    """
    Uses protein-capable transformer backbones (ESM2 / ProtBERT / ProtT5 / BERT / RoBERTa)
    and returns token hidden states plus a valid-token mask.
    """
    def __init__(
        self,
        model_name: str,
        backend: str = "hf",
        arch: str = "auto",
        max_len: int = 512,
        fp16: bool = False,
        use_input_embedding_only: bool = False,
        train_backbone: bool = False,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: str = "auto",
        lora_bias: str = "none",
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.model_name = model_name
        self.backend = backend.lower()
        self.arch = arch.lower()
        self.max_len = int(max_len)
        self.fp16 = bool(fp16)
        self.use_input_embedding_only = bool(use_input_embedding_only)
        self.train_backbone = bool(train_backbone)
        self.use_lora = bool(use_lora)
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_target_modules = lora_target_modules
        self.lora_bias = str(lora_bias or "none")
        self.device = device
        self._last_tokens: Optional[List[List[str]]] = None

        if self.backend != "hf":
            raise ValueError("Only backend='hf' is supported in end-to-end mode.")

        try:
            from transformers import (
                AutoTokenizer, AutoModel, EsmModel, BertModel,
                RobertaModel, T5EncoderModel, T5Tokenizer
            )
        except Exception as e:
            raise ImportError("Please install transformers: pip install transformers") from e

        name = self.model_name
        arch = self.arch
        if arch == "auto":
            lname = name.lower()
            if "prot_t5" in lname or "prott5" in lname or (lname.startswith("rostlab/") and "t5" in lname):
                arch = "prott5"
            elif "prot_bert" in lname or "protbert" in lname:
                arch = "protbert"
            elif "roberta" in lname:
                arch = "roberta"
            elif "llm2vec" in lname or "llama" in lname or "mistral" in lname:
                arch = "llm2vec"
            elif "bert" in lname and "roberta" not in lname:
                arch = "bert"
            elif "esm" in lname:
                arch = "esm2"
            else:
                arch = "bert"
        self.arch = arch

        self.is_t5 = False
        self._aa_style = "raw"
        self._lowercase = False

        if arch == "esm2":
            from transformers import AutoTokenizer, EsmModel
            self.tokenizer = AutoTokenizer.from_pretrained(name, do_lower_case=False)
            self.model = EsmModel.from_pretrained(name)
            self._aa_style = "raw"
        elif arch == "prott5":
            from transformers import T5EncoderModel, T5Tokenizer
            self.tokenizer = T5Tokenizer.from_pretrained(name, do_lower_case=False)
            self.model = T5EncoderModel.from_pretrained(name)
            self.is_t5 = True
            self._aa_style = "char_space"
        elif arch == "protbert":
            from transformers import AutoTokenizer, BertModel
            self.tokenizer = AutoTokenizer.from_pretrained(name, do_lower_case=False)
            self.model = BertModel.from_pretrained(name)
            self._aa_style = "char_space"
        elif arch == "roberta":
            from transformers import AutoTokenizer, RobertaModel
            self.tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, add_prefix_space=True)
            self.model = RobertaModel.from_pretrained(name)
            self._aa_style = "char_space"
        elif arch == "llm2vec":
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(
                name,
                use_fast=True,
                trust_remote_code=True,
            )
            self.model = AutoModel.from_pretrained(name, trust_remote_code=True)
            if self.tokenizer.pad_token_id is None:
                if self.tokenizer.eos_token is not None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                elif self.tokenizer.unk_token is not None:
                    self.tokenizer.pad_token = self.tokenizer.unk_token
            self._aa_style = "char_space"
        else:  # bert/other
            from transformers import AutoTokenizer, AutoModel, BertModel
            # For generic BERT models (e.g. google-bert/bert-large-uncased),
            # use character-level amino-acid tokenization.
            # Uncased models require lowercase input to avoid widespread [UNK].
            self._lowercase = "uncased" in name.lower()
            self.tokenizer = AutoTokenizer.from_pretrained(
                name, do_lower_case=self._lowercase
            )
            try:
                self.model = BertModel.from_pretrained(name)
            except Exception:
                self.model = AutoModel.from_pretrained(name)
            self._aa_style = "char_space"

        self.model.to(self.device)
        if self.fp16 and self.device.type == "cuda":
            self.model.half()

        if not self.train_backbone and not self.use_lora:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            if hasattr(cfg, "hidden_size"):
                self.d_model = int(cfg.hidden_size)
            elif hasattr(cfg, "d_model"):
                self.d_model = int(cfg.d_model)
            else:
                self.d_model = 768
        else:
            self.d_model = 768

        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = 0

        self._token_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        self._token_cache_lock = threading.Lock()
        self._tokenizer_lock = threading.Lock()

        self._last_attn_mask: Optional[torch.Tensor] = None
        self._last_spec_mask: Optional[torch.Tensor] = None
        self._lora_applied = False

        if self.use_lora:
            self._apply_lora_adapters()

        if not self.train_backbone:
            self._freeze_backbone_params(keep_lora=self.use_lora)
            if not self.use_lora:
                self.model.eval()
            else:
                self.model.train()
        else:
            # Some HF/remote-code backbones (e.g. certain LLM2Vec checkpoints)
            # can be loaded with requires_grad=False by default. Explicitly
            # unfreeze when full-parameter finetuning is requested.
            for p in self.model.parameters():
                p.requires_grad = True
            self.model.train()

    @staticmethod
    def _map_rare_aa_to_x(seq: str) -> str:
        return seq.upper().translate(str.maketrans({"U": "X", "Z": "X", "O": "X", "B": "X"}))

    def _available_module_names(self) -> List[str]:
        names = set()
        for n, _ in self.model.named_modules():
            if not n:
                continue
            names.add(n.split(".")[-1])
        return sorted(names)

    def _auto_lora_targets(self) -> List[str]:
        names = set(self._available_module_names())
        arch = self.arch
        candidates_by_arch = [
            ({"esm2"}, ["q_proj", "v_proj", "k_proj", "out_proj"]),
            ({"bert", "roberta", "protbert"}, ["query", "key", "value"]),
            ({"prott5"}, ["q", "k", "v", "o"]),
        ]
        for arches, cand in candidates_by_arch:
            if arch in arches:
                hits = [c for c in cand if c in names]
                if hits:
                    return hits
        # If architecture-specific patterns do not match, try generic projection names.
        generic_candidates = [["q_proj", "v_proj"], ["query", "value"], ["key", "k_proj"]]
        for cand in generic_candidates:
            hits = [c for c in cand if c in names]
            if hits:
                return hits
        proj_hits = [n for n in names if n.endswith("_proj")]
        return sorted(proj_hits)

    def _parse_lora_targets(self, target_cfg) -> List[str]:
        if isinstance(target_cfg, str):
            txt = target_cfg.strip().lower()
            if txt == "" or txt == "auto":
                targets = self._auto_lora_targets()
            else:
                targets = [t.strip() for t in target_cfg.split(",") if t.strip()]
        elif isinstance(target_cfg, (list, tuple, set)):
            targets = [str(t).strip() for t in target_cfg if str(t).strip()]
        else:
            targets = []
        if not targets:
            raise ValueError("LoRA is enabled, but no valid target_modules were found. Please set --lora_target explicitly.")
        return targets

    def _apply_lora_adapters(self):
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except Exception as e:
            raise ImportError("LoRA requires peft. Install with: pip install peft") from e

        targets = self._parse_lora_targets(self.lora_target_modules)
        lora_cfg = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=targets,
            bias=self.lora_bias,
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.model = get_peft_model(self.model, lora_cfg)
        self._lora_applied = True

    def _freeze_backbone_params(self, keep_lora: bool = False):
        for name, p in self.model.named_parameters():
            if keep_lora and "lora_" in name:
                p.requires_grad = True
                continue
            p.requires_grad = False

    def _preprocess_seq(self, s: str) -> str:
        seq = s
        if self._aa_style == "char_space":
            seq = self._map_rare_aa_to_x(seq)
            if self._lowercase:
                seq = seq.lower()
            return " ".join(list(seq))
        if self._lowercase:
            seq = seq.lower()
        return seq

    def _stack_cached_tokens(self, entries: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        if not entries:
            raise ValueError("No cached entries to stack.")
        max_len = max(entry["input_ids"].size(0) for entry in entries)
        batch = len(entries)
        input_ids = torch.full((batch, max_len), self.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((batch, max_len), dtype=torch.long)
        spec_mask = torch.zeros((batch, max_len), dtype=torch.long)
        for row, entry in enumerate(entries):
            L = entry["input_ids"].size(0)
            input_ids[row, :L] = entry["input_ids"]
            attn_mask[row, :L] = entry["attention_mask"]
            spec_mask[row, :L] = entry["special_tokens_mask"]
        batch = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "special_tokens_mask": spec_mask,
        }
        # Keep decoded tokens for visualization/debugging (including special-token positions).
        try:
            tokens = []
            for row in range(batch["input_ids"].size(0)):
                ids_row = batch["input_ids"][row].tolist()
                tokens.append(self.tokenizer.convert_ids_to_tokens(ids_row))
            self._last_tokens = tokens
        except Exception:
            self._last_tokens = None
        return batch

    def _tokenize_with_cache(self, seqs: List[str]) -> Dict[str, torch.Tensor]:
        prepped = [self._preprocess_seq(s) for s in seqs]
        cached_entries: List[Optional[Dict[str, torch.Tensor]]] = [None] * len(prepped)
        missing = []
        missing_pos = []
        with self._token_cache_lock:
            for idx, seq in enumerate(prepped):
                entry = self._token_cache.get(seq)
                if entry is None:
                    missing.append(seq)
                    missing_pos.append(idx)
                else:
                    cached_entries[idx] = entry

        if missing:
            with self._tokenizer_lock:
                enc = self.tokenizer(
                    missing,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    add_special_tokens=True,
                    max_length=self.max_len,
                    return_special_tokens_mask=True,
                )
            for rel_idx, abs_idx in enumerate(missing_pos):
                entry = {
                    "input_ids": enc["input_ids"][rel_idx].detach().cpu(),
                    "attention_mask": enc["attention_mask"][rel_idx].detach().cpu(),
                    "special_tokens_mask": enc["special_tokens_mask"][rel_idx].detach().cpu(),
                }
                valid_len = int(entry["attention_mask"].sum().item())
                if valid_len <= 0:
                    valid_len = entry["attention_mask"].size(0)
                for key in entry:
                    entry[key] = entry[key][:valid_len]
                cached_entries[abs_idx] = entry
                with self._token_cache_lock:
                    self._token_cache[prepped[abs_idx]] = entry

        entries: List[Dict[str, torch.Tensor]] = []
        for entry in cached_entries:
            if entry is None:
                raise RuntimeError("Token cache entry missing after encoding.")
            entries.append(entry)

        return self._stack_cached_tokens(entries)

    def prefill_token_cache(self, seqs: List[str]) -> None:
        """
        Pre-tokenize in a background thread and prefill token cache
        to improve CPU/GPU pipeline overlap. No batch is returned.
        """
        if not seqs:
            return
        prepped = [self._preprocess_seq(s) for s in seqs]
        missing = []
        with self._token_cache_lock:
            for s in prepped:
                if s not in self._token_cache:
                    missing.append(s)
        if not missing:
            return
        with self._tokenizer_lock:
            enc = self.tokenizer(
                missing,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=True,
                max_length=self.max_len,
                return_special_tokens_mask=True,
            )
        with self._token_cache_lock:
            for i, s in enumerate(missing):
                entry = {
                    "input_ids": enc["input_ids"][i].detach().cpu(),
                    "attention_mask": enc["attention_mask"][i].detach().cpu(),
                    "special_tokens_mask": enc["special_tokens_mask"][i].detach().cpu(),
                }
                valid_len = int(entry["attention_mask"].sum().item())
                if valid_len <= 0:
                    valid_len = entry["attention_mask"].size(0)
                for key in entry:
                    entry[key] = entry[key][:valid_len]
                self._token_cache[s] = entry

    def evict_token_cache(self, seqs: List[str]) -> None:
        if not seqs:
            return
        with self._token_cache_lock:
            for s in seqs:
                key = self._preprocess_seq(s)
                self._token_cache.pop(key, None)

    def forward(self, seqs: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(seqs) == 0:
            raise ValueError("Empty batch for ProteinBackbone")

        enc = self._tokenize_with_cache(seqs)
        non_blocking = self.device.type == "cuda"
        input_ids = enc["input_ids"].to(self.device, non_blocking=non_blocking)
        attn_mask = enc["attention_mask"].to(self.device, non_blocking=non_blocking)
        spec_mask = enc["special_tokens_mask"].to(self.device, non_blocking=non_blocking)

        emb_layer = self.model.get_input_embeddings()
        token_emb = emb_layer(input_ids)  # (B, L, D)
        B, L, D = token_emb.shape

        hidden_input = token_emb
        attn_mask2 = attn_mask
        spec_mask2 = spec_mask

        if self.use_input_embedding_only:
            hidden = hidden_input
        else:
            # In some transformers versions, ESM may mis-handle the inputs_embeds path.
            # For ESM, using input_ids directly is more stable; other architectures keep inputs_embeds.
            if self.arch == "esm2":
                out = self.model(input_ids=input_ids, attention_mask=attn_mask2)
            else:
                out = self.model(inputs_embeds=hidden_input, attention_mask=attn_mask2)
            hidden = out.last_hidden_state                           # (B, L', D)

        valid_mask = (attn_mask2 * (1 - spec_mask2)).bool()
        mask_sum = valid_mask.sum(dim=1)
        fallback = mask_sum == 0
        if fallback.any():
            valid_mask[fallback] = attn_mask2[fallback].bool()

        self._last_attn_mask = attn_mask2
        self._last_spec_mask = spec_mask2
        return hidden, valid_mask.float()


class CLSHead(nn.Module):
    """
    Supported pooling:
      - pool_type="attn": token-level attention pooling (optional gated branch)
      - pool_type="avg": mean pooling (ignores input-level CLS)
      - pool_type="max": max pooling (ignores input-level CLS)
      - pool_type="cls": direct input-level CLS
      - pool_type="prompt": multi-prompt cross-attention pooling (optional gated branch)
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int = 1,
        cls_hidden: int = 128,
        cls_layers: int = 2,
        dropout: float = 0.0,
        pool_type: str = "attn",
        attn_activation: str = "softmax",
        prompt_tokens: int = 1,
        gated: bool = False,
        gate_stopgrad: bool = False,
        attn_temperature: float = 1.0,
        attn_topk: int = 0,
        attn_learn_temp: bool = False,
        pool_concat: bool = False,
        out_dim: int = 1,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pool_type = (pool_type or "attn").lower()
        self.attn_activation = (attn_activation or "softmax").lower()
        self.num_heads = max(1, int(num_heads))
        self.gated = bool(gated)
        self.gate_stopgrad = bool(gate_stopgrad)
        self.prompt_tokens = max(1, int(prompt_tokens))
        self.pool_concat = bool(pool_concat)

        if self.gated and (self.d_model % self.num_heads != 0):
            self.num_heads = 1

        self.temperature = nn.Parameter(
            torch.tensor(float(attn_temperature), dtype=torch.float32),
            requires_grad=bool(attn_learn_temp),
        )
        self.attn_topk = int(attn_topk)

        cls_in_dim = d_model

        if self.pool_type == "attn":
            self.attn_score = nn.Linear(d_model, 1)
            if self.gated:
                self.gate_proj = nn.Linear(d_model, d_model)
            cls_in_dim = d_model

        if self.pool_type == "prompt":
            self.prompts = nn.Parameter(torch.randn(self.prompt_tokens, d_model) * 0.02)
            if self.gated:
                # Token/query-level head gates:
                # - token gate depends on each token state x_{b,l}
                # - query gate depends on each prompt(query) embedding q_p
                # Identity init is achieved by gate_gain=0 => gate == 1 at start.
                self.gate_token_proj = nn.Linear(d_model, self.num_heads)
                self.gate_query_proj = nn.Linear(d_model, self.num_heads)
                self.gate_gain = nn.Parameter(torch.tensor(0.0))
            # cls_in_dim = d_model * self.prompt_tokens if self.pool_concat else d_model

        cls_in_dim = cls_in_dim + extra_dim

        self.dropout_prompt = nn.Dropout(dropout)
        # self.x_ln = nn.LayerNorm(d_model)
        # self.p_ln = nn.LayerNorm(d_model)
        self.ln = nn.LayerNorm(d_model)
        self.mlp = MLPClassifier(
            d_model=cls_in_dim,
            hidden=cls_hidden,
            num_layers=cls_layers,
            dropout=dropout,
            out_dim=out_dim,
        )

        self._last_gate: Optional[torch.Tensor] = None

    @staticmethod
    def _identity_head_gate(raw: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        # Identity init: when gain == 0, gate == 1.
        return (1.0 + gain * torch.tanh(raw)).clamp_min(0.0)

    def _apply_attn_activation(self, scores: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        scores = scores.masked_fill(~mask_bool, -1e9)
        T = torch.clamp(self.temperature, min=1e-3)
        scores = scores / T

        if self.attn_topk > 0 and self.attn_topk < scores.size(-1):
            k = self.attn_topk
            top_vals, top_idx = scores.topk(k, dim=-1)
            new_scores = scores.new_full(scores.shape, -1e9)
            new_scores.scatter_(-1, top_idx, top_vals)
            scores = new_scores

        if self.attn_activation == "softmax":
            return torch.softmax(scores, dim=-1)
        elif self.attn_activation in ("sparsemax", "entmax15"):
            raise NotImplementedError("sparsemax/entmax is not built in. Please plug in your implementation.")
        else:
            return torch.softmax(scores, dim=-1)

    def prompt_ortho_loss(self) -> torch.Tensor:
        device = next(self.parameters()).device
        if not hasattr(self, "prompts"):
            return torch.zeros([], device=device)
        P = self.prompts
        if P.size(0) <= 1:
            return torch.zeros([], device=device)
        Pn = F.normalize(P, dim=-1)
        G = torch.matmul(Pn, Pn.t())
        I = torch.eye(G.size(0), device=device, dtype=G.dtype)
        loss = ((G - I) ** 2).mean()
        return loss

    @torch.no_grad()
    def get_last_gate(self) -> Optional[torch.Tensor]:
        return self._last_gate

    @torch.no_grad()
    def get_last_tokens(self) -> Optional[List[List[str]]]:
        return getattr(self.backbone, "_last_tokens", None)

    @torch.no_grad()
    def get_last_attn_mask(self) -> Optional[torch.Tensor]:
        return getattr(self.backbone, "_last_attn_mask", None)

    def _prompt_pool(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = torch.einsum("pd,bld->bpl", self.prompts, x)
        scores = scores.masked_fill(~token_mask.unsqueeze(1), -1e9)
        attn = self._apply_attn_activation(scores, token_mask.unsqueeze(1))  # (B,P,L)

        if not (self.gated and hasattr(self, "gate_token_proj") and hasattr(self, "gate_query_proj")):
            attn_out = torch.einsum("bpl,bld->bpd", attn, x)  # (B,P,D)
            return attn_out.mean(dim=1), attn

        B, L, Dm = x.shape
        H = self.num_heads
        Dh = Dm // H
        eps = 1e-12

        v_h = x.view(B, L, H, Dh).permute(0, 2, 1, 3).contiguous()  # (B,H,L,Dh)
        gain = torch.tanh(self.gate_gain)

        tok_raw = self.gate_token_proj(x).permute(0, 2, 1).contiguous()  # (B,H,L)
        tok_gate = self._identity_head_gate(tok_raw, gain)

        qry_raw = self.gate_query_proj(self.prompts)  # (P,H)
        qry_gate = self._identity_head_gate(qry_raw, gain).unsqueeze(0).unsqueeze(-1)  # (1,P,H,1)

        gated_attn_h = attn.unsqueeze(2) * tok_gate.unsqueeze(1) * qry_gate  # (B,P,H,L)
        gated_attn_h = gated_attn_h / gated_attn_h.sum(dim=-1, keepdim=True).clamp_min(eps)
        if self.gate_stopgrad:
            # Forward uses gated attention; backward follows ungated base attention.
            base_attn_h = attn.unsqueeze(2)
            gated_attn_h = base_attn_h + (gated_attn_h - base_attn_h).detach()

        attn_out_h = torch.einsum("bphl,bhld->bphd", gated_attn_h, v_h)  # (B,P,H,Dh)
        pooled = attn_out_h.reshape(B, self.prompt_tokens, Dm).mean(dim=1)  # (B,D)
        attn = gated_attn_h.mean(dim=2)  # (B,P,L)

        tok_mean = tok_gate.mean(dim=-1)  # (B,H)
        qry_mean = qry_gate.squeeze(0).squeeze(-1).mean(dim=0)  # (H,)
        self._last_gate = (tok_mean * qry_mean.unsqueeze(0)).detach()
        return pooled, attn

    def forward(self, x: torch.Tensor, mask: torch.Tensor,
                extra: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        assert D == self.d_model

        mask_bool = mask > 0
        token_mask = mask_bool.clone()
        if ~token_mask.any(dim=1).all():
            token_mask[~token_mask.any(dim=1)] = mask_bool[~token_mask.any(dim=1)]

        self._last_gate = None
        pt = self.pool_type

        if pt == "attn":
            scores = self.attn_score(x).squeeze(-1)             # (B,L)
            attn = self._apply_attn_activation(scores, token_mask)  # (B,L)
            Y = attn.unsqueeze(-1) * x                          # (B,L,D)

            if self.gated and hasattr(self, "gate_proj"):
                gate = torch.sigmoid(self.gate_proj(x))         # (B,L,D)
                Y = Y * gate
                self._last_gate = (gate * attn.unsqueeze(-1)).sum(dim=1).detach()  # (B,D)

            pooled = Y.sum(dim=1)                               # (B,D)
            if extra is not None:
                pooled = torch.cat([pooled, extra], dim=-1)
            logits = self.mlp(pooled)
            return logits, attn.unsqueeze(1)                    # (B,1,L)


        if pt == "prompt":
            pooled, attn = self._prompt_pool(x, token_mask)
            
            if extra is not None:
                pooled = torch.cat([pooled, extra], dim=-1)

            logits = self.mlp(pooled)

            return logits, attn

        if pt in ("avg", "mean"):
            w = token_mask.float()
            denom = w.sum(dim=1, keepdim=True).clamp_min(1.0)
            w = w / denom
            pooled = (x * w.unsqueeze(-1)).sum(dim=1)
            if extra is not None:
                pooled = torch.cat([pooled, extra], dim=-1)
            logits = self.mlp(pooled)
            return logits, w.unsqueeze(1)

        if pt == "max":
            x_masked = x.masked_fill(~token_mask.unsqueeze(-1), -1e9)
            pooled, _ = x_masked.max(dim=1)
            if extra is not None:
                pooled = torch.cat([pooled, extra], dim=-1)
            logits = self.mlp(pooled)
            feat_norm = x_masked.norm(dim=-1)
            max_norm, _ = feat_norm.max(dim=-1, keepdim=True)
            is_max = (feat_norm == max_norm) & token_mask
            w = is_max.float()
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1.0)
            return logits, w.unsqueeze(1)

        cls_vec = x[:, 0, :]
        if extra is not None:
            cls_vec = torch.cat([cls_vec, extra], dim=-1)
        logits = self.mlp(cls_vec)
        attn = x.new_zeros((B, 1, L))
        if L > 0:
            attn[:, :, 0] = 1.0
        return logits, attn


class End2EndClassifier(nn.Module):
    """
    ProteinBackbone + input-level CLS + configurable pooling head
    (CLS / Attention / Prompt Pool / Avg / Max).
    Supports multi-task outputs and optional handcrafted feature fusion.
    multitask_mode:
      - "none": single CLSHead, out_dim=num_tasks (legacy compatible)
      - "joint": shared backbone + multiple CLS heads (one per task)
    """
    def __init__(self, cfg: TrainConfig, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device

        self.backbone = ProteinBackbone(
            model_name=cfg.esm_model,
            backend=cfg.esm_backend,
            arch=cfg.esm_arch,
            max_len=cfg.esm_max_len,
            fp16=cfg.esm_fp16,
            use_input_embedding_only=cfg.esm_use_input_embedding_only,
            train_backbone=cfg.train_backbone,
            use_lora=getattr(cfg, "use_lora", False),
            lora_r=getattr(cfg, "lora_r", 8),
            lora_alpha=getattr(cfg, "lora_alpha", 16),
            lora_dropout=getattr(cfg, "lora_dropout", 0.05),
            lora_target_modules=getattr(cfg, "lora_target_modules", "auto"),
            lora_bias=getattr(cfg, "lora_bias", "none"),
            device=device,
        )

        init_path = (getattr(cfg, "init_backbone_path", "") or "").strip()
        if init_path:
            ckpt_path = init_path
            if os.path.isdir(init_path):
                cand_best = [
                    os.path.join(init_path, "gqp_model_best.pt"),
                    os.path.join(init_path, "attn_mlp_best.pt"),
                    os.path.join(init_path, "gqp_best.pt"),
                ]
                cand_last = [
                    os.path.join(init_path, "gqp_model.pt"),
                    os.path.join(init_path, "attn_mlp.pt"),
                    os.path.join(init_path, "gqp.pt"),
                ]
                if getattr(cfg, "init_backbone_best", False):
                    for cand in cand_best:
                        if os.path.isfile(cand):
                            ckpt_path = cand
                            break
                if ckpt_path == init_path:
                    for cand in cand_last:
                        if os.path.isfile(cand):
                            ckpt_path = cand
                            break
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"init_backbone_path '{init_path}' not found (resolved to '{ckpt_path}')")
            state = torch.load(ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            backbone_state = {k[len("backbone.") :]: v for k, v in state.items() if k.startswith("backbone.")}
            missing = self.backbone.load_state_dict(backbone_state, strict=getattr(cfg, "init_backbone_strict", False))
            if missing.missing_keys or missing.unexpected_keys:
                print(f"[init_backbone] loaded from {ckpt_path} with diff: missing={missing.missing_keys} unexpected={missing.unexpected_keys}")
            else:
                print(f"[init_backbone] loaded backbone from {ckpt_path}")

        self.num_tasks = int(getattr(cfg, "num_tasks", 1) or 1)
        self.multitask_mode = getattr(cfg, "multitask_mode", "none")

        self.use_extra = bool(cfg.use_extra_features)
        if self.use_extra:
            self.extra_raw_dim = 22
            self.extra_mlp = nn.Sequential(
                nn.Linear(self.extra_raw_dim, cfg.extra_feature_hidden),
                nn.GELU(),
            )
            extra_dim = cfg.extra_feature_hidden
        else:
            self.extra_raw_dim = 0
            self.extra_mlp = None
            extra_dim = 0

        if self.multitask_mode == "joint" and self.num_tasks > 1:
            self.cls_head = None
            self.heads = nn.ModuleList([
                CLSHead(
                    d_model=self.backbone.d_model,
                    num_heads=cfg.attn_heads,
                    cls_hidden=cfg.cls_hidden,
                    cls_layers=cfg.cls_layers,
                    dropout=cfg.cls_dropout,
                    pool_type=cfg.pool_type,
                    attn_activation=cfg.attn_activation,
                    prompt_tokens=getattr(cfg, "prompt_tokens", 1),
                    gated=cfg.gated,
                    gate_stopgrad=getattr(cfg, "gate_stopgrad", False),
                    attn_temperature=cfg.attn_temperature,
                    attn_topk=cfg.attn_topk,
                    attn_learn_temp=cfg.attn_learn_temp,
                    pool_concat=cfg.pool_concat,
                    out_dim=1,
                    extra_dim=extra_dim,
                )
                for _ in range(self.num_tasks)
            ])
        else:
            head = CLSHead(
                d_model=self.backbone.d_model,
                num_heads=cfg.attn_heads,
                cls_hidden=cfg.cls_hidden,
                cls_layers=cfg.cls_layers,
                dropout=cfg.cls_dropout,
                pool_type=cfg.pool_type,
                attn_activation=cfg.attn_activation,
                prompt_tokens=getattr(cfg, "prompt_tokens", 1),
                gated=cfg.gated,
                gate_stopgrad=getattr(cfg, "gate_stopgrad", False),
                attn_temperature=cfg.attn_temperature,
                attn_topk=cfg.attn_topk,
                attn_learn_temp=cfg.attn_learn_temp,
                pool_concat=cfg.pool_concat,
                out_dim=self.num_tasks,
                extra_dim=extra_dim,
            )
            self.cls_head = head
            self.heads = nn.ModuleList([head])

    def _compute_extra_features(self, seqs: List[str]) -> torch.Tensor:
        if not self.use_extra:
            return torch.zeros((len(seqs), 0), device=self.device)
        AA20 = "ACDEFGHIKLMNPQRSTVWY"
        hydrophobic_set = set("AVLIMFWY")
        feats = []
        for s in seqs:
            s_u = s.upper()
            L = max(len(s_u), 1)
            counts = [s_u.count(a) / L for a in AA20]
            len_norm = min(L / 512.0, 1.0)
            hydrophobic_frac = sum(1 for ch in s_u if ch in hydrophobic_set) / L
            vec = counts + [len_norm, hydrophobic_frac]
            feats.append(vec)
        x = torch.tensor(feats, dtype=torch.float32, device=self.device)
        return self.extra_mlp(x)  # (B, extra_feature_hidden)

    def forward(self, seqs: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.backbone(seqs)
        # Prompt pooling may need special tokens, so reuse backbone attention mask (only excludes padding).
        mask_for_head = mask
        # if getattr(self.cfg, "pool_type", "").lower() == "prompt":
        #     attn_mask_full = getattr(self.backbone, "_last_attn_mask", None)
        #     if attn_mask_full is not None:
        #         mask_for_head = attn_mask_full.float()
        extra = self._compute_extra_features(seqs) if self.use_extra else None

        if self.multitask_mode == "joint" and self.num_tasks > 1:
            logits_list: List[torch.Tensor] = []
            attn_list: List[torch.Tensor] = []
            for head in self.heads:
                l, a = head(x, mask_for_head, extra=extra)
                if l.ndim == 1:
                    l = l.unsqueeze(-1)
                logits_list.append(l)
                attn_list.append(a.unsqueeze(1))
            logits = torch.cat(logits_list, dim=-1)
            attn = torch.cat(attn_list, dim=1)
            return logits, attn

        logits, attn = self.cls_head(x, mask_for_head, extra=extra)
        return logits, attn

    def prompt_ortho_loss(self) -> torch.Tensor:
        device = next(self.parameters()).device
        if self.cfg.pool_type != "prompt":
            return torch.zeros([], device=device)
        if self.multitask_mode == "joint" and self.num_tasks > 1:
            losses = []
            for head in self.heads:
                if hasattr(head, "prompt_ortho_loss"):
                    losses.append(head.prompt_ortho_loss())
            if not losses:
                return torch.zeros([], device=device)
            return torch.stack(losses).mean()
        if self.cls_head is None or not hasattr(self.cls_head, "prompt_ortho_loss"):
            return torch.zeros([], device=device)
        return self.cls_head.prompt_ortho_loss()

    def attribute_feature_scores(self) -> Optional[np.ndarray]:
        if self.multitask_mode != "joint" or self.num_tasks <= 1:
            if hasattr(self.cls_head, "mlp") and hasattr(self.cls_head.mlp, "attribute_feature_scores"):
                return self.cls_head.mlp.attribute_feature_scores()
            return None

        scores_list: List[np.ndarray] = []
        for head in self.heads:
            mlp = getattr(head, "mlp", None)
            if mlp is None or not hasattr(mlp, "attribute_feature_scores"):
                continue
            s = mlp.attribute_feature_scores()
            if s is not None:
                scores_list.append(s)
        if not scores_list:
            return None
        if len(scores_list) == 1:
            return scores_list[0]
        return np.mean(np.stack(scores_list, axis=0), axis=0)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.cfg.train_backbone:
            if getattr(self.cfg, "use_lora", False):
                self.backbone.model.train(mode)
            else:
                self.backbone.model.eval()
        return self


__all__ = [
    "MLPClassifier",
    "ProteinBackbone",
    "CLSHead",
    "End2EndClassifier",
]
