"""Run a causal language model one decoder layer at a time.

Only one layer is on the GPU at any moment, so models larger than GPU memory can be profiled,
compressed, and evaluated. With `from_disk=True` the weights stay in the safetensors files and each
layer is read when it is needed, so the model does not have to fit in CPU memory either.
"""

from __future__ import annotations

import gc
import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

from moe_ortho.common import cleanup_gpu, load_model
from moe_ortho.geometry import LayerActivations


class CheckpointReader:
    """Reads single tensors and whole decoder layers from the safetensors files of a checkpoint."""

    # Checkpoint names of the gate, up, and down projections of one expert.
    PROJECTIONS = {
        "gate_proj": "gate", "up_proj": "up", "down_proj": "down",
        "w1": "gate", "w3": "up", "w2": "down",
    }  # fmt: skip

    def __init__(self, model_id: str, dtype: torch.dtype = torch.bfloat16) -> None:
        self.path = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"]))
        self.dtype = dtype
        index = self.path / "model.safetensors.index.json"
        if index.exists():
            self.file_of = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.path / "model.safetensors", framework="pt") as f:
                self.file_of = dict.fromkeys(f.keys(), "model.safetensors")

    def read(self, names: list[str]) -> dict[str, torch.Tensor]:
        by_file: dict[str, list[str]] = {}
        for name in names:
            by_file.setdefault(self.file_of[name], []).append(name)
        out = {}
        for file, group in by_file.items():
            with safe_open(self.path / file, framework="pt") as f:
                for name in group:
                    out[name] = f.get_tensor(name).to(self.dtype)
        return out

    def read_layer(self, layer_idx: int) -> dict[str, torch.Tensor]:
        """State dict of one decoder layer, with experts stacked as transformers stores them."""
        prefix = f"model.layers.{layer_idx}."
        raw = self.read([name for name in self.file_of if name.startswith(prefix)])
        state: dict[str, torch.Tensor] = {}
        experts: dict[str, dict[int, torch.Tensor]] = {"gate": {}, "up": {}, "down": {}}
        for name, tensor in raw.items():
            key = name.removeprefix(prefix).replace("block_sparse_moe.gate.", "mlp.router.")
            if ".experts." in key:
                _, _, expert, projection, _ = key.split(".")
                experts[self.PROJECTIONS[projection]][int(expert)] = tensor
            else:
                state[key] = tensor
        if experts["gate"]:
            gate, up, down = (
                torch.stack([group[e] for e in range(len(group))]) for group in experts.values()
            )
            state["mlp.experts.gate_up_proj"] = torch.cat([gate, up], dim=1)
            state["mlp.experts.down_proj"] = down
        return state


@dataclass
class DecoderLayer:
    """One decoder layer on the compute device. `block` and `router` are None in dense layers."""

    index: int
    module: nn.Module
    block: nn.Module | None
    router: nn.Module | None

    @property
    def is_moe(self) -> bool:
        return self.block is not None


def find_moe_block(layer: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Return (MoE block, router) of a decoder layer, or (None, None) if its FFN is dense."""
    for name in ("block_sparse_moe", "mlp"):
        block = getattr(layer, name, None)
        if block is not None and hasattr(block, "experts"):
            router = getattr(block, "router", None)
            return block, router if router is not None else block.gate
    return None, None


def shared_expert(block: nn.Module) -> nn.Module | None:
    """The always-active expert of a MoE block, if it has one."""
    for name in ("shared_expert", "shared_experts"):
        module = getattr(block, name, None)
        if module is not None:
            return module
    return None


def shared_expert_output(block: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Output of the always-active expert, including its sigmoid gate if it has one."""
    module = shared_expert(block)
    if module is None:
        return None
    gate = getattr(block, "shared_expert_gate", None)
    return module(x) if gate is None else torch.sigmoid(gate(x)) * module(x)


@contextmanager
def replaced_block_forward(block: nn.Module, forward: Callable[[torch.Tensor], torch.Tensor]):
    """Temporarily replace the forward function of a MoE block."""
    block.forward = forward
    try:
        yield
    finally:
        del block.forward


class LayerwiseModel:
    """A causal language model whose decoder layers are visited one at a time.

    Hidden states live on the CPU as [chunks, tokens, d] tensors. A typical pass is

        hidden = model.embed(chunks)
        for layer in model.layers():
            hidden = model.advance(layer, hidden)
        ppl = model.perplexity(hidden, chunks)
    """

    def __init__(self, model_id: str, device: str = "cuda", from_disk: bool = False) -> None:
        self.device = device
        self.reader = CheckpointReader(model_id) if from_disk else None
        if from_disk:
            config = AutoConfig.from_pretrained(model_id)
            with torch.device("meta"):
                self.model = AutoModelForCausalLM.from_config(
                    config, dtype=torch.bfloat16, attn_implementation="eager"
                )
            self.model.eval()
        else:
            self.model = load_model(model_id, device=None)
        self.config = self.model.config

    @classmethod
    def wrap(cls, model: nn.Module, device: str = "cuda") -> LayerwiseModel:
        """Use a model that is already in memory. Its layers are moved to the CPU between visits."""
        self = cls.__new__(cls)
        self.device, self.reader, self.model, self.config = device, None, model, model.config
        return self

    @property
    def num_layers(self) -> int:
        return self.config.num_hidden_layers

    def _materialize(self, module: nn.Module, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
        module.to(self.device)

    @contextmanager
    def _on_device(self, module: nn.Module, read: Callable[[], dict[str, torch.Tensor]]):
        """Move a module to the compute device, loading its weights first if they are on disk."""
        if self.reader is not None:
            self._materialize(module, read())
        else:
            module.to(self.device)
        try:
            yield module
        finally:
            module.to("cpu" if self.reader is None else "meta")
            cleanup_gpu()

    def _read_module(self, *names: str) -> dict[str, torch.Tensor]:
        """Read the tensors `{name}.*` and strip the prefix; used for embeddings, norm, and head."""
        for name in names:
            keys = [k for k in self.reader.file_of if k.startswith(name + ".")]
            if keys:
                return {k.removeprefix(name + "."): v for k, v in self.reader.read(keys).items()}
        raise KeyError(names)

    @torch.no_grad()
    def embed(self, chunks: torch.Tensor) -> torch.Tensor:
        embedding = self.model.model.embed_tokens
        multiplier = getattr(self.config, "embedding_multiplier", None) or 1.0
        with self._on_device(embedding, lambda: self._read_module("model.embed_tokens")):
            return (embedding(chunks.to(self.device)) * multiplier).cpu()

    def layers(self) -> Iterator[DecoderLayer]:
        for index, module in enumerate(self.model.model.layers):
            with self._on_device(module, lambda i=index: self.reader.read_layer(i)):
                yield DecoderLayer(index, module, *find_moe_block(module))
            gc.collect()

    def _position_inputs(self, seq_len: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        rotary = type(self.model.model.rotary_emb)(config=self.config).to(self.device)
        mask = torch.full((seq_len, seq_len), float("-inf"), dtype=dtype, device=self.device)
        return {
            "attention_mask": mask.triu(diagonal=1)[None, None],
            "position_ids": position_ids,
            "position_embeddings": rotary(
                torch.empty(1, dtype=dtype, device=self.device), position_ids
            ),
        }

    @torch.no_grad()
    def advance(
        self,
        layer: DecoderLayer,
        hidden: torch.Tensor,
        batch_size: int = 4,
        block_forward: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Pass all chunks through one layer, optionally with a replaced MoE block."""
        if block_forward is not None:
            with replaced_block_forward(layer.block, block_forward):
                return self.advance(layer, hidden, batch_size)
        inputs = self._position_inputs(hidden.shape[1], hidden.dtype)
        out = torch.empty_like(hidden)
        for start in range(0, hidden.shape[0], batch_size):
            batch = hidden[start : start + batch_size].to(self.device)
            result = layer.module(batch, use_cache=False, **inputs)
            result = result[0] if isinstance(result, tuple) else result
            out[start : start + batch_size] = result.cpu()
        return out

    @torch.no_grad()
    def advance_and_record(
        self, layer: DecoderLayer, hidden: torch.Tensor, batch_size: int = 4
    ) -> tuple[torch.Tensor, LayerActivations]:
        """Advance through a MoE layer and record the inputs and routing of its MoE block."""
        inputs, indices, weights = [], [], []

        def hook(module, args):
            x = args[0]
            _, w, i = layer.router(x.reshape(-1, x.shape[-1]))
            inputs.append(x.cpu())
            indices.append(i.reshape(*x.shape[:2], -1).cpu())
            weights.append(w.float().reshape(*x.shape[:2], -1).cpu())

        handle = layer.block.register_forward_pre_hook(hook)
        try:
            out = self.advance(layer, hidden, batch_size)
        finally:
            handle.remove()
        num_experts = layer.block.experts.num_experts
        return out, LayerActivations(
            torch.cat(inputs), torch.cat(indices), torch.cat(weights), num_experts
        )

    @contextmanager
    def head(self):
        """Final norm and output head as one function from hidden states to float32 logits."""
        norm, lm_head = self.model.model.norm, self.model.lm_head
        scaling = getattr(self.config, "logits_scaling", None) or 1.0
        with (
            self._on_device(norm, lambda: self._read_module("model.norm")),
            self._on_device(lm_head, lambda: self._read_module("lm_head", "model.embed_tokens")),
        ):
            yield lambda h: lm_head(norm(h.to(self.device))).float() / scaling

    @torch.no_grad()
    def perplexity(self, hidden: torch.Tensor, chunks: torch.Tensor) -> float:
        return self.compare(hidden, {}, chunks)["baseline"]["ppl"]

    @torch.no_grad()
    def compare(
        self,
        baseline: torch.Tensor,
        variants: dict[str, torch.Tensor],
        chunks: torch.Tensor,
        kl_chunks: int = 16,
    ) -> dict[str, dict[str, float]]:
        """Perplexity of each variant, and KL divergence and top-1 agreement with the baseline.

        All arguments are final hidden states before the output norm. KL and agreement use the first
        `kl_chunks` chunks.
        """
        states = {"baseline": baseline, **variants}
        nll = dict.fromkeys(states, 0.0)
        kl = dict.fromkeys(states, 0.0)
        agree = dict.fromkeys(states, 0)
        with self.head() as to_logits:
            for c in range(chunks.shape[0]):
                targets = chunks[c, 1:].to(self.device)
                reference = None
                for name, hidden in states.items():
                    logits = to_logits(hidden[c : c + 1, :-1])[0]
                    nll[name] += float(F.cross_entropy(logits, targets, reduction="sum"))
                    if c < kl_chunks:
                        log_p = F.log_softmax(logits, dim=-1)
                        reference = log_p if reference is None else reference
                        kl[name] += float((reference.exp() * (reference - log_p)).sum())
                        agree[name] += int((log_p.argmax(-1) == reference.argmax(-1)).sum())
        targets_per_chunk = chunks.shape[1] - 1
        n_all = targets_per_chunk * chunks.shape[0]
        n_kl = targets_per_chunk * min(kl_chunks, chunks.shape[0])
        return {
            name: {
                "ppl": round(math.exp(nll[name] / n_all), 4),
                "kl": round(kl[name] / n_kl, 5),
                "top1": round(agree[name] / n_kl, 4),
            }
            for name in states
        }
