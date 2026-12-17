from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from gguf.vocab import bytes_to_unicode

from .base import ModelBase, TextModel, _mistral_common_installed, gguf, logger


def _parse_hybrid_layer_pattern(pattern: str) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Parse Mistral 5 hybrid_layer_pattern into decoder blocks and sublayer->block map.

    Characters:
      - 'M': Gated DeltaProduct (GDP) linear attention mixer
      - '*': Sparse MQA attention + DSA Lightning Indexer mixer
      - '-': Dense Clamped ReLU^2 FFN (attaches to preceding mixer)
      - 'E': Latent Shortcut MoE FFN (attaches to preceding mixer)
    """
    blocks: list[dict[str, Any]] = []
    sublayer_to_block: dict[int, int] = {}
    for sublayer_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            bid = len(blocks)
            blocks.append({
                "block_idx": bid,
                "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                "mixer_sublayer_idx": sublayer_idx,
                "ffn_type": "none",
                "ffn_sublayer_idx": None,
            })
            sublayer_to_block[sublayer_idx] = bid
        elif ch in ("-", "E"):
            if not blocks:
                raise ValueError(f"FFN {ch!r} at sublayer {sublayer_idx} has no preceding mixer")
            if blocks[-1]["ffn_type"] != "none":
                raise ValueError(f"Back-to-back FFNs at sublayer {sublayer_idx} in {pattern!r}")
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sublayer_idx
            sublayer_to_block[sublayer_idx] = blocks[-1]["block_idx"]
        else:
            raise ValueError(f"Unknown character {ch!r} in hybrid_layer_pattern {pattern!r}")
    return blocks, sublayer_to_block


_LAYER_RE = re.compile(r"^(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(.+)$")
_MXFP4_EXPERT_RE = re.compile(
    r"^(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(?:(?:mlp|block_sparse_moe)\.)?experts\.(\d+)\.(w[12])\.weight$"
)
_SKIP_PREFIXES = (
    "mtp_",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "vision_tower.",
    "multi_modal_projector.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)
_SKIP_SUFFIXES = (
    ".qscale_weight",
    ".qscale_act",
)


@ModelBase.register(
    "NemoChonkForConditionalGeneration",
    "NemoChonkForCausalLM",
    "Mistral5ForConditionalGeneration",
    "Mistral5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5ForCausalLM",
)
class Mistral5Model(TextModel):
    """Mistral 5 (NemoChonk) text model converter (Nano 95B-A7B and Flash 422B-A24B).

    Supports both HuggingFace config format and Mistral native params.json format
    (via Mistral5NativeModel with --mistral-format).

    Both Nano and Flash store all non-expert weights in BF16 (Nano's unused
    *.qscale_weight FP32 tensors are ignored, never multiplied into BF16) and
    all routed experts (experts.{e}.{w1,w2}) in packed MXFP4.
    """

    model_arch = gguf.MODEL_ARCH.MISTRAL5
    is_mistral_format = False

    _conv_parts: dict[int, dict[str, Tensor]]
    _has_mxfp4_experts: bool

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._conv_parts = {}
        self._has_mxfp4_experts = False
        self._normalize_hparams()

        pattern = self.hparams["hybrid_layer_pattern"]
        self._blocks, self._sublayer_to_block = _parse_hybrid_layer_pattern(pattern)
        self._n_sublayers = len(pattern)

        # In Mistral native params.json, n_layers is the number of sublayers (72/92),
        # while GGUF stores decoder blocks (40/52).
        self.block_count = len(self._blocks)
        self.hparams["num_hidden_layers"] = self.block_count
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

        # Detect whether checkpoint layer indices are sublayer-indexed (native: 0..71/91)
        # or already block-indexed (HF: 0..39/51).
        self._indices_are_sublayers = self.is_mistral_format or self._detect_sublayer_indexing()

    def _detect_sublayer_indexing(self) -> bool:
        for name in self.model_tensors:
            m = _LAYER_RE.match(name)
            if m is not None and int(m.group(1)) >= self.block_count:
                return True
            if name.startswith("layers.") and (".attention_connection." in name or ".ffn.ffn." in name):
                return True
        return False

    def _normalize_hparams(self) -> None:
        hp = self.hparams
        # Remap Mistral native params.json keys if present
        if "dim" in hp and "hidden_size" not in hp:
            hp["hidden_size"] = hp["dim"]
        if "norm_eps" in hp and "rms_norm_eps" not in hp:
            hp["rms_norm_eps"] = hp["norm_eps"]
        if "n_heads" in hp and "num_attention_heads" not in hp:
            hp["num_attention_heads"] = hp["n_heads"]
        if "n_kv_heads" in hp and "num_key_value_heads" not in hp:
            hp["num_key_value_heads"] = hp["n_kv_heads"]
        if "hidden_dim" in hp and "intermediate_size" not in hp:
            hp["intermediate_size"] = hp["hidden_dim"]
        if "tied_embeddings" in hp and "tie_word_embeddings" not in hp:
            hp["tie_word_embeddings"] = hp["tied_embeddings"]
        if "max_position_embeddings" not in hp:
            hp["max_position_embeddings"] = hp.get("max_seq_len", 1048576)

        # GDP parameters (native nested dict or HF flat keys)
        gdp = hp.get("gdp") or {}
        if gdp:
            hp.setdefault("gdp_n_qk_heads", gdp["n_qk_heads"])
            hp.setdefault("gdp_n_v_heads", gdp["n_v_heads"])
            hp.setdefault("gdp_qk_head_dim", gdp["qk_head_dim"])
            hp.setdefault("gdp_v_head_dim", gdp["v_head_dim"])
            hp.setdefault("gdp_conv_kernel_size", gdp["conv_kernel_size"])
            hp.setdefault("gdp_num_householder", gdp["num_householder"])
            decay = gdp.get("decay") or {}
            hp.setdefault("gdp_decay_lower_bound", decay.get("lower_bound"))

        # DSA indexer parameters
        dsa = hp.get("dsa") or {}
        if dsa:
            hp.setdefault("dsa_topk", dsa["topk"])
            hp.setdefault("dsa_n_heads", dsa["n_heads"])
            hp.setdefault("dsa_head_dim", dsa["head_dim"])
            hp.setdefault("dsa_norm_eps", dsa.get("norm_eps", 1e-6))

        # MoE parameters
        moe = hp.get("moe") or {}
        if moe:
            hp.setdefault("moe_num_experts", moe["num_experts"])
            hp.setdefault("moe_num_experts_per_tok", moe["num_experts_per_tok"])
            hp.setdefault("moe_routed_scale", moe["routed_scale"])
            hp.setdefault("moe_expert_hidden_dim", moe["expert_hidden_dim"])
            hp.setdefault("moe_num_shared_experts", moe["num_shared_experts"])
            hp.setdefault("moe_expert_latent_dim", moe["expert_latent_dim"])
            hp.setdefault("moe_router_bias_space", moe.get("router_bias_space", "score"))

        # Wide residual parameters
        res = hp.get("residual") or {}
        wide = res.get("wide_residual") or {}
        if wide:
            hp.setdefault("wide_residual_num_streams", wide.get("num_residuals", 3))
            ret = wide.get("retention") or {}
            hp.setdefault("wide_residual_max_forget", ret.get("max_forget", 0.1))

    @staticmethod
    def _v15_chat_template() -> str:
        template_path = Path(__file__).parent.parent / "models" / "templates" / "Mistral-v15-Reasoning.jinja"
        return template_path.read_text(encoding="utf-8")

    def _set_vocab_tekken_direct(self, tekken_path: Path) -> None:
        """Load Mistral Tekken v15 directly from tekken.json without mistral_common."""
        logger.info(f"Loading Tekken tokenizer directly from {tekken_path}")
        with open(tekken_path, "r", encoding="utf-8") as f:
            tk = json.load(f)

        cfg = tk["config"]
        n_special = int(cfg.get("default_num_special_tokens", len(tk.get("special_tokens", []))))
        vocab_entries = tk["vocab"]
        vocab_size = int(cfg.get("default_vocab_size", n_special + len(vocab_entries)))
        n_regular = vocab_size - n_special

        byte_encoder = bytes_to_unicode()

        def bytes_to_str(b: bytes) -> str:
            return "".join(byte_encoder[c] for c in b)

        tokens: list[bytes] = []
        scores: list[float] = []
        toktypes: list[int] = []

        special_by_rank = {int(s["rank"]): s for s in tk.get("special_tokens", [])}
        bos_id, eos_id, unk_id, pad_id = 1, 2, 0, 11
        for rank in range(n_special):
            entry = special_by_rank.get(rank)
            tok_str = entry["token_str"] if entry is not None else f"<SPECIAL_{rank}>"
            tokens.append(tok_str.encode("utf-8"))
            scores.append(0.0)
            toktypes.append(gguf.TokenType.CONTROL)
            if tok_str == "<s>":
                bos_id = rank
            elif tok_str == "</s>":
                eos_id = rank
            elif tok_str == "<unk>":
                unk_id = rank
            elif tok_str == "<pad>":
                pad_id = rank

        mergeable_ranks: dict[bytes, int] = {}
        token_bytes_map: dict[int, bytes] = {}
        for entry in vocab_entries[:n_regular]:
            rank = int(entry["rank"])
            raw = base64.b64decode(entry["token_bytes"])
            mergeable_ranks[raw] = rank
            token_bytes_map[rank] = raw

        for rank in range(n_regular):
            tokens.append(bytes_to_str(token_bytes_map[rank]).encode("utf-8"))
            scores.append(0.0)
            toktypes.append(gguf.TokenType.NORMAL)

        # Reconstruct BPE merges sorted by rank (matches gguf.MistralVocab.extract_vocab_merges_from_model)
        merge_pairs: list[tuple[bytes, bytes, int]] = []
        for i in range(256, n_regular):
            merged = token_bytes_map[i]
            local: list[tuple[bytes, bytes, int]] = []
            for j in range(1, len(merged)):
                left, right = merged[:j], merged[j:]
                if left in mergeable_ranks and right in mergeable_ranks:
                    local.append((left, right, i))
            if not local:
                raise ValueError(f"Could not find valid merge for Tekken token rank {i}")
            local.sort(key=lambda x: (mergeable_ranks[x[0]], mergeable_ranks[x[1]]))
            merge_pairs.extend(local)
        merge_pairs.sort(key=lambda x: x[2])

        merges = [
            f"{bytes_to_str(l).replace(' ', chr(288))} {bytes_to_str(r).replace(' ', chr(288))}"
            for l, r, _ in merge_pairs
        ]

        pattern = cfg.get("pattern", "")
        pre = "tekken-num3" if "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))" in pattern else "tekken"

        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(pre)
        self.gguf_writer.add_token_merges(merges)
        self.gguf_writer.add_bos_token_id(bos_id)
        self.gguf_writer.add_eos_token_id(eos_id)
        self.gguf_writer.add_unk_token_id(unk_id)
        self.gguf_writer.add_pad_token_id(pad_id)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_vocab_size(vocab_size)
        self.gguf_writer.add_add_bos_token(True)
        self.gguf_writer.add_add_eos_token(False)

        local_tpl = self.dir_model / "chat_template.jinja"
        if local_tpl.is_file():
            self.gguf_writer.add_chat_template(local_tpl.read_text(encoding="utf-8"))
        elif not self.disable_mistral_community_chat_template:
            self.gguf_writer.add_chat_template(self._v15_chat_template())

    def set_vocab(self):
        tekken_path = self.dir_model / "tekken.json"
        if self.is_mistral_format or (tekken_path.is_file() and not (self.dir_model / "tokenizer.json").is_file()):
            if _mistral_common_installed:
                try:
                    self._set_vocab_mistral()
                    return
                except (ValueError, KeyError, NotImplementedError) as exc:
                    if tekken_path.is_file():
                        logger.warning(f"mistral_common failed on Tekken v15 ({exc}); falling back to direct loader")
                        self._set_vocab_tekken_direct(tekken_path)
                        return
                    raise
            if tekken_path.is_file():
                self._set_vocab_tekken_direct(tekken_path)
                return

        super().set_vocab()
        if gguf.SpecialVocab(self.dir_model, load_merges=False).chat_template is None:
            self.gguf_writer.add_chat_template(self._v15_chat_template())

    def dequant_model(self):
        # All non-expert weights are already BF16 (Nano's *.qscale_weight are unused and skipped).
        # Routed experts are packed MXFP4 and repacked losslessly in _write_mxfp4_experts().
        return

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        del name, bid, n_dims
        if new_name.endswith(("ssm_conv1d.weight", "ffn_gate_inp.weight")):
            return gguf.GGMLQuantizationType.F32
        return False

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith(_SKIP_PREFIXES) or name.endswith(_SKIP_SUFFIXES):
            return None
        if ".image_tokens_fake_quantizer" in name:
            return None
        return super().filter_tensors((name, gen))

    def _to_block_idx(self, raw_idx: int) -> int:
        if self._indices_are_sublayers:
            if raw_idx not in self._sublayer_to_block:
                raise ValueError(f"Sublayer index {raw_idx} out of range for pattern of length {self._n_sublayers}")
            return self._sublayer_to_block[raw_idx]
        if raw_idx < 0 or raw_idx >= self.block_count:
            raise ValueError(f"Block index {raw_idx} out of range for {self.block_count} blocks")
        return raw_idx

    def _write_mxfp4_experts(self) -> None:
        n_experts = int(self.hparams["moe_num_experts"])

        groups: dict[tuple[int, str], dict[int, tuple[str, str]]] = {}
        for name in self.model_tensors:
            m = _MXFP4_EXPERT_RE.match(name)
            if m is None:
                continue
            scale_name = name + "_scale"
            if scale_name not in self.model_tensors:
                continue
            bid = self._to_block_idx(int(m.group(1)))
            eid = int(m.group(2))
            wid = m.group(3)
            groups.setdefault((bid, wid), {})[eid] = (name, scale_name)

        if not groups:
            return

        self._has_mxfp4_experts = True
        proj_map = {
            "w1": gguf.MODEL_TENSOR.FFN_UP_EXP,
            "w2": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
        }

        consumed: list[str] = []
        for (bid, wid), experts in sorted(groups.items()):
            missing = [e for e in range(n_experts) if e not in experts]
            if missing:
                raise KeyError(
                    f"block {bid} {wid}: {len(missing)} of {n_experts} experts missing, first is {missing[0]}"
                )
            loaders = []
            for eid in range(n_experts):
                w_name, s_name = experts[eid]
                loaders.append((self.model_tensors[w_name], self.model_tensors[s_name]))
                consumed.extend((w_name, s_name))

            data = self._mxfp4_expert_tensor(loaders)
            new_name = self.format_tensor_name(proj_map[wid], bid)
            shape = gguf.quant_shape_from_byte_shape(data.shape, gguf.GGMLQuantizationType.MXFP4)
            logger.info(
                f"{new_name}: repacked {n_experts} experts to MXFP4, "
                f"shape = {{{', '.join(str(n) for n in reversed(shape))}}}"
            )
            self.gguf_writer.add_tensor(new_name, data, raw_dtype=gguf.GGMLQuantizationType.MXFP4)

        for name in consumed:
            del self.model_tensors[name]

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        self._write_mxfp4_experts()
        return ()

    def set_gguf_parameters(self):
        hp = self.hparams
        w = self.gguf_writer

        w.add_block_count(self.block_count)
        w.add_context_length(int(hp["max_position_embeddings"]))
        w.add_embedding_length(int(hp["hidden_size"]))
        w.add_vocab_size(int(hp["vocab_size"]))

        n_heads = int(hp["num_attention_heads"])
        n_kv_heads = int(hp.get("num_key_value_heads", 1))
        head_dim = int(hp.get("head_dim", 256))
        n_ff_dense = int(hp["intermediate_size"])
        n_ff_exp = int(hp["moe_expert_hidden_dim"])

        head_count_kv = [
            0 if blk["mixer_type"] == "gdp" else n_kv_heads
            for blk in self._blocks
        ]
        ff_lengths = [
            n_ff_dense if blk["ffn_type"] == "dense" else 0
            for blk in self._blocks
        ]
        ff_exp_lengths = [
            n_ff_exp if blk["ffn_type"] == "moe" else 0
            for blk in self._blocks
        ]
        indexer_types = [
            blk["mixer_type"] == "sparse_mqa"
            for blk in self._blocks
        ]

        w.add_head_count(n_heads)
        w.add_head_count_kv(head_count_kv)
        w.add_key_length(head_dim)
        w.add_value_length(head_dim)
        w.add_feed_forward_length(ff_lengths)

        w.add_layer_norm_rms_eps(float(hp.get("rms_norm_eps", 1e-5)))
        w.add_layer_norm_eps(float(hp.get("dsa_norm_eps", 1e-6)))

        # GDP linear attention
        gdp_n_qk = int(hp["gdp_n_qk_heads"])
        gdp_n_v = int(hp["gdp_n_v_heads"])
        gdp_d_k = int(hp["gdp_qk_head_dim"])
        gdp_d_v = int(hp["gdp_v_head_dim"])
        w.add_ssm_conv_kernel(int(hp["gdp_conv_kernel_size"]))
        w.add_ssm_inner_size(gdp_n_v * gdp_d_v)
        w.add_ssm_state_size(gdp_d_k)
        w.add_ssm_time_step_rank(gdp_n_v)
        w.add_ssm_group_count(gdp_n_qk)
        w.add_gdp_householder_count(int(hp["gdp_num_householder"]))
        if (lb := hp.get("gdp_decay_lower_bound")) is not None:
            w.add_gdp_decay_lower_bound(float(lb))

        # Wide residual streams
        w.add_wide_residual_stream_count(int(hp.get("wide_residual_num_streams", 3)))
        w.add_wide_residual_max_forget(float(hp.get("wide_residual_max_forget", 0.1)))

        # Clamped ReLU^2 activation
        w.add_activation_relu_sqr_clamp(float(hp.get("squared_relu_tanh_clamp_scale", 16.0)))

        # DSA lightning indexer
        w.add_indexer_head_count(int(hp["dsa_n_heads"]))
        w.add_indexer_key_length(int(hp["dsa_head_dim"]))
        w.add_indexer_top_k(int(hp["dsa_topk"]))
        w.add_indexer_types(indexer_types)

        # Latent shortcut MoE
        w.add_expert_count(int(hp["moe_num_experts"]))
        w.add_expert_used_count(int(hp["moe_num_experts_per_tok"]))
        w.add_expert_feed_forward_length(ff_exp_lengths)
        w.add_expert_shared_count(int(hp["moe_num_shared_experts"]))
        w.add_expert_shared_feed_forward_length(n_ff_exp * int(hp["moe_num_shared_experts"]))
        w.add_expert_weights_scale(float(hp["moe_routed_scale"]))
        w.add_expert_weights_norm(True)
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_expert_latent_length(int(hp["moe_expert_latent_dim"]))
        bias_space = hp.get("moe_router_bias_space", "score")
        if bias_space not in ("score", "logit"):
            raise ValueError(f"Unsupported router_bias_space: {bias_space!r}")
        w.add_expert_bias_in_logits(bias_space == "logit")

        w.add_file_type(self.ftype)

    def _emit_conv1d_if_ready(self, bid: int, part: str, data: Tensor) -> Iterable[tuple[str, Tensor]]:
        buf = self._conv_parts.setdefault(bid, {})
        if data.ndim == 3 and data.shape[1] == 1:
            data = data.squeeze(1)
        elif data.ndim != 2:
            raise ValueError(f"Unexpected conv1d tensor shape {tuple(data.shape)} for block {bid} {part}")
        buf[part] = data.float()
        if len(buf) < 3:
            return ()
        parts = self._conv_parts.pop(bid)
        # Concatenate [Q, K, V] along channel dim: [conv_channels, d_conv] -> ggml ne {d_conv, conv_channels}
        fused = torch.cat((parts["q"], parts["k"], parts["v"]), dim=0)
        return ((self.format_tensor_name(gguf.MODEL_TENSOR.SSM_CONV1D, bid), fused),)

    def _map_sublayer_tensor(self, bid: int, rest: str, data: Tensor) -> Iterable[tuple[str, Tensor]]:
        is_gdp = self._blocks[bid]["mixer_type"] == "gdp"

        # Wide residual logits (always F32)
        if rest in ("attention_connection.reader.read_logit", "attention_wide_residual.read_logit"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_WIDE_RES_READ, bid), data.float()),)
        if rest in ("attention_connection.writer.write_logit", "attention_wide_residual.write_logit"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_WIDE_RES_WRITE, bid), data.float()),)
        if rest in ("attention_connection.writer.discount.retention_logit", "attention_wide_residual.retention_logit"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_WIDE_RES_RETENTION, bid), data.float()),)
        if rest in ("ffn_connection.reader.read_logit", "ffn_wide_residual.read_logit"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_WIDE_RES_READ, bid), data.float()),)
        if rest in ("ffn_connection.writer.write_logit", "ffn_wide_residual.write_logit"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_WIDE_RES_WRITE, bid), data.float()),)
        if rest in ("ffn_connection.writer.discount.retention_logit", "ffn_wide_residual.retention_logit"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_WIDE_RES_RETENTION, bid), data.float()),)
        if rest in ("shortcut_moe_reader.read_logit", "mlp.shortcut_wide_residual.read_logit"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_SHORTCUT_WIDE_RES_READ, bid), data.float()),)

        # Norms
        if rest in ("attention_norm.weight", "input_layernorm.weight"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_NORM, bid), data),)
        if rest in ("ffn_norm.weight", "post_attention_layernorm.weight"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_NORM, bid), data),)
        if rest in ("shortcut_moe_pre_norm.weight", "mlp.shortcut_norm.weight"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_SHORTCUT_NORM, bid), data),)

        # Normalize optional HF prefixes
        norm_rest = rest
        if norm_rest.startswith("self_attn."):
            norm_rest = "attention." + norm_rest[len("self_attn."):]
        elif norm_rest.startswith("mlp."):
            norm_rest = norm_rest[len("mlp."):]

        if is_gdp:
            if norm_rest in ("attention.wq.weight", "attention.q_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), data),)
            if norm_rest in ("attention.wk.weight", "attention.k_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid), data),)
            if norm_rest in ("attention.wv.weight", "attention.v_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid), data),)
            if norm_rest in ("attention.wo_gate.weight", "attention.o_gate.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_GATE, bid), data),)
            if norm_rest == "attention.w_decay.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.SSM_ALPHA, bid), data),)
            if norm_rest == "attention.w_beta.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.SSM_BETA, bid), data),)
            if norm_rest == "attention.q_conv1d.weight":
                return self._emit_conv1d_if_ready(bid, "q", data)
            if norm_rest == "attention.k_conv1d.weight":
                return self._emit_conv1d_if_ready(bid, "k", data)
            if norm_rest == "attention.v_conv1d.weight":
                return self._emit_conv1d_if_ready(bid, "v", data)
            if norm_rest in ("attention.decay.A_log", "attention.A_log"):
                # Fold -exp(A_log) at conversion time (no .weight suffix, matches LLM_TENSOR_SSM_A_NOSCAN)
                return ((gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.SSM_A].format(bid=bid), -torch.exp(data.float())),)
            if norm_rest in ("attention.decay.dt_bias", "attention.dt_bias"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.SSM_DT, bid, ".bias"), data.float()),)
            if norm_rest == "attention.o_norm.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.SSM_NORM, bid), data),)
            if norm_rest in ("attention.wo.weight", "attention.o_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.SSM_OUT, bid), data),)
        else:
            # Sparse MQA + DSA indexer
            if norm_rest in ("attention.wq.weight", "attention.q_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), data),)
            if norm_rest in ("attention.wk.weight", "attention.k_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid), data),)
            if norm_rest in ("attention.wv.weight", "attention.v_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid), data),)
            if norm_rest in ("attention.wo.weight", "attention.o_proj.weight"):
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_OUT, bid), data),)
            if norm_rest == "attention.indexer.q_input_norm.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_Q_NORM, bid, ".weight"), data),)
            if norm_rest == "attention.indexer.q_input_norm.bias":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_Q_NORM, bid, ".bias"), data),)
            if norm_rest == "attention.indexer.wq_b.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_ATTN_Q_B, bid), data),)
            if norm_rest == "attention.indexer.wk.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_ATTN_K, bid), data),)
            if norm_rest == "attention.indexer.k_norm.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_K_NORM, bid, ".weight"), data),)
            if norm_rest == "attention.indexer.k_norm.bias":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_K_NORM, bid, ".bias"), data),)
            if norm_rest == "attention.indexer.weights_proj.weight":
                return ((self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_PROJ, bid), data),)

        # Dense FFN ('-')
        if norm_rest in ("ffn.ffn.w1.weight", "feed_forward.w1.weight", "w1.weight", "up_proj.weight"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid), data),)
        if norm_rest in ("ffn.ffn.w2.weight", "feed_forward.w2.weight", "w2.weight", "down_proj.weight"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN, bid), data),)

        # Latent Shortcut MoE ('E')
        if norm_rest == "gate.weight":
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_INP, bid), data.float()),)
        if norm_rest == "router_biases":
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_EXP_PROBS_B, bid, ".bias"), data.float()),)
        if norm_rest == "routed_expert_down_proj.weight":
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_ROUTED_DOWN, bid), data),)
        if norm_rest == "routed_expert_norm.weight":
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_ROUTED_NORM, bid), data),)
        if norm_rest == "routed_expert_up_proj.weight":
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_ROUTED_UP, bid), data),)
        if norm_rest in ("shared_experts.w1.weight", "shared_experts.up_proj.weight"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP_SHEXP, bid), data),)
        if norm_rest in ("shared_experts.w2.weight", "shared_experts.down_proj.weight"):
            return ((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_SHEXP, bid), data),)

        raise ValueError(f"Unexpected Mistral 5 tensor at block {bid}: {rest!r}")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Global tensors
        if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight", "model.embed_tokens.weight", "language_model.model.embed_tokens.weight"):
            yield (gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.TOKEN_EMBD] + ".weight", data_torch)
            return
        if name in ("norm.weight", "model.norm.weight", "language_model.model.norm.weight"):
            yield (gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.OUTPUT_NORM] + ".weight", data_torch)
            return
        if name in ("output.weight", "lm_head.weight", "language_model.lm_head.weight"):
            yield (gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.OUTPUT] + ".weight", data_torch)
            return
        if name in ("wide_residual_readout.read_logit", "model.wide_residual_readout.read_logit", "language_model.model.wide_residual_readout.read_logit"):
            yield (gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.WIDE_RES_READOUT] + ".weight", data_torch.float())
            return

        m = _LAYER_RE.match(name)
        if m is None:
            raise ValueError(f"Unexpected global Mistral 5 tensor: {name!r}")

        mapped_bid = self._to_block_idx(int(m.group(1)))
        yield from self._map_sublayer_tensor(mapped_bid, m.group(2), data_torch)

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._conv_parts:
            leftover = {bid: sorted(parts.keys()) for bid, parts in self._conv_parts.items()}
            raise ValueError(f"Unpaired GDP conv1d tensors: {leftover}")
        if self._has_mxfp4_experts:
            self._is_mxfp4 = True
            self.ftype = gguf.LlamaFileType.MOSTLY_MXFP4_MOE


class Mistral5NativeModel(Mistral5Model):
    """Mistral 5 (NemoChonk) in official Mistral consolidated format (--mistral-format)."""
    model_arch = gguf.MODEL_ARCH.MISTRAL5
    is_mistral_format = True
