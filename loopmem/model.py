from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from loopmem import config as C
from loopmem.flops import default_d_ff_for_arm
from loopmem.tokens import FACT, PAD


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Rotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor):
        freqs = torch.outer(pos.float(), self.inv_freq.to(device=q.device, dtype=torch.float32))
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, None, :, :].to(dtype=q.dtype)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, None, :, :].to(dtype=q.dtype)
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def causal_conv3(
    conv: nn.Conv1d,
    x: torch.Tensor,
    pad_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly causal within-session 1D conv (kernel_size=3):
    left-padded by 2 zeros ONLY so token t depends solely on tokens {t-2, t-1, t} of the current session.
    Zero cross-session state; PAD positions are zeroed before and after."""
    if pad_mask is not None:
        m = (~pad_mask).unsqueeze(-1).to(dtype=x.dtype)
        x = x * m
    xc = F.pad(x.transpose(1, 2), (2, 0))
    out = conv(xc).transpose(1, 2)
    if pad_mask is not None:
        out = out * m
    return out


def topk_st(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Straight-through sparse top-k softmax: exact k nonzeros in forward, dense+sparse gradient in backward."""
    k_eff = min(k, logits.size(-1))
    w_dense = F.softmax(logits, dim=-1)
    top_v, top_i = logits.topk(k_eff, dim=-1)
    w_sparse = torch.zeros_like(logits).scatter_(-1, top_i, F.softmax(top_v, dim=-1))
    return w_sparse + (w_dense - w_dense.detach())


class CausalAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        # Strictly causal depthwise token-shift conv (enables 2-hop induction alongside RoPE).
        self.short_conv = nn.Conv1d(d, d, kernel_size=3, padding=0, groups=d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.rope = Rotary(self.head_dim)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x = x + causal_conv3(self.short_conv, x, pad_mask)
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.rope(q, k, pos)
        if not bool(pad_mask.any()):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Additive mask: 0 = allowed, -inf = blocked. Never pass a bool mask on PyTorch 2.11.
            forbidden = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
            attn_mask = torch.zeros(t, t, device=x.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(forbidden, torch.finfo(q.dtype).min)
            attn_mask = attn_mask.view(1, 1, t, t).expand(b, 1, t, t).clone()
            attn_mask = attn_mask.masked_fill(pad_mask[:, None, None, :], torch.finfo(q.dtype).min)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(out)


class InLLMSparseAssocTable(nn.Module):
    """Chocolate in-LLM Sparse Associative-Memory Table (multi-head top-k learned key-value table inside blocks).
    Strictly token-local (no cross-token or cross-session state), backed by batched Tensor-Core GEMMs."""

    def __init__(
        self,
        d: int,
        n_entries: int = C.IN_LLM_ENTRIES,
        n_heads: int = C.IN_LLM_HEADS,
        k: int = C.IN_LLM_K,
    ):
        super().__init__()
        eff_heads = min(n_heads, d)
        while d % eff_heads != 0:
            eff_heads -= 1
        self.h = eff_heads
        self.dh = d // eff_heads
        self.n_entries = min(n_entries, max(16, d))
        self.k = min(k, self.n_entries)

        self.q_proj = nn.Linear(d, d, bias=False)
        self.keys = nn.Parameter(F.normalize(torch.randn(self.h, self.n_entries, self.dh), dim=-1))
        self.vals = nn.Parameter(torch.randn(self.h, self.n_entries, self.dh) * 0.02)
        self.out_proj = nn.Linear(d, d)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.log_temp = nn.Parameter(torch.tensor(math.log(8.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        dt = x.dtype
        q = F.normalize(self.q_proj(x).view(b, t, self.h, self.dh).float(), dim=-1).to(dt)
        k = F.normalize(self.keys.float(), dim=-1).to(dt)
        scale = self.log_temp.exp().clamp(1.0, 50.0).to(dt)
        qh = q.permute(2, 0, 1, 3).reshape(self.h, b * t, self.dh)
        scores = torch.bmm(qh, k.transpose(1, 2)) * scale
        sdt = scores.dtype
        k_eff = min(self.k, scores.size(-1))
        tv, ti = scores.topk(k_eff, dim=-1)
        w_sparse = torch.zeros_like(scores).scatter_(-1, ti, F.softmax(tv.float(), dim=-1).to(sdt))
        w_dense = F.softmax(scores.float(), dim=-1).to(sdt)
        w = w_sparse + (w_dense - w_dense.detach())
        picked = torch.bmm(w, self.vals.to(sdt)).view(self.h, b, t, self.dh).permute(1, 2, 0, 3).reshape(b, t, d)
        return self.out_proj(picked.to(dt))


class Block(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        d_ff: int,
        in_llm_sparse: bool = False,
        in_llm_entries: int = C.IN_LLM_ENTRIES,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalAttention(d, n_heads)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d),
        )
        self.sparse_table = InLLMSparseAssocTable(d, n_entries=in_llm_entries) if in_llm_sparse else None

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), pad_mask, pos)
        h = self.ln2(x)
        y = self.mlp(h)
        if self.sparse_table is not None:
            y = y + self.sparse_table(h)
        return x + y


class PermanentMemory(nn.Module):
    """Vanilla continuous 1,024-slot PermanentMemory (dense softmax read/write, NO sparse top-k table).
    Uses fp32 math, normalized keys with learned temperature, causal k=3 local Q/K/V projections,
    per-token write gate, and un-amplified gated superposition + per-slot LayerNorm."""

    def __init__(self, d: int, n_slots: int, usage_deflect: bool = True):
        super().__init__()
        self.d = d
        self.n_slots = n_slots
        self.usage_deflect = bool(usage_deflect)
        init_k = F.normalize(torch.randn(n_slots, d), dim=-1)
        init_v = torch.randn(n_slots, d) * 0.01
        self.init_k = nn.Parameter(init_k)
        self.init_v = nn.Parameter(init_v)

        self.ln_r = nn.LayerNorm(d)
        self.ln_w = nn.LayerNorm(d)
        self.conv_q = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.conv_k = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.conv_v = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.write_ln = nn.LayerNorm(d)

        self.tok_gate = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.tok_gate_out = nn.Linear(d, 1)
        nn.init.constant_(self.tok_gate_out.bias, -1.5)

        self.gate = nn.Linear(2 * d, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, C.GATE_BIAS)

        self.read_out = nn.Linear(d, d)
        self.log_temp = nn.Parameter(torch.tensor(math.log(16.0)))
        # Retained in state_dict for full checkpoint compatibility; disabled via --no-usage-deflect
        # because write-only -usage deflection on fixed mem_k misaligns write vs read buckets.
        self.usage_scale = nn.Parameter(
            torch.tensor(0.05 if self.usage_deflect else 0.0),
            requires_grad=self.usage_deflect,
        )

    def initial_state(self, batch: int, device: torch.device):
        k = self.init_k.float().unsqueeze(0).expand(batch, -1, -1).contiguous().to(device)
        v = self.init_v.float().unsqueeze(0).expand(batch, -1, -1).contiguous().to(device)
        usage = torch.zeros(batch, self.n_slots, device=device, dtype=torch.float32)
        return k, v, usage

    def read(
        self,
        x: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x32 = x.float()
            q = F.normalize(causal_conv3(self.conv_q, self.ln_r(x32), pad_mask), dim=-1)
            mk = F.normalize(mem_k.float(), dim=-1)
            temp = self.log_temp.exp().clamp(1.0, 60.0)
            attn = torch.softmax((q @ mk.transpose(-2, -1)) * temp, dim=-1)
            read = attn @ mem_v.float()
            out = self.read_out(read)
        return x + out.to(dtype=x.dtype)

    def write(
        self,
        x: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        usage: torch.Tensor,
        pad_mask: torch.Tensor,
    ):
        with torch.amp.autocast("cuda", enabled=False):
            xl = self.ln_w(x.float())
            wk = F.normalize(causal_conv3(self.conv_k, xl, pad_mask), dim=-1)
            wv = self.write_ln(causal_conv3(self.conv_v, xl, pad_mask))
            beta = torch.sigmoid(self.tok_gate_out(causal_conv3(self.tok_gate, xl, pad_mask)))
            beta = beta.masked_fill(pad_mask.unsqueeze(-1), 0.0)

            mk = F.normalize(mem_k.float(), dim=-1)
            mv = mem_v.float()
            temp = self.log_temp.exp().clamp(1.0, 60.0)
            scores = (wk @ mk.transpose(-2, -1)) * temp
            if self.usage_deflect:
                scores = scores - self.usage_scale.abs() * usage.unsqueeze(1)
            attn = torch.softmax(scores, dim=-1) * beta  # (B, T, S)

            write_mass = attn.sum(dim=1)  # (B, S)
            delta = attn.transpose(1, 2) @ wv  # (B, S, D)
            erase = torch.tanh(write_mass.unsqueeze(-1)) * torch.sigmoid(self.gate(torch.cat([mv, delta], dim=-1)))
            mem_v_new = F.layer_norm((1.0 - erase) * mv + delta, (self.d,))
            usage = usage + write_mass.detach()
        return mem_k, mem_v_new, usage


class SparseAssociativeMemory(nn.Module):
    """Chocolate 1,024-slot Multi-Head Kanerva Sparse Associative-Memory Table.
    - 1,024 slots factored into H=16 associative sub-tables of 64 slots each (16 * 64 = 1,024 slots).
    - Straight-Through Top-k (k=2) sparse slot routing per head in both read and write.
    - Un-amplified Kanerva superposition + gated erase + per-slot LayerNorm in fp32."""

    def __init__(
        self,
        d: int,
        n_slots: int,
        n_heads: int = C.MEM_HEADS,
        k_sparse: int = C.MEM_K_SPARSE,
    ):
        super().__init__()
        self.d = d
        self.n_slots = n_slots
        eff_h = min(n_heads, max(1, n_slots // 2), d)
        while eff_h > 1 and (n_slots % eff_h != 0 or d % eff_h != 0):
            eff_h -= 1
        self.h = eff_h
        self.sh = n_slots // eff_h
        self.dv = d // eff_h
        self.k = min(k_sparse, self.sh)

        init_k = F.normalize(torch.randn(self.h, self.sh, self.dv), dim=-1).reshape(n_slots, self.dv)
        init_v = torch.randn(n_slots, self.dv) * 0.01
        self.init_k = nn.Parameter(init_k)
        self.init_v = nn.Parameter(init_v)

        self.ln_r = nn.LayerNorm(d)
        self.ln_w = nn.LayerNorm(d)
        self.conv_q = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.conv_k = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.conv_v = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.write_ln = nn.LayerNorm(d)

        self.tok_gate = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.tok_gate_out = nn.Linear(d, self.h)
        nn.init.constant_(self.tok_gate_out.bias, -1.5)

        self.gate = nn.Linear(2 * self.dv, self.dv)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, C.GATE_BIAS)

        self.read_out = nn.Linear(d, d)
        self.log_temp = nn.Parameter(torch.tensor(math.log(8.0)))

    def initial_state(self, batch: int, device: torch.device):
        k = self.init_k.float().unsqueeze(0).expand(batch, -1, -1).contiguous().to(device)
        v = self.init_v.float().unsqueeze(0).expand(batch, -1, -1).contiguous().to(device)
        usage = torch.zeros(batch, self.n_slots, device=device, dtype=torch.float32)
        return k, v, usage

    def read(
        self,
        x: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            b, t, d = x.shape
            q = F.normalize(
                causal_conv3(self.conv_q, self.ln_r(x.float()), pad_mask).view(b, t, self.h, self.dv),
                dim=-1,
            )
            mk = F.normalize(mem_k.float().view(b, self.h, self.sh, self.dv), dim=-1)
            mv = mem_v.float().view(b, self.h, self.sh, self.dv)
            temp = self.log_temp.exp().clamp(1.0, 50.0)
            scores = torch.einsum("bthd,bhsd->bths", q, mk) * temp
            w = topk_st(scores, self.k)
            read_h = torch.einsum("bths,bhsd->bthd", w, mv).reshape(b, t, d)
            out = self.read_out(read_h)
        return x + out.to(dtype=x.dtype)

    def write(
        self,
        x: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        usage: torch.Tensor,
        pad_mask: torch.Tensor,
    ):
        with torch.amp.autocast("cuda", enabled=False):
            b, t, d = x.shape
            xl = self.ln_w(x.float())
            wk = F.normalize(causal_conv3(self.conv_k, xl, pad_mask).view(b, t, self.h, self.dv), dim=-1)
            wv = self.write_ln(causal_conv3(self.conv_v, xl, pad_mask)).view(b, t, self.h, self.dv)
            beta = torch.sigmoid(self.tok_gate_out(causal_conv3(self.tok_gate, xl, pad_mask)))
            beta = beta.masked_fill(pad_mask.unsqueeze(-1), 0.0)

            mk = F.normalize(mem_k.float().view(b, self.h, self.sh, self.dv), dim=-1)
            vh = mem_v.float().view(b, self.h, self.sh, self.dv)
            temp = self.log_temp.exp().clamp(1.0, 50.0)
            scores = torch.einsum("bthd,bhsd->bths", wk, mk) * temp
            w = topk_st(scores, self.k) * beta.unsqueeze(-1)

            mass = w.sum(dim=1)  # (B, H, Sh)
            delta = torch.einsum("bths,bthd->bhsd", w, wv)
            erase = torch.tanh(mass.unsqueeze(-1)) * torch.sigmoid(self.gate(torch.cat([vh, delta], dim=-1)))
            vh_new = F.layer_norm((1.0 - erase) * vh + delta, (self.dv,))
            mem_v_new = vh_new.reshape(b, self.n_slots, self.dv)
            usage = usage + mass.reshape(b, self.n_slots).detach()
        return mem_k, mem_v_new, usage


@dataclass
class SessionAux:
    pos0: int
    layer_passes: int
    mem_reads: int
    slot_norm: float
    usage_entropy: float
    mem_writes: int = 0


@torch._dynamo.disable
def _mem_aux_stats(mem_v: torch.Tensor, usage: torch.Tensor) -> tuple[float, float]:
    slot_norm = float(mem_v.detach().norm(dim=-1).mean().item())
    p = usage.detach()
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    usage_entropy = float((-(p * p.clamp_min(1e-8).log()).sum(dim=-1)).mean().item())
    return slot_norm, usage_entropy


class LoopedMemoryTransformer(nn.Module):
    def __init__(
        self,
        arm: str,
        d_model: int = C.D_MODEL,
        n_heads: int = C.N_HEADS,
        d_ff: int | None = None,
        n_slots: int = C.N_SLOTS,
        vocab: int = C.VOCAB_SIZE,
        mem_aware_write: bool = False,
        loop_step_emb: bool = False,
        in_llm_entries: int | None = None,
        usage_deflect: bool | None = None,
    ):
        super().__init__()
        self.arm = arm
        self.flavor = C.arm_flavor(arm)
        self.base = C.base_arm(arm)
        self.sleep_mode = C.is_sleep_arm(arm)
        self.looped = self.base != "C"
        self.use_memory = self.base != "A"
        self.reset_each_session = self.base == "D"
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_slots = n_slots
        self.mem_aware_write = bool(mem_aware_write)
        self.loop_step_emb = bool(loop_step_emb)
        if usage_deflect is None:
            self.usage_deflect = arm != "Sleep-B"
        else:
            self.usage_deflect = bool(usage_deflect)
        eff_dff = default_d_ff_for_arm(arm, d_ff, d_model=d_model)
        self.d_ff = eff_dff
        eff_entries = (
            in_llm_entries
            if in_llm_entries is not None
            else (C.LARGE_IN_LLM_ENTRIES if d_model >= C.LARGE_D_MODEL else C.IN_LLM_ENTRIES)
        )
        in_llm_sparse = self.flavor == "chocolate"

        self.embed = nn.Embedding(vocab, d_model, padding_idx=PAD)
        self.embed.weight.data[PAD].zero_()
        self.prelude = nn.ModuleList(
            Block(d_model, n_heads, eff_dff, in_llm_sparse, eff_entries) for _ in range(C.N_PRELUDE)
        )
        self.core = nn.ModuleList(
            Block(d_model, n_heads, eff_dff, in_llm_sparse, eff_entries) for _ in range(C.N_CORE)
        )
        self.coda = nn.ModuleList(
            Block(d_model, n_heads, eff_dff, in_llm_sparse, eff_entries) for _ in range(C.N_CODA)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        if self.use_memory:
            if self.flavor == "chocolate":
                self.memory: nn.Module | None = SparseAssociativeMemory(d_model, n_slots)
            else:
                self.memory = PermanentMemory(d_model, n_slots, usage_deflect=self.usage_deflect)
        else:
            self.memory = None

        if self.loop_step_emb and self.looped:
            self.step_emb: nn.Embedding | None = nn.Embedding(C.MAX_LOOP_EMB, d_model)
            nn.init.zeros_(self.step_emb.weight)
        else:
            self.step_emb = None

        if self.mem_aware_write and self.looped and self.use_memory:
            # Retained in state_dict so pre-fix --v2 checkpoints load cleanly; memory writes always use post-loop loop_out.
            self.write_loop_gate: nn.Parameter | None = nn.Parameter(torch.zeros(1), requires_grad=False)
        else:
            self.write_loop_gate = None

        self._kv_cache = None
        self._loop_state = None
        self._conv_state = None
        self._position_offset = 0
        self.last_aux: SessionAux | None = None

    def assert_session_cleared(self) -> None:
        assert self._kv_cache is None, "KV cache leaked across sessions"
        assert self._loop_state is None, "loop state leaked across sessions"
        assert self._conv_state is None, "conv state leaked across sessions"
        assert self._position_offset == 0, "position offset leaked across sessions"

    def clear_transient(self) -> None:
        self._kv_cache = None
        self._loop_state = None
        self._conv_state = None
        self._position_offset = 0

    def session(
        self,
        tokens: torch.Tensor,
        mem_k: torch.Tensor | None,
        mem_v: torch.Tensor | None,
        usage: torch.Tensor | None,
        L: int,
        write: bool = True,
    ):
        self.assert_session_cleared()
        pad_mask = tokens.eq(PAD)
        b, t = tokens.shape
        pos = torch.arange(t, device=tokens.device)
        if not torch.compiler.is_compiling():
            assert int(pos[0].item()) == 0
        x0 = self.embed(tokens)
        x = x0

        layer_passes = 0
        mem_reads = 0
        mem_writes = 0

        def apply_block(block: Block, h: torch.Tensor) -> torch.Tensor:
            nonlocal layer_passes
            layer_passes += 1
            return block(h, pad_mask, pos)

        def mem_read(h: torch.Tensor) -> torch.Tensor:
            nonlocal mem_reads
            if not self.use_memory:
                return h
            assert self.memory is not None and mem_k is not None and mem_v is not None
            mem_reads += 1
            return self.memory.read(h, mem_k, mem_v, pad_mask)

        if self.sleep_mode:
            # Optional Sleep arm (Lee et al., "Do Language Models Need Sleep?", arXiv:2605.26099):
            # 1) Wake phase: read facts & answer questions with ONE pass of core (no extra loops).
            # 2) Sleep phase: when the context holds a fact batch (no new input), run exact N=L offline
            #    consolidation loops over the stored context (each loop reads permanent memory, runs core,
            #    and writes into permanent memory via its normal write rule).
            # 3) Clear all transient context immediately after sleep; later recall uses permanent memory only.
            assert L >= 1, f"sleep loops N must be >= 1, got {L}"
            assert self.memory is not None and mem_k is not None and mem_v is not None and usage is not None
            non_pad = (~pad_mask).unsqueeze(-1).to(dtype=x.dtype)
            if self.mem_aware_write:
                x = apply_block(self.prelude[0], x)
                x = mem_read(x)
                x = apply_block(self.prelude[1], x)
                if self.step_emb is not None:
                    sv = self.step_emb.weight[0].to(dtype=x.dtype)
                    x = x + sv.view(1, 1, -1) * non_pad
                for block in self.core:
                    x = apply_block(block, x)
            else:
                for block in self.prelude:
                    x = apply_block(block, x)
                x = mem_read(x)
                if self.step_emb is not None:
                    sv = self.step_emb.weight[0].to(dtype=x.dtype)
                    x = x + sv.view(1, 1, -1) * non_pad
                for block in self.core:
                    x = apply_block(block, x)
            h_wake = x
            wake_out = x
            for block in self.coda:
                wake_out = apply_block(block, wake_out)
            logits = self.lm_head(self.ln_f(wake_out))

            do_sleep = write and (True if torch.compiler.is_compiling() else bool((tokens == FACT).any().item()))
            if do_sleep:
                h_sleep = h_wake
                for s_idx in range(L):
                    h_sleep = mem_read(h_sleep)
                    if self.step_emb is not None:
                        sv = self.step_emb.weight[min(s_idx + 1, self.step_emb.num_embeddings - 1)].to(dtype=h_sleep.dtype)
                        h_sleep = h_sleep + sv.view(1, 1, -1) * non_pad
                    for block in self.core:
                        h_sleep = apply_block(block, h_sleep)
                    mem_k, mem_v, usage = self.memory.write(x0 + h_sleep, mem_k, mem_v, usage, pad_mask)
                    mem_writes += 1
            slot_norm, usage_entropy = _mem_aux_stats(mem_v, usage)
            self.last_aux = SessionAux(
                pos0=0,
                layer_passes=layer_passes,
                mem_reads=mem_reads,
                slot_norm=slot_norm,
                usage_entropy=usage_entropy,
                mem_writes=mem_writes,
            )
            self.clear_transient()
            self.assert_session_cleared()
            return logits, mem_k, mem_v, usage

        if self.looped:
            assert L >= 1, f"loop depth L must be >= 1, got {L}"
            non_pad = (~pad_mask).unsqueeze(-1).to(dtype=x.dtype)
            if self.mem_aware_write:
                # Read #1 runs between prelude[0] and prelude[1] (matching CC's 100% memory-aware write),
                # and reads #2..#L run before core passes 1..L-1 so total mem_reads == L.
                x = apply_block(self.prelude[0], x)
                x = mem_read(x)
                x = apply_block(self.prelude[1], x)
                pre = x
                for l_idx in range(L):
                    if l_idx > 0:
                        x = mem_read(x)
                    if self.step_emb is not None:
                        sv = self.step_emb.weight[min(l_idx, self.step_emb.num_embeddings - 1)].to(dtype=x.dtype)
                        x = x + sv.view(1, 1, -1) * non_pad
                    for block in self.core:
                        x = apply_block(block, x)
                loop_out = x
            else:
                for block in self.prelude:
                    x = apply_block(block, x)
                pre = x
                for l_idx in range(L):
                    x = mem_read(x)
                    if self.step_emb is not None:
                        sv = self.step_emb.weight[min(l_idx, self.step_emb.num_embeddings - 1)].to(dtype=x.dtype)
                        x = x + sv.view(1, 1, -1) * non_pad
                    for block in self.core:
                        x = apply_block(block, x)
                loop_out = x
            for block in self.coda:
                x = apply_block(block, x)
        else:
            # Arm C / CC: core once, memory read at 4 points (same as B / CB at test L=4).
            x = apply_block(self.prelude[0], x)
            x = mem_read(x)
            x = apply_block(self.prelude[1], x)
            pre = x
            x = mem_read(x)
            x = apply_block(self.core[0], x)
            x = mem_read(x)
            x = apply_block(self.core[1], x)
            x = mem_read(x)
            loop_out = x
            for block in self.coda:
                x = apply_block(block, x)

        hidden = self.ln_f(x)
        logits = self.lm_head(hidden)

        if self.use_memory:
            assert self.memory is not None and mem_k is not None and mem_v is not None and usage is not None
            if write:
                write_src = x0 + loop_out
                mem_k, mem_v, usage = self.memory.write(write_src, mem_k, mem_v, usage, pad_mask)
                mem_writes = 1
            slot_norm, usage_entropy = _mem_aux_stats(mem_v, usage)
        else:
            slot_norm = 0.0
            usage_entropy = 0.0

        self.last_aux = SessionAux(
            pos0=0,
            layer_passes=layer_passes,
            mem_reads=mem_reads,
            slot_norm=slot_norm,
            usage_entropy=usage_entropy,
            mem_writes=mem_writes,
        )
        self.clear_transient()
        self.assert_session_cleared()
        return logits, mem_k, mem_v, usage


def build_model(arm: str, **kwargs) -> LoopedMemoryTransformer:
    return LoopedMemoryTransformer(arm, **kwargs)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def memory_grad_norm(model: LoopedMemoryTransformer) -> float:
    norms = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if name.startswith("memory.") or ".sparse_table." in name or name == "write_loop_gate":
            norms.append(p.grad.detach().float().norm())
    if not norms:
        return 0.0
    return float(torch.stack(norms).norm().item())
