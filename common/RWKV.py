from common.rwkv_utils.model_utils import RWKV_x060, RWKVConfig, JITMODULE, JITSCRIPT
from typing import Tuple, Optional, List, Dict, Generator, Union
import torch.nn as nn
import torch
import os


class MS_RWKV_Block(JITMODULE):

    def __init__(
        self,
        block_w: dict,
        n_embd: int,
        n_head: int,
        config: RWKVConfig,
        kernel_function=None,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.config = config
        self.kernel_function = kernel_function
        # read from scale env
        self.scale = float(os.environ.get("RWKV_SCALE", "1.0"))

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln1.weight = nn.Parameter(block_w["ln1.weight"])
        self.ln1.bias = nn.Parameter(block_w["ln1.bias"])
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln2.weight = nn.Parameter(block_w["ln2.weight"])
        self.ln2.bias = nn.Parameter(block_w["ln2.bias"])

        self.shift_linear = nn.Linear(self.n_embd*3, self.n_embd, bias=False)

        self.silu = nn.SiLU(inplace=False)

        self.att_time_maa_x1 = nn.Parameter(block_w["att.time_maa_x"])
        self.att_time_maa_x3 = nn.Parameter(block_w["att.time_maa_x3"])
        self.att_time_maa_x5 = nn.Parameter(block_w["att.time_maa_x5"])
        self.att_time_maa_x_dec = nn.Parameter(block_w["att.time_maa_dec"])
        self.att_time_maa_w = nn.Parameter(block_w["att.time_maa_w"])
        self.att_time_maa_k = nn.Parameter(block_w["att.time_maa_k"])
        self.att_time_maa_v = nn.Parameter(block_w["att.time_maa_v"])
        self.att_time_maa_r = nn.Parameter(block_w["att.time_maa_r"])
        self.att_time_maa_g = nn.Parameter(block_w["att.time_maa_g"])
        self.att_time_maa_w1 = nn.Parameter(block_w["att.time_maa_w1"])
        self.att_time_maa_w2 = nn.Parameter(block_w["att.time_maa_w2"])
        self.att_time_decay = nn.Parameter(block_w["att.time_decay"])
        self.att_time_decay_w1 = nn.Parameter(block_w["att.time_decay_w1"])
        self.att_time_decay_w2 = nn.Parameter(block_w["att.time_decay_w2"])
        self.att_time_faaaa = nn.Parameter(block_w["att.time_faaaa"])
        self.att_receptance = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_receptance.weight = nn.Parameter(block_w["att.receptance.weight"])
        self.att_key = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_key.weight = nn.Parameter(block_w["att.key.weight"])
        self.att_value = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_value.weight = nn.Parameter(block_w["att.value.weight"])
        self.att_output = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_output.weight = nn.Parameter(block_w["att.output.weight"])
        self.att_gate = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_gate.weight = nn.Parameter(block_w["att.gate.weight"])

        self.att_group_norm = nn.GroupNorm(
            num_groups=n_head, num_channels=n_embd, eps=1e-5, affine=True
        )
        self.att_group_norm.weight = nn.Parameter(block_w["att.ln_x.weight"])
        self.att_group_norm.bias = nn.Parameter(block_w["att.ln_x.bias"])

        self.ffn_time_maa_k = nn.Parameter(block_w["ffn.time_maa_k"])
        self.ffn_time_maa_r = nn.Parameter(block_w["ffn.time_maa_r"])
        self.ffn_key = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ffn_key.weight = nn.Parameter(block_w["ffn.key.weight"])
        self.ffn_receptance = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ffn_receptance.weight = nn.Parameter(block_w["ffn.receptance.weight"])
        self.ffn_value = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ffn_value.weight = nn.Parameter(block_w["ffn.value.weight"])

    @JITSCRIPT
    def channel_mixing(
        self, x: torch.Tensor, state: torch.Tensor, i: int
    ) -> torch.Tensor:

        i0 = (2 + self.head_size) * i
        sx = state[:, i0] - x
        state[:, i0] = x
        xk = torch.addcmul(x, sx, self.ffn_time_maa_k)
        xr = torch.addcmul(x, sx, self.ffn_time_maa_r)
        r = torch.sigmoid(self.ffn_receptance(xr))
        k = torch.relu(self.ffn_key(xk)).pow_(2)
        output = r * self.ffn_value(k)
        return output

    @JITSCRIPT
    def channel_mixing_parallel(
        self, x: torch.Tensor, state: torch.Tensor, i: int, training: bool
    ) -> torch.Tensor:

        i0 = (2 + self.head_size) * i

        sx_lerp = torch.empty_like(x)
        sx_lerp[:, 0] = state[:, i0] - x[:, 0]

        sx_lerp[:, 1:] = x[:, :-1] - x[:, 1:]

        state[:, i0] = x[:, -1]

        xk = torch.addcmul(x, sx_lerp, self.ffn_time_maa_k)
        xr = torch.addcmul(x, sx_lerp, self.ffn_time_maa_r)

        r = torch.sigmoid(self.ffn_receptance(xr))  # [Batch, L, n_embd]
        k = (
            torch.relu(self.ffn_key(xk)).pow_(2)
            if not training
            else torch.relu(self.ffn_key(xk)).pow(2)
        )

        output = r * self.ffn_value(k)
        return output

    def time_mixing(self, x: torch.Tensor, state: torch.Tensor, i: int) -> torch.Tensor:

        batch_size, H, S = x.size(0), self.n_head, self.head_size
        r, w, k, v, g, state = self.time_mixing_jit(x, state, i, batch_size, H, S)
        x, state = self.apply_time_mixxing_kernel(
            r,
            w,
            k,
            v,
            state,
            i,
            batch_size,
            1,
            H,
            S,
            backend=self.config.prefill_kernel,
            training=False,
        )
        x = self.time_mixing_jit2(x, g)
        return x

    @JITSCRIPT
    def time_mixing_jit(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        i: int,
        batch_size: int,
        H: int,
        S: int,
    ):
        i1 = (2 + S) * i + 1

        sx = state[:, i1] - x
        state[:, i1] = x

        xxx = torch.addcmul(x, sx, self.att_time_maa_x)
        xxx = torch.tanh(xxx @ self.att_time_maa_w1).view(batch_size, 5, 1, -1)
        xxx = torch.matmul(xxx, self.att_time_maa_w2).view(batch_size, 5, -1)
        mw, mk, mv, mr, mg = xxx.unbind(dim=1)

        xw, xk, xv, xr, xg = (
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty_like(x),
        )
        torch.addcmul(x, sx, self.att_time_maa_w + mw, out=xw)
        torch.addcmul(x, sx, self.att_time_maa_k + mk, out=xk)
        torch.addcmul(x, sx, self.att_time_maa_v + mv, out=xv)
        torch.addcmul(x, sx, self.att_time_maa_r + mr, out=xr)
        torch.addcmul(x, sx, self.att_time_maa_g + mg, out=xg)

        w = self.att_time_decay + (
            torch.tanh(xw @ self.att_time_decay_w1) @ self.att_time_decay_w2
        )

        w = -torch.exp(w.view(batch_size, 1, H, S))

        r = self.att_receptance(xr).view(batch_size, 1, H, S)
        k = self.att_key(xk).view(batch_size, 1, H, S)
        v = self.att_value(xv).view(batch_size, 1, H, S)
        g = self.silu(self.att_gate(xg))

        return r, w, k, v, g, state

    @JITSCRIPT
    def time_mixing_jit2(self, x: torch.Tensor, g):
        return self.att_output(self.att_group_norm(x.flatten(start_dim=1)) * g)

    def time_mixing_parallel(
        self, x: torch.Tensor, state: torch.Tensor, i: int, training: bool = False, scale_num=3
    ) -> torch.Tensor:

        batch_size, L, H, S = x.size(0), x.size(1), self.n_head, self.head_size
        r, w, k, v, g, state = self.time_mixing_parallel_jit1(
            x, state, i, batch_size, L, H, S, scale_num
        )
        x, state = self.apply_time_mixxing_kernel(
            r,
            w,
            k,
            v,
            state,
            i,
            batch_size,
            L,
            H,
            S,
            backend=self.config.prefill_kernel,
            training=training,
        )
        x = self.time_mixing_parallel_jit2(x, g, batch_size, L)
        return x, state

    def ms_time_shift(self, x: torch.Tensor, state: torch.Tensor, i: int, batch_size:int, L:int, S: int, scale_num=3):
        # multi-scale time-shift
        i1 = (2 + S) * i + 1
        if scale_num == 2:
            sx_lerp = torch.empty_like(x)
            sx_lerp[:, 0] = state[:, i1] - x[:, 0]
            sx_lerp[:, 1:] = x[:, :-1] - x[:, 1:]
            w_multi_x = torch.addcmul(x, sx_lerp, self.att_time_maa_x_dec)
            xxx = torch.tanh(w_multi_x @ self.att_time_maa_w1).view(batch_size, L, 5, 1, -1)
            xxx = torch.matmul(xxx, self.att_time_maa_w2).view(
                batch_size, L, 5, -1
            )  # [Batch, L, 5, n_embd]
            return xxx, w_multi_x

        sx_lerp1, sx_lerp3, sx_lerp5 = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)

        sx_lerp1[:, 0] = state[:, i1] - x[:, 0]
        sx_lerp1[:, 1:] = x[:, :-1] - x[:, 1:]

        sx_lerp3[:, 0:3] = state[:, i1:i1+3] - x[:, 0:3]
        sx_lerp3[:, 3:] = x[:, :-3] - x[:, 3:]

        sx_lerp5[:, 0:5] = state[:, i1:i1+5] - x[:, 0:5]
        sx_lerp5[:, 5:] = x[:, :-5] - x[:, 5:]

        att_time_maa_x = (1 - self.att_time_maa_x1 - self.att_time_maa_x3 - self.att_time_maa_x5)
        w_multi_x = att_time_maa_x * x \
              + sx_lerp1 * self.att_time_maa_x1 \
              + sx_lerp3 * self.att_time_maa_x3 \
              + sx_lerp5 * self.att_time_maa_x5
        # att_time_maa_w1: [n_embd, 160]
        xxx = torch.tanh(w_multi_x @ self.att_time_maa_w1).view(batch_size, L, 5, 1, -1)
        xxx = torch.matmul(xxx, self.att_time_maa_w2).view(
            batch_size, L, 5, -1
        )  # [Batch, L, 5, n_embd]

        return xxx, w_multi_x


    @JITSCRIPT
    def time_mixing_parallel_jit1(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        i: int,
        batch_size: int,
        L: int,
        H: int,
        S: int,
        scale_num=3
    ):
        xxx, w_multi_x = self.ms_time_shift(x, state, i, batch_size, L, S, scale_num=scale_num)

        mw, mk, mv, mr, mg = xxx.unbind(dim=2)  # [10, 100, n_embd]

        xw_t2 = self.att_time_maa_w + mw
        xw = torch.addcmul(x, w_multi_x, xw_t2)

        xk_t2 = self.att_time_maa_k + mk
        xk = torch.addcmul(x, w_multi_x, xk_t2)

        xv_t2 = self.att_time_maa_v + mv
        xv = torch.addcmul(x, w_multi_x, xv_t2)

        xr_t2 = self.att_time_maa_r + mr
        xr = torch.addcmul(x, w_multi_x, xr_t2)

        xg_t2 = self.att_time_maa_g + mg
        xg = torch.addcmul(x, w_multi_x, xg_t2)

        w = self.att_time_decay + (
            torch.tanh(xw @ self.att_time_decay_w1) @ self.att_time_decay_w2
        )
        w = -torch.exp(w.view(batch_size, L, H, S))

        r = self.att_receptance(xr).view(batch_size, L, H, S)
        k = self.att_key(xk).view(batch_size, L, H, S)
        v = self.att_value(xv).view(batch_size, L, H, S)
        g = self.silu(self.att_gate(xg))  # [10, 100, n_embd]

        return r, w, k, v, g, state

    def apply_time_mixxing_kernel(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        state: torch.Tensor,
        i: int,
        batch_size: int,
        L: int,
        H: int,
        S: int,
        backend: str = "torch",
        training: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the time mixing kernel operation with support for multiple backend implementations.

        This function implements the core time mixing operation of the RWKV model,
        offering different backend options for computation:

        - "torch": Native PyTorch implementation. Uses built-in PyTorch operations,
                which may be slower on certain hardware.

        - "torch-manual": Manual implementation with PyTorch, using FP32 for backward pass.
                        Suitable for scenarios requiring precise gradients.

        - "triton": Triton backend implementation, computing in FP32.
                    Offers a good balance between performance and precision.

        - "triton-chunk": chunk rwkv Triton backend, computing at input precision.
                        Provides optimal performance but may introduce some precision loss.
                        Suitable for state fine-tuning but not recommended for full fine-tuning
                        due to potentially larger gradient errors.

        Args:
            r, w, k, v (torch.Tensor): Input tensors
            state (torch.Tensor): State tensor
            i (int): Current head index being processed
            batch_size (int): Batch size
            L (int): Sequence length
            H (int): Number of attention heads
            S (int): State size
            backend (str): Computation backend choice, default is "torch"

        Returns:
            tuple: (x, state)
                x (torch.Tensor): Output tensor
                state (torch.Tensor): Updated state tensor
        """
        s = state[:, (2 + S) * i + 2 : (2 + S) * (i + 1)].view(batch_size, H, S, S)
        # we dont want to support cuda, since it is only supported by nvidia
        # and AMD
        if backend != "torch":
            u = self.att_time_faaaa.view(H, S)
            B = r.shape[0]
            r = r.permute(0, 2, 1, 3).contiguous()
            w = w.permute(0, 2, 1, 3).contiguous()
            k = k.permute(0, 2, 1, 3).contiguous()
            v = v.permute(0, 2, 1, 3).contiguous()

            # Apply the chosen kernel function
            # scale = -1.0 to apply scale for fp16
            o, state_layer = self.kernel_function(
                r,
                k,
                v,
                w,
                u=u,
                scale=self.scale,
                initial_state=s,
                output_final_state=True,
                training=training,
            )
            x = o.permute(0, 2, 1, 3).reshape(B, L, H * S)
            state[:, (2 + S) * i + 2 : (2 + S) * (i + 1)] = state_layer.view(
                batch_size, S, -1
            )

        else:
            x, state_layer = self.native_torch_time_mixing_kernel(
                r, w.unsqueeze(-1), k, v, s, batch_size, L, H, S, scale=self.scale
            )
            state[:, (2 + S) * i + 2 : (2 + S) * (i + 1)] = state_layer.view(
                batch_size, S, -1
            )
        return x, state

    @JITSCRIPT
    def native_torch_time_mixing_kernel(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        s: torch.Tensor,
        batch_size: int,
        L: int,
        H: int,
        S: int,
        scale: float = 1.0,
    ):
        if scale != 1.0:
            scale = H**-0.5
            r = r * scale
            k = k * scale
            v = v * scale
        a = k.view(batch_size, L, H, S, 1) @ v.view(
            batch_size, L, H, 1, S
        )  # a: [batch_size, L, H, S, S]
        w = torch.exp(w)
        state_s = torch.zeros(
            batch_size, L + 1, H, S, S, dtype=s.dtype, device=s.device
        )
        state_s[:, 0] = s

        updated_state_s = state_s.clone()
        for l in range(L):
            ss = state_s[:, l]

            updated_state_s[:, l + 1] = torch.addcmul(a[:, l], w[:, l], ss)
        state_s = updated_state_s

        xx_t1 = self.att_time_faaaa.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        xx_t1 = xx_t1.repeat(a.shape[0], a.shape[1], a.shape[2], 1, 8)
        xx = torch.addcmul(state_s[:, :-1, :, :, :], xx_t1, a)
        xxx = r.view(batch_size, L, H, 1, S)
        x = xxx @ xx

        return x, state_s[:, -1].view(batch_size, S, -1)

    @JITSCRIPT
    def time_mixing_parallel_jit2(
        self, x: torch.Tensor, g: torch.Tensor, batch_size: int, L: int
    ):
        return self.att_output(
            self.att_group_norm(x.flatten(start_dim=2).view(batch_size * L, -1)).view(
                batch_size, L, -1
            )
            * g
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor, state: torch.Tensor, i: int) -> torch.Tensor:
        x = x + self.time_mixing(self.ln1(x), state, i)
        x = x + self.channel_mixing(self.ln2(x), state, i)
        return x

    def forward_prefill(
        self, x: torch.Tensor, state: torch.Tensor, i: int = 0, training: bool = False, scale_num=3
    ) -> torch.Tensor:
        out_tm, state_tm = self.time_mixing_parallel(self.ln1(x), state, i, training, scale_num)
        x = x + out_tm
        x = x + self.channel_mixing_parallel(self.ln2(x), state, i, training)

        return x, state_tm

class Bi_RWKV_Block(JITMODULE):

    def __init__(
        self,
        block_w: dict,
        n_embd: int,
        n_head: int,
        config: RWKVConfig,
        kernel_function=None,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.config = config
        self.kernel_function = kernel_function
        # read from scale env
        self.scale = float(os.environ.get("RWKV_SCALE", "1.0"))

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln1.weight = nn.Parameter(block_w["ln1.weight"])
        self.ln1.bias = nn.Parameter(block_w["ln1.bias"])
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln2.weight = nn.Parameter(block_w["ln2.weight"])
        self.ln2.bias = nn.Parameter(block_w["ln2.bias"])

        self.shift_linear = nn.Linear(self.n_embd*3, self.n_embd, bias=False)

        self.silu = nn.SiLU(inplace=False)

        self.att_time_maa_x1 = nn.Parameter(block_w["att.time_maa_x_bi_l"])
        self.att_time_maa_x2 = nn.Parameter(block_w["att.time_maa_x_bi_r"])
        self.att_time_maa_w = nn.Parameter(block_w["att.time_maa_w"])
        self.att_time_maa_k = nn.Parameter(block_w["att.time_maa_k"])
        self.att_time_maa_v = nn.Parameter(block_w["att.time_maa_v"])
        self.att_time_maa_r = nn.Parameter(block_w["att.time_maa_r"])
        self.att_time_maa_g = nn.Parameter(block_w["att.time_maa_g"])
        self.att_time_maa_w1 = nn.Parameter(block_w["att.time_maa_w1"])
        self.att_time_maa_w2 = nn.Parameter(block_w["att.time_maa_w2"])
        self.att_time_decay = nn.Parameter(block_w["att.time_decay"])
        self.att_time_decay_w1 = nn.Parameter(block_w["att.time_decay_w1"])
        self.att_time_decay_w2 = nn.Parameter(block_w["att.time_decay_w2"])
        self.att_time_faaaa = nn.Parameter(block_w["att.time_faaaa"])
        self.att_receptance = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_receptance.weight = nn.Parameter(block_w["att.receptance.weight"])
        self.att_key = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_key.weight = nn.Parameter(block_w["att.key.weight"])
        self.att_value = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_value.weight = nn.Parameter(block_w["att.value.weight"])
        self.att_output = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_output.weight = nn.Parameter(block_w["att.output.weight"])
        self.att_gate = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.att_gate.weight = nn.Parameter(block_w["att.gate.weight"])

        self.att_group_norm = nn.GroupNorm(
            num_groups=n_head, num_channels=n_embd, eps=1e-5, affine=True
        )
        self.att_group_norm.weight = nn.Parameter(block_w["att.ln_x.weight"])
        self.att_group_norm.bias = nn.Parameter(block_w["att.ln_x.bias"])

        self.ffn_time_maa_k = nn.Parameter(block_w["ffn.time_maa_k"])
        self.ffn_time_maa_r = nn.Parameter(block_w["ffn.time_maa_r"])
        self.ffn_key = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ffn_key.weight = nn.Parameter(block_w["ffn.key.weight"])
        self.ffn_receptance = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ffn_receptance.weight = nn.Parameter(block_w["ffn.receptance.weight"])
        self.ffn_value = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ffn_value.weight = nn.Parameter(block_w["ffn.value.weight"])

    @JITSCRIPT
    def channel_mixing(
        self, x: torch.Tensor, state: torch.Tensor, i: int
    ) -> torch.Tensor:

        i0 = (2 + self.head_size) * i
        sx = state[:, i0] - x
        state[:, i0] = x
        xk = torch.addcmul(x, sx, self.ffn_time_maa_k)
        xr = torch.addcmul(x, sx, self.ffn_time_maa_r)
        r = torch.sigmoid(self.ffn_receptance(xr))
        k = torch.relu(self.ffn_key(xk)).pow_(2)
        output = r * self.ffn_value(k)
        return output

    @JITSCRIPT
    def channel_mixing_parallel(
        self, x: torch.Tensor, state: torch.Tensor, i: int, training: bool
    ) -> torch.Tensor:

        i0 = (2 + self.head_size) * i

        sx_lerp = torch.empty_like(x)
        sx_lerp[:, 0] = state[:, i0] - x[:, 0]

        sx_lerp[:, 1:] = x[:, :-1] - x[:, 1:]

        state[:, i0] = x[:, -1]

        xk = torch.addcmul(x, sx_lerp, self.ffn_time_maa_k)
        xr = torch.addcmul(x, sx_lerp, self.ffn_time_maa_r)

        r = torch.sigmoid(self.ffn_receptance(xr))  # [Batch, L, n_embd]
        k = (
            torch.relu(self.ffn_key(xk)).pow_(2)
            if not training
            else torch.relu(self.ffn_key(xk)).pow(2)
        )

        output = r * self.ffn_value(k)
        return output

    def time_mixing(self, x: torch.Tensor, state: torch.Tensor, i: int) -> torch.Tensor:

        batch_size, H, S = x.size(0), self.n_head, self.head_size
        r, w, k, v, g, state = self.time_mixing_jit(x, state, i, batch_size, H, S)
        x, state = self.apply_time_mixxing_kernel(
            r,
            w,
            k,
            v,
            state,
            i,
            batch_size,
            1,
            H,
            S,
            backend=self.config.prefill_kernel,
            training=False,
        )
        x = self.time_mixing_jit2(x, g)
        return x

    @JITSCRIPT
    def time_mixing_jit(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        i: int,
        batch_size: int,
        H: int,
        S: int,
    ):
        i1 = (2 + S) * i + 1

        sx = state[:, i1] - x
        state[:, i1] = x

        xxx = torch.addcmul(x, sx, self.att_time_maa_x)
        xxx = torch.tanh(xxx @ self.att_time_maa_w1).view(batch_size, 5, 1, -1)
        xxx = torch.matmul(xxx, self.att_time_maa_w2).view(batch_size, 5, -1)
        mw, mk, mv, mr, mg = xxx.unbind(dim=1)

        xw, xk, xv, xr, xg = (
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty_like(x),
        )
        torch.addcmul(x, sx, self.att_time_maa_w + mw, out=xw)
        torch.addcmul(x, sx, self.att_time_maa_k + mk, out=xk)
        torch.addcmul(x, sx, self.att_time_maa_v + mv, out=xv)
        torch.addcmul(x, sx, self.att_time_maa_r + mr, out=xr)
        torch.addcmul(x, sx, self.att_time_maa_g + mg, out=xg)

        w = self.att_time_decay + (
            torch.tanh(xw @ self.att_time_decay_w1) @ self.att_time_decay_w2
        )

        w = -torch.exp(w.view(batch_size, 1, H, S))

        r = self.att_receptance(xr).view(batch_size, 1, H, S)
        k = self.att_key(xk).view(batch_size, 1, H, S)
        v = self.att_value(xv).view(batch_size, 1, H, S)
        g = self.silu(self.att_gate(xg))

        return r, w, k, v, g, state

    @JITSCRIPT
    def time_mixing_jit2(self, x: torch.Tensor, g):
        return self.att_output(self.att_group_norm(x.flatten(start_dim=1)) * g)

    def time_mixing_parallel(
        self, x: torch.Tensor, state: torch.Tensor, i: int, training: bool = False, scale_num=3
    ) -> torch.Tensor:

        batch_size, L, H, S = x.size(0), x.size(1), self.n_head, self.head_size
        r, w, k, v, g, state = self.time_mixing_parallel_jit1(
            x, state, i, batch_size, L, H, S
        )
        x, state = self.apply_time_mixxing_kernel(
            r,
            w,
            k,
            v,
            state,
            i,
            batch_size,
            L,
            H,
            S,
            backend=self.config.prefill_kernel,
            training=training,
        )
        x = self.time_mixing_parallel_jit2(x, g, batch_size, L)
        return x, state

    @JITSCRIPT
    def time_mixing_parallel_jit1(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        i: int,
        batch_size: int,
        L: int,
        H: int,
        S: int
    ):
        i1 = (2 + S) * i + 1
        sx_lerp1 = torch.empty_like(x)
        sx_lerp2 = torch.empty_like(x)

        sx_lerp1[:, 0] = state[:, i1] - x[:, 0]
        sx_lerp1[:, 1:] = x[:, :-1] - x[:, 1:]
        sx_lerp2[:, -1] = state[:, i1] - x[:, 0]
        sx_lerp2[:, :-1] = x[:, 1:] - x[:, :-1]

        att_time_maa_x = (1 - self.att_time_maa_x1 - self.att_time_maa_x2)
        w_multi_x = att_time_maa_x * x + sx_lerp1 * self.att_time_maa_x1 + sx_lerp2 * self.att_time_maa_x2

        xxx = torch.tanh(w_multi_x @ self.att_time_maa_w1).view(batch_size, L, 5, 1, -1)
        xxx = torch.matmul(xxx, self.att_time_maa_w2).view(
            batch_size, L, 5, -1
        )  # [Batch, L, 5, n_embd]
        mw, mk, mv, mr, mg = xxx.unbind(dim=2)  # [10, 100, n_embd]

        xw_t2 = self.att_time_maa_w + mw
        xw = torch.addcmul(x, w_multi_x, xw_t2)

        xk_t2 = self.att_time_maa_k + mk
        xk = torch.addcmul(x, w_multi_x, xk_t2)

        xv_t2 = self.att_time_maa_v + mv
        xv = torch.addcmul(x, w_multi_x, xv_t2)

        xr_t2 = self.att_time_maa_r + mr
        xr = torch.addcmul(x, w_multi_x, xr_t2)

        xg_t2 = self.att_time_maa_g + mg
        xg = torch.addcmul(x, w_multi_x, xg_t2)

        w = self.att_time_decay + (
            torch.tanh(xw @ self.att_time_decay_w1) @ self.att_time_decay_w2
        )
        w = -torch.exp(w.view(batch_size, L, H, S))

        r = self.att_receptance(xr).view(batch_size, L, H, S)
        k = self.att_key(xk).view(batch_size, L, H, S)
        v = self.att_value(xv).view(batch_size, L, H, S)
        g = self.silu(self.att_gate(xg))  # [10, 100, n_embd]

        return r, w, k, v, g, state

    def apply_time_mixxing_kernel(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        state: torch.Tensor,
        i: int,
        batch_size: int,
        L: int,
        H: int,
        S: int,
        backend: str = "torch",
        training: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the time mixing kernel operation with support for multiple backend implementations.

        This function implements the core time mixing operation of the RWKV model,
        offering different backend options for computation:

        - "torch": Native PyTorch implementation. Uses built-in PyTorch operations,
                which may be slower on certain hardware.

        - "torch-manual": Manual implementation with PyTorch, using FP32 for backward pass.
                        Suitable for scenarios requiring precise gradients.

        - "triton": Triton backend implementation, computing in FP32.
                    Offers a good balance between performance and precision.

        - "triton-chunk": chunk rwkv Triton backend, computing at input precision.
                        Provides optimal performance but may introduce some precision loss.
                        Suitable for state fine-tuning but not recommended for full fine-tuning
                        due to potentially larger gradient errors.

        Args:
            r, w, k, v (torch.Tensor): Input tensors
            state (torch.Tensor): State tensor
            i (int): Current head index being processed
            batch_size (int): Batch size
            L (int): Sequence length
            H (int): Number of attention heads
            S (int): State size
            backend (str): Computation backend choice, default is "torch"

        Returns:
            tuple: (x, state)
                x (torch.Tensor): Output tensor
                state (torch.Tensor): Updated state tensor
        """
        s = state[:, (2 + S) * i + 2 : (2 + S) * (i + 1)].view(batch_size, H, S, S)
        # we dont want to support cuda, since it is only supported by nvidia
        # and AMD
        if backend != "torch":
            u = self.att_time_faaaa.view(H, S)
            B = r.shape[0]
            r = r.permute(0, 2, 1, 3).contiguous()
            w = w.permute(0, 2, 1, 3).contiguous()
            k = k.permute(0, 2, 1, 3).contiguous()
            v = v.permute(0, 2, 1, 3).contiguous()

            # Apply the chosen kernel function
            # scale = -1.0 to apply scale for fp16
            o, state_layer = self.kernel_function(
                r,
                k,
                v,
                w,
                u=u,
                scale=self.scale,
                initial_state=s,
                output_final_state=True,
                training=training,
            )
            x = o.permute(0, 2, 1, 3).reshape(B, L, H * S)
            state[:, (2 + S) * i + 2 : (2 + S) * (i + 1)] = state_layer.view(
                batch_size, S, -1
            )

        else:
            x, state_layer = self.native_torch_time_mixing_kernel(
                r, w.unsqueeze(-1), k, v, s, batch_size, L, H, S, scale=self.scale
            )
            state[:, (2 + S) * i + 2 : (2 + S) * (i + 1)] = state_layer.view(
                batch_size, S, -1
            )
        return x, state

    @JITSCRIPT
    def native_torch_time_mixing_kernel(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        s: torch.Tensor,
        batch_size: int,
        L: int,
        H: int,
        S: int,
        scale: float = 1.0,
    ):
        if scale != 1.0:
            scale = H**-0.5
            r = r * scale
            k = k * scale
            v = v * scale
        a = k.view(batch_size, L, H, S, 1) @ v.view(
            batch_size, L, H, 1, S
        )  # a: [batch_size, L, H, S, S]
        w = torch.exp(w)
        state_s = torch.zeros(
            batch_size, L + 1, H, S, S, dtype=s.dtype, device=s.device
        )
        state_s[:, 0] = s

        updated_state_s = state_s.clone()
        for l in range(L):
            ss = state_s[:, l]

            updated_state_s[:, l + 1] = torch.addcmul(a[:, l], w[:, l], ss)
        state_s = updated_state_s

        xx_t1 = self.att_time_faaaa.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        xx_t1 = xx_t1.repeat(a.shape[0], a.shape[1], a.shape[2], 1, 8)
        xx = torch.addcmul(state_s[:, :-1, :, :, :], xx_t1, a)
        xxx = r.view(batch_size, L, H, 1, S)
        x = xxx @ xx

        return x, state_s[:, -1].view(batch_size, S, -1)

    @JITSCRIPT
    def time_mixing_parallel_jit2(
        self, x: torch.Tensor, g: torch.Tensor, batch_size: int, L: int
    ):
        return self.att_output(
            self.att_group_norm(x.flatten(start_dim=2).view(batch_size * L, -1)).view(
                batch_size, L, -1
            )
            * g
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor, state: torch.Tensor, i: int) -> torch.Tensor:
        x = x + self.time_mixing(self.ln1(x), state, i)
        x = x + self.channel_mixing(self.ln2(x), state, i)
        return x

    def forward_prefill(
        self, x: torch.Tensor, state: torch.Tensor, i: int = 0, training: bool = False, scale_num=3
    ) -> torch.Tensor:
        out_tm, state_tm = self.time_mixing_parallel(self.ln1(x), state, i, training, scale_num)
        x = x + out_tm
        x = x + self.channel_mixing_parallel(self.ln2(x), state, i, training)

        return x, state_tm
