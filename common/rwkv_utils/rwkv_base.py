from common.rwkv_utils.model_utils import RWKV_x060, RWKVConfig, JITMODULE, JITSCRIPT
from typing import Tuple, Optional, List, Dict, Generator, Union
import torch.nn as nn
import torch
import os

class RWKV6(JITMODULE):

    def __init__(self, config: RWKVConfig):
        super().__init__()
        self.config = config
        self.device = config.device
        # self.tokenizer = RWKV_TOKENIZER(self.config.vocab_file)
        self.data_format = self.config.data_format
        assert self.data_format in ["fp32", "fp16", "bf16"]
        if self.data_format == "fp16":
            # set scale env to -1.0
            os.environ["RWKV_SCALE"] = "-1.0"
        else:
            os.environ["RWKV_SCALE"] = "1.0"
        assert self.config.prefill_kernel in [
            "torch",
            "triton",
            "triton-chunk",
            "torch-manual",
        ]
        from common.rwkv_utils.rwkv_kernel import naive_recurrent_rwkv6
        self.kernel_func = naive_recurrent_rwkv6

        if self.config.init_model:
            self.init_params()
        else:
            self.load_params()

        self.eval()
        self._convert_dataformat()
        self.to(self.config.device)

    def _convert_dataformat(self):
        if self.data_format == "fp16":
            self.half()
        elif self.data_format == "fp32":
            self.float()
        elif self.data_format == "bf16":
            self.bfloat16()

    def init_params(self):
        model_init = RWKV_x060(self.config)

        self.load_params(load_from_file=False, w=model_init.state_dict())
        del model_init
        import gc

        gc.collect()

    def load_params(self, load_from_file: bool = True, w: dict = None):
        if load_from_file:
            if not self.config.model_path.endswith(".pth"):
                self.config.model_path += ".pth"
            w = torch.load(
                self.config.model_path, map_location="cpu", weights_only=True
            )
        else:
            assert w is not None

        self.num_layer = 0
        for k in w.keys():
            if ".time_" in k:
                w[k] = w[k].squeeze()
            if ".time_faaaa" in k:
                w[k] = w[k].unsqueeze(-1)
            if "blocks" in k:
                self.num_layer = max(self.num_layer, int(k.split(".")[1]))

        self.num_layer += 1

        self.n_head = w["blocks.0.att.time_faaaa"].shape[0]
        self.n_embd = w["blocks.0.ln1.weight"].shape[0]
        self.head_size = self.n_embd // self.n_head
        self.state_size = [self.num_layer * (2 + self.head_size), self.n_embd]

        self.emb = nn.Embedding.from_pretrained(w["emb.weight"], freeze=True)

        self.ln0 = nn.LayerNorm(self.n_embd)
        self.ln0.weight = nn.Parameter(w["blocks.0.ln0.weight"])
        self.ln0.bias = nn.Parameter(w["blocks.0.ln0.bias"])

        self.blocks: List[RWKV_Block] = nn.ModuleList()

        for i in range(self.num_layer):
            block_w = {
                k[len(f"blocks.{i}.") :]: v for k, v in w.items() if f"blocks.{i}." in k
            }
            self.blocks.append(
                RWKV_Block(
                    block_w, self.n_embd, self.n_head, self.config, self.kernel_func
                )
            )

        self.ln_out = nn.LayerNorm(self.n_embd)
        self.ln_out.weight = nn.Parameter(w["ln_out.weight"])
        self.ln_out.bias = nn.Parameter(w["ln_out.bias"])

        self.head = nn.Linear(self.n_embd, self.config.vocab_size, bias=False)
        self.head.weight = nn.Parameter(w["head.weight"])

    @torch.no_grad
    def forward(
        self, token: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            state = self.init_state(token.size(0))
        if token.dim() == 1:
            out, state = self.forward_autoregressive(token, state)
        elif self.config.chunk_size == 0:
            out, state = self.forward_prefill(token, state)
            out = out[:, -1]
        else:
            out, state = self.forward_prefill_chunks(
                token, state, self.config.chunk_size
            )
            out = out[:, -1]
        return out, state

    def forward_autoregressive(
        self, token: torch.Tensor, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            token (torch.Tensor): [Batch_size]
            state (torch.Tensor): [Batch_size, State_size, N_embd]
        Returns:
            torch.Tensor
        """
        x = self.forward_jit1(token)
        for i, block in enumerate(self.blocks):
            x = block(x, state, i)

        x = self.forward_jit2(x)
        return x, state

    @staticmethod
    def forward_prefill_wrapper(block: RWKV_Block, x, state, i, training):
        return block.forward_prefill(x, state, i, training)

    def forward_prefill(
        self, token: torch.Tensor, state: torch.Tensor, training: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            token (torch.Tensor): [Batch_size, L]
            state (torch.Tensor): [Batch_size, State_size, N_embd]
        Returns:
            torch.Tensor
        """
        x = self.forward_jit1(token)
        if training:
            for i, block in enumerate(self.blocks):
                x = checkpoint(
                    self.forward_prefill_wrapper,
                    block,
                    x,
                    state,
                    i,
                    True,
                    use_reentrant=False,
                )
        else:
            for i, block in enumerate(self.blocks):
                x = block.forward_prefill(x, state, i, training)
        x = self.forward_jit2(x)
        return x, state

    @JITSCRIPT
    def forward_jit1(self, token: torch.Tensor) -> torch.Tensor:
        return self.ln0(self.emb(token))

    @JITSCRIPT
    def forward_jit2(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.ln_out(x))

    @torch.no_grad()
    def forward_prefill_chunks(
        self, token: torch.Tensor, state: torch.Tensor, slice_len: int = 64
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            token (torch.Tensor): [Batch_size, L]
            state (torch.Tensor): [Batch_size, State_size, N_embd]
        Returns:
            torch.Tensor
        """
        data_len = token.shape[1]
        for i in range((data_len - 2) // slice_len + 1):
            start = i * slice_len
            end = min((i + 1) * slice_len, data_len)
            token_i = token[:, start:end]
            token_out, state = self.forward_prefill(token_i, state)

        return token_out, state

    def init_state(self, batch_size: int) -> torch.Tensor:
        """
        rgs:
            batch_size (int)
        Returns:
            state (torch.Tensor): [Batch_size, State_size, N_embd], device="cpu"
        """
        state = torch.zeros(batch_size, self.state_size[0], self.state_size[1])

        if self.config.state_path != "":
            STATE = torch.load(
                self.config.state_path.replace(".pth", "") + ".pth",
                map_location=torch.device("cpu"),
                weights_only=True,
            )
            head_size = self.head_size
            for i, (key, value) in enumerate(STATE.items()):
                state[:, ((2 + head_size) * i + 2) : ((2 + head_size) * (i + 1)), :] = (
                    value.contiguous().permute(0, 2, 1).reshape(head_size, -1)
                )

        if self.data_format == "fp16":
            state = state.half()
        elif self.data_format == "bf16":
            state = state.bfloat16()
        elif self.data_format == "fp32":
            state = state.float()

        return state.to(self.config.device)

    def save_state(self, state: torch.Tensor, filename: str, bf16=True):

        head_size = self.head_size
        n_head = self.n_head
        STATE = {}
        for i in range(self.num_layer):
            start = (2 + head_size) * i + 2
            end = (2 + head_size) * (i + 1)
            layer_state = state[:, start:end, :].detach()
            batch_size, _, _ = layer_state.size()
            assert (
                batch_size == 1
            ), "saving batch = 1"
            STATE[f"blocks.{i}.att.time_state"] = (
                layer_state.contiguous()
                .view(n_head, head_size, head_size)
                .permute(0, 1, 2)
            )

        if bf16:
            for key in STATE.keys():
                STATE[key] = STATE[key].bfloat16()
        else:
            for key in STATE.keys():
                STATE[key] = STATE[key].float()
        torch.save(STATE, filename)

    def save_model(self, model_path, bf16=True):
        state_dict = {}
        state_dict["emb.weight"] = self.emb.weight.data

        for name, param in self.named_parameters():
            if "ln0" in name:
                state_dict[name.replace("ln0.", "blocks.0.ln0.")] = param.data
            if "blocks" not in name:
                state_dict[name] = param.data

        for i, block in enumerate(self.blocks):
            for name, param in block.named_parameters():
                if name == "att_group_norm.weight":
                    name = "att.ln_x.weight"
                elif name == "att_group_norm.bias":
                    name = "att.ln_x.bias"

                if name.startswith("att_"):
                    name = "att." + name[4:]
                elif name.startswith("ffn_"):
                    name = "ffn." + name[4:]

                if ".time_faaaa" in name:
                    param_data = param.data
                elif ".time_" in name:
                    param_data = param.data.unsqueeze(-1)
                else:
                    param_data = param.data

                state_dict[f"blocks.{i}.{name}"] = param_data

        for name in state_dict:
            if (
                ".time_maa_w1" in name
                or ".time_decay_w1" in name
                or ".time_decay_w2" in name
                or "att.time_faaaa" in name
            ):
                state_dict[name] = state_dict[name].view(
                    state_dict[name].shape[0], state_dict[name].shape[1]
                )
            elif ".time_maa_w2" in name:
                state_dict[name] = state_dict[name].view(
                    state_dict[name].shape[0],
                    state_dict[name].shape[1],
                    state_dict[name].shape[2],
                )
            elif (
                "att.time_maa_x" in name
                or "att.time_maa_w" in name
                or "att.time_maa_k" in name
                or "att.time_maa_v" in name
                or "att.time_maa_r" in name
                or "att.time_maa_g" in name
                or "ffn.time_maa_k" in name
                or "ffn.time_maa_r" in name
                or "time_decay" in name
            ):
                state_dict[name] = state_dict[name].view(
                    1, 1, state_dict[name].shape[0]
                )
            else:
                state_dict[name] = state_dict[name]

        if bf16:
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].bfloat16()
        else:
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].float()
        if not model_path.endswith(".pth"):
            model_path += ".pth"
        torch.save(state_dict, model_path)
        print(f"Model saved as {model_path}")