## Our PoseFormer model was revised from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py

import math
import logging
from functools import partial
from collections import OrderedDict
from einops import rearrange, repeat
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import time

from math import sqrt

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.helpers import load_pretrained
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
# from timm.models.registry import register_model
from common.rela import RectifiedLinearAttention
from common.routing_transformer import KmeansAttention
from common.linearattention import LinearMultiheadAttention

from common.RWKV import MS_RWKV_Block, Bi_RWKV_Block
from typing import Tuple, Optional, List, Dict, Generator, Union

class  WiMo_RWKV(nn.Module):
    def __init__(self, num_frame=50, num_joints=17, in_chans=2, embed_dim_ratio=32, depth=4,
                 num_heads=8, num_seq_past = 50, num_seq_pred = 10,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2,  norm_layer=None):
        """    ##########hybrid_backbone=None, representation_size=None,
        Args:
            num_frame (int, tuple): input frame number
            num_joints (int, tuple): joints number
            in_chans (int): number of input channels, 2D joints have 2 channels: (x,y)
            embed_dim_ratio (int): embedding dimension ratio
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            qk_scale (float): override default qk scale of head_dim ** -0.5 if set
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            norm_layer: (nn.Module): normalization layer
        """
        super().__init__()

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        embed_dim = embed_dim_ratio   #### temporal embed_dim is num_joints * spatial embedding dim ratio
        out_dim = 3     #### output dimension is num_joints * 3

        ### spatial patch embedding
        self.Spatial_patch_to_embedding = nn.Linear(in_chans, embed_dim_ratio)
        # self.Spatial_patch_to_embedding = nn.Conv1d(in_chans, embed_dim_ratio, kernel_size=1, stride=1)
        self.Spatial_pos_embed = nn.Parameter(torch.zeros(1, num_joints, embed_dim_ratio))
        # nn.init.kaiming_normal_(self.Spatial_pos_embed)
        # torch.nn.init.normal_(self.Spatial_pos_embed, std = .02)

        self.Temporal_pos_embed = nn.Parameter(torch.zeros(1, num_seq_past, embed_dim))
        # nn.init.kaiming_normal_(self.Temporal_pos_embed)
        # torch.nn.init.normal_(self.Temporal_pos_embed, std = .02)

        self.pos_drop = nn.Dropout(p=drop_rate)


        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.block_depth = depth
        self.num_seq_pred = num_seq_pred

        prefill_kernel = "torch-manual"
        if prefill_kernel == "torch-manual":
            from common.rwkv_utils.rwkv_kernel import naive_recurrent_rwkv6
            self.kernel_func = naive_recurrent_rwkv6
        elif prefill_kernel == "triton":
            from fla.ops.rwkv6 import chunk_rwkv6, fused_recurrent_rwkv6
            self.kernel_func = fused_recurrent_rwkv6
        elif prefill_kernel == "triton-chunk":
            from fla.ops.rwkv6 import chunk_rwkv6
            self.kernel_func = chunk_rwkv6
        else:
            self.kernel_func = None

        from common.rwkv_utils.model_utils import RWKV_x060, RWKVConfig
        rwkv_config = RWKVConfig("model_path")
        model_init = RWKV_x060(rwkv_config)
        w=model_init.state_dict()
        self.DyE_blocks: List[MS_RWKV_Block] = nn.ModuleList()

        self.GCE_blocks: List[Bi_RWKV_Block] = nn.ModuleList()

        self.Dec_blocks: List[MS_RWKV_Block] = nn.ModuleList()

        self.num_layer = rwkv_config.n_layer
        self.n_embd = rwkv_config.n_embd
        self.head_size = self.n_embd // self.num_layer

        for i in range(self.num_layer):
            block_w = {
                k[len(f"blocks.{i}."):]: v for k, v in w.items() if f"blocks.{i}." in k
            }
            self.DyE_blocks.append(
                MS_RWKV_Block(
                    block_w=block_w, n_embd=self.n_embd, n_head=num_heads, config=rwkv_config, kernel_function=self.kernel_func
                )
            )

            if i < self.num_layer-1:
                self.GCE_blocks.append(
                    Bi_RWKV_Block(
                        block_w=block_w, n_embd=self.n_embd, n_head=num_heads, config=rwkv_config, kernel_function=self.kernel_func
                    )
                )
            self.Dec_blocks.append(self.DyE_blocks[-1])
            
        del model_init

        self.Spatial_norm = norm_layer(embed_dim_ratio)
        self.Temporal_norm = norm_layer(embed_dim)

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim , out_dim),
        )

        # time map
        self.Time_map = nn.Sequential(
            nn.LayerNorm(num_frame),
            nn.Conv1d(in_channels=512, out_channels=512, kernel_size=6, stride=2, padding=2)
        )

    def GCE_foward(self, x, state):
        assert len(x.shape) == 3, "shape is equal to 3"
        b, f, _  = x.shape

        x = self.pos_drop(x)
        blk = self.GCE_blocks[0]

        x, _ = blk.forward_prefill(x, state, 0, training=True)

        x = self.Spatial_norm(x)
        return x, state

    def DyE_foward(self, x, state):
        assert len(x.shape) == 3, "shape is equal to 3"
        b, f, _  = x.shape
        x_ = x + self.Temporal_pos_embed
        x = self.pos_drop(x_)
        blk = self.DyE_blocks[0]

        x, state = blk.forward_prefill(x, state, 0, training=True, scale_num=2)

        x = self.Temporal_norm(x)
        return x, state

    def Enc_foward(self, x, state_tte, state_ste):
        assert len(x.shape)==4, "shape is equal to 4"
        for i in range(1, self.block_depth-1):
            b, f, n, cw = x.shape

            gceblock = self.GCE_blocks[i]
            dyeblock = self.DyE_blocks[i]

            # x = rearrange(x, 'b f n cw -> (b f) n cw')
            x = rearrange(x, 'b f n cw -> (b n) f cw')
            x, state_last_block = dyeblock.forward_prefill(x, state_tte, i, training=True)
            x = self.Temporal_norm(x)
            x = rearrange(x, '(b n) f cw -> (b f) n cw', b=b)

            x, _ = gceblock.forward_prefill(x, state_ste, i, training=True)
            x = self.Spatial_norm(x)
            x = rearrange(x, '(b f) n cw -> b f n cw', b=b)

        return x, state_last_block

    def Dec_forward(self, x, Dy_state):
        b, f, n, cw = x.shape

        x = rearrange(x, 'b f n cw -> (b n) cw f')
        x = self.Time_map(x)
        x = rearrange(x, '(b n) cw f -> (b n) f cw', b=b)

        tteblock = self.Dec_blocks[0]
        x, _ = tteblock.forward_prefill(x, Dy_state, training=True)
        x = self.Temporal_norm(x)
        x = rearrange(x, '(b n) f cw -> b f n cw', n=n)
        return x

    def forward(self, x):
        b, f, n, c = x.shape
        ### now x is [batch_size, 2 channels, receptive frames, joint_num], following image data
        # x shape:(b f n c)
        x = rearrange(x, 'b f n c  -> (b f) n c', )
        ### now x is [batch_size, receptive frames, joint_num, 2 channels]
        x = self.Spatial_patch_to_embedding(x)
        x = rearrange(x, '(b f) n cw -> (b n) f cw', f=f)

        state_tte = torch.zeros(x.shape[0], self.num_layer * (2 + self.head_size), self.n_embd).to(x.device)
        x, state_tte_final = self.DyE_foward(x, state_tte)

        x = rearrange(x, '(b n) f cw  -> (b f) n cw', b=b)
        state_ste = torch.zeros(x.shape[0], self.num_layer * (2 + self.head_size), self.n_embd).to(x.device)
        x, _ = self.GCE_foward(x, state_ste)

        # now x shape is (b n) f cw
        x = rearrange(x, '(b f) n cw -> b f n cw', b=b)

        if self.block_depth <= 2:
            state_tte = state_tte_final
        x, Dy_state = self.Enc_foward(x, state_tte, state_ste)

        x = self.Dec_forward(x, Dy_state)

        x = self.head(x)
        x = x.view(b, self.num_seq_pred, n, -1)
        return x
