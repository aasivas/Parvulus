"""Parvulus: A 10M-Scale World Action Model for Robot Manipulation.

Architecture:
- High-Resolution (256x256) Dual-POV Convolutional Hierarchy (agentview + wristview)
- Intermediate Cross-View Fusion (CVMixer) across all hierarchical stages
- Multi-Head Attention Pooling (AttnPool2d, 16 visual tokens)
- 4-Layer Continuous Action Chunk Flow Matching Transformer Decoder (H=8, C=4)
- Detachable Multi-Scale UNet Auxiliary Decoders for physical world grounding:
    * Video flow prediction (6-channel, predicting I_{t+1})
    * Denoising self-reconstruction (6-channel, reconstructing clean I_t)
    * Dynamic motion change prediction (2-channel, predicting delta I_t)
- Mathematically lossless Key-Value (KV) cache execution for sub-10ms inference.
"""

import math
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParvulusOutput(NamedTuple):
    action_flow: Optional[torch.Tensor] = None
    video_flow: Optional[torch.Tensor] = None
    self_recon: Optional[torch.Tensor] = None
    change_pred: Optional[torch.Tensor] = None


class TimestepMLP(nn.Module):
    """Sinusoidal timestep embedding followed by a 2-layer MLP."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) / half_dim
        freqs = torch.exp(exponent)
        args = timesteps[:, None].float() * freqs[None, :]
        sin_emb = torch.sin(args)
        cos_emb = torch.cos(args)
        emb = torch.cat([sin_emb, cos_emb], dim=-1)
        return self.mlp(emb)


class FiLMResBlock2d(nn.Module):
    """2D Convolutional Residual Block with Feature-wise Linear Modulation (FiLM)."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.gn1 = nn.GroupNorm(8, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.film = nn.Linear(cond_dim, 2 * out_channels)

        self.gn2 = nn.GroupNorm(8, out_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.gn1(x)))
        scale, shift = self.film(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.gn2(h) * (1.0 + scale) + shift
        h = self.conv2(self.act2(h))
        return h + self.skip(x)


class CVMixer(nn.Module):
    """Intermediate Cross-View Mixer for bidirectional feature exchange between
    agentview and wristview streams."""

    def __init__(self, channels: int):
        super().__init__()
        self.context_conv = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.gate_agent = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.gate_wrist = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.update_agent = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.update_wrist = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, agent_feat: torch.Tensor, wrist_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        joint = torch.cat([agent_feat, wrist_feat], dim=1)
        ctx = self.context_conv(joint)
        agent_out = agent_feat + self.update_agent(ctx) * self.gate_agent(ctx)
        wrist_out = wrist_feat + self.update_wrist(ctx) * self.gate_wrist(ctx)
        return agent_out, wrist_out


class AttnPool2d(nn.Module):
    """Multi-Head Attention Pooling for 2D spatial feature maps into fixed visual query tokens."""

    def __init__(self, in_channels: int, embed_dim: int = 256, num_queries: int = 4, num_heads: int = 8):
        super().__init__()
        self.in_proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1)
        self.queries = nn.Parameter(torch.randn(1, num_queries, embed_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        feat = self.in_proj(x).flatten(2).transpose(1, 2)  # [B, H*W, embed_dim]
        q = self.queries.repeat(b, 1, 1)                    # [B, num_queries, embed_dim]
        out, _ = self.cross_attn(q, feat, feat)
        return self.norm(out)


class DualViewEncoder(nn.Module):
    """Hierarchical 4-stage convolutional perception hierarchy with intermediate cross-view fusion."""

    def __init__(
        self,
        base_channels: int = 48,
        channel_mults: Tuple[int, ...] = (1, 2, 2, 4),
        num_res_blocks: int = 1,
        cond_dim: int = 256,
        tokens_per_stage: int = 4,
    ):
        super().__init__()
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.cond_dim = cond_dim

        self.agent_stem = nn.Conv2d(3, base_channels, kernel_size=3, padding=1)
        self.wrist_stem = nn.Conv2d(3, base_channels, kernel_size=3, padding=1)

        self.agent_stages = nn.ModuleList()
        self.wrist_stages = nn.ModuleList()
        self.cv_mixers = nn.ModuleList()
        self.attn_poolers = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        ch_in = base_channels
        for i, mult in enumerate(channel_mults):
            ch_out = base_channels * mult

            self.agent_stages.append(FiFilmStage(ch_in, ch_out, num_res_blocks, cond_dim))
            self.wrist_stages.append(FiFilmStage(ch_in, ch_out, num_res_blocks, cond_dim))
            self.cv_mixers.append(CVMixer(ch_out))
            self.attn_poolers.append(AttnPool2d(2 * ch_out, embed_dim=cond_dim, num_queries=tokens_per_stage))

            if i < len(channel_mults) - 1:
                self.downsamples.append(nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=2, padding=1))
            ch_in = ch_out

    def forward(self, obs: torch.Tensor, cond: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        agent = self.agent_stem(obs[:, 0:3])
        wrist = self.wrist_stem(obs[:, 3:6])

        skips = []
        visual_tokens = []

        for i in range(len(self.channel_mults)):
            agent = self.agent_stages[i](agent, cond)
            wrist = self.wrist_stages[i](wrist, cond)
            agent, wrist = self.cv_mixers[i](agent, wrist)

            mixed_feat = torch.cat([agent, wrist], dim=1)
            skips.append(mixed_feat)
            visual_tokens.append(self.attn_poolers[i](mixed_feat))

            if i < len(self.channel_mults) - 1:
                agent = self.downsamples[i](agent)
                wrist = self.downsamples[i](wrist)

        z_vis = torch.cat(visual_tokens, dim=1)  # [B, 16, 256]
        return skips, z_vis


class FiFilmStage(nn.Module):
    """Sequence of FiLM residual blocks within a hierarchical stage."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int, cond_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList()
        ch_in = in_channels
        for _ in range(num_blocks):
            self.blocks.append(FiLMResBlock2d(ch_in, out_channels, cond_dim=cond_dim))
            ch_in = out_channels

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, cond)
        return x


class TransformerDecoderLayer(nn.Module):
    """Transformer Decoder Layer with temporal self-attention, visual cross-attention, and FiLM MLP."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 8, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)

        self.norm3 = nn.LayerNorm(embed_dim)
        self.film = nn.Linear(embed_dim, 2 * embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.SiLU(),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        q1 = self.norm1(x)
        x = x + self.self_attn(q1, q1, q1)[0]

        q2 = self.norm2(x)
        x = x + self.cross_attn(q2, context, context)[0]

        scale, shift = self.film(cond).unsqueeze(1).chunk(2, dim=-1)
        norm_x = self.norm3(x) * (1.0 + scale) + shift
        x = x + self.mlp(norm_x)
        return x


class ActionChunkTransformerDecoder(nn.Module):
    """4-Layer Cross-Attention Transformer Decoder for continuous 8-step action chunks (H=8)."""

    def __init__(self, action_dim: int = 7, chunk_size: int = 8, embed_dim: int = 256, num_layers: int = 4, num_heads: int = 8):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.embed_dim = embed_dim

        self.action_in_proj = nn.Linear(action_dim, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, chunk_size, embed_dim) * 0.02)

        self.layers = nn.ModuleList([
            TransformerDecoderLayer(embed_dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embed_dim)
        self.out_head = nn.Linear(embed_dim, action_dim)

    def forward(self, z_sigma: torch.Tensor, z_vis: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, s, _ = z_sigma.shape
        h = self.action_in_proj(z_sigma) + self.pos_emb[:, :s, :]
        for layer in self.layers:
            h = layer(h, z_vis, cond)
        return self.out_head(self.final_norm(h))


class MultiScaleUNetDecoder(nn.Module):
    """Dense multi-scale UNet upsampling decoder for auxiliary video, self-reconstruction,
    and change prediction heads."""

    def __init__(
        self,
        out_channels: int = 6,
        base_channels: int = 48,
        channel_mults: Tuple[int, ...] = (1, 2, 2, 4),
        cond_dim: int = 256,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.channel_mults = channel_mults

        skip_channels = [2 * base_channels * m for m in channel_mults]  # [96, 192, 192, 384]

        self.up_blocks = nn.ModuleList()
        self.up_convs = nn.ModuleList()

        ch_in = skip_channels[-1]
        for i in range(len(channel_mults) - 1, 0, -1):
            ch_out = skip_channels[i - 1]
            self.up_convs.append(nn.ConvTranspose2d(ch_in, ch_out, kernel_size=4, stride=2, padding=1))
            self.up_blocks.append(FiLMResBlock2d(ch_out * 2, ch_out, cond_dim=cond_dim))
            ch_in = ch_out

        self.final_up = nn.Conv2d(skip_channels[0], base_channels, kernel_size=3, padding=1)
        self.final_gn = nn.GroupNorm(8, base_channels)
        self.final_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, skips: List[torch.Tensor], cond: torch.Tensor) -> torch.Tensor:
        h = skips[-1]
        num_stages = len(self.channel_mults) - 1

        for i in range(num_stages):
            h = self.up_convs[i](h)
            skip = skips[len(self.channel_mults) - 2 - i]
            h = torch.cat([h, skip], dim=1)
            h = self.up_blocks[i](h, cond)

        h = self.final_act(self.final_gn(self.final_up(h)))
        return self.out_conv(h)


class ParvulusFlowModel(nn.Module):
    """Parvulus Unified World Action Model:
    - 4-Stage Dual-View Vision Encoder with CVMixer (4.90M params)
    - 4-Layer Continuous Action Chunk Transformer Decoder (5.01M params)
    - Total Standalone Policy: 9.90M Parameters (sub-10ms detached inference)
    - Multi-Scale UNet Auxiliary Decoders for physical world grounding (active in training)
    """

    def __init__(
        self,
        base_channels: int = 48,
        channel_mults: Tuple[int, ...] = (1, 2, 2, 4),
        num_res_blocks: int = 1,
        cond_dim: int = 256,
        action_dim: int = 7,
        chunk_size: int = 8,
        text_encoder: Optional[nn.Module] = None,
        use_video_decoder: bool = True,
        use_self_decoder: bool = True,
        use_change_decoder: bool = True,
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.text_encoder = text_encoder

        self.encoder = DualViewEncoder(
            base_channels=base_channels,
            channel_mults=channel_mults,
            num_res_blocks=num_res_blocks,
            cond_dim=cond_dim,
            tokens_per_stage=4,
        )

        self.action_t_mlp = TimestepMLP(dim=cond_dim)
        self.action_decoder = ActionChunkTransformerDecoder(
            action_dim=action_dim,
            chunk_size=chunk_size,
            embed_dim=cond_dim,
            num_layers=4,
            num_heads=8,
        )

        self.video_t_mlp = TimestepMLP(dim=cond_dim) if use_video_decoder else None
        self.video_decoder = MultiScaleUNetDecoder(
            out_channels=6,
            base_channels=base_channels,
            channel_mults=channel_mults,
            cond_dim=cond_dim,
        ) if use_video_decoder else None

        self.self_decoder = MultiScaleUNetDecoder(
            out_channels=6,
            base_channels=base_channels,
            channel_mults=channel_mults,
            cond_dim=cond_dim,
        ) if use_self_decoder else None

        self.change_decoder = MultiScaleUNetDecoder(
            out_channels=2,
            base_channels=base_channels,
            channel_mults=channel_mults,
            cond_dim=cond_dim,
        ) if use_change_decoder else None

    def forward(
        self,
        obs_input: torch.Tensor,
        z_sigma: Optional[torch.Tensor] = None,
        action_sigma: Optional[torch.Tensor] = None,
        next_target: Optional[torch.Tensor] = None,
        video_tau: Optional[torch.Tensor] = None,
        text: Optional[List[str]] = None,
        text_emb: Optional[torch.Tensor] = None,
        primary_batch_size: Optional[int] = None,
        compute_action: bool = True,
        compute_video: bool = True,
        compute_self_recon: bool = True,
        compute_change: bool = True,
    ) -> ParvulusOutput:
        if text_emb is None:
            if self.text_encoder is None:
                raise ValueError("Model requires text_encoder when text_emb is not provided.")
            text_emb = self.text_encoder(text)

        skips, z_vis = self.encoder(obs_input, text_emb)

        b_prim = primary_batch_size if primary_batch_size is not None else obs_input.shape[0]
        skips_prim = [s[:b_prim] for s in skips]
        t_emb_prim = text_emb[:b_prim]

        action_flow = None
        if compute_action and z_sigma is not None and action_sigma is not None:
            t_mlp = self.action_t_mlp(action_sigma)
            act_cond = text_emb + t_mlp
            action_flow = self.action_decoder(z_sigma, z_vis, act_cond)

        video_flow = None
        if compute_video and self.video_decoder is not None and next_target is not None and video_tau is not None:
            vid_cond = t_emb_prim + self.video_t_mlp(video_tau)
            video_flow = self.video_decoder(skips_prim, vid_cond)

        self_recon = None
        if compute_self_recon and self.self_decoder is not None:
            self_recon = self.self_decoder(skips_prim, t_emb_prim)

        change_pred = None
        if compute_change and self.change_decoder is not None:
            change_pred = self.change_decoder(skips_prim, t_emb_prim)

        return ParvulusOutput(
            action_flow=action_flow,
            video_flow=video_flow,
            self_recon=self_recon,
            change_pred=change_pred,
        )

    @torch.no_grad()
    def predict_action_chunk(
        self,
        obs: torch.Tensor,
        text_emb: torch.Tensor,
        num_ode_steps: int = 10,
    ) -> torch.Tensor:
        """Detached Fast Inference Mode: Bypasses all auxiliary UNet decoders (0 FLOP overhead)."""
        b = obs.shape[0]
        _, z_vis = self.encoder(obs, text_emb)

        z = torch.randn(b, self.chunk_size, self.action_dim, device=obs.device, dtype=obs.dtype)
        dt = 1.0 / num_ode_steps

        for step in range(num_ode_steps):
            sigma_val = float(step) / num_ode_steps
            sigma_tensor = obs.new_full((b,), sigma_val)
            act_cond = text_emb + self.action_t_mlp(sigma_tensor)
            v_pred = self.action_decoder(z, z_vis, act_cond)
            z = z + v_pred * dt

        return z.clamp(-1.0, 1.0)


class OptimizedKVCacheDecoderLayer(nn.Module):
    """Optimized transformer decoder layer precomputing cross-attention Key and Value tensors."""

    def __init__(self, orig_layer: TransformerDecoderLayer):
        super().__init__()
        self.norm1 = orig_layer.norm1
        self.self_attn = orig_layer.self_attn
        self.norm2 = orig_layer.norm2
        self.cross_attn = orig_layer.cross_attn
        self.norm3 = orig_layer.norm3
        self.mlp = orig_layer.mlp
        self.film = orig_layer.film

    def precompute_kv(self, z_vis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.cross_attn.in_proj_weight
        b = self.cross_attn.in_proj_bias
        w_k = w[256:512, :]
        b_k = b[256:512] if b is not None else None
        w_v = w[512:768, :]
        b_v = b[512:768] if b is not None else None

        k = F.linear(z_vis, w_k, b_k)
        v = F.linear(z_vis, w_v, b_v)
        return k, v

    def forward_with_kv(self, x: torch.Tensor, k_vis: torch.Tensor, v_vis: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        q1 = self.norm1(x)
        h = x + self.self_attn(q1, q1, q1, need_weights=False)[0]

        q2 = self.norm2(h)
        w_q = self.cross_attn.in_proj_weight[:256, :]
        b_q = self.cross_attn.in_proj_bias[:256] if self.cross_attn.in_proj_bias is not None else None
        q_proj = F.linear(q2, w_q, b_q)

        B, S, D = q_proj.shape
        H = 8
        d_k = 32
        q_h = q_proj.view(B, S, H, d_k).transpose(1, 2)
        k_h = k_vis.view(B, 16, H, d_k).transpose(1, 2)
        v_h = v_vis.view(B, 16, H, d_k).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q_h, k_h, v_h)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        out = F.linear(attn_out, self.cross_attn.out_proj.weight, self.cross_attn.out_proj.bias)
        h = h + out

        scale, shift = self.film(cond).unsqueeze(1).chunk(2, dim=-1)
        norm_h = self.norm3(h) * (1.0 + scale) + shift
        return h + self.mlp(norm_h)


class OptimizedKVCacheModel(nn.Module):
    """Accelerated runtime model executing KV-cached cross-attention for sub-10ms chunk inference."""

    def __init__(self, model: ParvulusFlowModel, num_ode_steps: int = 10):
        super().__init__()
        self.encoder = model.encoder
        self.action_t_mlp = model.action_t_mlp
        self.action_in_proj = model.action_decoder.action_in_proj
        self.pos_emb = model.action_decoder.pos_emb
        self.layers = nn.ModuleList([OptimizedKVCacheDecoderLayer(l) for l in model.action_decoder.layers])
        self.final_norm = model.action_decoder.final_norm
        self.out_head = model.action_decoder.out_head
        self.num_ode_steps = num_ode_steps
        self.timesteps = [float(i) / float(num_ode_steps) for i in range(num_ode_steps)]
        self.dt = 1.0 / float(num_ode_steps)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor, text_emb: torch.Tensor, z0: Optional[torch.Tensor] = None) -> torch.Tensor:
        b = obs.shape[0]
        if z0 is None:
            z0 = torch.randn(b, 8, 7, device=obs.device, dtype=obs.dtype)

        _, z_vis = self.encoder(obs, text_emb)
        kv_caches = [layer.precompute_kv(z_vis) for layer in self.layers]

        conds = []
        for t_val in self.timesteps:
            sigma = obs.new_tensor([t_val])
            conds.append(text_emb + self.action_t_mlp(sigma))

        z = z0
        for step in range(self.num_ode_steps):
            cond = conds[step]
            _, s, _ = z.shape
            h = self.action_in_proj(z) + self.pos_emb[:, :s, :]
            for layer, (k_v, v_v) in zip(self.layers, kv_caches):
                h = layer.forward_with_kv(h, k_v, v_v, cond)
            v_pred = self.out_head(self.final_norm(h))
            z = z + v_pred * self.dt

        return z.clamp(-1.0, 1.0)
