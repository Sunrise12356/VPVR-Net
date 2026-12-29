from __future__ import annotations
from collections.abc import Sequence
import torch
from torch import nn
from monai.networks.nets import SwinUNETR
from .modules import VASRBlock, VesselSemanticVASRBlock, _conv


class SwinUNETRTCEVASR(SwinUNETR):
    """Swin UNETR with spatial-only or vessel-semantic skip recalibration."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 3,
        patch_size: int = 2,
        depths: Sequence[int] = (2, 2, 2, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: Sequence[int] | int = 7,
        feature_size: int = 24,
        norm_name: tuple | str = "instance",
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        dropout_path_rate: float = 0.0,
        normalize: bool = True,
        patch_norm: bool = False,
        use_checkpoint: bool = False,
        spatial_dims: int = 3,
        use_vasr: bool = False,
        use_vasr_spatial_gate: bool = True,
        use_vasr_channel_gate: bool = True,
        vasr_hard_prior_spatial_gate: bool = False,
        use_vessel_semantic_vasr: bool = False,
        use_vessel_prior_aux: bool = False,
        vessel_prior_residual_scale_init: float = 0.0,
        vessel_prior_max_residual_scale: float = 0.3,
        vasr_reduction: int = 4,
        vasr_block_type: str = "default",
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            patch_size=patch_size,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            feature_size=feature_size,
            norm_name=norm_name,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate,
            normalize=normalize,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
        )
        self.use_vasr = use_vasr
        self.use_vasr_prior = False
        self.use_vasr_spatial_gate = use_vasr_spatial_gate
        self.use_vasr_channel_gate = use_vasr_channel_gate
        self.vasr_hard_prior_spatial_gate = vasr_hard_prior_spatial_gate
        self.use_vessel_semantic_vasr = use_vessel_semantic_vasr
        self.use_vessel_prior_aux = use_vessel_prior_aux
        self.spatial_dims = spatial_dims
        fs = feature_size
        if use_vessel_semantic_vasr and (not use_vasr):
            raise ValueError("Vessel-semantic VASR requires use_vasr=True.")
        if use_vessel_prior_aux and (not use_vessel_semantic_vasr):
            raise ValueError("Vessel-prior supervision requires vessel-semantic VASR.")
        if vasr_hard_prior_spatial_gate:
            raise ValueError("Hard prior spatial gating requires use_vasr_prior=True.")
        if use_vasr:
            conv = _conv(spatial_dims)
            if use_vessel_semantic_vasr:
                self.vessel_prior_heads = nn.ModuleList(
                    [
                        conv(16 * fs, 1, kernel_size=1, bias=True),
                        conv(8 * fs, 1, kernel_size=1, bias=True),
                        conv(4 * fs, 1, kernel_size=1, bias=True),
                        conv(2 * fs, 1, kernel_size=1, bias=True),
                        conv(fs, 1, kernel_size=1, bias=True),
                    ]
                )
            if use_vessel_semantic_vasr:
                vasr_block = VesselSemanticVASRBlock
                vasr_kwargs = {
                    "spatial_dims": spatial_dims,
                    "reduction": vasr_reduction,
                    "residual_scale_init": vessel_prior_residual_scale_init,
                    "max_residual_scale": vessel_prior_max_residual_scale,
                }
            elif vasr_block_type == "default":
                vasr_block = VASRBlock
                vasr_kwargs = {
                    "spatial_dims": spatial_dims,
                    "reduction": vasr_reduction,
                    "use_spatial_gate": use_vasr_spatial_gate,
                    "use_channel_gate": use_vasr_channel_gate,
                    "hard_prior_spatial_gate": vasr_hard_prior_spatial_gate,
                }
            else:
                raise ValueError(f"Unknown vasr_block_type='{vasr_block_type}'.")
            self.vasr_skip4 = vasr_block(8 * fs, 16 * fs, **vasr_kwargs)
            self.vasr_enc3 = vasr_block(4 * fs, 8 * fs, **vasr_kwargs)
            self.vasr_enc2 = vasr_block(2 * fs, 4 * fs, **vasr_kwargs)
            self.vasr_enc1 = vasr_block(fs, 2 * fs, **vasr_kwargs)
            self.vasr_enc0 = vasr_block(fs, fs, **vasr_kwargs)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_scripting() and (not torch.jit.is_tracing()):
            self._check_input_size(x_in.shape[2:])
        hidden_states_out = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        skip4 = hidden_states_out[3]
        dec4 = self.encoder10(hidden_states_out[4])
        vessel_prior_logits: list[torch.Tensor] = []
        if self.use_vasr and self.use_vessel_semantic_vasr:
            vessel_prior_logit = self.vessel_prior_heads[0](dec4)
            vessel_prior = torch.sigmoid(vessel_prior_logit)
            if self.training and self.use_vessel_prior_aux:
                vessel_prior_logits.append(vessel_prior_logit)
        elif self.use_vasr:
            prior = None
        else:
            prior = None
        if self.use_vasr:
            skip4 = self.vasr_skip4(
                skip4, dec4, vessel_prior if self.use_vessel_semantic_vasr else prior
            )
        dec3 = self.decoder5(dec4, skip4)
        if self.use_vasr:
            if self.use_vessel_semantic_vasr:
                vessel_prior_logit = self.vessel_prior_heads[1](dec3)
                vessel_prior = torch.sigmoid(vessel_prior_logit)
                if self.training and self.use_vessel_prior_aux:
                    vessel_prior_logits.append(vessel_prior_logit)
            enc3 = self.vasr_enc3(
                enc3, dec3, vessel_prior if self.use_vessel_semantic_vasr else prior
            )
        dec2 = self.decoder4(dec3, enc3)
        if self.use_vasr:
            if self.use_vessel_semantic_vasr:
                vessel_prior_logit = self.vessel_prior_heads[2](dec2)
                vessel_prior = torch.sigmoid(vessel_prior_logit)
                if self.training and self.use_vessel_prior_aux:
                    vessel_prior_logits.append(vessel_prior_logit)
            enc2 = self.vasr_enc2(
                enc2, dec2, vessel_prior if self.use_vessel_semantic_vasr else prior
            )
        dec1 = self.decoder3(dec2, enc2)
        if self.use_vasr:
            if self.use_vessel_semantic_vasr:
                vessel_prior_logit = self.vessel_prior_heads[3](dec1)
                vessel_prior = torch.sigmoid(vessel_prior_logit)
                if self.training and self.use_vessel_prior_aux:
                    vessel_prior_logits.append(vessel_prior_logit)
            enc1 = self.vasr_enc1(
                enc1, dec1, vessel_prior if self.use_vessel_semantic_vasr else prior
            )
        dec0 = self.decoder2(dec1, enc1)
        if self.use_vasr:
            if self.use_vessel_semantic_vasr:
                vessel_prior_logit = self.vessel_prior_heads[4](dec0)
                vessel_prior = torch.sigmoid(vessel_prior_logit)
                if self.training and self.use_vessel_prior_aux:
                    vessel_prior_logits.append(vessel_prior_logit)
            enc0 = self.vasr_enc0(
                enc0, dec0, vessel_prior if self.use_vessel_semantic_vasr else prior
            )
        out = self.decoder1(dec0, enc0)
        logits = self.out(out)
        if self.training and self.use_vessel_prior_aux:
            outputs = {"logits": logits}
            if self.use_vessel_prior_aux:
                outputs["vessel_prior_logits"] = vessel_prior_logits
            return outputs
        return logits
