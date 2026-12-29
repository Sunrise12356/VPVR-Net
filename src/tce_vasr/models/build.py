from __future__ import annotations
from typing import Any
from torch import nn
from monai.networks.nets import SegResNet, UNet, UNETR
from .swin_unetr_tce_vasr import SwinUNETRTCEVASR

MODEL_VARIANTS = (
    "baseline",
    "vasr_spatial_only",
    "vasr_vsp",
    "vasr_vsp_no_aux",
    "unet3d",
    "segresnet",
    "nnunetv2",
    "unetr",
    "mednext_s",
)


def build_model(config: dict[str, Any]) -> nn.Module:
    model_cfg = config["model"]
    variant = model_cfg.get("variant", "baseline").lower()
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unsupported paper experiment: {variant}")
    builders = {
        "segresnet": build_segresnet,
        "unet3d": build_unet3d,
        "nnunetv2": build_nnunetv2,
        "unetr": build_unetr,
        "mednext_s": build_mednext_s,
    }
    if variant in builders:
        return builders[variant](model_cfg)
    use_vasr = variant in {"vasr_spatial_only", "vasr_vsp", "vasr_vsp_no_aux"}
    use_vasr_prior = False
    use_vasr_spatial_gate = True
    use_vasr_channel_gate = variant != "vasr_spatial_only"
    use_vasr_hard_prior_spatial_gate = False
    use_vessel_semantic_vasr = variant in {"vasr_vsp", "vasr_vsp_no_aux"}
    use_vessel_prior_aux = variant == "vasr_vsp"
    return SwinUNETRTCEVASR(
        in_channels=model_cfg.get("in_channels", 1),
        out_channels=model_cfg.get("out_channels", 3),
        patch_size=model_cfg.get("patch_size", 2),
        depths=tuple(model_cfg.get("depths", (2, 2, 2, 2))),
        num_heads=tuple(model_cfg.get("num_heads", (3, 6, 12, 24))),
        window_size=model_cfg.get("window_size", 7),
        feature_size=model_cfg.get("feature_size", 24),
        norm_name=model_cfg.get("norm_name", "instance"),
        use_checkpoint=model_cfg.get("use_checkpoint", False),
        spatial_dims=3,
        use_vasr=use_vasr,
        use_vasr_spatial_gate=use_vasr_spatial_gate,
        use_vasr_channel_gate=use_vasr_channel_gate,
        vasr_hard_prior_spatial_gate=use_vasr_hard_prior_spatial_gate,
        use_vessel_semantic_vasr=use_vessel_semantic_vasr,
        use_vessel_prior_aux=use_vessel_prior_aux,
        vessel_prior_residual_scale_init=float(
            model_cfg.get("vessel_prior_residual_scale_init", 0.0)
        ),
        vessel_prior_max_residual_scale=float(
            model_cfg.get("vessel_prior_max_residual_scale", 0.3)
        ),
        vasr_reduction=model_cfg.get("vasr_reduction", 4),
    )


def build_segresnet(model_cfg: dict[str, Any]) -> SegResNet:
    kwargs = segresnet_kwargs(model_cfg)
    return SegResNet(**kwargs)


def segresnet_kwargs(model_cfg: dict[str, Any]) -> dict[str, Any]:
    blocks_down = positive_int_tuple(
        model_cfg.get("segresnet_blocks_down", (1, 2, 2, 4)), "model.segresnet_blocks_down"
    )
    blocks_up = positive_int_tuple(
        model_cfg.get("segresnet_blocks_up", (1, 1, 1)), "model.segresnet_blocks_up"
    )
    if len(blocks_down) != len(blocks_up) + 1:
        raise ValueError(
            "model.segresnet_blocks_down must contain exactly one more stage than model.segresnet_blocks_up."
        )
    init_filters = int(model_cfg.get("segresnet_init_filters", 32))
    if init_filters <= 0:
        raise ValueError("model.segresnet_init_filters must be positive.")
    dropout_value = model_cfg.get("segresnet_dropout_prob")
    dropout_prob = None if dropout_value is None else float(dropout_value)
    return {
        "spatial_dims": 3,
        "init_filters": init_filters,
        "in_channels": int(model_cfg.get("in_channels", 1)),
        "out_channels": int(model_cfg.get("out_channels", 3)),
        "dropout_prob": dropout_prob,
        "act": model_cfg.get("segresnet_act", "RELU"),
        "norm": model_cfg.get("segresnet_norm", "INSTANCE"),
        "use_conv_final": True,
        "blocks_down": blocks_down,
        "blocks_up": blocks_up,
        "upsample_mode": model_cfg.get("segresnet_upsample_mode", "deconv"),
    }


def build_unet3d(model_cfg: dict[str, Any]) -> UNet:
    channels = positive_int_tuple(
        model_cfg.get("unet3d_channels", (32, 64, 128, 256, 320)), "model.unet3d_channels"
    )
    strides = positive_int_tuple(
        model_cfg.get("unet3d_strides", (2, 2, 2, 2)), "model.unet3d_strides"
    )
    if len(channels) < 2:
        raise ValueError("model.unet3d_channels must contain at least two stages.")
    if len(strides) != len(channels) - 1:
        raise ValueError("model.unet3d_strides must contain len(unet3d_channels) - 1 values.")
    num_res_units = int(model_cfg.get("unet3d_num_res_units", 0))
    if num_res_units < 0:
        raise ValueError("model.unet3d_num_res_units must be non-negative.")
    return UNet(
        spatial_dims=3,
        in_channels=int(model_cfg.get("in_channels", 1)),
        out_channels=int(model_cfg.get("out_channels", 3)),
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        act=model_cfg.get("unet3d_act", "PRELU"),
        norm=model_cfg.get("unet3d_norm", "INSTANCE"),
        dropout=float(model_cfg.get("unet3d_dropout", 0.0)),
    )


def build_unetr(model_cfg: dict[str, Any]) -> UNETR:
    img_size = positive_int_tuple(
        model_cfg.get("unetr_img_size", (128, 128, 96)), "model.unetr_img_size"
    )
    if len(img_size) != 3:
        raise ValueError("model.unetr_img_size must contain exactly three values.")
    hidden_size = int(model_cfg.get("unetr_hidden_size", 768))
    num_heads = int(model_cfg.get("unetr_num_heads", 12))
    if hidden_size <= 0 or num_heads <= 0 or hidden_size % num_heads != 0:
        raise ValueError(
            "model.unetr_hidden_size must be positive and divisible by model.unetr_num_heads."
        )
    return UNETR(
        in_channels=int(model_cfg.get("in_channels", 1)),
        out_channels=int(model_cfg.get("out_channels", 3)),
        img_size=img_size,
        feature_size=int(model_cfg.get("unetr_feature_size", 16)),
        hidden_size=hidden_size,
        mlp_dim=int(model_cfg.get("unetr_mlp_dim", 3072)),
        num_heads=num_heads,
        proj_type=str(model_cfg.get("unetr_proj_type", "conv")),
        norm_name=model_cfg.get("unetr_norm_name", "instance"),
        conv_block=bool(model_cfg.get("unetr_conv_block", True)),
        res_block=bool(model_cfg.get("unetr_res_block", True)),
        dropout_rate=float(model_cfg.get("unetr_dropout_rate", 0.0)),
        spatial_dims=3,
        qkv_bias=bool(model_cfg.get("unetr_qkv_bias", False)),
    )


def build_nnunetv2(model_cfg: dict[str, Any]) -> nn.Module:
    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
    except ImportError as error:
        raise ImportError(
            "The nnU-Net v2 architecture dependency is missing. Run scripts/setup_external_comparison_models.ps1 before using variant='nnunetv2'."
        ) from error
    features = positive_int_tuple(
        model_cfg.get("nnunetv2_features_per_stage", (32, 64, 128, 256, 320, 320)),
        "model.nnunetv2_features_per_stage",
    )
    n_stages = len(features)
    encoder_convs = positive_int_tuple(
        model_cfg.get("nnunetv2_n_conv_per_stage", (2,) * n_stages),
        "model.nnunetv2_n_conv_per_stage",
    )
    decoder_convs = positive_int_tuple(
        model_cfg.get("nnunetv2_n_conv_per_stage_decoder", (2,) * (n_stages - 1)),
        "model.nnunetv2_n_conv_per_stage_decoder",
    )
    if len(encoder_convs) != n_stages or len(decoder_convs) != n_stages - 1:
        raise ValueError("nnU-Net v2 stage and convolution-count settings are inconsistent.")
    strides = [(1, 1, 1)] + [(2, 2, 2)] * (n_stages - 1)
    model = PlainConvUNet(
        input_channels=int(model_cfg.get("in_channels", 1)),
        n_stages=n_stages,
        features_per_stage=features,
        conv_op=nn.Conv3d,
        kernel_sizes=[(3, 3, 3)] * n_stages,
        strides=strides,
        n_conv_per_stage=encoder_convs,
        num_classes=int(model_cfg.get("out_channels", 3)),
        n_conv_per_stage_decoder=decoder_convs,
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-05, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )
    if hasattr(model, "initialize"):
        model.apply(model.initialize)
    return model


def build_mednext_s(model_cfg: dict[str, Any]) -> nn.Module:
    try:
        from nnunet_mednext import create_mednext_v1
    except ImportError as error:
        raise ImportError(
            "The official MedNeXt dependency is missing. Run scripts/setup_external_comparison_models.ps1 before using variant='mednext_s'."
        ) from error
    return create_mednext_v1(
        num_input_channels=int(model_cfg.get("in_channels", 1)),
        num_classes=int(model_cfg.get("out_channels", 3)),
        model_id="S",
        kernel_size=int(model_cfg.get("mednext_kernel_size", 3)),
        deep_supervision=False,
    )


def positive_int_tuple(value: Any, field_name: str) -> tuple[int, ...]:
    try:
        values = tuple((int(item) for item in value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a sequence of positive integers.") from error
    if not values or any((item <= 0 for item in values)):
        raise ValueError(f"{field_name} must be a non-empty sequence of positive integers.")
    return values
