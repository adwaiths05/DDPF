import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

import config as cfg

class SwinTinyBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=cfg.IMAGE_SIZE,
        )

    def forward(self, x):
        features = self.backbone(x)
        outputs = []
        for f in features:
            if f.shape[-1] in [96, 192, 384, 768]:
                f = f.permute(0, 3, 1, 2).contiguous()
            outputs.append(f)
        return outputs

def norm_layer(channels):
    groups = 32
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)

class ConvGNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            norm_layer(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvGNAct(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            norm_layer(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.act(x + identity)
        return x

class SwinUNetDecoder(nn.Module):
    def __init__(self, in_channels=[96, 192, 384, 768], out_channels=256):
        super().__init__()
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv1 = ConvGNAct(in_channels[3] + in_channels[2], in_channels[2])
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv2 = ConvGNAct(in_channels[2] + in_channels[1], in_channels[1])
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv3 = ConvGNAct(in_channels[1] + in_channels[0], out_channels)
        self.hires_stem = nn.Sequential(
            ConvGNAct(3, 32),
            ConvGNAct(32, 32),
        )
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv4 = ConvGNAct(out_channels + 32, out_channels)
        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv5 = ConvGNAct(out_channels + 32, out_channels)
        self.shared_conv = ResidualBlock(out_channels)

    def forward(self, c1, c2, c3, c4, image):
        x = self.up1(c4)
        x = torch.cat([x, c3], dim=1)
        x = self.conv1(x)
        x = self.up2(x)
        x = torch.cat([x, c2], dim=1)
        x = self.conv2(x)
        x = self.up3(x)
        x = torch.cat([x, c1], dim=1)
        x = self.conv3(x)
        hires = self.hires_stem(image)
        hires_half = F.avg_pool2d(hires, 2)
        x = self.up4(x)
        x = torch.cat([x, hires_half], dim=1)
        x = self.conv4(x)
        x = self.up5(x)
        x = torch.cat([x, hires], dim=1)
        x = self.conv5(x)
        return self.shared_conv(x)

class DensityHead(nn.Module):
    def __init__(self, in_channels, out_channels=1, activation="softplus"):
        super().__init__()
        self.activation = str(activation).lower()
        self.head = nn.Sequential(
            ConvGNAct(in_channels, 128),
            ConvGNAct(128, 64),
            nn.Conv2d(64, out_channels, kernel_size=1)
        )
        if self.activation == "relu":
            nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.02)
            nn.init.constant_(self.head[-1].bias, 0.0)
        else:
            nn.init.constant_(self.head[-1].bias, -4.0)

    def forward(self, x):
        logits = self.head(x)
        if self.activation == "relu":
            return F.relu(logits)
        return F.softplus(logits)

class LocalizationHead(nn.Module):
    def __init__(self, in_channels, out_channels=1, hidden_channels=(128, 64)):
        super().__init__()
        hidden1, hidden2 = hidden_channels
        self.head = nn.Sequential(
            ConvGNAct(in_channels, hidden1),
            ConvGNAct(hidden1, hidden2),
            nn.Conv2d(hidden2, out_channels, kernel_size=1)
        )
        nn.init.constant_(self.head[-1].bias, -2.19)

    def forward(self, x):
        return self.head(x)

class OffsetHead(nn.Module):
    def __init__(self, in_channels, out_channels=2, hidden_channels=(128, 64)):
        super().__init__()
        hidden1, hidden2 = hidden_channels
        self.head = nn.Sequential(
            ConvGNAct(in_channels, hidden1),
            ConvGNAct(hidden1, hidden2),
            nn.Conv2d(hidden2, out_channels, kernel_size=1)
        )
        nn.init.constant_(self.head[-1].bias, 0.0)

    def forward(self, x):
        return 0.5 * torch.tanh(self.head(x))

class DDPFNet(nn.Module):
    """DDPF-Net V1 kept unchanged for legacy checkpoints and baselines."""
    def freeze_early_stages(self):
        for name, param in self.encoder.named_parameters():
            if any(name.startswith(p) for p in ["patch_embed", "layers.0", "layers.1"]):
                param.requires_grad = False

    def __init__(self, pretrained=True, shared_channels=256):
        super().__init__()
        self.encoder = SwinTinyBackbone(pretrained=pretrained)
        self.decoder = SwinUNetDecoder(in_channels=[96, 192, 384, 768], out_channels=shared_channels)
        self.density_head = DensityHead(in_channels=shared_channels)
        self.heatmap_head = LocalizationHead(in_channels=shared_channels)
        self.offset_head = OffsetHead(in_channels=shared_channels)

    def forward(self, x):
        c1, c2, c3, c4 = self.encoder(x)
        shared_feat = self.decoder(c1, c2, c3, c4, x)
        density = self.density_head(shared_feat)
        heatmap_logits = self.heatmap_head(shared_feat)
        offset = self.offset_head(shared_feat)
        return {
            "density": density,
            "heatmap_logits": heatmap_logits,
            "offset": offset
        }


class ASPPContext(nn.Module):
    """Legacy checkpoint context block retained solely for V1 reproducibility."""
    def __init__(self, in_channels=768, channels=64):
        super().__init__()
        self.b0 = ConvGNAct(in_channels, channels, kernel_size=1, padding=0)
        self.b1 = ConvGNAct(in_channels, channels, kernel_size=3, padding=6)
        self.b1.block[0].dilation = (6, 6)
        self.b2 = ConvGNAct(in_channels, channels, kernel_size=3, padding=12)
        self.b2.block[0].dilation = (12, 12)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvGNAct(in_channels, channels, kernel_size=1, padding=0))
        self.proj = ConvGNAct(channels * 4, 256, kernel_size=1, padding=0)

    def forward(self, x):
        pooled = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj(torch.cat((self.b0(x), self.b1(x), self.b2(x), pooled), dim=1))


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels // reduction, 1), nn.SiLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class LegacyDecoder(nn.Module):
    """The decoder identified from the stored baseline state-dict structure."""
    def __init__(self):
        super().__init__()
        self.context = ASPPContext()
        self.conv1 = ConvGNAct(640, 256)
        self.conv2 = ConvGNAct(448, 192)
        self.conv3 = ConvGNAct(288, 128)
        self.hires_stem = nn.Sequential(ConvGNAct(3, 32), ResidualBlock(32))
        self.conv4 = nn.Sequential(ConvGNAct(160, 96), ResidualBlock(96))
        self.conv5 = ConvGNAct(128, 64)
        self.shared_conv = nn.Sequential(ResidualBlock(64), SqueezeExcitation(64))

    def forward(self, c1, c2, c3, c4, image):
        x = F.interpolate(self.context(c4), size=c3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv1(torch.cat((x, c3), dim=1))
        x = F.interpolate(x, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv2(torch.cat((x, c2), dim=1))
        x = F.interpolate(x, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv3(torch.cat((x, c1), dim=1))
        hires = self.hires_stem(image)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.conv4(torch.cat((x, F.avg_pool2d(hires, 2)), dim=1))
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return self.shared_conv(self.conv5(torch.cat((x, hires), dim=1)))


class LegacyDensityHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(ConvGNAct(64, 64), ConvGNAct(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        return F.softplus(self.head(x))


class LegacyLocalizationHead(LegacyDensityHead):
    def forward(self, x):
        return self.head(x)


class LegacyOffsetHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(ConvGNAct(64, 32), nn.Conv2d(32, 2, 1))

    def forward(self, x):
        return 0.5 * torch.tanh(self.head(x))


class DDPFNetLegacy(nn.Module):
    """Exact state-dict-compatible model for the bundled evaluated checkpoint."""
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = SwinTinyBackbone(pretrained=pretrained)
        self.decoder = LegacyDecoder()
        self.density_head = LegacyDensityHead()
        self.heatmap_head = LegacyLocalizationHead()
        self.offset_head = LegacyOffsetHead()

    def forward(self, x):
        c1, c2, c3, c4 = self.encoder(x)
        features = self.decoder(c1, c2, c3, c4, x)
        return {"density": self.density_head(features), "heatmap_logits": self.heatmap_head(features),
                "offset": self.offset_head(features)}

class PyramidContext(nn.Module):
    """Multi-scale pyramid pooling context on the deepest encoder stage."""
    def __init__(self, channels=128, bins=(1, 2, 4, 8)):
        super().__init__()
        branch_ch = max(16, channels // len(bins))
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(b),
                nn.Conv2d(channels, branch_ch, kernel_size=1, padding=0, bias=True),
                nn.SiLU(inplace=True),
            )
            for b in bins
        ])
        self.proj = ConvGNAct(channels + branch_ch * len(bins), channels, kernel_size=1, padding=0)

    def forward(self, x):
        h, w = x.shape[-2:]
        pooled = [
            F.interpolate(stage(x), size=(h, w), mode="bilinear", align_corners=False)
            for stage in self.stages
        ]
        return self.proj(torch.cat([x] + pooled, dim=1))


class MultiScaleDensityFusion(nn.Module):
    """FPN with deep pyramid context, hypercolumn fusion, and dilated refinement."""
    def __init__(self, channels=128, dilations=(1, 2, 3)):
        super().__init__()
        self.lateral = nn.ModuleList([
            nn.Conv2d(in_ch, channels, 1, bias=False)
            for in_ch in (96, 192, 384, 768)
        ])
        self.context = PyramidContext(channels)
        self.smooth = nn.ModuleList([ConvGNAct(channels, channels) for _ in range(3)])
        self.hypercolumn_proj = ConvGNAct(channels * 4, channels, kernel_size=1, padding=0)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=d, dilation=d, bias=False),
                norm_layer(channels), nn.SiLU(inplace=True),
            ) for d in dilations
        ])
        self.fuse = ConvGNAct(channels * len(dilations), channels, kernel_size=1, padding=0)
        self.residual = ResidualBlock(channels)
        self.se = SqueezeExcitation(channels)

    @staticmethod
    def _up(x, reference):
        return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, c1, c2, c3, c4):
        p4 = self.context(self.lateral[3](c4))
        p3 = self.smooth[2](self.lateral[2](c3) + self._up(p4, c3))
        p2 = self.smooth[1](self.lateral[1](c2) + self._up(p3, c2))
        p1 = self.smooth[0](self.lateral[0](c1) + self._up(p2, c1))
        hyper = self.hypercolumn_proj(torch.cat([
            p1, self._up(p2, p1), self._up(p3, p1), self._up(p4, p1)
        ], dim=1)) + p1
        multi_scale = torch.cat([branch(hyper) for branch in self.branches], dim=1)
        return self.se(self.residual(self.fuse(multi_scale))), (p2, p3, p4)


class DensityDecoderV2(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.rgb_stem = nn.Sequential(ConvGNAct(3, 32), ConvGNAct(32, 32))
        self.half_refine = ConvGNAct(channels, channels)
        self.full_refine = ConvGNAct(channels + 32, channels)
        self.refine = ResidualBlock(channels)
        self.se = SqueezeExcitation(channels)

    def forward(self, fused, image):
        x = F.interpolate(fused, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.half_refine(x)
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        rgb = self.rgb_stem(image)
        return self.se(self.refine(self.full_refine(torch.cat([x, rgb], dim=1))))


class LocalizationDecoderV2(nn.Module):
    """Progressive 2x->2x localization pathway with detached multi-scale and density priors."""
    def __init__(self, channels=96, target_scale=1, context_channels=None, density_prior_channels=None):
        super().__init__()
        self.target_scale = target_scale
        self.c1 = nn.Conv2d(96, channels, 1, bias=False)
        self.c2 = nn.Conv2d(192, channels, 1, bias=False)
        self.c3 = nn.Conv2d(384, channels, 1, bias=False)
        self.c4 = nn.Conv2d(768, channels, 1, bias=False)
        self.context_proj = (
            nn.Conv2d(context_channels, channels, 1, bias=False)
            if context_channels is not None else None
        )
        merge_in = channels * (5 if self.context_proj is not None else 4)
        self.merge = ConvGNAct(merge_in, channels, kernel_size=1, padding=0)
        self.rgb_stem = nn.Sequential(ConvGNAct(3, 32), ConvGNAct(32, 32))
        self.prior_proj = (
            ConvGNAct(density_prior_channels, 32, kernel_size=1, padding=0)
            if density_prior_channels is not None else None
        )
        extra_ch = 64 if self.prior_proj is not None else 32
        self.half_refine = nn.Sequential(
            ConvGNAct(channels + extra_ch, channels),
            ResidualBlock(channels),
        )
        self.full_refine = nn.Sequential(
            ConvGNAct(channels + extra_ch, channels),
            ResidualBlock(channels),
            ResidualBlock(channels),
            SqueezeExcitation(channels),
        )

    def forward(self, c1, c2, c3, c4, image, fused=None, density_prior=None):
        target_size = c1.shape[-2:]
        parts = [
            self.c1(c1),
            F.interpolate(self.c2(c2), size=target_size, mode="bilinear", align_corners=False),
            F.interpolate(self.c3(c3), size=target_size, mode="bilinear", align_corners=False),
            F.interpolate(self.c4(c4), size=target_size, mode="bilinear", align_corners=False),
        ]
        if self.context_proj is not None and fused is not None:
            parts.append(self.context_proj(fused))
        x = self.merge(torch.cat(parts, dim=1))
        rgb = self.rgb_stem(image)
        rgb_half = F.avg_pool2d(rgb, 2)
        half_inputs = [F.interpolate(x, size=rgb_half.shape[-2:], mode="bilinear", align_corners=False), rgb_half]
        full_extra = [rgb]
        if self.prior_proj is not None:
            if density_prior is not None:
                prior_full = self.prior_proj(density_prior)
                prior_half = F.avg_pool2d(prior_full, 2)
            else:
                prior_full = x.new_zeros((x.shape[0], 32, image.shape[-2], image.shape[-1]))
                prior_half = x.new_zeros((x.shape[0], 32, rgb_half.shape[-2], rgb_half.shape[-1]))
            half_inputs.append(prior_half)
            full_extra.append(prior_full)
        x = self.half_refine(torch.cat(half_inputs, dim=1))
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        x = self.full_refine(torch.cat([x] + full_extra, dim=1))
        if self.target_scale != 1:
            x = F.interpolate(x, scale_factor=self.target_scale, mode="bilinear", align_corners=False)
        return x


class GlobalCountGate(nn.Module):
    """Bounded per-image density calibration from the deepest Swin context."""
    def __init__(self, in_channels=768, hidden_channels=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_channels, hidden_channels),
            nn.SiLU(inplace=True), nn.Linear(hidden_channels, 1),
        )
        # A fresh V2 exactly preserves density-head behaviour at scale one.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, deep_feature):
        return 0.65 + 0.70 * torch.sigmoid(self.net(deep_feature)).view(-1, 1, 1, 1)


class DDPFNetV2(nn.Module):
    """DDPF-Net V2: shared FPN fusion and task-specific density/localization decoders."""
    def __init__(self, pretrained=True, feature_channels=None, localization_channels=None,
                 localization_target_scale=None, dedicated_localization=None,
                 localization_head_channels=None, global_count_gate=None,
                 density_activation=None, density_guided_localization=None):
        super().__init__()
        feature_channels = feature_channels or cfg.V2_FEATURE_CHANNELS
        localization_channels = localization_channels or cfg.V2_LOCALIZATION_CHANNELS
        localization_target_scale = localization_target_scale or cfg.LOCALIZATION_TARGET_SCALE
        dedicated_localization = cfg.V2_DEDICATED_LOCALIZATION if dedicated_localization is None else dedicated_localization
        localization_head_channels = localization_head_channels or cfg.V2_LOCALIZATION_HEAD_CHANNELS
        global_count_gate = cfg.V2_GLOBAL_COUNT_GATE if global_count_gate is None else global_count_gate
        density_activation = density_activation or getattr(cfg, "V2_DENSITY_ACTIVATION", "relu")
        density_guided_localization = (
            getattr(cfg, "V2_DENSITY_GUIDED_LOCALIZATION", False)
            if density_guided_localization is None else bool(density_guided_localization)
        )
        self.encoder = SwinTinyBackbone(pretrained=pretrained)
        self.fusion = MultiScaleDensityFusion(feature_channels, cfg.V2_DILATIONS)
        self.density_decoder = DensityDecoderV2(feature_channels)
        density_prior_channels = (feature_channels + 2) if (dedicated_localization and density_guided_localization) else None
        self.localization_decoder = (
            LocalizationDecoderV2(
                localization_channels, localization_target_scale,
                context_channels=feature_channels,
                density_prior_channels=density_prior_channels,
            )
            if dedicated_localization else None
        )
        self.localization_projection = None if dedicated_localization else ConvGNAct(feature_channels, localization_channels, kernel_size=1, padding=0)
        self.density_head = DensityHead(feature_channels, activation=density_activation)
        self.heatmap_head = LocalizationHead(localization_channels, hidden_channels=localization_head_channels)
        self.offset_head = OffsetHead(localization_channels, hidden_channels=localization_head_channels)
        self.count_gate = GlobalCountGate() if global_count_gate else None
        self.localization_target_scale = localization_target_scale
        self.dedicated_localization = dedicated_localization
        self.density_guided_localization = density_guided_localization
        self.global_count_gate = global_count_gate
        self.density_activation = density_activation

    def freeze_early_stages(self):
        for name, param in self.encoder.named_parameters():
            if any(name.startswith(p) for p in ("patch_embed", "layers.0", "layers.1")):
                param.requires_grad = False

    def forward(self, x):
        c1, c2, c3, c4 = self.encoder(x)
        fused, _ = self.fusion(c1, c2, c3, c4)
        density_features = self.density_decoder(fused, x)
        density = self.density_head(density_features)
        count_scale = self.count_gate(c4) if self.count_gate is not None else density.new_ones((density.shape[0], 1, 1, 1))
        scaled_density = density * count_scale
        if self.localization_decoder is not None:
            density_prior = None
            if self.density_guided_localization:
                d_det = scaled_density.detach()
                density_prior = torch.cat([
                    torch.log1p(d_det.clamp_min(0.0)),
                    (d_det > 0.05).to(d_det.dtype),
                    density_features.detach(),
                ], dim=1)
            localization_features = self.localization_decoder(
                c1, c2, c3, c4, x, fused=fused.detach(), density_prior=density_prior
            )
        else:
            localization_features = self.localization_projection(density_features)
        return {
            "density": scaled_density,
            "heatmap_logits": self.heatmap_head(localization_features),
            "offset": self.offset_head(localization_features),
            "count_scale": count_scale,
        }


def build_model(architecture=None, pretrained=True, **kwargs):
    architecture = (architecture or cfg.ARCHITECTURE).lower()
    if architecture in {"legacy", "checkpoint_v1"}:
        return DDPFNetLegacy(pretrained=pretrained)
    if architecture in {"v1", "ddpfnet", "baseline"}:
        return DDPFNet(pretrained=pretrained, **kwargs)
    if architecture in {"v2", "ddpfnetv2"}:
        return DDPFNetV2(pretrained=pretrained, **kwargs)
    raise ValueError(f"Unknown architecture: {architecture}")


def architecture_from_state_dict(state_dict, configured_architecture=None):
    """Identify the historical baseline whose decoder was not in current source."""
    if configured_architecture:
        return configured_architecture
    return "legacy" if any(k.startswith("decoder.context.") for k in state_dict) else "v1"


def load_compatible_state_dict(model, state_dict):
    """Load every shape-compatible tensor; useful when V2 warm-starts from V1."""
    own = model.state_dict()
    compatible = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
    result = model.load_state_dict(compatible, strict=False)
    return result, sorted(compatible)


DDPFNetV3 = DDPFNet
