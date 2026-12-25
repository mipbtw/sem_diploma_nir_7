import torch
from torch import nn
from torch.nn import functional as F


class BinaryOffSegB(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        import sys

        sys.path.insert(0, cfg.repository_root)
        from mmseg.models.backbones.efficientformer_v2 import efficientformerv2_s2_feat
        from mmseg.models.decode_heads.offseg_head import OffSegHead

        self.encoder = efficientformerv2_s2_feat(init_cfg=None, resolution=cfg.size)
        self.decoder = OffSegHead(
            in_channels=[32, 64, 144, 288],
            new_channels=[32, 64, 128, 256],
            in_index=[0, 1, 2, 3],
            channels=256,
            dropout_ratio=0.1,
            num_classes=2,
            norm_cfg=dict(type="GN", num_groups=32, requires_grad=True),
            align_corners=False,
            loss_decode=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0),
        )
        if pretrained:
            self.load_imagenet(cfg.pretrained_path)

    def load_imagenet(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("state_dict", "model"):
            if isinstance(state, dict) and key in state:
                state = state[key]
                break
        own = self.encoder.state_dict()
        candidates = []
        for prefix in ("", "module.", "backbone.", "module.backbone.", "encoder."):
            candidate = {
                k[len(prefix) :]: v
                for k, v in state.items()
                if k.startswith(prefix) and torch.is_tensor(v)
            }
            matched = {k: v for k, v in candidate.items() if k in own and v.shape == own[k].shape}
            candidates.append(matched)
        matched = max(candidates, key=len)
        expected_new = {
            k for k, _ in self.encoder.named_parameters() if k.endswith("attention_biases_seg")
        }
        self.encoder.load_state_dict(matched, strict=False)
        print(
            f"ImageNet: {len(matched)} tensors loaded; {len(expected_new)} official segmentation positional tables initialized anew.",
            flush=True,
        )

    def forward(self, x):
        z = self.decoder(self.encoder(x))
        return F.interpolate(
            (z[:, 1:2] - z[:, 0:1]).float(), size=x.shape[-2:], mode="bilinear", align_corners=False
        )


def make_model(cfg, pretrained=False):
    return BinaryOffSegB(cfg, pretrained=pretrained)
