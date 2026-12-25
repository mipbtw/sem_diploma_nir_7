from pathlib import Path
from torch import nn
from torch.nn import functional as F


class BinarySegMANS(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        import sys

        sys.path.insert(0, str(Path(cfg.repository_root) / "segmentation"))
        from mmseg.models.backbones.segman_encoder import SegMANEncoder_s
        from mmseg.models.decode_heads.segman_decoder import SegMANDecoder

        self.encoder = SegMANEncoder_s(pretrained=None, image_size=224)
        self.decoder = SegMANDecoder(
            in_channels=[64, 144, 288, 512],
            in_index=[0, 1, 2, 3],
            channels=144,
            feat_proj_dim=288,
            dropout_ratio=0.1,
            num_classes=2,
            out_channels=1,
            threshold=0.5,
            norm_cfg=dict(type="BN", requires_grad=True),
            align_corners=False,
            image_size=cfg.size,
            loss_decode=dict(type="CrossEntropyLoss", use_sigmoid=True, loss_weight=1.0),
        )
        self.decoder.conv_seg = nn.Conv2d(self.decoder.channels, 1, kernel_size=1)
        nn.init.normal_(self.decoder.conv_seg.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.decoder.conv_seg.bias)

    def forward(self, x):
        features = self.encoder(x)
        logits = self.decoder(features)
        return F.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)


def make_model(cfg):
    return BinarySegMANS(cfg)
