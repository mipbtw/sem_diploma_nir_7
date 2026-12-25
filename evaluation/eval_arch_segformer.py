from pathlib import Path
from torch import nn
from torch.nn import functional as F


class BinarySegFormerB2(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        import copy
        from transformers import SegformerModel, SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            encoder, loading = SegformerModel.from_pretrained(
                cfg.pretrained_path, output_loading_info=True, local_files_only=True
            )
            config = copy.deepcopy(encoder.config)
        elif (Path(cfg.pretrained_path) / "config.json").is_file():
            config = SegformerConfig.from_pretrained(cfg.pretrained_path, local_files_only=True)
        else:
            config = SegformerConfig(
                depths=[3, 4, 6, 3],
                hidden_sizes=[64, 128, 320, 512],
                num_attention_heads=[1, 2, 5, 8],
                sr_ratios=[8, 4, 2, 1],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                mlp_ratios=[4] * 4,
            )
        config.decoder_hidden_size = 768
        config.num_labels = 1
        config.id2label = {0: "foreground"}
        config.label2id = {"foreground": 0}
        self.network = SegformerForSemanticSegmentation(config)
        if pretrained:
            self.network.segformer = encoder
        print("Standard SegFormer-B2: original encoder and decoder; binary classifier.", flush=True)

    def forward(self, x):
        logits = self.network(pixel_values=x).logits
        return F.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)


def make_model(cfg):
    return BinarySegFormerB2(cfg, pretrained=False)
