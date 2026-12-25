import segmentation_models_pytorch as smp


def make_model(cfg):
    return smp.Unet(
        encoder_name=cfg.encoder, encoder_weights=None, in_channels=3, classes=1, activation=None
    )
