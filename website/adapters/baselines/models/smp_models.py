"""segmentation_models_pytorch models with ImageNet-pretrained ResNet-34 encoders (3-channel input)."""
import segmentation_models_pytorch as smp


def unet_resnet34():
    return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)


def unetpp_resnet34():
    return smp.UnetPlusPlus("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)


def manet_resnet34():
    return smp.MAnet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)
