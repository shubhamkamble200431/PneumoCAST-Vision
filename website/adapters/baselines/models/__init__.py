"""Model registry. Keys are the canonical model names used everywhere (runs/, checkpoints/, results/)."""


def build_model(name: str):
    if name == "ptxsegnet":
        from .ptxsegnet import PTXSegNet
        return PTXSegNet()
    if name == "unet_resnet50":
        from .torchvision_unets import UNetResNet50
        return UNetResNet50()
    if name == "unet_effnetb4":
        from .torchvision_unets import UNetEfficientNetB4
        return UNetEfficientNetB4()
    if name == "unet_effnetb0":
        from .unet_effnetb0 import UNetEffNetB0
        return UNetEffNetB0()
    if name in ("unet_resnet34", "unetpp_resnet34", "manet_resnet34"):
        from . import smp_models
        return getattr(smp_models, name)()
    raise KeyError(name)
