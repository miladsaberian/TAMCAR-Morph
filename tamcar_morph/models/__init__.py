from .decoder import RegistrationDecoder
from .fusion import TemporalDifferenceFusion
from .warp import SpatialWarp3D

__all__ = [
    "RegistrationEncoder",
    "BTMF",
    "TemporalDifferenceFusion",
    "RegistrationDecoder",
    "SpatialWarp3D",
    "TAMCARMorph",
]


def __getattr__(name):
    if name == "RegistrationEncoder":
        from .encoder import RegistrationEncoder
        return RegistrationEncoder
    if name == "BTMF":
        from .temporal import BTMF
        return BTMF
    if name == "TAMCARMorph":
        from .tamcar_morph import TAMCARMorph
        return TAMCARMorph
    raise AttributeError(name)
