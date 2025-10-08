"""
Model components including CNN branches, attention mechanisms and U-Net architecture.
"""

from .branches import TimeBranch, ChannelBranch, FrequencyBranch, MultiBranchExtractor
from .cross_attention import BranchAttentionFusion
from .unet import EEGEncoder, fMRIDecoder, Discriminator, create_unet, EEG2fMRINet, CompatibleUNetPipeline

__all__ = [
    "TimeBranch",
    "ChannelBranch", 
    "FrequencyBranch",
    "MultiBranchExtractor",
    "BranchAttentionFusion",
    "EEGEncoder",
    "fMRIDecoder",
    "Discriminator",
    "create_unet",
    "EEG2fMRINet",
    "CompatibleUNetPipeline",
]