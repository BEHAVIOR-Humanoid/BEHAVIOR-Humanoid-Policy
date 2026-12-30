"""Old name of ``behavior_humanoid_policy.policy.dreamzero.lora``. DreamZero's patches/0002 imports
it by this name inside the patched DreamZero checkout, so it stays."""
import sys

from .policy.dreamzero import lora

sys.modules[__name__] = lora
