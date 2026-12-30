from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import Any


_QWEN_BACKBONES = {"nvidia/Cosmos-Reason2-2B", "Qwen/Qwen3-VL-2B-Instruct"}


def _skip_offline_mistral_probe(tokenizer_base: Any = None, *, offline: bool | None = None) -> bool:
    """Skip Transformers 4.57.3's Hub model_info call for GR00T's Qwen tokenizers.

    The probe runs even in offline mode, after the tokenizer has loaded from cache.
    Local directories use a separate config.json check that needs no network.
    """
    if offline is None:
        from huggingface_hub import constants

        offline = constants.HF_HUB_OFFLINE
        if offline:
            print(f"[gr00t] Offline HF_HUB_CACHE={constants.HF_HUB_CACHE}", file=sys.stderr)
    if not offline:
        return False
    if tokenizer_base is None:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase as tokenizer_base

    original = tokenizer_base.__dict__.get("_patch_mistral_regex")
    func = getattr(original, "__func__", None)
    if func is None or getattr(func, "_bhp_offline_guard", False):
        return False

    def guarded(cls: Any, tokenizer: Any, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("_is_local") is False and pretrained_model_name_or_path in _QWEN_BACKBONES:
            return tokenizer
        return func(cls, tokenizer, pretrained_model_name_or_path, *args, **kwargs)

    setattr(guarded, "_bhp_offline_guard", True)
    tokenizer_base._patch_mistral_regex = classmethod(guarded)
    return True


if __name__ == "__main__":
    sys.argv.pop(0)
    sys.path[0] = str(Path(sys.argv[0]).resolve().parent)
    _skip_offline_mistral_probe()
    runpy.run_path(sys.argv[0], run_name="__main__")
