"""pi0.5 training configuration.

EXPERIMENT: finetune ``lerobot/pi05_base`` on this repo's 80-D action space
(64 SONIC latent + 7 hand_left + 7 hand_right + 2 neck), end to end. Only three of
the checkpoint's 812 tensors depend on the action dimension --
``action_in_proj.weight``, ``action_out_proj.weight``, ``action_out_proj.bias`` --
and pi05_base's 32-D joint actions mean something else entirely than ours.

``action_init`` picks what the action side starts from; each choice is its own baked
base directory (``ACTION_INIT_BASES``, made by ``prepare_base.py``):

- ``new_projections`` (default): ``action_in_proj`` and ``action_out_proj`` (weight
  and bias) freshly initialized as a newly built LeRobot PI05 model has them; the
  action expert, ``time_mlp_*`` and the VLM pretrained.
- ``new_expert``: also ``gemma_expert.*`` and ``time_mlp_*`` fresh; the VLM pretrained.
- ``pretrained``: the original bake, pretrained 32-block with zero-initialized padding.

Two invariants this file exists to protect:

1. **Never emit ``--policy.path``.** It is mutually exclusive with
   ``--policy.type`` (hard ArgumentError), it requires single-token ``--k=v``
   form that this repo's two-token ``policy_cli_args`` would corrupt, and it
   would restore the checkpoint's own 32-D config. The route here is
   ``--policy.type=pi05`` plus ``--policy.pretrained_path``.
2. **``max_action_dim`` must equal the dataset's action dim.** LeRobot's
   ``pad_vector`` only pads, never truncates, so a too-small value does not
   raise at config time -- it dies at step 0 inside the model with
   ``mat1 and mat2 shapes cannot be multiplied``. ``preflight`` catches it.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Literal, Mapping

from ...paths import REPO_ROOT
from .._recipe import recipe_defaults
from .._shared import SharedTrainingConfig, arg_value, launcher_flag, launcher_only, validate_ema, without_flag


# The gated tokenizer pi0.5 hard-codes; not overridable through the policy config.
TOKENIZER_REPO_ID = "google/paligemma-3b-pt-224"

# Upstream weights. prepare_base.py bakes a widened local copy.
PRETRAINED_REPO_ID = "lerobot/pi05_base"

# Local checkpoints produced by prepare_base.py: pi05_base with the action
# head widened to 80, the baked preprocessor's tokenizer max_length raised to match
# tokenizer_max_length below, and the action side initialized per ``action_init``.
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

#: ``action_init`` -> the base directory baked for it under ``checkpoints/``. Every variant
#: has the same tensors and shapes; they differ only in which tensors start fresh.
ACTION_INIT_BASES: Mapping[str, str] = {
    "new_projections": "pi05_base_a80_newproj",
    "new_expert": "pi05_base_a80_newexpert",
    "pretrained": "pi05_base_a80",
}
DEFAULT_ACTION_INIT = "new_projections"
#: The launcher flag that selects ``action_init`` for one run (``-- --action_init new_expert``).
ACTION_INIT_FLAG = "--action_init"
#: ``pretrained_path`` value meaning "the base baked for ``action_init``".
AUTO_PRETRAINED_PATH = "auto"


def base_dir_for(action_init: str, checkpoints_dir: Path | None = None, *, action_dim: int = 80) -> Path:
    """The baked base directory for *action_init*."""
    if action_init not in ACTION_INIT_BASES:
        raise ValueError(f"pi05 action_init must be one of {', '.join(ACTION_INIT_BASES)}, got {action_init!r}")
    if action_dim < 1:
        raise ValueError("action_dim must be positive")
    return Path(checkpoints_dir or CHECKPOINTS_DIR) / ACTION_INIT_BASES[action_init].replace("a80", f"a{action_dim}")


def bake_command(action_init: str, action_dim: int = 80, state_dim: int = 48) -> str:
    """The command that bakes *action_init*'s base (deriving it from ``pi05_base_a80``)."""
    command = f"HF_TOKEN=... python -m behavior_humanoid_policy.policy.pi05.prepare_base --action-init {action_init}"
    return command + (f" --action-dim {action_dim}" if action_dim != 80 else "") + (
        f" --state-dim {state_dim}" if state_dim != 48 else "")


INIT_SNAPSHOT = "pi05_init.json"

# Written by the bake script; its presence is what distinguishes a prepared
# checkpoint from a bare snapshot_download.
PROVENANCE_FILENAME = "provenance.json"


@dataclass(frozen=True)
@recipe_defaults
class TrainingConfig(SharedTrainingConfig):
    #: An ``epochs`` run sets the cosine decay length to the steps it derives.
    STEP_LINKED_FIELDS: ClassVar[tuple[str, ...]] = ("scheduler_decay_steps",)

    batch_size: int
    steps: int
    epochs: float | None
    save_freq: int
    wandb_project: str
    num_gpus: int = field(metadata={"flag": None})

    # What the action side starts from: new_projections, new_expert or pretrained (module
    # docstring). The launcher maps --action_init to --policy.pretrained_path.
    action_init: Literal["new_projections", "new_expert", "pretrained"] = launcher_flag(ACTION_INIT_FLAG)
    # "auto" -> the base baked for action_init (ACTION_INIT_BASES), resolved when the config
    # is built; a path or hub id is used as given, and the preflight checks that a local one
    # was baked for action_init. None drops
    # the flag entirely -> LeRobot builds fresh weights AND fresh processors from this
    # config, which is the only mode where tokenizer_max_length and max_state_dim below are
    # live at runtime.
    pretrained_path: str | None

    # --- Dimensions. Both must match the dataset; see the module docstring. ---
    max_action_dim: int  # == dataset action dim. Less dies at step 0; more wastes head width.
    max_state_dim: int  # == dataset state dim. Larger digitizes zero padding into constant prompt bins.

    chunk_size: int  # pi0.5's pretraining value; 1.0 s at this dataset's 50 Hz.
    n_action_steps: int  # 1..chunk_size; actions executed per model call. Deployment metadata only.

    # NOTE: with pretrained_path set, the RUNTIME value comes from the baked
    # checkpoint's policy_preprocessor.json, not from here -- LeRobot loads the
    # tokenizer step from the checkpoint and does not override it. preflight
    # cross-checks the two so they cannot drift silently.
    tokenizer_max_length: int  # 48 state values tokenize to ~190-260 before the task text; 200 truncates.
    empty_cameras: int  # Masked empties are excluded from attention anyway; 2 would cost 512 prefix tokens.

    # The dtype the weights are STORED and updated in. float32 trains under bf16 autocast
    # (mixed_precision below): the matmuls run in bf16, the weights, gradients and AdamW
    # state stay fp32. "bfloat16" casts the weights themselves, and then an update smaller
    # than half a bf16 step rounds away: at lr 2.5e-5 any weight above ~0.013 never moves,
    # and a 24K-step run left 86-90% of the VLM and action-expert weights bit-identical to
    # the base model. openpi (and XPolicyLab through it) keeps trainable weights in fp32 too.
    # Costs ~36 GB more GPU memory (14.6 GB weights + fp32 grads + AdamW) and twice the
    # checkpoint size.
    dtype: str
    gradient_checkpointing: bool  # ~20-30% step-time cost, bought as OOM insurance.
    # End to end by default: SigLIP, the Gemma VLM, the 300M action expert and the projections
    # all train (~3.6B params, ~43 GB on one GPU).
    freeze_vision_encoder: bool  # True freezes just SigLIP; the VLM and expert still train.
    train_expert_only: bool  # True freezes PaliGemma, training the 300M expert + projections only.
    compile_model: bool  # torch.compile on 3.6B params means a very long first step.

    # --- Inference defaults stored in the checkpoint ---
    num_inference_steps: int  # >0 flow-matching denoise steps.

    # --- Optimization preset (upstream pi0.5 values, restated so this file is authoritative) ---
    optimizer_lr: float
    optimizer_betas: tuple[float, float]  # AdamW (beta1, beta2), each in [0, 1).
    optimizer_weight_decay: float  # AdamW weight decay; >=0.
    optimizer_grad_clip_norm: float  # Positive global grad-norm clip.
    scheduler_warmup_steps: int  # >=0 warmup steps; must be <= scheduler_decay_steps.
    scheduler_decay_steps: int  # Kept == steps so cosine decay completes exactly at the end.
    scheduler_decay_lr: float  # Final LR after decay; <= optimizer_lr.

    # --- Weight EMA (training/ema.py), off. Set up as openpi's (a constant 0.99 from the
    # first update: openpi training/config.py ema_decay, scripts/train.py) for when it is
    # switched on; it would add a ~14.6 GB fp32 shadow on the main GPU. Launcher-only.
    ema: bool = launcher_only()  # True keeps an EMA; pretrained_model/ then holds the EMA weights.
    ema_max_decay: float = launcher_only()  # The constant decay, as ema_power is None.
    ema_min_decay: float = launcher_only()  # >=0; the decay's floor (unused at a constant decay).
    ema_power: float | None = launcher_only()  # None = constant ema_max_decay; >0 = DP's warmup schedule.
    ema_inv_gamma: float = launcher_only()  # >0; warmup time scale (unused at a constant decay).
    ema_update_after_step: int = launcher_only()  # >=0 updates that copy the weights before averaging.

    def __post_init__(self) -> None:
        # "auto" becomes action_init's base here, so the field holds what is emitted.
        if self.pretrained_path == AUTO_PRETRAINED_PATH and self.action_init in ACTION_INIT_BASES:
            object.__setattr__(self, "pretrained_path", str(base_dir_for(self.action_init, action_dim=self.max_action_dim)))

    @property
    def resolved_pretrained_path(self) -> str | None:
        """The weights this run loads (``pretrained_path``; ``"auto"`` resolves at construction)."""
        if self.pretrained_path == AUTO_PRETRAINED_PATH:
            return str(base_dir_for(self.action_init, action_dim=self.max_action_dim))
        return self.pretrained_path

    def with_launcher_args(self, args: list[str]) -> tuple["TrainingConfig", list[str]]:
        """``--action_init`` moves a ``pretrained_path`` that followed the old action_init to
        the new one's base; an explicit ``--policy.pretrained_path auto`` resolves too."""
        config, args = super().with_launcher_args(args)
        if config.action_init != self.action_init and self.pretrained_path == str(base_dir_for(self.action_init, action_dim=self.max_action_dim)):
            config = replace(config, pretrained_path=AUTO_PRETRAINED_PATH)
        if arg_value(args, "--policy.pretrained_path") == AUTO_PRETRAINED_PATH:
            args = [*without_flag(args, "--policy.pretrained_path"),
                    "--policy.pretrained_path", str(base_dir_for(config.action_init, action_dim=config.max_action_dim))]
        return config, args

    @classmethod
    def mixed_precision(cls, command: list[str]) -> str:
        """bf16 autocast over fp32 weights; none for bf16 weights, which keeps a run asked
        for with ``--policy.dtype bfloat16`` exactly as it trained before."""
        dtype = arg_value(command, "--policy.dtype") or cls().dtype
        return "bf16" if dtype == "float32" else "no"

    @classmethod
    def for_dataset(cls, dataset_root: Path | None):
        config = super().for_dataset(dataset_root)
        if dataset_root is None or not (Path(dataset_root) / "meta/info.json").is_file():
            return config
        from ...data.schema import read_info, dimensions
        info = read_info(dataset_root)
        if "observation.state" not in info.get("features", {}):
            return config
        state_dim, action_dim = dimensions(info)
        automatic = config.pretrained_path == str(base_dir_for(config.action_init, action_dim=config.max_action_dim))
        return replace(config, max_state_dim=state_dim, max_action_dim=action_dim,
                       pretrained_path=AUTO_PRETRAINED_PATH if automatic else config.pretrained_path)

    def validate(self) -> None:
        super().validate()
        if self.num_gpus < 1:
            raise ValueError("num_gpus must be at least 1")
        validate_ema(self)
        if self.chunk_size <= 0:
            raise ValueError("pi05 chunk_size must be positive")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("pi05 n_action_steps must be between 1 and chunk_size")
        if self.max_action_dim <= 0 or self.max_state_dim <= 0:
            raise ValueError("pi05 max_action_dim and max_state_dim must be positive")
        if self.dtype not in {"bfloat16", "float32"}:
            raise ValueError("pi05 dtype must be bfloat16 or float32")
        if self.empty_cameras < 0:
            raise ValueError("pi05 empty_cameras cannot be negative")
        if not 64 <= self.tokenizer_max_length <= 2048:
            raise ValueError("pi05 tokenizer_max_length must be between 64 and 2048")
        if self.num_inference_steps <= 0:
            raise ValueError("pi05 num_inference_steps must be positive")
        if self.optimizer_lr <= 0 or self.scheduler_decay_lr <= 0:
            raise ValueError("pi05 learning rates must be positive")
        if self.scheduler_decay_lr > self.optimizer_lr:
            raise ValueError("pi05 scheduler_decay_lr cannot exceed optimizer_lr")
        if not 0 <= self.optimizer_betas[0] < 1 or not 0 <= self.optimizer_betas[1] < 1:
            raise ValueError("pi05 optimizer_betas must each be in [0, 1)")
        if self.optimizer_weight_decay < 0 or self.optimizer_grad_clip_norm <= 0:
            raise ValueError("invalid pi05 optimizer settings")
        if self.scheduler_warmup_steps < 0 or self.scheduler_decay_steps <= 0:
            raise ValueError("invalid pi05 scheduler settings")
        if self.scheduler_warmup_steps > self.scheduler_decay_steps:
            raise ValueError("pi05 scheduler_warmup_steps cannot exceed scheduler_decay_steps")
        if self.pretrained_path is not None and not str(self.pretrained_path).strip():
            raise ValueError("pi05 pretrained_path must be None or a non-empty path/repo id")
        if self.action_init not in ACTION_INIT_BASES:
            raise ValueError(f"pi05 action_init must be one of {', '.join(ACTION_INIT_BASES)}, "
                             f"got {self.action_init!r}")

    def prepare_run(self, dataset_root: Path, run_dir: Path, command: list[str], *,
                    resuming: bool) -> dict[str, str]:
        if not resuming:
            print(f"[train_lerobot] pi0.5 action_init={self.action_init}, base "
                  f"{self.resolved_pretrained_path}", flush=True)
            write_init_snapshot(self, run_dir)
        return super().prepare_run(dataset_root, run_dir, command, resuming=resuming)

    def preflight(self, dataset_root: Path) -> None:
        """Fail loudly, and early, on the four ways a pi0.5 run dies quietly."""
        check_transformers_fork()
        check_dataset_dims(dataset_root, self.max_action_dim, self.max_state_dim)
        check_quantile_stats(dataset_root)
        if self.pretrained_path is not None:
            check_pretrained_source(
                self.resolved_pretrained_path,
                max_action_dim=self.max_action_dim,
                max_state_dim=self.max_state_dim,
                tokenizer_max_length=self.tokenizer_max_length,
                action_init=self.action_init,
            )
        check_tokenizer_access()


def _fail(message: str) -> None:
    raise ValueError(f"[pi05 preflight] {message}")


def check_transformers_fork() -> None:
    """pi0.5 needs the transformers its LeRobot was built against, and says so far too late.

    LeRobot 0.4 ran pi0.5 on its own transformers fork, recognisable by the
    ``transformers.models.siglip.check`` module; stock transformers imported fine and the
    run died inside ``make_policy``, after the whole dataset was built, with a message that
    never mentions siglip. LeRobot 0.5 runs pi0.5 on stock transformers and pins the
    version in its ``transformers-dep`` extra (``lerobot[pi]``), so require exactly that.
    """
    import importlib.metadata as metadata

    try:
        lerobot_version = metadata.version("lerobot")
    except metadata.PackageNotFoundError:
        _fail("lerobot is not installed in this env")
    if int(lerobot_version.split(".")[0]) == 0 and int(lerobot_version.split(".")[1]) < 5:
        try:
            found = importlib.util.find_spec("transformers.models.siglip.check") is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            found = False
        if not found:
            _fail(
                f"lerobot {lerobot_version} needs its transformers fork for pi0.5 "
                "('transformers.models.siglip.check' is missing). Install it into this env:\n"
                "    pip install -e '<your lerobot checkout>[pi]'\n"
                "Without it the run fails inside make_policy, minutes in and after the "
                "dataset is loaded, with the misleading 'An incorrect transformer version is used'."
            )
        return
    from packaging.requirements import Requirement

    wanted = [Requirement(r.split(";")[0]) for r in metadata.requires("lerobot") or []
              if r.startswith("transformers") and 'extra == "transformers-dep"' in r]
    try:
        installed = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        installed = None
    if installed is None or any(installed not in req.specifier for req in wanted):
        spec = ", ".join(str(req.specifier) for req in wanted) or "any"
        _fail(
            f"pi0.5 on lerobot {lerobot_version} needs transformers {spec}, found "
            f"{installed or 'none'}. Install it into this env:\n"
            f"    pip install 'lerobot[pi]=={lerobot_version}'"
        )


def _dataset_info(dataset_root: Path) -> dict:
    info_path = Path(dataset_root) / "meta" / "info.json"
    if not info_path.is_file():
        _fail(f"no LeRobot meta/info.json under {dataset_root}")
    with info_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def check_dataset_dims(dataset_root: Path, max_action_dim: int, max_state_dim: int) -> None:
    """LeRobot never validates these; a mismatch surfaces as a matmul error."""
    features = _dataset_info(dataset_root).get("features") or {}
    action_shape = tuple((features.get("action") or {}).get("shape") or ())
    state_shape = tuple((features.get("observation.state") or {}).get("shape") or ())
    if len(action_shape) != 1 or len(state_shape) != 1:
        _fail(
            f"{dataset_root} declares action shape {action_shape} and observation.state "
            f"shape {state_shape}; pi0.5 needs both to be one-dimensional"
        )

    action_dim, state_dim = action_shape[0], state_shape[0]
    if max_action_dim != action_dim:
        _fail(f"max_action_dim={max_action_dim} does not match the dataset's {action_dim}-D action. "
              "The action projections must use the dataset width; prepare a matching base with "
              f"--dataset-dir {dataset_root}.")
    if max_state_dim != state_dim:
        _fail(f"max_state_dim={max_state_dim} does not match the dataset's {state_dim}-D state. "
              f"Set max_state_dim={state_dim}.")


def check_quantile_stats(dataset_root: Path) -> None:
    """pi0.5 normalizes STATE and ACTION with QUANTILES, which needs q01/q99."""
    stats_path = Path(dataset_root) / "meta" / "stats.json"
    if not stats_path.is_file():
        _fail(f"no meta/stats.json under {dataset_root}")
    with stats_path.open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    missing = [
        f"{key}.{quantile}"
        for key in ("observation.state", "action")
        for quantile in ("q01", "q99")
        if quantile not in (stats.get(key) or {})
    ]
    if missing:
        _fail(
            f"{stats_path} is missing {missing}. pi0.5 normalizes STATE and ACTION with "
            "QUANTILES. Either re-convert the dataset, run LeRobot's "
            "datasets/v30/augment_dataset_quantile_stats.py, or override with "
            "EXTRA_ARGS=--policy.normalization_mapping='{\"ACTION\": \"MEAN_STD\", "
            "\"STATE\": \"MEAN_STD\", \"VISUAL\": \"IDENTITY\"}'"
        )
    # Present is not enough: LeRobot's own q01/q99 average per-episode quantiles, which
    # leaves 6-15% of frames outside [q01, q99] and some hand dims near-zero width.
    from ...data.lerobot_stats import stats_problem

    reason = stats_problem(dataset_root)
    if reason is not None:
        _fail(
            f"{reason}. pi0.5 normalizes STATE and ACTION with these quantiles. Write exact "
            "ones first (rows only, no video decode):\n"
            f"    python -m behavior_humanoid_policy.data.lerobot_stats {dataset_root}"
        )


#: Processor steps a newer lerobot/pi05_base names differently from the installed LeRobot:
#: revision 22c30e5 stores RelativeActionsProcessorStep as "relative_actions_processor",
#: which LeRobot 0.5.1 registers as "delta_actions_processor". Same class and fields.
PROCESSOR_ALIASES = {"relative_actions_processor": "delta_actions_processor"}
PROCESSOR_FILES = ("policy_preprocessor.json", "policy_postprocessor.json")


def unresolved_processor_steps(checkpoint: Path) -> list[str]:
    """``file:registry_name`` for each processor step the installed LeRobot cannot build.

    LeRobot rebuilds these steps from the checkpoint by registry name, after the 3.6B
    model has loaded, so a name it lacks costs a ~20-minute load before the run dies.
    Empty when LeRobot is unavailable.
    """
    try:
        from lerobot.processor import ProcessorStepRegistry
        import lerobot.policies.pi05.processor_pi05  # noqa: F401  registers pi0.5's own steps
    except ImportError:
        return []
    missing = []
    for name in PROCESSOR_FILES:
        path = Path(checkpoint) / name
        if not path.is_file():
            continue
        for step in json.loads(path.read_text(encoding="utf-8")).get("steps") or []:
            registry_name = step.get("registry_name")
            if registry_name is None:
                continue
            try:
                ProcessorStepRegistry.get(registry_name)
            except KeyError:
                missing.append(f"{name}:{registry_name}")
    return missing


def baked_action_init(provenance: Mapping[str, Any]) -> str:
    """The ``action_init`` a base was baked for. A bake from before the variants existed
    records none: it is the pretrained-projections one."""
    return str(provenance.get("action_init") or "pretrained")


def check_pretrained_source(
    pretrained_path: str,
    *,
    max_action_dim: int,
    tokenizer_max_length: int,
    action_init: str = DEFAULT_ACTION_INIT,
    max_state_dim: int = 48,
) -> None:
    """A local bake is verifiable; a bare hub id is not. Say which one this is."""
    path = Path(pretrained_path).expanduser()
    # A local path that is not there is a missing bake, not a hub id: say how to bake it.
    looks_local = path.is_absolute() or str(pretrained_path).startswith((".", "~"))
    if not path.is_dir() and looks_local:
        canonical = {str(base_dir_for(name, action_dim=max_action_dim)): name for name in ACTION_INIT_BASES}
        intended = canonical.get(str(path.resolve()), action_init)
        command = bake_command(intended, max_action_dim, max_state_dim) + ("" if str(path.resolve()) in canonical else f" --out-dir {path}")
        _fail(
            f"the pi0.5 base {path} does not exist. Bake the action_init={intended} base with\n"
            f"    {command}\n"
            f"It is derived from checkpoints/pi05_base_a{max_action_dim}, which the same command downloads "
            "and bakes first when it is missing."
        )
    if not path.is_dir():
        print(
            f"[pi05 preflight] WARNING: pretrained_path {pretrained_path!r} is not a local "
            "directory, so it is treated as a hub id. Two consequences:\n"
            "  - The action head is widened only by LeRobot's swallowed size-mismatch "
            "exception. Expect exactly three 'size mismatch for' lines naming "
            "model.action_in_proj.weight / model.action_out_proj.weight / "
            "model.action_out_proj.bias. Any other key means a real problem.\n"
            f"  - tokenizer_max_length={tokenizer_max_length} is INERT: the tokenizer step "
            "comes from the hub repo's policy_preprocessor.json, which hard-codes 200. "
            "Prompts will be truncated.\n"
            f"  - action_init={action_init} does not apply: the hub weights load as they are.\n"
            f"Bake a local checkpoint instead: {bake_command(action_init, max_action_dim, max_state_dim)}"
        )
        return

    for required in ("model.safetensors", "policy_preprocessor.json", PROVENANCE_FILENAME):
        if not (path / required).is_file():
            _fail(
                f"{path} is missing {required}; it does not look like a prepared "
                f"checkpoint. Bake it with: {bake_command(action_init, max_action_dim, max_state_dim)}"
            )

    with (path / PROVENANCE_FILENAME).open("r", encoding="utf-8") as handle:
        provenance = json.load(handle)
    baked_init = baked_action_init(provenance)
    if baked_init != action_init:
        _fail(
            f"{path} was baked for action_init={baked_init!r} but this run asks for "
            f"action_init={action_init!r}. Use the base baked for it, "
            f"{base_dir_for(action_init, action_dim=max_action_dim)} (bake it with: {bake_command(action_init, max_action_dim, max_state_dim)}), "
            f"or pass {ACTION_INIT_FLAG} {baked_init} to train from this one."
        )
    baked_action_dim = provenance.get("max_action_dim")
    if baked_action_dim != max_action_dim:
        _fail(
            f"{path} was baked with max_action_dim={baked_action_dim} but the recipe asks "
            f"for {max_action_dim}. Rebuild it: {bake_command(action_init, max_action_dim, max_state_dim)} --force"
        )

    baked_max_length = _preprocessor_max_length(path / "policy_preprocessor.json")
    if baked_max_length != tokenizer_max_length:
        _fail(
            f"{path}/policy_preprocessor.json has tokenizer max_length={baked_max_length} "
            f"but the recipe declares tokenizer_max_length={tokenizer_max_length}. The "
            "baked value is the one that takes effect at runtime, so this drift would be "
            f"silent. Rebuild it: {bake_command(action_init, max_action_dim, max_state_dim)} --force"
        )
    missing = unresolved_processor_steps(path)
    if missing:
        _fail(
            f"{path} has processor steps this LeRobot cannot build: {missing}. Rename them "
            f"to the installed names with python -m behavior_humanoid_policy.policy.pi05.prepare_base --action-init {action_init} --align-processors "
            "(or rebuild with --force)."
        )


def _preprocessor_max_length(preprocessor_path: Path) -> int | None:
    """Read the tokenizer step's max_length out of a policy_preprocessor.json."""
    with preprocessor_path.open("r", encoding="utf-8") as handle:
        preprocessor = json.load(handle)
    for step in preprocessor.get("steps") or []:
        if step.get("registry_name") == "tokenizer_processor":
            return (step.get("config") or {}).get("max_length")
    return None


def check_tokenizer_access() -> None:
    """google/paligemma-3b-pt-224 is gated, and pi0.5 hard-codes it."""
    try:
        from huggingface_hub import auth_check, try_to_load_from_cache
        from huggingface_hub.errors import GatedRepoError
    except ImportError:
        _fail("huggingface_hub is not installed, so the pi0.5 tokenizer cannot be fetched")

    cached = try_to_load_from_cache(TOKENIZER_REPO_ID, "tokenizer_config.json")
    if isinstance(cached, str):
        return

    try:
        auth_check(TOKENIZER_REPO_ID)
    except GatedRepoError:
        _fail(
            f"{TOKENIZER_REPO_ID} is a gated repo and this environment cannot read it. "
            f"Request access at https://huggingface.co/{TOKENIZER_REPO_ID} and export "
            "HF_TOKEN. pi0.5 hard-codes this tokenizer, so training would die at "
            "processor construction -- after the 14 GB weight load."
        )
    except Exception as error:  # network down, no token, hub unreachable
        _fail(
            f"cannot verify access to the gated tokenizer {TOKENIZER_REPO_ID}: {error}. "
            "Warm the cache by running python -m behavior_humanoid_policy.policy.pi05.prepare_base with HF_TOKEN set, "
            "or export HF_TOKEN here."
        )


def init_snapshot(config: "TrainingConfig") -> dict[str, Any]:
    """What a run's weights started from: ``action_init``, the base and its provenance."""
    path = config.resolved_pretrained_path
    snapshot: dict[str, Any] = {"schema": 1, "action_init": config.action_init, "pretrained_path": path}
    provenance_path = Path(path).expanduser() / PROVENANCE_FILENAME if path else None
    if provenance_path is not None and provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        snapshot["base"] = {
            "action_init": baked_action_init(provenance),
            "source_repo": provenance.get("source_repo"),
            "revision": provenance.get("revision"),
            "baked_at": provenance.get("baked_at"),
            "init_seed": provenance.get("init_seed"),
            "reinitialized_tensors": provenance.get("reinitialized_tensors"),
            "derived_from": provenance.get("derived_from"),
        }
    elif path is None:
        snapshot["base"] = None  # LeRobot's fresh weights for the whole model
    return snapshot


def init_path(output: Path) -> Path:
    return output.with_name(f"{output.name}.{INIT_SNAPSHOT}")


def write_init_snapshot(config: "TrainingConfig", output: Path) -> Path:
    target = init_path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(init_snapshot(config), indent=2) + "\n", encoding="utf-8")
    return target
