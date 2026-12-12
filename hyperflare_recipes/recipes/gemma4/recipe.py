# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 text preparation across dense, MoE, and Assistant MTP checkpoints."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    UsageError,
    VisionParameters,
    explicit_flags_from_args,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    NativeDenseActivationsParameters,
    PackedPrefillParameters,
)


def _checkpoint_supports_vision(checkpoint: Any, alias: str | None = None) -> bool:
    """Return whether a checkpoint's vision tower is supported by the Gemma 4 recipe."""
    if checkpoint is not None and checkpoint.architecture != "Gemma4ForConditionalGeneration":
        return False
    key = f"{getattr(checkpoint, 'alias', '')} {getattr(checkpoint, 'repository', '')} {alias or ''}".casefold()
    return not any(tag in key for tag in ("e2b", "e4b", "12b"))


@dataclass(frozen=True)
class Gemma4Parameters(RecipeParameters):
    """Preparation parameters for Gemma 4 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()

    def _for_context(self, context: ParameterContext | None) -> "Gemma4Parameters":
        if (
            self.vision is not None
            and not self.vision.language_model_only
            and context is not None
            and context.checkpoint is not None
            and not _checkpoint_supports_vision(context.checkpoint, context.alias)
        ):
            return replace(
                self,
                vision=replace(self.vision, language_model_only=True, image_concurrency=None),
            )
        return self

    def resolve(self, args: Any, configuration: Any, alias: str, context: ParameterContext) -> "Gemma4Parameters":
        resolved = super().resolve(args, configuration, alias, context)
        if resolved.vision is not None and not _checkpoint_supports_vision(context.checkpoint, alias):
            if resolved.vision.image_concurrency is not None or "--image-concurrency" in explicit_flags_from_args(args):
                raise UsageError(
                    f"{alias}: vision tower is not parameterized for this checkpoint; "
                    "omit --image-concurrency or pass --language-model-only"
                )
            return replace(
                resolved,
                vision=replace(resolved.vision, language_model_only=True, image_concurrency=None),
            )
        return resolved

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if (
            self.vision is not None
            and not self.vision.language_model_only
            and context.checkpoint is not None
            and not _checkpoint_supports_vision(context.checkpoint, context.alias)
        ):
            if self.vision.image_concurrency is not None or "--image-concurrency" in context.explicit_flags:
                raise UsageError(
                    f"{context.alias}: vision tower is not parameterized for this checkpoint; "
                    "omit --image-concurrency or pass --language-model-only"
                )

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        return super(Gemma4Parameters, self._for_context(context)).adjust_rank_costs(costs, context)

    def capacity_relief_options(self, attempt, context: ParameterContext) -> list[str]:
        return super(Gemma4Parameters, self._for_context(context)).capacity_relief_options(attempt, context)

    def validate_for_benchmark(self, settings: Any, context: ParameterContext) -> None:
        super(Gemma4Parameters, self._for_context(context)).validate_for_benchmark(settings, context)

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        return super(Gemma4Parameters, self._for_context(context)).manifest_parameters(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        return super(Gemma4Parameters, self._for_context(context)).reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        return super(Gemma4Parameters, self._for_context(context)).to_dict(context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        return super(Gemma4Parameters, self._for_context(context)).status_parts(context)


_GRAPH_BYTES = 4 << 30


def _ranks(tp1: tuple[int, int], tp2: tuple[int, int], tp4: tuple[int, int]):
    return {
        1: RankCosts(*tp1, _GRAPH_BYTES),
        2: RankCosts(*tp2, _GRAPH_BYTES),
        4: RankCosts(*tp4, _GRAPH_BYTES),
    }


_E2B_RANKS = _ranks((3_542_272, 393_216), (3_542_272, 393_216), (3_542_272, 393_216))
_E4B_RANKS = _ranks((11_539_712, 1_048_576), (5_772_544, 524_288), (5_772_544, 524_288))
_12B_RANKS = _ranks((168_828_672, 1_048_576), (84_942_592, 1_048_576), (42_999_552, 1_048_576))
_26B_RANKS = _ranks((106_174_208, 1_310_720), (53_090_048, 655_360), (26_875_648, 655_360))
_31B_RANKS = _ranks((424_684_288, 5_242_880), (212_347_648, 2_621_440), (106_179_328, 1_310_720))


def _assistant_for(snapshot, checkpoint):
    from .config import ASSISTANT_REPOSITORIES, ModelConfig

    if (Path(snapshot) / "config.json").is_file():
        return ASSISTANT_REPOSITORIES[ModelConfig.load(snapshot).hidden]
    key = f"{checkpoint.alias} {checkpoint.repository}".casefold()
    for tag, hidden in (("31b", 5376), ("12b", 3840), ("e4b", 2560), ("e2b", 1536)):
        if tag in key:
            return ASSISTANT_REPOSITORIES[hidden]
    return ASSISTANT_REPOSITORIES[2816]


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank
    from .config import DRAFT_DIRECTORY

    draft_checkpoint = None
    draft_is_embedded = False
    draft_source = None
    if plan.speculation is not None:
        from hyperflare_recipes.components.draft_snapshot import (
            SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            has_draft_checkpoint_files,
        )

        draft_source = _assistant_for(snapshot, plan.checkpoint)
        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        if has_draft_checkpoint_files(local_draft, allow_sharded=True):
            draft_checkpoint = str(local_draft)
            draft_is_embedded = True
        else:
            from huggingface_hub import snapshot_download

            draft_checkpoint = snapshot_download(
                draft_source[0],
                revision=draft_source[1],
                cache_dir=plan.hub_cache,
                allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            )
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        hub_cache=plan.hub_cache,
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
        draft_source=draft_source,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="gemma4",
    served_model_name="Gemma-4",
    prepare=prepare,
    usage=usage,
    max_images=4,
    image_bytes=32 << 20,
    # Gemma 4 model card sampling recommendations: https://huggingface.co/google/gemma-4-26B-A4B-it.
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="gemma-4-e2b",
            repository="google/gemma-4-E2B-it",
            revision="3e22461f65e89153144f8adb70e3b8c2cc9845a7",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=10_246_621_918,
            device_bytes=9_414_698_574,
            draft_bytes=157_559_816,
            ranks=_E2B_RANKS,
            plain_ranks=_E2B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-e4b",
            repository="google/gemma-4-E4B-it",
            revision="ee0ef6023621cff504d758262d4e04895a5af4a2",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=15_992_595_884,
            device_bytes=15_085_159_516,
            draft_bytes=159_132_680,
            ranks=_E4B_RANKS,
            plain_ranks=_E4B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-12b",
            repository="google/gemma-4-12B-it",
            revision="707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7",
            architecture="Gemma4UnifiedForConditionalGeneration",
            stored_bytes=23_919_549_408,
            device_bytes=24_660_414_568,
            draft_bytes=845_713_928,
            ranks=_12B_RANKS,
            plain_ranks=_12B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-26b-a4b",
            repository="google/gemma-4-26B-A4B-it",
            revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=51_611_872_412,
            device_bytes=51_305_706_052,
            draft_bytes=839_422_472,
            ranks=_26B_RANKS,
            plain_ranks=_26B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-31b",
            repository="google/gemma-4-31B-it",
            revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=62_546_177_752,
            device_bytes=62_333_727_872,
            draft_bytes=939_037_192,
            ranks=_31B_RANKS,
            plain_ranks=_31B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-e4b-nvfp4",
            repository="unsloth/gemma-4-E4B-it-NVFP4",
            revision="1c363766fcfe575ac17a6d544963201a0d9b24c3",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=8_108_321_140,
            device_bytes=7_311_277_052,
            draft_bytes=159_132_680,
            ranks=_E4B_RANKS,
            plain_ranks=_E4B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-12b-nvfp4",
            repository="unsloth/gemma-4-12b-it-NVFP4",
            revision="b1f649734b34aa5575b03d186abd1b9be3d0d5c4",
            architecture="Gemma4UnifiedForConditionalGeneration",
            stored_bytes=9_304_786_336,
            device_bytes=10_116_093_864,
            draft_bytes=845_713_928,
            ranks=_12B_RANKS,
            plain_ranks=_12B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-26b-a4b-nvfp4",
            repository="nvidia/Gemma-4-26B-A4B-NVFP4",
            revision="a19cfe00be84568a6867111c9a68c9c44fdcffe6",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=18_782_360_732,
            device_bytes=18_476_148_292,
            draft_bytes=839_422_472,
            ranks=_26B_RANKS,
            plain_ranks=_26B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-31b-nvfp4",
            repository="nvidia/Gemma-4-31B-IT-NVFP4",
            revision="4135a98a9b728a548947683219633b25682223ac",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=32_633_255_032,
            device_bytes=32_420_805_152,
            draft_bytes=939_037_192,
            ranks=_31B_RANKS,
            plain_ranks=_31B_RANKS,
        ),
    ),
    context=262144,
    page_tokens=128,
    verification_rows=0,
    parameters=Gemma4Parameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    ranks=_26B_RANKS,
    plain_ranks=_26B_RANKS,
)
