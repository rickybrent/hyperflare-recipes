# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 image preparation settings, contract wiring, and vision loading gates."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from hyperflare_recipes.components.image_specs import gemma4_image_spec
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.gemma4.config import ModelConfig
from hyperflare_recipes.recipes.gemma4.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.gemma4.recipe import RECIPE
from hyperflare_recipes.recipes.gemma4.weights import should_load_vision
from ignition import planning
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import image_settings, prepare_frontend


ROOT = Path(__file__).resolve().parents[2]


def snapshot():
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    for alias in ("gemma-4-31b", "gemma-4-31b-nvfp4"):
        checkpoint = next(c for c in RECIPE.checkpoints if c.alias == alias)
        path = (
            hub
            / ("models--" + checkpoint.repository.replace("/", "--"))
            / "snapshots"
            / checkpoint.revision
        )
        if all((path / name).is_file() for name in ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")):
            return path
    pytest.skip("Gemma 4 31B checkpoint assets are not cached")


def _write_synthetic_snapshot(root: Path):
    vocab = {
        "<unk>": 0,
        "<eos>": 1,
        "<|image>": 255999,
        "<|image|>": 258880,
        "<image|>": 258882,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(root / "tokenizer.json"))

    processor = {
        "processor_class": "Gemma4Processor",
        "image_processor": {
            "image_processor_type": "Gemma4ImageProcessor",
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "max_soft_tokens": 280,
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": False,
            "do_convert_rgb": True,
            "resample": 3,
            "rescale_factor": 1 / 255,
            "image_mean": [0.0, 0.0, 0.0],
            "image_std": [1.0, 1.0, 1.0],
        },
    }
    model = {
        "model_type": "gemma4",
        "image_token_id": 258880,
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "vision_config": {
            "model_type": "gemma4_vision",
            "patch_size": 16,
            "pooling_kernel_size": 3,
        },
    }
    tokenizer_config = {
        "eos_token": "<eos>",
        "image_token": "<|image|>",
        "boi_token": "<|image>",
        "eoi_token": "<image|>",
    }
    (root / "processor_config.json").write_text(json.dumps(processor))
    (root / "config.json").write_text(json.dumps(model))
    (root / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    return processor, model


def _minimal_model_raw(*, architecture="Gemma4ForConditionalGeneration", model_type="gemma4_text", vision_config=None):
    return {
        "architectures": [architecture],
        "text_config": {
            "model_type": model_type,
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "vocab_size": 262144,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "attention_k_eq_v": True,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
        },
        "vision_config": vision_config,
    }


def test_prepared_image_settings_follow_the_checkpoint_processor():
    path = snapshot()
    settings = prepare_frontend(path, eos_token_ids=[1], image_spec=gemma4_image_spec(path))["image"]
    assert settings == {"area_budget": {
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "max_soft_tokens": 280,
    }}


def test_image_tokens_are_atomic_and_distinct():
    from tokenizers import Tokenizer

    path = snapshot()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    assert tokenizer.token_to_id("<|image>") == 255999
    assert tokenizer.token_to_id("<|image|>") == 258880
    assert tokenizer.token_to_id("<image|>") == 258882
    for token in ("<|image>", "<|image|>", "<image|>"):
        assert tokenizer.encode(token, add_special_tokens=False).ids == [
            tokenizer.token_to_id(token)]


def test_image_settings_reject_a_changed_processor():
    path = snapshot()
    spec = gemma4_image_spec(path)
    config = json.loads((path / "processor_config.json").read_text())
    model = json.loads((path / "config.json").read_text())
    with pytest.raises(ValueError):
        image_settings({**config, "image_processor": {
            **config["image_processor"], "patch_size": 14}}, model, spec)
    with pytest.raises(ValueError):
        image_settings({**config, "image_processor": {
            **config["image_processor"], "max_soft_tokens": 300}}, model, spec)
    with pytest.raises(ValueError, match="model_type"):
        image_settings(config, {**model, "model_type": "gemma4_unified"}, spec)


def test_synthetic_gemma4_image_spec_validates_and_rejects_unified(tmp_path):
    processor, model = _write_synthetic_snapshot(tmp_path)
    spec = gemma4_image_spec(tmp_path)

    prepared = prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)
    assert prepared["image"] == {
        "area_budget": {
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "max_soft_tokens": 280,
        }
    }

    with pytest.raises(ValueError, match="model_type"):
        image_settings(processor, {**model, "model_type": "gemma4_unified"}, spec)

    bad_patch = copy.deepcopy(processor)
    bad_patch["image_processor"]["patch_size"] = 14
    with pytest.raises(ValueError, match="patch_size"):
        image_settings(bad_patch, model, spec)

    bad_soft = copy.deepcopy(processor)
    bad_soft["image_processor"]["max_soft_tokens"] = 300
    with pytest.raises(ValueError, match="max_soft_tokens"):
        image_settings(bad_soft, model, spec)

    bool_soft = copy.deepcopy(processor)
    bool_soft["image_processor"]["max_soft_tokens"] = True
    with pytest.raises(ValueError, match="max_soft_tokens"):
        image_settings(bool_soft, model, spec)

    with pytest.raises(ValueError, match="image_token_id"):
        image_settings(processor, {**model, "image_token_id": 999999}, spec)

    bad_tok_dir = tmp_path / "mismatched_tok_id"
    bad_tok_dir.mkdir()
    _, tok_model = _write_synthetic_snapshot(bad_tok_dir)
    drifted_tok = Tokenizer(
        models.WordLevel(
            vocab={
                "<unk>": 0,
                "<eos>": 1,
                "<|image>": 255999,
                "<|image|>": 258881,
                "<image|>": 258882,
            },
            unk_token="<unk>",
        )
    )
    drifted_tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    drifted_tok.save(str(bad_tok_dir / "tokenizer.json"))
    tok_model["image_token_id"] = 258881
    (bad_tok_dir / "config.json").write_text(json.dumps(tok_model))
    with pytest.raises(ValueError, match="contract token ID"):
        image_settings(processor, tok_model, gemma4_image_spec(bad_tok_dir))


def test_prepare_contract_with_vision_emits_patch_features_and_bracketed_spans():
    signatures = {
        "vision2520": SimpleNamespace(
            kind="vision",
            inputs=("vision_pixels", "vision_positions", "vision_cu_seqlens", "vision_num_patches", "vision_feature_slot"),
            speculation_enabled=False,
        ),
        "prefill4096": SimpleNamespace(
            kind="prefill",
            inputs=("token_ids", "prefill_positions", "vision_token_indices", "vision_feature_slot"),
            speculation_enabled=False,
        ),
    }
    pool = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=4096, region=lambda name: SimpleNamespace(offset=16, nbytes=4)),
        pages={},
    )
    with_vision = prepare_contract(signatures, {}, pool, vocabulary=262144, vision=True, image_slots=2)
    assert with_vision["vision"] == {
        "features_per_request": 4480,
        "max_images": 4,
        "patches_per_feature": 9,
        "patch_features": 768,
        "patch_capacities": [630, 1260, 2520, 5040, 10080],
        "feature_slots": 2,
    }
    assert with_vision["frontend"]["image_preparation"] == p.AREA_BUDGET_IMAGE_PREPARATION
    assert with_vision["frontend"]["image_layout"] == p.BRACKETED_IMAGE_LAYOUT
    assert with_vision["frontend"]["image_tokens"]["span"]["max_tokens"] == 1122
    assert {g["kind"] for g in with_vision["graphs"]} == {p.VISION, p.PREFILL}

    text_only = prepare_contract(signatures, {}, pool, vocabulary=262144, vision=False)
    assert text_only["vision"]["patch_features"] == 0
    assert text_only["vision"]["feature_slots"] == 0
    assert text_only["frontend"]["image_tokens"] is None


def test_unsupported_vision_configs_are_gated_for_e2b_and_12b():
    tensors = {"model.vision_tower.patch_embedder.input_proj.weight"}
    supported_vision = {
        "model_type": "gemma4_vision",
        "hidden_size": 1152,
        "num_attention_heads": 16,
        "head_dim": 72,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": True,
        "use_clipped_linears": False,
    }
    e2b_vision = {
        "model_type": "gemma4_vision",
        "hidden_size": 768,
        "num_attention_heads": 12,
        "head_dim": 64,
        "intermediate_size": 3072,
        "num_hidden_layers": 16,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": False,
        "use_clipped_linears": True,
    }

    cfg_31b = ModelConfig.from_dict(_minimal_model_raw(vision_config=supported_vision))
    cfg_e2b = ModelConfig.from_dict(_minimal_model_raw(vision_config=e2b_vision))
    cfg_12b = ModelConfig.from_dict(
        _minimal_model_raw(
            architecture="Gemma4UnifiedForConditionalGeneration",
            model_type="gemma4_unified_text",
            vision_config={**supported_vision, "model_type": "gemma4_unified_vision"},
        )
    )

    assert should_load_vision(cfg_31b, tensors)
    assert not should_load_vision(cfg_31b, tensors, language_model_only=True)
    assert not should_load_vision(cfg_e2b, tensors)
    assert not should_load_vision(cfg_12b, tensors)


@pytest.mark.parametrize("alias", ("gemma-4-e2b", "gemma-4-e4b", "gemma-4-e4b-nvfp4", "gemma-4-12b", "gemma-4-12b-nvfp4"))
def test_unsupported_vision_checkpoints_resolve_as_text_only_and_reject_image_concurrency(alias):
    model = resolve(alias)
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))

    args = parse_args(["export", alias], recipes=(RECIPE,))
    params = resolve_parameters(model, args)
    assert params.vision is not None and params.vision.language_model_only is True
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    assert plan.language_model_only is True
    assert plan.image_concurrency == 0
    assert plan.max_images == 0

    ctx = plan.parameter_context
    status = params.status_parts(ctx)
    repro = params.reproduction_args(ctx)
    manifest = dict((k, v) for k, _, v in params.manifest_parameters(ctx))
    assert "images 0" in status and "language model only" in status
    assert "--language-model-only" in repro and "--image-concurrency" not in repro
    assert manifest["image_concurrency"] == 0 and manifest["language_model_only"] is True

    raw_ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint, root=RECIPE.parameters, defaults=RECIPE.parameters)
    assert "images 0" in RECIPE.parameters.status_parts(raw_ctx)
    assert "language model only" in RECIPE.parameters.status_parts(raw_ctx)

    bad_args = parse_args(["export", alias, "--image-concurrency", "2"], recipes=(RECIPE,))
    with pytest.raises(UsageError, match="vision tower is not parameterized"):
        resolve_parameters(model, bad_args)


@pytest.mark.parametrize("alias", ("gemma-4-26b-a4b", "gemma-4-31b-nvfp4"))
def test_supported_vision_checkpoints_keep_vision_plan_and_concurrency(alias):
    model = resolve(alias)
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    args = parse_args(["export", alias, "--max-concurrency", "4"], recipes=(RECIPE,))
    params = resolve_parameters(model, args)
    assert params.vision is not None and params.vision.language_model_only is False
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    assert plan.language_model_only is False
    assert plan.image_concurrency == 4
    assert plan.max_images == 4
    status = params.status_parts(plan.parameter_context)
    repro = params.reproduction_args(plan.parameter_context)
    assert "images 4" in status and "language model only" not in status
    assert "--image-concurrency" in repro and "--language-model-only" not in repro
