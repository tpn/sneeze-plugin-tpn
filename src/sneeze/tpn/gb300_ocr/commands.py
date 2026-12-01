# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import os
from importlib import metadata
from pathlib import Path

from sneeze.command import CommandError

from sneeze.tpn.commands import OcrPdfPages, _option_value
from sneeze.tpn.ocr_vllm import (
    DEFAULT_OCR_MODEL,
    DEFAULT_OCR_MODEL_REVISION,
    validate_deepseek_moe_backend,
)

_CONFIG_ENV = "VLLM_TUNED_CONFIG_FOLDER"

# These pins identify the measurements independently of future backend pins.
_MEASURED_MODEL = "deepseek-ai/DeepSeek-OCR"
_MEASURED_REVISION = "9f30c71f441d010e5429c532364a86705536c53a"
_MEASURED_VERSIONS = {
    "vllm": "0.21.1rc1.dev438+g4ff865c38",
    "triton": "3.6.0",
    "torch": "2.11.0+cu130",
}


class Gb300OcrPdfPages(OcrPdfPages):
    """Run raw DeepSeek-OCR with the GB300 Triton MoE configuration.

    Accepts the page input, output, batching, and prompt options of
    ocr-pdf-pages. Uses one GPU and the pinned DeepSeek-OCR model.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        option = self._invariants["moe_backend"]
        option._default = "triton"
        option._help = "GB300 MoE backend (auto selects triton) [%default]"

    def run(self):
        profile_options = (
            "pipeline",
            "execution_profile",
            "memory_tier",
            "allow_provisional_profile",
            "explain_profile",
        )
        if any(_option_value(self, key) for key in profile_options):
            raise CommandError(
                "Use ocr-pdf-pages for structured OCR profiles"
            )
        model = _option_value(self, "model", DEFAULT_OCR_MODEL)
        revision = _option_value(
            self, "model_revision", DEFAULT_OCR_MODEL_REVISION
        )
        if (model, revision) != (_MEASURED_MODEL, _MEASURED_REVISION):
            raise CommandError(
                "The GB300 table requires the pinned DeepSeek-OCR "
                "model and revision"
            )
        if int(_option_value(self, "tensor_parallel_size", 1)) != 1:
            raise CommandError(
                "The GB300 table requires --tensor-parallel-size 1"
            )

        backend = _option_value(self, "moe_backend", "auto").strip().lower()
        try:
            validate_deepseek_moe_backend(backend)
        except ValueError as exc:
            raise CommandError(str(exc)) from exc
        self.moe_backend = "triton"
        if _CONFIG_ENV in os.environ:
            return super().run()
        for package, expected in _MEASURED_VERSIONS.items():
            try:
                actual = metadata.version(package)
            except metadata.PackageNotFoundError:
                actual = "missing"
            if actual != expected:
                raise CommandError(
                    f"The GB300 table requires {package}=={expected} "
                    f"(found {actual})"
                )
        folder = Path(__file__).resolve().parents[1] / "ocr_moe_configs_data"
        os.environ[_CONFIG_ENV] = str(folder)
        try:
            return super().run()
        finally:
            os.environ.pop(_CONFIG_ENV, None)
