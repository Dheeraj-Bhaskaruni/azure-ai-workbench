"""Model export: merge LoRA, convert to GGUF/SafeTensors, push to Hub.

Handles model format conversion and publishing for deployment.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class ModelExporter:
    """Export fine-tuned models to various formats."""

    def __init__(self, model=None, tokenizer=None, model_path: Optional[str] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.model_path = model_path

    def merge_lora_and_save(
        self,
        adapter_path: str,
        output_dir: str,
        base_model_path: Optional[str] = None,
        safe_merge: bool = True,
    ) -> str:
        """Merge LoRA adapter into base model and save.

        Args:
            adapter_path: Path to LoRA adapter.
            output_dir: Output directory for merged model.
            base_model_path: Base model path (if not already loaded).
            safe_merge: Use safe merge for numerical stability.

        Returns:
            Path to saved merged model.
        """
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.model is None:
            if base_model_path is None:
                # Read adapter config to find base model
                config_path = Path(adapter_path) / "adapter_config.json"
                with open(config_path) as f:
                    adapter_config = json.load(f)
                base_model_path = adapter_config.get("base_model_name_or_path")

            logger.info("loading_base_model", path=base_model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model_path,
                torch_dtype="auto",
                device_map="cpu",
            )
            self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)

        # Load and merge adapter
        logger.info("merging_lora", adapter=adapter_path)
        model = PeftModel.from_pretrained(self.model, adapter_path)
        merged = model.merge_and_unload(safe_merge=safe_merge)

        # Save
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(output_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(output_dir)

        logger.info("lora_merged_and_saved", output=output_dir)
        return output_dir

    def convert_to_gguf(
        self,
        model_dir: str,
        output_path: str,
        quantization: str = "q4_k_m",
        llama_cpp_path: Optional[str] = None,
    ) -> str:
        """Convert model to GGUF format for llama.cpp.

        Args:
            model_dir: Path to HuggingFace model.
            output_path: Output GGUF file path.
            quantization: GGUF quantization type (q4_0, q4_k_m, q5_k_m, q8_0, f16).
            llama_cpp_path: Path to llama.cpp directory.

        Returns:
            Path to GGUF file.
        """
        output_path = str(Path(output_path))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Step 1: Convert to GGUF (f16)
        if llama_cpp_path:
            convert_script = str(Path(llama_cpp_path) / "convert_hf_to_gguf.py")
        else:
            convert_script = "convert_hf_to_gguf.py"

        f16_path = output_path.replace(".gguf", "-f16.gguf")

        convert_cmd = [
            "python",
            convert_script,
            model_dir,
            "--outfile",
            f16_path,
            "--outtype",
            "f16",
        ]

        logger.info("converting_to_gguf_f16", model_dir=model_dir)
        result = subprocess.run(convert_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"GGUF conversion failed: {result.stderr}")

        # Step 2: Quantize
        if quantization != "f16":
            if llama_cpp_path:
                quantize_bin = str(Path(llama_cpp_path) / "llama-quantize")
            else:
                quantize_bin = "llama-quantize"

            quantize_cmd = [quantize_bin, f16_path, output_path, quantization]

            logger.info("quantizing_gguf", quantization=quantization)
            result = subprocess.run(quantize_cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"GGUF quantization failed: {result.stderr}")

            # Clean up f16 file
            Path(f16_path).unlink(missing_ok=True)
        else:
            shutil.move(f16_path, output_path)

        logger.info("gguf_export_complete", path=output_path, quantization=quantization)
        return output_path

    def save_safetensors(
        self,
        output_dir: str,
        model=None,
    ) -> str:
        """Save model in SafeTensors format.

        Args:
            output_dir: Output directory.
            model: Model to save (uses self.model if None).

        Returns:
            Output directory path.
        """
        model = model or self.model
        if model is None:
            raise ValueError("No model to save")

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir, safe_serialization=True)

        if self.tokenizer:
            self.tokenizer.save_pretrained(output_dir)

        logger.info("safetensors_saved", path=output_dir)
        return output_dir

    def push_to_hub(
        self,
        repo_id: str,
        model=None,
        commit_message: str = "Upload fine-tuned model",
        private: bool = False,
        token: Optional[str] = None,
    ) -> str:
        """Push model and tokenizer to HuggingFace Hub.

        Args:
            repo_id: Hub repository ID (e.g., 'user/model-name').
            model: Model to push.
            commit_message: Commit message.
            private: Create private repository.
            token: HuggingFace token.

        Returns:
            Repository URL.
        """
        model = model or self.model
        if model is None:
            raise ValueError("No model to push")

        kwargs = {"commit_message": commit_message, "private": private}
        if token:
            kwargs["token"] = token

        model.push_to_hub(repo_id, **kwargs)

        if self.tokenizer:
            self.tokenizer.push_to_hub(repo_id, **kwargs)

        url = f"https://huggingface.co/{repo_id}"
        logger.info("model_pushed_to_hub", repo=repo_id, url=url)
        return url

    def export_for_vllm(
        self,
        output_dir: str,
        model=None,
    ) -> str:
        """Export model in a format optimized for vLLM inference.

        Args:
            output_dir: Output directory.
            model: Model to export.

        Returns:
            Output directory path.
        """
        model = model or self.model
        return self.save_safetensors(output_dir, model)

    def export_for_tgi(
        self,
        output_dir: str,
        model=None,
    ) -> str:
        """Export model for HuggingFace Text Generation Inference.

        Args:
            output_dir: Output directory.
            model: Model to export.

        Returns:
            Output directory path.
        """
        model = model or self.model
        return self.save_safetensors(output_dir, model)
