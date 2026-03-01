"""LoRA adapter management: merge, stack, save, load, and compare adapters.

Utilities for working with PEFT adapters including multi-adapter
stacking, merging into base model, and adapter arithmetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AdapterManager:
    """Manage LoRA adapters: load, save, merge, stack, and compare."""

    def __init__(self, base_model=None, tokenizer=None):
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.loaded_adapters: Dict[str, str] = {}

    def load_adapter(
        self,
        adapter_path: str,
        adapter_name: str = "default",
    ) -> None:
        """Load a LoRA adapter into the model.

        Args:
            adapter_path: Path to the adapter weights.
            adapter_name: Name for this adapter.
        """
        from peft import PeftModel

        if not isinstance(self.base_model, PeftModel):
            self.base_model = PeftModel.from_pretrained(
                self.base_model,
                adapter_path,
                adapter_name=adapter_name,
            )
        else:
            self.base_model.load_adapter(adapter_path, adapter_name=adapter_name)

        self.loaded_adapters[adapter_name] = adapter_path
        logger.info("adapter_loaded", name=adapter_name, path=adapter_path)

    def set_active_adapter(self, adapter_name: str) -> None:
        """Set the active adapter for inference.

        Args:
            adapter_name: Name of the adapter to activate.
        """
        from peft import PeftModel

        if not isinstance(self.base_model, PeftModel):
            raise ValueError("No adapters loaded. Load an adapter first.")

        self.base_model.set_adapter(adapter_name)
        logger.info("adapter_activated", name=adapter_name)

    def merge_adapter(
        self,
        adapter_name: str = "default",
        safe_merge: bool = True,
    ) -> torch.nn.Module:
        """Merge a LoRA adapter into the base model weights.

        Args:
            adapter_name: Adapter to merge.
            safe_merge: Use safe merge to avoid numerical issues.

        Returns:
            Merged model (no longer has separate adapter weights).
        """
        from peft import PeftModel

        if not isinstance(self.base_model, PeftModel):
            raise ValueError("No adapters to merge.")

        self.base_model.set_adapter(adapter_name)

        if safe_merge:
            merged = self.base_model.merge_and_unload(safe_merge=True)
        else:
            merged = self.base_model.merge_and_unload()

        logger.info("adapter_merged", name=adapter_name)
        return merged

    def merge_and_save(
        self,
        output_dir: str,
        adapter_name: str = "default",
        safe_merge: bool = True,
        push_to_hub: bool = False,
        hub_repo_id: Optional[str] = None,
    ) -> str:
        """Merge adapter and save the full model.

        Args:
            output_dir: Output directory for merged model.
            adapter_name: Adapter to merge.
            safe_merge: Use safe merge.
            push_to_hub: Push to HuggingFace Hub.
            hub_repo_id: Hub repository ID.

        Returns:
            Path to saved model.
        """
        merged_model = self.merge_adapter(adapter_name, safe_merge)

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(output_dir)

        if self.tokenizer:
            self.tokenizer.save_pretrained(output_dir)

        if push_to_hub and hub_repo_id:
            merged_model.push_to_hub(hub_repo_id)
            if self.tokenizer:
                self.tokenizer.push_to_hub(hub_repo_id)
            logger.info("model_pushed_to_hub", repo=hub_repo_id)

        logger.info("merged_model_saved", path=output_dir)
        return output_dir

    def save_adapter(
        self,
        output_dir: str,
        adapter_name: str = "default",
    ) -> None:
        """Save only the adapter weights (not the base model).

        Args:
            output_dir: Output directory.
            adapter_name: Adapter to save.
        """
        from peft import PeftModel

        if not isinstance(self.base_model, PeftModel):
            raise ValueError("No adapters loaded.")

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.base_model.save_pretrained(output_dir)
        logger.info("adapter_saved", name=adapter_name, path=output_dir)

    def stack_adapters(
        self,
        adapter_names: List[str],
        weights: Optional[List[float]] = None,
        combination: str = "linear",
    ) -> None:
        """Combine multiple adapters through weighted combination.

        Args:
            adapter_names: Names of adapters to combine.
            weights: Combination weights (default: equal weighting).
            combination: Combination method ('linear', 'cat', 'svd').
        """
        from peft import PeftModel

        if not isinstance(self.base_model, PeftModel):
            raise ValueError("No adapters loaded.")

        if weights is None:
            weights = [1.0 / len(adapter_names)] * len(adapter_names)

        if len(weights) != len(adapter_names):
            raise ValueError("Number of weights must match number of adapters")

        if combination == "linear":
            self.base_model.add_weighted_adapter(
                adapter_names,
                weights,
                combination_type="linear",
                adapter_name="stacked",
            )
            self.base_model.set_adapter("stacked")
            logger.info(
                "adapters_stacked",
                adapters=adapter_names,
                weights=weights,
                method=combination,
            )
        else:
            self.base_model.add_weighted_adapter(
                adapter_names,
                weights,
                combination_type=combination,
                adapter_name="stacked",
            )
            self.base_model.set_adapter("stacked")

    def list_adapters(self) -> Dict[str, str]:
        """List all loaded adapters.

        Returns:
            Dict mapping adapter names to their source paths.
        """
        return dict(self.loaded_adapters)

    def delete_adapter(self, adapter_name: str) -> None:
        """Delete a loaded adapter.

        Args:
            adapter_name: Adapter to delete.
        """
        from peft import PeftModel

        if isinstance(self.base_model, PeftModel):
            self.base_model.delete_adapter(adapter_name)
            self.loaded_adapters.pop(adapter_name, None)
            logger.info("adapter_deleted", name=adapter_name)

    def get_adapter_info(self, adapter_name: str = "default") -> Dict[str, Any]:
        """Get information about a loaded adapter.

        Args:
            adapter_name: Adapter name.

        Returns:
            Dict with adapter configuration details.
        """
        from peft import PeftModel

        if not isinstance(self.base_model, PeftModel):
            return {}

        config = self.base_model.peft_config.get(adapter_name)
        if config is None:
            return {}

        return {
            "adapter_name": adapter_name,
            "r": config.r,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "target_modules": list(config.target_modules) if config.target_modules else [],
            "bias": config.bias,
            "task_type": str(config.task_type),
            "path": self.loaded_adapters.get(adapter_name, ""),
        }
