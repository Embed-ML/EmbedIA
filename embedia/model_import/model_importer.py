from __future__ import annotations
"""Small importer contract; no C names, target options or framework objects."""
from abc import ABC, abstractmethod
from embedia.model_data import ModelData


class ModelImportError(ValueError):
    """Invalid input or a feature outside the supported subset."""


class ModelImporter(ABC):
    def import_model(self, source) -> ModelData:
        """Convert a source and validate the resulting normalized model."""
        try:
            model = self._import_model(source)
            self.validate_model(model)
            return model
        except ModelImportError:
            raise
        except (ValueError, TypeError) as exc:
            raise ModelImportError(str(exc)) from exc

    @abstractmethod
    def _import_model(self, source) -> ModelData:
        """Implemented by each source-format importer."""

    @staticmethod
    def validate_model(model: ModelData) -> None:
        model.validate()

    @staticmethod
    def unique_name(proposed: str, used: set[str], fallback: str) -> str:
        """Resolve descriptive names, without sanitizing them for C."""
        base = proposed or fallback
        name, index = base, 2
        while name in used:
            name = f"{base}_{index}"
            index += 1
        used.add(name)
        return name

    @staticmethod
    def unsupported(operation: str, name: str, detail: str) -> ModelImportError:
        return ModelImportError(f"{operation} ({name or '<unnamed>'}): {detail}")
