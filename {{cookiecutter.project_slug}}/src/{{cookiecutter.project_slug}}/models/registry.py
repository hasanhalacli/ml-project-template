"""Model registry for dynamic model creation."""

from typing import Any, Callable, Dict, Optional, Type

from .base import BaseModel


class ModelRegistry:
    """Registry for model classes with factory pattern."""

    _registry: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseModel]], Type[BaseModel]]:
        """Register a model class with a name.

        Usage:
            @ModelRegistry.register("my_model")
            class MyModel(BaseModel):
                ...

        Args:
            name: Name to register the model under.

        Returns:
            Decorator function.
        """

        def decorator(model_class: Type[BaseModel]) -> Type[BaseModel]:
            if name in cls._registry:
                raise ValueError(f"Model '{name}' is already registered")
            cls._registry[name] = model_class
            return model_class

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> BaseModel:
        """Create a model instance by name.

        Args:
            name: Registered model name.
            **kwargs: Arguments to pass to model constructor.

        Returns:
            Model instance.

        Raises:
            ValueError: If model name is not registered.
        """
        if name not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(
                f"Model '{name}' not found. Available models: {available}"
            )

        return cls._registry[name](**kwargs)

    @classmethod
    def get(cls, name: str) -> Type[BaseModel]:
        """Get a model class by name.

        Args:
            name: Registered model name.

        Returns:
            Model class.

        Raises:
            ValueError: If model name is not registered.
        """
        if name not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(
                f"Model '{name}' not found. Available models: {available}"
            )

        return cls._registry[name]

    @classmethod
    def list_models(cls) -> list[str]:
        """List all registered model names.

        Returns:
            List of registered model names.
        """
        return list(cls._registry.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if a model is registered.

        Args:
            name: Model name to check.

        Returns:
            True if model is registered.
        """
        return name in cls._registry

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a model from the registry.

        Args:
            name: Model name to remove.
        """
        if name in cls._registry:
            del cls._registry[name]

    @classmethod
    def clear(cls) -> None:
        """Clear all registered models."""
        cls._registry.clear()


# Register built-in models
from .base import MLP  # noqa: E402

ModelRegistry.register("mlp")(MLP)
