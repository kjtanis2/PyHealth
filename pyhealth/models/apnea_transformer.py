"""Multimodal transformer for pediatric sleep apnea detection."""

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.processors import BinaryLabelProcessor, TensorProcessor


class PatchEmbedding(nn.Module):
    """Project equal, non-overlapping patches of a multichannel signal.

    Args:
        num_channels: Number of input channels.
        signal_length: Number of time samples per channel.
        num_patches: Number of temporal patches per signal.
        embedding_dim: Number of features per output patch.

    Raises:
        ValueError: If any argument is not a positive integer or
            ``signal_length`` is not divisible by ``num_patches``.
    """

    def __init__(
        self,
        num_channels: int = 7,
        signal_length: int = 1920,
        num_patches: int = 30,
        embedding_dim: int = 32,
    ) -> None:
        super().__init__()
        for name, value in (
            ("num_channels", num_channels),
            ("signal_length", signal_length),
            ("num_patches", num_patches),
            ("embedding_dim", embedding_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if signal_length % num_patches:
            raise ValueError(
                f"signal_length ({signal_length}) must be divisible by "
                f"num_patches ({num_patches})."
            )

        self.num_channels = num_channels
        self.signal_length = signal_length
        self.patch_length = signal_length // num_patches
        self.projection = nn.Linear(num_channels * self.patch_length, embedding_dim)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """Embed each temporal patch using all its channels.

        Args:
            signal: Tensor of shape ``(batch_size, num_channels, signal_length)``.

        Returns:
            Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Raises:
            TypeError: If ``signal`` is not a tensor.
            ValueError: If the tensor rank, channel count, or length is invalid.
        """
        if not isinstance(signal, torch.Tensor):
            raise TypeError("signal must be a torch.Tensor.")
        expected_dims = (self.num_channels, self.signal_length)
        if signal.ndim != 3 or signal.shape[1:] != expected_dims:
            raise ValueError(
                f"Expected signal shape (batch_size, {self.num_channels}, "
                f"{self.signal_length}), got {tuple(signal.shape)}."
            )

        # Group the channels within each temporal patch before flattening.
        patches = signal.unfold(-1, self.patch_length, self.patch_length)
        patches = patches.transpose(1, 2).flatten(start_dim=2)
        return self.projection(patches)


class ApneaTransformerEncoder(nn.Module):
    """Encode a sequence of embedded signal patches.

    Args:
        embedding_dim: Number of features per patch.
        num_heads: Number of attention heads per layer.
        num_layers: Number of transformer encoder layers.
        feedforward_dim: Hidden dimension of each feedforward network.
        dropout: Dropout probability in the encoder layers.
        num_patches: Number of patches per signal.
        use_positional_embedding: Whether to learn an embedding per patch position.

    Raises:
        ValueError: If any dimension or count is not a positive integer,
            ``embedding_dim`` is not divisible by ``num_heads``,
            ``dropout`` is not a probability, or
            ``use_positional_embedding`` is not a boolean.
    """

    def __init__(
        self,
        embedding_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 5,
        feedforward_dim: int = 128,
        dropout: float = 0.25,
        num_patches: int = 30,
        use_positional_embedding: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("embedding_dim", embedding_dim),
            ("num_heads", num_heads),
            ("num_layers", num_layers),
            ("feedforward_dim", feedforward_dim),
            ("num_patches", num_patches),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if embedding_dim % num_heads:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads})."
            )
        if isinstance(dropout, bool) or not (
            isinstance(dropout, (int, float)) and 0 <= dropout <= 1
        ):
            raise ValueError(f"dropout must be in [0, 1], got {dropout!r}.")
        if not isinstance(use_positional_embedding, bool):
            raise ValueError("use_positional_embedding must be a boolean.")

        self.num_patches = num_patches
        self.embedding_dim = embedding_dim
        self.positional_embedding = None
        if use_positional_embedding:
            self.positional_embedding = nn.Parameter(
                torch.empty(1, num_patches, embedding_dim)
            )
            nn.init.normal_(self.positional_embedding, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        # Draw fresh weights for each clone and retain the default biases and norms.
        for encoder_layer in self.encoder.layers:
            nn.init.xavier_uniform_(encoder_layer.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(encoder_layer.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(encoder_layer.linear1.weight)
            nn.init.xavier_uniform_(encoder_layer.linear2.weight)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Encode patches while preserving their batch, patch, and feature axes.

        Args:
            patches: Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Returns:
            Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Raises:
            TypeError: If ``patches`` is not a tensor.
            ValueError: If the tensor rank, patch count, or feature size is invalid.
        """
        if not isinstance(patches, torch.Tensor):
            raise TypeError("patches must be a torch.Tensor.")
        expected_dims = (self.num_patches, self.embedding_dim)
        if patches.ndim != 3 or patches.shape[1:] != expected_dims:
            raise ValueError(
                f"Expected patches shape (batch_size, {self.num_patches}, "
                f"{self.embedding_dim}), got {tuple(patches.shape)}."
            )

        if self.positional_embedding is not None:
            # Share the learned patch positions across the batch.
            patches = patches + self.positional_embedding
        return self.encoder(patches)


class ApneaClassificationHead(nn.Module):
    """Map encoded patches to one raw apnea detection logit per signal.

    Args:
        num_patches: Number of patches per signal.
        embedding_dim: Number of features per patch.
        hidden_dim: Number of features in the hidden layer.
        dropout: Dropout probability after the hidden activation.

    Raises:
        ValueError: If any dimension is not a positive integer or
            ``dropout`` is not a probability.
    """

    def __init__(
        self,
        num_patches: int = 30,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        for name, value in (
            ("num_patches", num_patches),
            ("embedding_dim", embedding_dim),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if isinstance(dropout, bool) or not (
            isinstance(dropout, (int, float)) and 0 <= dropout <= 1
        ):
            raise ValueError(f"dropout must be in [0, 1], got {dropout!r}.")

        self.num_patches = num_patches
        self.embedding_dim = embedding_dim
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(num_patches * embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Classify each signal from its encoded patches.

        Args:
            patches: Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Returns:
            Raw logits of shape ``(batch_size, 1)``.

        Raises:
            TypeError: If ``patches`` is not a tensor.
            ValueError: If the tensor rank, patch count, or feature size is invalid.
        """
        if not isinstance(patches, torch.Tensor):
            raise TypeError("patches must be a torch.Tensor.")
        expected_dims = (self.num_patches, self.embedding_dim)
        if patches.ndim != 3 or patches.shape[1:] != expected_dims:
            raise ValueError(
                f"Expected patches shape (batch_size, {self.num_patches}, "
                f"{self.embedding_dim}), got {tuple(patches.shape)}."
            )

        return self.classifier(patches)


class ApneaTransformer(BaseModel):
    """Detect apnea or hypopnea in a window of multichannel sleep signals.

    Args:
        dataset: Sample dataset with a tensor ``signal`` and one binary ``label``.
        num_channels: Number of signal channels.
        signal_length: Number of time samples per channel.
        num_patches: Number of equal temporal patches.
        embedding_dim: Number of features per embedded patch.
        num_heads: Number of attention heads per encoder layer.
        num_layers: Number of transformer encoder layers.
        feedforward_dim: Hidden dimension of each encoder feedforward network.
        classifier_hidden_dim: Hidden dimension of the classification head.
        dropout: Dropout probability in the encoder and classification head.
        use_positional_embedding: Whether to learn an embedding per patch position.

    Raises:
        ValueError: If the dataset processors or architecture settings are incompatible.
    """

    def __init__(
        self,
        dataset: SampleDataset,
        num_channels: int = 7,
        signal_length: int = 1920,
        num_patches: int = 30,
        embedding_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 5,
        feedforward_dim: int = 128,
        classifier_hidden_dim: int = 64,
        dropout: float = 0.25,
        use_positional_embedding: bool = False,
    ) -> None:
        super().__init__(dataset=dataset)
        if "signal" not in dataset.input_schema or not isinstance(
            dataset.input_processors.get("signal"), TensorProcessor
        ):
            raise ValueError("ApneaTransformer requires a tensor input named 'signal'.")
        if set(dataset.output_schema) != {"label"} or not isinstance(
            dataset.output_processors.get("label"), BinaryLabelProcessor
        ):
            raise ValueError("ApneaTransformer requires one binary output named 'label'.")

        self.patch_embedding = PatchEmbedding(
            num_channels=num_channels,
            signal_length=signal_length,
            num_patches=num_patches,
            embedding_dim=embedding_dim,
        )
        self.encoder = ApneaTransformerEncoder(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
            num_patches=num_patches,
            use_positional_embedding=use_positional_embedding,
        )
        self.classification_head = ApneaClassificationHead(
            num_patches=num_patches,
            embedding_dim=embedding_dim,
            hidden_dim=classifier_hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        signal: torch.Tensor,
        label: torch.Tensor | None = None,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        """Score a batch of windows and compute loss when labels are present.

        Args:
            signal: Tensor of shape ``(batch_size, num_channels, signal_length)``.
            label: Optional processed binary targets of shape ``(batch_size, 1)``.
            **kwargs: Additional batch fields such as patient and record IDs.

        Returns:
            ``logit`` and ``y_prob`` of shape ``(batch_size, 1)``, plus
            scalar ``loss`` and ``y_true`` when labels are provided.

        Raises:
            TypeError: If the signal or label is not a tensor, or the label
                tensor is not floating-point.
            ValueError: If the signal or label shape is incompatible.
        """
        if not isinstance(signal, torch.Tensor):
            raise TypeError("signal must be a torch.Tensor.")
        if label is not None and not isinstance(label, torch.Tensor):
            raise TypeError("label must be a torch.Tensor.")

        signal = signal.to(
            device=self.device, dtype=self.patch_embedding.projection.weight.dtype
        )
        patches = self.patch_embedding(signal)
        logits = self.classification_head(self.encoder(patches))
        processor = self.label_processor
        results = {"logit": logits, "y_prob": processor.activation(logits)}
        if label is not None:
            if label.shape != logits.shape:
                raise ValueError(
                    f"Expected label shape {tuple(logits.shape)} (batch_size, 1), "
                    f"got {tuple(label.shape)}."
                )
            if not label.is_floating_point():
                raise TypeError("label must be a floating-point tensor of binary targets.")
            y_true = label.to(self.device)
            results["loss"] = processor.loss(logits, y_true)
            results["y_true"] = y_true
        return results
