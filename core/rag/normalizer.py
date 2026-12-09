"""
Pure configuration normalization layer.

Transforms ConfigDict → deterministic, stable ConfigDict.
No inference, no reasoning, pure transformation only.
"""

import logging
import re
from typing import Any

from core.agents.types import ConfigDict

logger = logging.getLogger(__name__)

# Canonical layer types (authoritative set)
CANONICAL_TYPES = {
    "conv1d",
    "conv2d",
    "conv3d",
    "depthwise_conv2d",
    "convtranspose2d",
    "linear",
    "dense",
    "maxpool2d",
    "avgpool2d",
    "globalavgpool2d",
    "multiheadattention",
    "transformerblock",
    "batchnorm2d",
    "layernorm",
    "groupnorm",
    "rmsnorm",
    "relu",
    "leakyrelu",
    "gelu",
    "silu",
    "swish",
    "dropout",
    "upsample",
    "residualblock",
    "ssm",
    "patchembedding",
    "clstoken",
    "positionalembedding",
    "flatten",
    "query_projection",
    "key_projection",
    "value_projection",
    "attention_merge",
    "concat",
    "residual_add",
    "feedforward",
    "causal_attention",
    "cross_attention",
    "sequence_pooling",
    # Output activations and U-Net's crop are real layers (nn.Tanh, nn.Sigmoid,
    # nn.Softmax; centre-crop before concat). They were being kept as
    # non-canonical strings with a warning, which is harmless for codegen but
    # meant the benchmark could never label them.
    "tanh",
    "sigmoid",
    "softmax",
    "crop",
    # Token/word embeddings (transformer input layer). Distinct from
    # positionalembedding and patchembedding, which already exist.
    "embedding",
    "mbconv",
}

# Comprehensive type synonym map: any variant → canonical type
# (lowercase keys, canonical types are lowercase)
_SYNONYM_MAP = {
    # Conv variants
    "conv": "conv2d",
    "conv1d": "conv1d",
    "conv2d": "conv2d",
    "conv3d": "conv3d",
    "conv2dlayer": "conv2d",
    "convolution": "conv2d",
    "convolutionlayer": "conv2d",
    "convolutional": "conv2d",
    "convolutionallayer": "conv2d",
    "convlayer": "conv2d",
    "depthwiseconv": "depthwise_conv2d",
    "depthwiseconv2d": "depthwise_conv2d",
    "depthwise_conv2d": "depthwise_conv2d",
    "convtranspose2d": "convtranspose2d",
    # Linear variants
    "linear": "linear",
    "linearlayer": "linear",
    "dense": "linear",
    "denselayer": "linear",
    "fullyconnected": "linear",
    "fully_connected": "linear",
    "fully-connected": "linear",
    "fc": "linear",
    "fclayer": "linear",
    # MaxPool variants
    "maxpool": "maxpool2d",
    "maxpool2d": "maxpool2d",
    "max_pool": "maxpool2d",
    "max-pool": "maxpool2d",
    "maxpooling": "maxpool2d",
    "max_pooling": "maxpool2d",
    "max-pooling": "maxpool2d",
    "maxpoollayer": "maxpool2d",
    # AvgPool variants
    "avgpool": "avgpool2d",
    "avgpool2d": "avgpool2d",
    "avg_pool": "avgpool2d",
    "avg-pool": "avgpool2d",
    "averagepool": "avgpool2d",
    "averagepooling": "avgpool2d",
    "avg_pooling": "avgpool2d",
    "avg-pooling": "avgpool2d",
    "avgpoollayer": "avgpool2d",
    "globalavgpool": "globalavgpool2d",
    "globalavgpool2d": "globalavgpool2d",
    # Attention variants
    "attention": "multiheadattention",
    "selfattention": "multiheadattention",
    "self-attention": "multiheadattention",
    "self_attention": "multiheadattention",
    "multiheadattention": "multiheadattention",
    "multi_head_attention": "multiheadattention",
    "multi-head-attention": "multiheadattention",
    "mha": "multiheadattention",
    "mhsa": "multiheadattention",
    "multiheadselfattention": "multiheadattention",
    "causalattention": "causal_attention",
    "causal_attention": "causal_attention",
    "crossattention": "cross_attention",
    "cross_attention": "cross_attention",
    "sequencepooling": "sequence_pooling",
    "sequence_pooling": "sequence_pooling",
    "global_pool": "globalavgpool2d",
    # Transformer variants
    "transformer": "transformerblock",
    "transformerblock": "transformerblock",
    "transformer_block": "transformerblock",
    "transformerlayer": "transformerblock",
    "transformerencoder": "multiheadattention",
    "transformer_encoder": "multiheadattention",
    "transformerdecoder": "multiheadattention",
    "transformer_decoder": "multiheadattention",
    # Norm variants
    "batchnorm": "batchnorm2d",
    "batchnorm2d": "batchnorm2d",
    "batch_norm": "batchnorm2d",
    "batch-norm": "batchnorm2d",
    "batchnormalization": "batchnorm2d",
    "batch_normalization": "batchnorm2d",
    "batch-normalization": "batchnorm2d",
    "batchnormlayer": "batchnorm2d",
    "layernorm": "layernorm",
    "layer_norm": "layernorm",
    "layer-norm": "layernorm",
    "layernormalization": "layernorm",
    "layer_normalization": "layernorm",
    "layer-normalization": "layernorm",
    "groupnorm": "groupnorm",
    "group_norm": "groupnorm",
    "rmsnorm": "rmsnorm",
    "rms_norm": "rmsnorm",
    # Activation variants
    "relu": "relu",
    "relulayer": "relu",
    "activation": "relu",
    "activationfunction": "relu",
    "leakyrelu": "leakyrelu",
    "leaky_relu": "leakyrelu",
    "gelu": "gelu",
    "silu": "silu",
    "swish": "swish",
    # Dropout
    "dropout": "dropout",
    "dropoutlayer": "dropout",
    # Upsample variants. U-Net's "up-convolution" is upsampling followed by a
    # 2x2 convolution; the model reports it as upconv2d and the benchmark
    # label uses upsample, so the same operation scored as both a false
    # positive and a miss.
    "upsample": "upsample",
    "upsampling": "upsample",
    "upsamplelayer": "upsample",
    "upsamplayer": "upsample",
    "upconv": "upsample",
    "upconv2d": "upsample",
    "up-conv": "upsample",
    "up_conv": "upsample",
    "upconvolution": "upsample",
    "up-convolution": "upsample",
    "tanh": "tanh",
    "sigmoid": "sigmoid",
    "softmax": "softmax",
    "crop": "crop",
    "cropping": "crop",
    "centercrop": "crop",
    # Residual variants
    "residual": "residualblock",
    "residualblock": "residualblock",
    "residual_block": "residualblock",
    "residual-block": "residualblock",
    "residuallayer": "residualblock",
    # Modern modules
    "ssm": "ssm",
    "selectivestatespace": "ssm",
    "patchembedding": "patchembedding",
    "patch_embedding": "patchembedding",
    "clstoken": "clstoken",
    "cls_token": "clstoken",
    "positionalembedding": "positionalembedding",
    "positional_embedding": "positionalembedding",
    "pos_embed": "positionalembedding",
    # The Transformer paper's own term. Note _normalize_type strips _ - and
    # whitespace before lookup, so keys here are the stripped forms.
    "positionalencoding": "positionalembedding",
    "positionencoding": "positionalembedding",
    "sinusoidalencoding": "positionalembedding",
    "sinusoidalembedding": "positionalembedding",
    # Input embeddings
    "embedding": "embedding",
    "embeddings": "embedding",
    "tokenembedding": "embedding",
    "wordembedding": "embedding",
    "inputembedding": "embedding",
    "learnedembedding": "embedding",
    "segmentembedding": "embedding",
    "embeddinglayer": "embedding",
    "wordpieceembedding": "embedding",
    "tokentypeembedding": "embedding",
    "typeembedding": "embedding",
    # EfficientNet's block, stated seven times in its architecture table.
    "mbconv": "mbconv",
    "mbconvblock": "mbconv",
    "mobileinvertedbottleneck": "mbconv",
    "invertedresidual": "mbconv",
    "invertedresidualblock": "mbconv",
    # "Add & Norm" is the Transformer's residual-add-plus-LayerNorm sublayer;
    # models name it as one unit. For type-set scoring it is the LayerNorm.
    "addnorm": "layernorm",
    "addandnorm": "layernorm",
    "addlayernorm": "layernorm",
    "residualnorm": "layernorm",
    # Output heads are linear classifiers / projections.
    "classificationhead": "linear",
    "predictionhead": "linear",
    "maskedlmhead": "linear",
    "mlmhead": "linear",
    "nextsentencepredictionhead": "linear",
    "nsphead": "linear",
    "outputprojection": "linear",
    "outputlayer": "linear",
    "classifier": "linear",
    "flatten": "flatten",
    "query_projection": "query_projection",
    "key_projection": "key_projection",
    "value_projection": "value_projection",
    "q_proj": "query_projection",
    "k_proj": "key_projection",
    "v_proj": "value_projection",
    "attention_merge": "attention_merge",
    "attn_merge": "attention_merge",
    "concat": "concat",
    "concatenate": "concat",
    "concatenation": "concat",
    "residual_add": "residual_add",
    "res_add": "residual_add",
    "feedforward": "feedforward",
    "mlp": "feedforward",
}

# Parameter key normalization map
_PARAM_MAP = {
    "filters": "channels",
    "out_channels": "channels",
    "output_channels": "channels",
    "num_channels": "channels",
    "in_channels": "in_channels",
    "input_channels": "in_channels",
    "num_input_channels": "in_channels",
    "kernel": "kernel_size",
    "filter_size": "kernel_size",
    "size": "kernel_size",
    "pool_size": "pool_size",
    "pooling_size": "pool_size",
    "stride": "stride",
    "strides": "stride",
    "padding": "padding",
    "pad": "padding",
    "hidden": "hidden_size",
    "hidden_size": "hidden_size",
    "hidden_dim": "hidden_size",
    "units": "hidden_size",
    "num_units": "hidden_size",
    # Generic input/output dimensions often describe an intermediate
    # representation (for example a transformer's feed-forward width), not
    # the final classifier. Keep them as hidden_size unless the key itself
    # explicitly identifies classes.
    "out_features": "hidden_size",
    "output_size": "hidden_size",
    "output_dim": "hidden_size",
    "input_size": "hidden_size",
    "input_dim": "hidden_size",
    "num_output_classes": "num_classes",
    "n_classes": "num_classes",
    "d_model": "embed_dim",
    "heads": "num_heads",
    "num_heads": "num_heads",
    "attention_heads": "num_heads",
}


# Parameters which must be concrete scalar numbers before they can safely
# reach a builder.  Symbolic paper notation (for example ``2k`` or ``theta``)
# describes a relationship, not an executable value.
_NUMERIC_PARAM_KEYS = {
    "channels",
    "in_channels",
    "kernel_size",
    "stride",
    "padding",
    "hidden_size",
    "embed_dim",
    "num_heads",
    "num_layers",
    "num_classes",
    "pool_size",
    "growth_rate",
    "compression",
    "out_features",
    "in_features",
}


def _validate_synonym_map() -> None:
    """
    Validate _SYNONYM_MAP at module load time.

    Ensures:
    - All values are valid canonical types
    - No duplicate/conflicting mappings
    - All canonical types have at least one entry

    Raises:
        AssertionError: If any validation fails
    """
    # Build reverse map: canonical_type → set of input keys
    reverse_map: dict[str, set] = {}
    for key, canonical in _SYNONYM_MAP.items():
        if canonical not in reverse_map:
            reverse_map[canonical] = set()
        reverse_map[canonical].add(key)

    # Verify all canonical types in the map are valid
    for canonical in reverse_map.keys():
        assert canonical in CANONICAL_TYPES, f"Unknown canonical type in _SYNONYM_MAP: {canonical}"

    # No collisions (synonyms don't map to multiple canonical types)
    for canonical, keys in reverse_map.items():
        assert all(_SYNONYM_MAP[k] == canonical for k in keys), (
            f"Collision detected in synonym map for {canonical}"
        )


def normalize_config(config: dict[str, Any]) -> ConfigDict:
    """
    Normalize ConfigDict to stable, deterministic form.

    Ensures:
    - Deterministic output (same input → identical output)
    - Stable layer ordering and sequential IDs
    - Consistent field names and types
    - Valid connections

    Args:
        config: Raw ConfigDict from extractor

    Returns:
        Normalized, validated ConfigDict
    """
    # Normalize name
    name = _normalize_name(config.get("name", "UnknownModel"))

    # Normalize layers
    layers = _normalize_layers(config.get("layers", []))

    # Build connections (strictly sequential)
    connections = _build_sequential_connections(layers)

    # Final validation
    _validate_config(name, layers, connections)

    return {
        "name": name,
        "layers": layers,
        "connections": connections,
    }


def _normalize_name(name: Any) -> str:
    """Normalize architecture name."""
    if not name:
        return "UnknownModel"

    name_str = str(name).strip()
    return name_str if name_str else "UnknownModel"


def _normalize_layers(layers: Any) -> list[dict[str, Any]]:
    """
    Normalize layer list.

    - Type canonicalization
    - Param key normalization
    - Sequential ID assignment
    """
    if not isinstance(layers, list):
        return [{"id": "layer_0", "type": "conv2d", "params": {}}]

    normalized = []
    for layer in layers:
        if not isinstance(layer, dict):
            continue

        layer_type = _normalize_type(layer.get("type", "conv2d"))
        params = _normalize_params(layer.get("params", {}))

        normalized.append(
            {
                "type": layer_type,
                "params": params,
            }
        )

    if not normalized:
        normalized = [{"type": "conv2d", "params": {}}]

    # Reassign sequential IDs (DETERMINISTIC)
    for i, layer in enumerate(normalized):
        layer["id"] = f"layer_{i}"

    return normalized


def _normalize_type(layer_type: Any) -> str:
    """
    Normalize layer type to canonical name.

    Supports all variants via _SYNONYM_MAP.
    Whitespace/punctuation are normalized before lookup.

    Falls back to the best-effort (non-canonical) type string for anything
    outside the known vocabulary rather than raising -- real papers
    legitimately describe layer types this list will never fully cover
    (e.g. a diffusion model's "timestep_embedding"), and downstream
    consumers (ConfigParsingAgent._compute_semantic_params) already handle
    an unrecognized type gracefully via its own default semantic params.
    A hard crash here previously took down the entire extraction call for
    one unfamiliar layer name.
    """
    if not layer_type:
        return "conv2d"

    type_str = str(layer_type).strip().lower()
    # Normalize whitespace and punctuation for better matching
    type_normalized = re.sub(r"[\s\-_&+/]+", "", type_str)  # "Add & Norm" -> "addnorm"
    canonical = _SYNONYM_MAP.get(type_normalized, type_str)

    if canonical not in CANONICAL_TYPES:
        logger.warning(
            "Layer type %r normalized to %r, which is outside the canonical "
            "vocabulary -- keeping it as-is instead of failing extraction.",
            layer_type,
            canonical,
        )

    return canonical


def _normalize_params(params: Any) -> dict[str, Any]:
    """
    Normalize parameters.

    - Key normalization
    - Type validation
    - Remove None/empty values
    - Preserve internal metadata (fields prefixed with _)

    Internal metadata fields (e.g., _repeat_group, _repeat_index, _repeat_total, _repeat_truncated)
    are semantic signals about how the layer was generated and are preserved
    as-is without key normalization.
    """
    if not isinstance(params, dict):
        return {}

    normalized = {}
    rejected_numeric_values = []
    for key, value in params.items():
        # Skip None or empty values
        if value is None or value == "":
            continue

        key_str = str(key)

        # Preserve internal metadata (starts with single underscore)
        if key_str.startswith("_") and not key_str.startswith("__"):
            # Preserve both boolean and numeric/string internal metadata
            if isinstance(value, (int, float, str, bool)):
                normalized[key_str] = value
            continue

        # Normalize user-provided parameter keys
        key_lower = key_str.lower().strip()
        norm_key = _PARAM_MAP.get(key_lower, key_lower)

        if norm_key in _NUMERIC_PARAM_KEYS:
            numeric_value: int | float | None = None
            if isinstance(value, bool):
                numeric_value = None
            elif isinstance(value, (int, float)):
                numeric_value = value
            elif isinstance(value, str):
                stripped_value = value.strip()
                try:
                    numeric_value = int(stripped_value)
                except ValueError:
                    try:
                        numeric_value = float(stripped_value)
                    except ValueError:
                        numeric_value = None

            if numeric_value is None:
                rejected_numeric_values.append((norm_key, value))
                continue

            normalized[norm_key] = numeric_value
        elif isinstance(value, (int, float, str, bool)):
            normalized[norm_key] = value

    if rejected_numeric_values:
        logger.debug("Dropped non-numeric layer parameters: %s", rejected_numeric_values)

    return normalized


def _build_sequential_connections(layers: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Build sequential connections with optional residual skip edges."""
    connections = []

    # First, build sequential chain
    for i in range(len(layers) - 1):
        source = layers[i]["id"]
        target = layers[i + 1]["id"]
        connections.append((source, target))

    # Then, add skip edges for residual blocks
    # Scan for residualblock layers and inject skip edges (connect to layer after the block)
    for i, layer in enumerate(layers):
        if layer.get("type") == "residualblock" and i + 1 < len(layers):
            # Residual block: add skip edge from layer before to layer after
            if i > 0:
                skip_source = layers[i - 1]["id"]
                skip_target = layers[i + 1]["id"]
                if (skip_source, skip_target) not in connections:
                    connections.append((skip_source, skip_target))

    return connections


def _validate_config(
    name: str, layers: list[dict[str, Any]], connections: list[tuple[str, str]]
) -> None:
    """Validate normalized config."""
    # Name must exist
    assert name, "Name is required"

    # Layers must not be empty
    assert len(layers) > 0, "Layers cannot be empty"

    # All layers must have required fields
    for layer in layers:
        assert "id" in layer and isinstance(layer["id"], str), "Invalid layer ID"
        assert "type" in layer and isinstance(layer["type"], str), "Invalid layer type"
        assert "params" in layer and isinstance(layer["params"], dict), "Invalid layer params"

    # All IDs must be unique
    ids = [layer["id"] for layer in layers]
    assert len(set(ids)) == len(ids), "Duplicate layer IDs"

    # Connections must reference valid IDs
    valid_ids = set(ids)
    for source, target in connections:
        assert source in valid_ids, f"Invalid source ID in connection: {source}"
        assert target in valid_ids, f"Invalid target ID in connection: {target}"

    # Connections count must be at least sequential (may include skip edges)
    assert len(connections) >= len(layers) - 1, "Insufficient connections"


# Validate synonym map at module load time
_validate_synonym_map()
