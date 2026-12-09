"""Architecture graph response assembly."""


def _build_response(spec, result, code, code_source):
    from core.codegen import _node_to_layer
    from core.explainers.graph_explainer import explain_node
    from core.metrics_estimator import estimate_activation_memory, estimate_metrics_from_graph

    graph = result["graph"]
    metrics = estimate_metrics_from_graph(graph)
    mem_data = estimate_activation_memory(graph, batch_size=1, input_spatial=224)
    total_mem_mb = sum(row["mem_mb"] for row in mem_data) if mem_data else 0

    layer_breakdown = []
    for node in graph.nodes:
        node_code = _node_to_layer(node) or f"# Custom block implementation needed for {node.type}"
        layer_breakdown.append(
            {
                "id": node.id,
                "label": node.label,
                "type": node.type,
                "params": node.params,
                "semantic": node.semantic_params,
                "description": node.description,
                "explanation": explain_node(node),
                "code_snippet": node_code,
            }
        )

    return {
        "name": graph.name,
        "svg": result["visual"]["graphviz_dot"],
        "explanation": result["explanation"],
        "metadata": result["metadata"],
        "code": code,
        "code_source": code_source,
        "layer_breakdown": layer_breakdown,
        "metrics": {
            "flops_score": metrics["total_flops_score"],
            "params": metrics["total_params_estimate"],
            "depth": metrics["depth"],
            "memory_mb": round(total_mem_mb, 1),
        },
        "tensor_trace": graph.metadata.get("tensor_trace", []),
        "cross_attention_events": graph.metadata.get("cross_attention_events", []),
        "flops_events": graph.metadata.get("flops_events", []),
        "kag_motifs": result.get("kag_motifs", []),
        "kag_anomalies": result.get("kag_anomalies", []),
        "kag_semantic_roles": result.get("kag_semantic_roles", {}),
    }
