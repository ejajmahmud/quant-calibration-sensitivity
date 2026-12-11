"""CLI for Quant Calibration Sensitivity."""
import argparse
import json
import math
from typing import List, Optional
from .core import LayerTensorProfile, QuantSensitivityProfiler


def _demo_layers() -> List[LayerTensorProfile]:
    # Normal Gaussian-like weights vs heavy-tailed outlier weights
    smooth = [0.08 * math.sin(i * 0.7) for i in range(64)]
    outlier_heavy = [0.02 * math.cos(i * 0.5) for i in range(64)]
    outlier_heavy[7] = 6.4
    outlier_heavy[31] = -5.9
    return [
        LayerTensorProfile("layer0.attn.q_proj", param_count=16_000_000, weights=outlier_heavy),
        LayerTensorProfile("layer0.mlp.gate_proj", param_count=32_000_000, weights=smooth),
        LayerTensorProfile("layer1.mlp.down_proj", param_count=32_000_000, weights=smooth),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Profile quantization sensitivity and plan mixed precision")
    parser.add_argument("--input", help="JSON file with target_avg_bits, min_sqnr_db, and layers")
    parser.add_argument("--target-bits", type=float, default=6.0, help="Target average bits per weight")
    parser.add_argument("--min-sqnr", type=float, default=18.0, help="Minimum per-layer SQNR (dB)")
    args = parser.parse_args(argv)

    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        layers = [LayerTensorProfile(**item) for item in payload["layers"]]
        target_bits = float(payload.get("target_avg_bits", args.target_bits))
        min_sqnr = float(payload.get("min_sqnr_db", args.min_sqnr))
    else:
        layers = _demo_layers()
        target_bits = args.target_bits
        min_sqnr = args.min_sqnr

    plan = QuantSensitivityProfiler().recommend_mixed_precision(
        layers,
        target_avg_bits=target_bits,
        min_sqnr_db=min_sqnr,
    )
    print(json.dumps({
        "targetAvgBits": plan.target_avg_bits,
        "averageBits": plan.average_bits,
        "compressionRatio": plan.compression_ratio,
        "fp16MemoryMb": plan.fp16_memory_mb,
        "quantizedMemoryMb": plan.quantized_memory_mb,
        "minAchievedSqnrDb": plan.min_achieved_sqnr_db,
        "weightedSqnrDb": plan.weighted_sqnr_db,
        "assignments": [
            {
                "layerName": a.layer_name,
                "format": a.assigned_format.value,
                "effectiveBits": a.effective_bits,
                "sqnrDb": a.sqnr_db,
                "excessKurtosis": a.excess_kurtosis,
            }
            for a in plan.assignments
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
