"""Pure-Python quantization error, kurtosis, outlier profiling, and mixed-precision allocation."""
import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple


class QuantProfileError(ValueError):
    """Raised on empty tensors, invalid bit budgets, or infeasible SQNR constraints."""


class QuantFormat(str, Enum):
    INT4_G128 = "INT4"
    INT8 = "INT8"
    FP8_E4M3 = "FP8"
    FP16 = "FP16"

    @property
    def effective_bits(self) -> float:
        return {
            QuantFormat.INT4_G128: 4.25,  # 4-bit weights + FP16 scale/zp per 128 group
            QuantFormat.INT8: 8.0,
            QuantFormat.FP8_E4M3: 8.0,
            QuantFormat.FP16: 16.0,
        }[self]


@dataclass(frozen=True)
class LayerTensorProfile:
    """Calibration tensor sample for a transformer weight/activation layer."""
    layer_name: str
    param_count: int
    weights: Sequence[float]
    activations: Optional[Sequence[float]] = None

    def __post_init__(self) -> None:
        if not self.layer_name:
            raise QuantProfileError("layer_name must be non-empty")
        if self.param_count <= 0:
            raise QuantProfileError("param_count must be positive")
        if not self.weights:
            raise QuantProfileError("weights cannot be empty")


@dataclass(frozen=True)
class DistributionStats:
    """Moment and outlier statistics for a calibration sample."""
    mean: float
    std: float
    max_abs: float
    excess_kurtosis: float
    outlier_ratio: float
    dynamic_range_db: float


@dataclass(frozen=True)
class LayerFormatMetrics:
    """Simulated quantization distortion metrics for one (layer, format) pair."""
    quant_format: QuantFormat
    mse: float
    rmse: float
    max_abs_error: float
    sqnr_db: float
    cosine_similarity: float
    sensitivity_loss: float


@dataclass(frozen=True)
class LayerSensitivityReport:
    """Full calibration diagnostic report for a single transformer layer."""
    layer_name: str
    param_count: int
    weight_stats: DistributionStats
    activation_stats: Optional[DistributionStats]
    metrics_by_format: Dict[QuantFormat, LayerFormatMetrics]
    recommended_min_format: QuantFormat


@dataclass(frozen=True)
class MixedPrecisionAssignment:
    """Final format decision for one layer under a memory/bitwidth budget."""
    layer_name: str
    param_count: int
    assigned_format: QuantFormat
    effective_bits: float
    sqnr_db: float
    excess_kurtosis: float


@dataclass(frozen=True)
class MixedPrecisionPlan:
    """Cluster/model-wide mixed-precision assignment and memory savings summary."""
    target_avg_bits: float
    average_bits: float
    fp16_memory_mb: float
    quantized_memory_mb: float
    compression_ratio: float
    min_achieved_sqnr_db: float
    weighted_sqnr_db: float
    assignments: Tuple[MixedPrecisionAssignment, ...]


def compute_distribution_stats(values: Sequence[float], outlier_sigma: float = 4.0) -> DistributionStats:
    """Computes mean, std, excess kurtosis, outlier fraction, and dynamic range."""
    if not values:
        raise QuantProfileError("values cannot be empty")
    n = len(values)
    mean = sum(values) / n
    diffs = [v - mean for v in values]
    m2 = sum(d * d for d in diffs) / n
    std = math.sqrt(m2)
    max_abs = max(abs(v) for v in values)
    nonzero_abs = [abs(v) for v in values if abs(v) > 1e-12]
    min_pos = min(nonzero_abs) if nonzero_abs else 1e-12
    dyn_db = 20.0 * math.log10(max_abs / min_pos) if max_abs > 0.0 else 0.0

    if std < 1e-12:
        return DistributionStats(
            mean=round(mean, 6),
            std=0.0,
            max_abs=round(max_abs, 6),
            excess_kurtosis=0.0,
            outlier_ratio=0.0,
            dynamic_range_db=round(dyn_db, 3),
        )

    m4 = sum((d ** 4) for d in diffs) / n
    kurtosis = (m4 / (m2 * m2)) - 3.0
    outliers = sum(1 for d in diffs if abs(d) > outlier_sigma * std)
    return DistributionStats(
        mean=round(mean, 6),
        std=round(std, 6),
        max_abs=round(max_abs, 6),
        excess_kurtosis=round(kurtosis, 4),
        outlier_ratio=round(outliers / n, 6),
        dynamic_range_db=round(dyn_db, 3),
    )


def _quantize_uniform_group(values: Sequence[float], bits: int, group_size: int) -> List[float]:
    qmax = (1 << (bits - 1)) - 1
    out: List[float] = []
    step = group_size if group_size > 0 else len(values)
    for idx in range(0, len(values), step):
        chunk = values[idx:idx + step]
        amax = max(abs(v) for v in chunk)
        if amax < 1e-12:
            out.extend([0.0] * len(chunk))
            continue
        scale = amax / qmax
        for v in chunk:
            q = max(-qmax, min(qmax, round(v / scale)))
            out.append(q * scale)
    return out


def _quantize_fp8_e4m3(values: Sequence[float]) -> List[float]:
    """Simulates scaled FP8 E4M3 (max finite 448.0, 3-bit mantissa precision)."""
    amax = max(abs(v) for v in values)
    if amax < 1e-12:
        return [0.0] * len(values)
    tensor_scale = amax / 448.0
    out: List[float] = []
    for v in values:
        sv = v / tensor_scale
        if abs(sv) < 2.0 ** -9:
            out.append(0.0)
            continue
        sign = -1.0 if sv < 0 else 1.0
        av = abs(sv)
        exp = max(-6, min(8, math.floor(math.log2(av))))
        step = math.pow(2.0, exp - 3)  # 3 mantissa bits -> 8 steps per binade
        quant = min(448.0, round(av / step) * step)
        out.append(sign * quant * tensor_scale)
    return out


def _quantize_fp16(values: Sequence[float]) -> List[float]:
    """Simulates IEEE-754 FP16 (10-bit mantissa) rounding error."""
    out: List[float] = []
    for v in values:
        if abs(v) < 6e-8:
            out.append(0.0)
            continue
        sign = -1.0 if v < 0 else 1.0
        av = min(65504.0, abs(v))
        exp = math.floor(math.log2(av))
        step = math.pow(2.0, exp - 10)
        out.append(sign * round(av / step) * step)
    return out


def _simulate_format(values: Sequence[float], fmt: QuantFormat) -> List[float]:
    if fmt == QuantFormat.INT4_G128:
        return _quantize_uniform_group(values, bits=4, group_size=128)
    if fmt == QuantFormat.INT8:
        return _quantize_uniform_group(values, bits=8, group_size=0)
    if fmt == QuantFormat.FP8_E4M3:
        return _quantize_fp8_e4m3(values)
    return _quantize_fp16(values)


class QuantSensitivityProfiler:
    """Profiles layer quantization sensitivity and solves mixed-precision budgets."""

    def __init__(self, outlier_sigma: float = 4.0, kurtosis_penalty: float = 0.15) -> None:
        if outlier_sigma <= 0.0 or kurtosis_penalty < 0.0:
            raise QuantProfileError("Invalid profiler hyperparameters")
        self.outlier_sigma = outlier_sigma
        self.kurtosis_penalty = kurtosis_penalty

    def profile_layer(
        self,
        layer: LayerTensorProfile,
        min_sqnr_db: float = 20.0,
    ) -> LayerSensitivityReport:
        w_stats = compute_distribution_stats(layer.weights, outlier_sigma=self.outlier_sigma)
        a_stats = (
            compute_distribution_stats(layer.activations, outlier_sigma=self.outlier_sigma)
            if layer.activations
            else None
        )

        # Amplify sensitivity when weights or activations exhibit heavy-tailed outliers
        peak_kurtosis = max(0.0, w_stats.excess_kurtosis, a_stats.excess_kurtosis if a_stats else 0.0)
        outlier_amp = 1.0 + self.kurtosis_penalty * math.log1p(peak_kurtosis) + 2.0 * (
            max(w_stats.outlier_ratio, a_stats.outlier_ratio if a_stats else 0.0)
        )

        n = len(layer.weights)
        sig_power = sum(w * w for w in layer.weights) / n
        sig_norm = math.sqrt(sum(w * w for w in layer.weights))

        metrics_map: Dict[QuantFormat, LayerFormatMetrics] = {}
        for fmt in (QuantFormat.INT4_G128, QuantFormat.INT8, QuantFormat.FP8_E4M3, QuantFormat.FP16):
            q_vals = _simulate_format(layer.weights, fmt)
            errs = [a - b for a, b in zip(layer.weights, q_vals)]
            mse = sum(e * e for e in errs) / n
            rmse = math.sqrt(mse)
            max_err = max(abs(e) for e in errs)
            if mse <= 1e-18:
                sqnr = 72.0
            elif sig_power <= 1e-18:
                sqnr = 0.0
            else:
                sqnr = 10.0 * math.log10(sig_power / mse)

            q_norm = math.sqrt(sum(q * q for q in q_vals))
            dot = sum(a * b for a, b in zip(layer.weights, q_vals))
            cos_sim = (dot / (sig_norm * q_norm)) if (sig_norm > 1e-12 and q_norm > 1e-12) else 1.0
            rel_noise = (mse / sig_power) if sig_power > 1e-18 else mse
            sens_loss = rel_noise * outlier_amp
            metrics_map[fmt] = LayerFormatMetrics(
                quant_format=fmt,
                mse=round(mse, 8),
                rmse=round(rmse, 6),
                max_abs_error=round(max_err, 6),
                sqnr_db=round(sqnr, 3),
                cosine_similarity=round(cos_sim, 6),
                sensitivity_loss=round(sens_loss, 8),
            )

        rec_min = QuantFormat.FP16
        for fmt in (QuantFormat.INT4_G128, QuantFormat.INT8, QuantFormat.FP8_E4M3, QuantFormat.FP16):
            if metrics_map[fmt].sqnr_db >= min_sqnr_db:
                rec_min = fmt
                break

        return LayerSensitivityReport(
            layer_name=layer.layer_name,
            param_count=layer.param_count,
            weight_stats=w_stats,
            activation_stats=a_stats,
            metrics_by_format=metrics_map,
            recommended_min_format=rec_min,
        )

    def recommend_mixed_precision(
        self,
        layers: Sequence[LayerTensorProfile],
        target_avg_bits: float = 6.0,
        min_sqnr_db: float = 20.0,
        prefer_fp8_over_int8: bool = True,
    ) -> MixedPrecisionPlan:
        """Assigns FP16/FP8/INT8/INT4 per layer under target average bitwidth & SQNR floor."""
        if not layers:
            raise QuantProfileError("layers cannot be empty")
        if target_avg_bits < 4.25 or target_avg_bits > 16.0:
            raise QuantProfileError("target_avg_bits must be in [4.25, 16.0]")

        reports = [self.profile_layer(layer, min_sqnr_db=min_sqnr_db) for layer in layers]
        total_params = sum(r.param_count for r in reports)
        mid_fmt = QuantFormat.FP8_E4M3 if prefer_fp8_over_int8 else QuantFormat.INT8
        ladder = [QuantFormat.INT4_G128, mid_fmt, QuantFormat.FP16]

        # Start each layer at its lowest-bit format satisfying min_sqnr_db (or best available)
        chosen: Dict[str, QuantFormat] = {}
        for rep in reports:
            start_fmt = QuantFormat.FP16
            for fmt in ladder:
                if rep.metrics_by_format[fmt].sqnr_db >= min_sqnr_db:
                    start_fmt = fmt
                    break
            chosen[rep.layer_name] = start_fmt

        def current_avg_bits() -> float:
            return sum(r.param_count * chosen[r.layer_name].effective_bits for r in reports) / total_params

        # If floor-satisfied minimum already exceeds budget, still respect floor or downgrade non-critical
        # Otherwise greedily upgrade layers with highest sensitivity reduction per extra bit
        while True:
            cur_bits = current_avg_bits()
            best_upgrade: Optional[Tuple[float, str, QuantFormat]] = None
            for rep in reports:
                cur_fmt = chosen[rep.layer_name]
                cur_idx = ladder.index(cur_fmt)
                if cur_idx + 1 >= len(ladder):
                    continue
                nxt_fmt = ladder[cur_idx + 1]
                delta_bits = (nxt_fmt.effective_bits - cur_fmt.effective_bits) * (rep.param_count / total_params)
                if cur_bits + delta_bits > target_avg_bits + 1e-9:
                    continue
                cur_loss = rep.metrics_by_format[cur_fmt].sensitivity_loss
                nxt_loss = rep.metrics_by_format[nxt_fmt].sensitivity_loss
                gain = max(0.0, cur_loss - nxt_loss)
                efficiency = gain / max(1e-9, delta_bits)
                if best_upgrade is None or efficiency > best_upgrade[0]:
                    best_upgrade = (efficiency, rep.layer_name, nxt_fmt)

            if best_upgrade is None or best_upgrade[0] <= 0.0:
                break
            _, target_layer, target_fmt = best_upgrade
            chosen[target_layer] = target_fmt

        avg_bits = current_avg_bits()
        fp16_mb = (total_params * 16.0) / (8.0 * 1024.0 * 1024.0)
        quant_mb = (total_params * avg_bits) / (8.0 * 1024.0 * 1024.0)

        assignments: List[MixedPrecisionAssignment] = []
        sqnrs: List[float] = []
        weighted_sqnr = 0.0
        for rep in reports:
            fmt = chosen[rep.layer_name]
            sqnr = rep.metrics_by_format[fmt].sqnr_db
            sqnrs.append(sqnr)
            weighted_sqnr += sqnr * (rep.param_count / total_params)
            assignments.append(MixedPrecisionAssignment(
                layer_name=rep.layer_name,
                param_count=rep.param_count,
                assigned_format=fmt,
                effective_bits=fmt.effective_bits,
                sqnr_db=sqnr,
                excess_kurtosis=rep.weight_stats.excess_kurtosis,
            ))

        return MixedPrecisionPlan(
            target_avg_bits=round(target_avg_bits, 3),
            average_bits=round(avg_bits, 3),
            fp16_memory_mb=round(fp16_mb, 3),
            quantized_memory_mb=round(quant_mb, 3),
            compression_ratio=round(16.0 / avg_bits, 3),
            min_achieved_sqnr_db=round(min(sqnrs), 3),
            weighted_sqnr_db=round(weighted_sqnr, 3),
            assignments=tuple(assignments),
        )
