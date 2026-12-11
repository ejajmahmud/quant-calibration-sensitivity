import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from quant_calibration_sensitivity import (
    LayerTensorProfile,
    QuantFormat,
    QuantProfileError,
    QuantSensitivityProfiler,
    compute_distribution_stats,
)
from quant_calibration_sensitivity.cli import main


class TestQuantCalibrationSensitivity(unittest.TestCase):
    def test_detects_high_kurtosis_and_outliers(self):
        smooth = [0.05 * math.sin(i) for i in range(64)]
        spiky = list(smooth)
        spiky[10] = 9.0
        s_smooth = compute_distribution_stats(smooth)
        s_spiky = compute_distribution_stats(spiky)
        self.assertGreater(s_spiky.excess_kurtosis, 15.0)
        self.assertGreater(s_spiky.outlier_ratio, 0.0)
        self.assertLess(s_smooth.excess_kurtosis, 1.0)

    def test_fp8_and_fp16_beat_int4_sqnr_on_outlier_layer(self):
        spiky = [0.02 * math.cos(i) for i in range(64)]
        spiky[5] = 8.0
        spiky[17] = -7.5
        rep = QuantSensitivityProfiler().profile_layer(LayerTensorProfile("q_proj", 1000, spiky))
        self.assertGreater(
            rep.metrics_by_format[QuantFormat.FP8_E4M3].sqnr_db,
            rep.metrics_by_format[QuantFormat.INT4_G128].sqnr_db,
        )
        self.assertGreater(
            rep.metrics_by_format[QuantFormat.FP16].sqnr_db,
            rep.metrics_by_format[QuantFormat.FP8_E4M3].sqnr_db,
        )

    def test_mixed_precision_upgrades_outlier_layer_over_smooth_layer(self):
        smooth = [0.1 * math.sin(i * 0.4) for i in range(64)]
        spiky = [0.02 * math.sin(i * 0.4) for i in range(64)]
        spiky[3] = 7.5
        layers = [
            LayerTensorProfile("outlier_attn", param_count=10_000_000, weights=spiky),
            LayerTensorProfile("smooth_mlp", param_count=30_000_000, weights=smooth),
        ]
        plan = QuantSensitivityProfiler().recommend_mixed_precision(layers, target_avg_bits=6.0, min_sqnr_db=14.0)
        fmt_by_name = {a.layer_name: a.assigned_format for a in plan.assignments}
        self.assertGreater(fmt_by_name["outlier_attn"].effective_bits, fmt_by_name["smooth_mlp"].effective_bits)
        self.assertLessEqual(plan.average_bits, 6.05)

    def test_sqnr_floor_forces_higher_precision(self):
        dense = [0.6 * math.sin(i * 0.37) for i in range(64)]
        dense[0] = 5.5
        dense[15] = -4.8
        layers = [LayerTensorProfile("fragile", param_count=1_000_000, weights=dense)]
        plan = QuantSensitivityProfiler().recommend_mixed_precision(layers, target_avg_bits=4.5, min_sqnr_db=42.0)
        self.assertEqual(plan.assignments[0].assigned_format, QuantFormat.FP16)

    def test_validation_errors(self):
        with self.assertRaises(QuantProfileError):
            LayerTensorProfile("", 100, [1.0])
        with self.assertRaises(QuantProfileError):
            LayerTensorProfile("x", 100, [])
        with self.assertRaises(QuantProfileError):
            QuantSensitivityProfiler().recommend_mixed_precision([], target_avg_bits=6.0)
        with self.assertRaises(QuantProfileError):
            QuantSensitivityProfiler().recommend_mixed_precision([LayerTensorProfile("x", 10, [1.0])], target_avg_bits=2.0)

    def test_cli_demo_and_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main([]), 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(len(out["assignments"]), 3)
        self.assertGreater(out["compressionRatio"], 1.5)

        payload = {
            "target_avg_bits": 8.0,
            "min_sqnr_db": 15.0,
            "layers": [{"layer_name": "l0", "param_count": 1024, "weights": [0.1, -0.2, 0.3, -0.1]}],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(payload, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(main(["--input", path]), 0)
            self.assertEqual(json.loads(buf2.getvalue())["assignments"][0]["layerName"], "l0")
        finally:
            os.remove(path)
