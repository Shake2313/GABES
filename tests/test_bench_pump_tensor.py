"""One physical point exercises the pump benchmark without compiling kernels."""
from gabes import kernels
from gabes_lab.blocks.io import read_json
from gabes_lab.tools import bench_pump_tensor


def test_pump_tensor_run_record(tmp_path):
    with kernels.numpy_only():
        bench_pump_tensor.main(["--grid", "point", "--repeats", "1", "--out", str(tmp_path)])

    run = read_json(tmp_path / "run.json")
    assert run["status"] == "complete"
    assert [x["path"] for x in run["outputs"]] == ["benchmark.json"]
    result = read_json(tmp_path / "benchmark.json")
    point = result["cases"]["point"]
    assert point["readouts"]["tensor44"]["diagnostics"]["tensor_pump_status"] == "applied"
    for route, dim in (("dense88", 88), ("mirror44", 44), ("tensor44", 44)):
        row = point["readouts"][route]
        assert row["diagnostics"]["steady_sector_dimension"] == dim
        assert row["diagnostics"]["velocity_classes"] == 1
        assert row["cold_warm_arrays_equal"]
        if route != "dense88":
            errors = row["errors_vs_dense88"]
            assert errors["pump_state"]["max_absolute"] <= 5e-12
            assert errors["positive_frequency_chi_s"]["max_relative_per_nonzero_matrix"] <= 1e-12
        for phase in ("cold", "warm"):
            measurement = point["timing"][phase][route]
            assert len(measurement["seconds"]) == 1
            assert measurement["peak_traced_allocation_bytes"] > 0
