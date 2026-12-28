"""Rewrite chain.json from the current code. Run by hand, only for a decided value change:

    python -m tests.fixtures.sabes_etalon_chain.capture
"""
import json
from pathlib import Path

DETUNINGS_GHZ = ((0.0, 0.0, 0.0), (0.3, -0.2, 0.1), (1.0, 1.0, 1.0), (-2.0, 0.0, 2.0))


def record():
    from sabes.beamline import SetupSettings, build_source_chain

    cases = []
    for detune in DETUNINGS_GHZ:
        chain = build_source_chain(SetupSettings(etalon_detune_ghz=detune))
        cases.append(dict(
            etalon_detune_ghz=list(detune),
            carrier_ratio=chain.carrier_ratio,
            seed_purity=chain.seed_purity,
            seed_power_w=chain.seed_power_w,
            orders=[dict(order=row.order,
                         stages=list(row.stage_power_transmissions),
                         total=row.total_power_transmission)
                    for row in chain.etalon_mode_transfers]))
    return cases


if __name__ == "__main__":
    target = Path(__file__).with_name("chain.json")
    target.write_bytes((json.dumps(dict(
        source="SABES default source chain, public main 77d06ba", cases=record()),
        indent=1) + "\n").encode("ascii"))
