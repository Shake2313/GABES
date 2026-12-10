"""Jasperse gain-pair inversion from the command line.

Example::

    python -m gabes_lab.tools.jasperse_invert 13.875 13.625 --eta 1 0.97 0.9
    python -m gabes_lab.tools.jasperse_invert 5.3 4.4 --measured-db -1.5 --json

Each gain pair is (probe, conjugate) per incident seed photon, as in
Jasperse et al., Opt. Express 19, 3765 (2011), Eq. (15). Several --eta values
give a table that shows how the inferred split depends on detection efficiency.
"""

import argparse
import json

from gabes.jasperse import invert_jasperse_gains


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("probe_gain", type=float)
    parser.add_argument("conjugate_gain", type=float)
    parser.add_argument("--eta", type=float, nargs="+", default=[1.0],
                        help="common external efficiency values to scan")
    parser.add_argument("--eta-conjugate", type=float, default=None,
                        help="separate conjugate efficiency (default: same)")
    parser.add_argument("--tb", type=float, default=1.0,
                        help="declared conjugate in-cell transmission")
    parser.add_argument("--seed-fano", type=float, default=1.0)
    parser.add_argument("--measured-db", type=float, default=None,
                        help="measured squeezing for the excess-noise diagnostic")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    rows = []
    for eta in args.eta:
        rows.append(invert_jasperse_gains(
            args.probe_gain, args.conjugate_gain, probe_efficiency=eta,
            conjugate_efficiency=(eta if args.eta_conjugate is None
                                  else args.eta_conjugate),
            conjugate_transmission=args.tb, seed_fano=args.seed_fano,
            measured_squeezing_dB=args.measured_db))
    if args.json:
        print(json.dumps(rows, indent=1))
        return rows
    print("eta_p  eta_c  G_int     Ta       NF_pred_dB  excess_dB  solvable  resid")
    for r in rows:
        excess = r.get("excess_noise_dB")
        print(f"{r['probe_efficiency']:.3f}  {r['conjugate_efficiency']:.3f}  "
              f"{r['intrinsic_gain']:8.4f}  {r['probe_transmission']:.5f}  "
              f"{r['predicted_squeezing_dB']:10.3f}  "
              f"{'' if excess is None else f'{excess:9.3f}':>9}  "
              f"{str(r['solvable']):8s}  {r['max_log_residual']:.1e}")
    return rows


if __name__ == "__main__":
    main()
