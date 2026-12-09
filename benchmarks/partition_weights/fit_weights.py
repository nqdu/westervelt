#!/usr/bin/env python3
"""Per-element costs and METIS weights from the runs of slurm_measure.sh.

Cost model, per step of one rank (all ~10k-element NE=26 meshes):
    T = n_el c_el + n_elpml c_elpml + n_ac c_ac + n_acpml c_acpml + n_pair c_pair
c_el, c_ac from the meshes with no absorbing layer; c_elpml, c_acpml from PML
2 and 4 elements thick (two estimates each: if they agree the model is linear);
c_pair (extra cost of one fluid-solid element pair, both sides) from asi with
no absorbing layer. asi with PML 3 is not used in the fit, it is the check.

Weights, in the units of metis_interface.cpp (acoustic = 10):
    elastic = 10 c_el / c_ac
    PML factor = c_pml / c_regular (separately for el and ac)
    discon factor f: both elements of a pair are multiplied by f, so
        (f - 1)(w_el + w_ac) = c_pair / (c_ac / 10)
"""
import re, statistics as st, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NE, NZ, NZS, NZF = 26, 15, 11, 4
N = NE * NE * NZ
PAIRS = NE * NE


def counts(phys, t):
    reg = lambda nz: (NE - 2 * t) ** 2 * max(nz, 0)
    if phys == "asi":
        ns, nf = NE * NE * NZS, NE * NE * NZF
        s_reg, f_reg = reg(NZS - t), reg(NZF)
        return dict(el=s_reg, elpml=ns - s_reg, ac=f_reg, acpml=nf - f_reg, pair=PAIRS)
    r = reg(NZ - t)
    return {phys: r, phys + "pml": N - r}


def times(build, phys, t, tag):
    f = HERE / "cases" / build / f"{phys}_pml{t}" / f"times_{tag}.txt"
    x = [float(v) for v in f.read_text().split()]
    return st.mean(x), (st.stdev(x) if len(x) > 1 else 0.0), len(x)


def check_counts(build, phys, t):
    log = (HERE / "cases" / build / f"{phys}_pml{t}" / "solve_solo.log").read_text()
    m = re.search(r"nelmnts_abs = (\d+)", log)
    c = counts(phys, t)
    npml = c.get("elpml", 0) + c.get("acpml", 0)
    if t and m and int(m.group(1)) != npml:
        sys.exit(f"{build} {phys} pml{t}: log says {m.group(1)} PML elements, model {npml}")


def fit(build, tag):
    c = {}
    T = lambda p, t: times(build, p, t, tag)[0]
    for p in ("el", "ac"):
        c[p] = T(p, 0) / N
        est = []
        for t in (2, 4):
            check_counts(build, p, t)
            n = counts(p, t)
            est.append((T(p, t) - n[p] * c[p]) / n[p + "pml"])
        c[p + "pml"], c[p + "pml_spread"] = st.mean(est), abs(est[0] - est[1]) / st.mean(est)
    n = counts("asi", 0)
    c["pair"] = (T("asi", 0) - n["el"] * c["el"] - n["ac"] * c["ac"]) / PAIRS
    check_counts(build, "asi", 3)
    n3 = counts("asi", 3)
    pred = sum(n3[k] * c[k] for k in n3)
    c["asi3_pred"], c["asi3_meas"] = pred, T("asi", 3)
    return c


def coupling_share(build):
    f = HERE / "cases" / build / "asi_pml0" / "perf.data"
    if not f.exists():
        return None
    out = subprocess.run(["perf", "report", "-i", str(f), "--time", "40%-100%", "--stdio",
                          "--sort", "sym", "--percent-limit", "0.05"],
                         capture_output=True, text=True).stdout
    rows = [(float(m.group(1)), m.group(2)) for m in
            re.finditer(r"^\s*([\d.]+)%\s+\[.\]\s+(.*)$", out, re.M)]
    cpl = [(p, s) for p, s in rows if re.search(r"coupl|el2ac|ac2el", s, re.I)]
    return sum(p for p, _ in cpl), cpl[:6]


def main():
    for build in ("cart", "curv"):
        if not (HERE / "cases" / build).exists():
            continue
        print(f"\n######## {build} ########")
        for tag in ("solo", "loaded"):
            try:
                c = fit(build, tag)
            except (OSError, ValueError, IndexError) as e:
                print(f"  {tag}: incomplete ({e})")
                continue
            u = c["ac"] / 10.0
            w_el = c["el"] / u
            f_el, f_ac = c["elpml"] / c["el"], c["acpml"] / c["ac"]
            f_pair = 1 + c["pair"] / (u * (w_el + 10.0))
            print(f"  [{tag}] us per element-step: el {c['el']*1e6:.3f}  ac {c['ac']*1e6:.3f}  "
                  f"el-PML {c['elpml']*1e6:.3f} (t=2/4 differ {c['elpml_spread']:.1%})  "
                  f"ac-PML {c['acpml']*1e6:.3f} (differ {c['acpml_spread']:.1%})  "
                  f"pair extra {c['pair']*1e6:.3f}")
            print(f"     weights: elastic {w_el:.1f} (acoustic 10);  PML factor el {f_el:.2f}, "
                  f"ac {f_ac:.2f};  discon factor {f_pair:.2f}")
            print(f"     check, asi with PML 3: predicted {c['asi3_pred']*1e3:.2f} ms, "
                  f"measured {c['asi3_meas']*1e3:.2f} ms ({c['asi3_meas']/c['asi3_pred']-1:+.1%})")
        cs = coupling_share(build)
        if cs:
            print(f"  perf, solo asi: coupling functions {cs[0]:.1f}% of samples: "
                  + "; ".join(f"{p:.1f}% {s[:60]}" for p, s in cs[1]))
        for p, t in [(p, t) for p in ("el", "ac", "asi") for t in ((0, 2, 4) if p != "asi" else (0, 3))]:
            line = f"    {p}_pml{t}:"
            for tag in ("solo", "loaded"):
                try:
                    m, sd, n = times(build, p, t, tag)
                    line += f"  {tag} {m*1e3:7.2f} ms (sd {sd/m:4.1%}, n={n})"
                except OSError:
                    pass
            print(line)


if __name__ == "__main__":
    main()
