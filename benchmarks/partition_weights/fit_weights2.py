#!/usr/bin/env python3
"""Final per-element costs and weights from slurm_measure2.sh (windowed, steps
50-350, all 192 copies running). See fit_weights.py for the cost model.

Weights in the units of src/generate_mesh/metis_interface.cpp, acoustic = 10:
    elastic       = 10 c_el / c_ac
    PML factor    = c_pml / c_regular, per physics; one factor for the code is
                    the geometric mean of the two (equal relative error each way)
    discon factor = f, multiplying both elements of a fluid-solid pair:
                    (f - 1)(w_el + w_ac) = c_pair / (c_ac / 10)
                    c_pair from perf under load: the coupling functions' share
                    of an asi step, times the step, divided by the pairs
"""
import re, statistics as st, subprocess, math
from pathlib import Path
from fit_weights import HERE, N, PAIRS, counts

def wt(build, phys, t, tag="hom"):
    f = HERE / "cases" / build / f"{phys}_pml{t}" / f"wtimes_{tag}.txt"
    x = [float(v) for v in f.read_text().split()]
    return st.mean(x), st.stdev(x) / st.mean(x), len(x)

def coupling_pct(build):
    pcts = []
    for f in sorted((HERE / "cases" / build / "asi_pml0").glob("perf_hom_*.data")):
        out = subprocess.run(["perf", "report", "-i", str(f), "--time", "15%-65%", "--stdio",
                              "--sort", "sym"], capture_output=True, text=True).stdout
        pcts.append(sum(float(m.group(1)) for m in re.finditer(
            r"^\s*([\d.]+)%\s+\[.\]\s+\S*(?:coupl|el2ac|ac2el)\S*", out, re.M | re.I)))
    return pcts

def main():
    res = {}
    for build in ("cart", "curv"):
        T = lambda p, t: wt(build, p, t)[0]
        c = {p: T(p, 0) / N for p in ("el", "ac")}
        for p in ("el", "ac"):
            est = []
            for t in (2, 4):
                n = counts(p, t)
                est.append((T(p, t) - n[p] * c[p]) / n[p + "pml"])
            c[p + "pml"], c[p + "pml_d"] = st.mean(est), abs(est[0] - est[1]) / st.mean(est)
        n3 = counts("asi", 3); n3p = dict(n3); n3p.pop("pair")
        pcts = coupling_pct(build)
        cp = st.mean(pcts) / 100 if pcts else float("nan")
        c["pair"] = cp * T("asi", 0) / PAIRS
        pred = sum(n3[k] * c[k] for k in n3)
        u = c["ac"] / 10
        w_el = c["el"] / u
        f_el, f_ac = c["elpml"] / c["el"], c["acpml"] / c["ac"]
        f_pml = math.sqrt(f_el * f_ac)
        f_dis = 1 + c["pair"] / (u * (w_el + 10))
        res[build] = (w_el, f_el, f_ac, f_pml, f_dis)
        print(f"\n######## {build} (loaded, steps 50-350) ########")
        print(f"  us per element-step: el {c['el']*1e6:.3f}  ac {c['ac']*1e6:.3f}  "
              f"el-PML {c['elpml']*1e6:.3f} (t=2/4 differ {c['elpml_d']:.1%})  "
              f"ac-PML {c['acpml']*1e6:.3f} (differ {c['acpml_d']:.1%})")
        print(f"  coupling under load (perf, {len(pcts)} copies): "
              f"{', '.join(f'{p:.2f}%' for p in pcts)} of an asi step -> {c['pair']*1e6:.3f} us per pair")
        print(f"  check, asi PML 3: predicted {pred*1e3:.2f} ms, measured {T('asi', 3)*1e3:.2f} ms "
              f"({T('asi', 3)/pred - 1:+.1%})")
        print(f"  weights: elastic {w_el:.1f}; PML factor el {f_el:.2f}, ac {f_ac:.2f}, "
              f"single {f_pml:.2f} (errors {f_el/f_pml-1:+.0%}/{f_ac/f_pml-1:+.0%}); "
              f"discon factor (fluid-solid only) {f_dis:.3f}")
        for p, t in [("el", 0), ("el", 2), ("el", 4), ("ac", 0), ("ac", 2), ("ac", 4), ("asi", 0), ("asi", 3)]:
            m, sd, k = wt(build, p, t)
            print(f"    {p}_pml{t}: {m*1e3:8.2f} ms  sd {sd:4.1%}  n={k}")
    print("\n######## mixed loads (cart): cost next to another type vs alone ########")
    for a, b in [("el0", "ac0"), ("el4", "ac0"), ("el0", "ac4"), ("el4", "ac4")]:
        tag = f"mix_{a}_{b}"
        for x in (a, b):
            m, sd, k = wt("cart", x[:2], int(x[2]), tag)
            h = wt("cart", x[:2], int(x[2]))[0]
            print(f"  {tag:16s} {x}: {m*1e3:8.2f} ms vs {h*1e3:8.2f} alone ({m/h-1:+.1%}), n={k}")

if __name__ == "__main__":
    main()
