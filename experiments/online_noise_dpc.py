"""Online measurement noise (Proposition 1): DeePC, s1-s3 and small networks with v_on = 0.004.
Usage: python online_noise_dpc.py [--v 0.004] [--nets]
"""
import argparse

from common import ORDER2, C, case, short, save, pool, prepare_all, net, predictor_set_of
from certdeepc.online_noise import certify, simulate

if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--v", type=float, nargs="+", default=[0.004])
    pa.add_argument("--nets", action="store_true")
    a = pa.parse_args()
    cfg = ORDER2()
    arch = [(2, 2), (4, 4), (8, 8)] if a.nets else [()]
    prepare_all([(cfg, cfg.v, s) for s in C.REALIZATIONS], [(cfg, cfg.v, s, q, r) for s in C.REALIZATIONS for q in arch for r in C.NET_SEEDS])
    result = {}
    with pool() as p:
        for seed in C.REALIZATIONS:
            cs, law = case(cfg, cfg.v, seed)
            tb = predictor_set_of(cfg, cfg.v, seed)
            for q in arch:
                for r in (C.NET_SEEDS if a.nets else (None,) + C.NET_SEEDS):
                    R = None if r is None else net(cfg, cfg.v, seed, q, r)
                    nb = "DeePC" if r is None else ("x".join(map(str, q)) or "sat") + f"_s{r}"
                    for v_on in a.v:
                        e = certify(p, cs, law, R, tb, v_on)
                        if e["certified"]:
                            for m in ("uniform", "adverse"):
                                e["simulation_" + m], h = simulate(law, R, e["c"], e["c_min"], tb, v_on, m)
                                if seed == 401 and nb == "sat_s1" and m == "uniform":
                                    e["history"] = h
                        result[f"{seed}|{nb}|{v_on:g}"] = e
                        print(seed, nb, v_on, short(e, ("certified", "dbar", "c", "c_min_over_c", "margin_LMI_min", "time_s")), e.get("simulation_uniform"), flush=True)
    save("online_noise" + ("_nets" if a.nets else ""), result)
