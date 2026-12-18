"""Full chain with noisy data (0.1 % of the output range): DeePC and saturated linear laws s1-s3 in five realizations with the predictor set.
Usage: python noise_chain.py
"""
from common import ORDER2, C, case, short, save, np, pool, prepare_all, net, predictor_set_of
from certdeepc.deepc import U_fun, area_X0, mesh, samples
from certdeepc.plant import simulate_certified
from certdeepc.laws import law_of, regions_of
from certdeepc.predictor_set import summary
from certdeepc.verification import Domain, evaluate

if __name__ == "__main__":
    cfg = ORDER2()
    v, a0 = cfg.v, area_X0(cfg)[0]
    prepare_all([(cfg, v, s) for s in C.REALIZATIONS], [(cfg, v, s, (), r) for s in C.REALIZATIONS for r in C.NET_SEEDS])
    result = {"v": v, "area_X0": a0, "by_seed": {}}
    with pool() as p:
        for seed in C.REALIZATIONS:
            cs, law = case(cfg, v, seed)
            tb, M = predictor_set_of(cfg, v, seed), mesh(law)
            row, dm = {"predictor_set": summary(tb), "laws": {}}, Domain(cfg, tb["f"], tb["P"], cs=cs)
            for nb in ("DeePC", "s1", "s2", "s3"):
                R = None if nb == "DeePC" else net(cfg, v, seed, (), int(nb[1]))
                ev = evaluate(law, regions_of(R, law), dm, p, M, cs, a0)
                if ev["c"] > 0:
                    X = samples(law, 40000, np.random.default_rng(301))
                    ev["simulation"] = simulate_certified(cfg, X[U_fun(law)(X) <= ev["c_cert"]][:10000], law_of(R, law), U_fun(law), ev["c_cert"], (tb["f"], tb["P"]))
                row["laws"][nb] = ev
                print(seed, nb, short(ev, ("c", "limited_by", "area", "over_X0", "cells", "margin_LMI_min")), ev.get("simulation"), flush=True)
            result["by_seed"][str(seed)] = row
    ls = [x for f in result["by_seed"].values() for x in f["laws"].values()]
    result["certified"], result["total"] = sum(x.get("area", 0) >= 0.30 for x in ls), len(ls)
    result["over_X0_min_median_max"] = [float(f([x.get("over_X0", 0.0) for x in ls])) for f in (np.min, np.median, np.max)]
    print(result["certified"], result["total"], result["over_X0_min_median_max"])
    save("chain_noise", result)
