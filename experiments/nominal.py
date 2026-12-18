"""Exact data, order 2: explicit DeePC law, saturated linear laws s1-s3, decrease alpha on the whole domain and area over X_0 (nominal case of Sec. V).
Usage: python nominal.py
"""
from common import ORDER2, C, case, save, np, pool, prepare_all, net
from certdeepc.deepc import U_fun, area_X0, state_area, diagnosis, samples
from certdeepc.plant import simulate_certified
from certdeepc.laws import law_of, regions_of
from certdeepc.verification import Domain, cells, evaluate, t_alpha

if __name__ == "__main__":
    cfg = ORDER2()
    prepare_all([(cfg, 0.0, None)], [(cfg, 0.0, None, (), s) for s in C.NET_SEEDS])
    cs, law = case(cfg)
    a0, dom = area_X0(cfg)[0], state_area(cs, 1e4, n=720)[0]
    result = {"area_X0": a0, "domain": dom, "domain_over_X0": dom / a0, "law": diagnosis(cs, law), "laws": {}}
    dm = Domain(cfg, cs.f, np.zeros((cfg.D, cfg.D)), cs=cs)
    X = samples(law, 10000, np.random.default_rng(301))
    with pool() as p:
        for nb in ("DeePC", "s1", "s2", "s3"):
            R = None if nb == "DeePC" else net(cfg, rng_seed=int(nb[1]))
            regs = regions_of(R, law)
            ev = evaluate(law, regs, dm, p)
            cell_list, _ = cells(law, regs, dm, p)
            ev["alpha_min"] = float(min(p.map(t_alpha, [(c, dm) for c in cell_list])))
            result["laws"][nb] = {**ev, "all_domain": bool(ev["fail_without_level"] == 0 and ev["c"] >= 1e4), "over_X0": dom / a0, "simulation": simulate_certified(cfg, X, law_of(R, law), U_fun(law), np.inf)}
            print(nb, ev["alpha_min"], ev["cells"], ev["fail_without_level"], result["laws"][nb]["simulation"], flush=True)
    print(a0, dom, dom / a0)
    save("nominal", result)
