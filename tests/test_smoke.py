"""Smoke test: order 2, exact data, DeePC law computed from scratch (law, domain, certificate), compared with results/single_output/nominal.json."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    os.environ["CERTDEEPC_CACHE"] = str(tmp_path_factory.mktemp("cache"))
    os.environ["CERTDEEPC_RECOMPUTE"] = "1"
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from common import ORDER2, case
    cfg = ORDER2()
    cs, law = case(cfg)
    with open(os.path.join(ROOT, "results", "single_output", "nominal.json"), encoding="utf-8") as f:
        return cfg, cs, law, json.load(f)


def test_law(fresh):
    cfg, cs, law, ref = fresh
    assert law["complete"]
    assert len(law["regions"]) == ref["law"]["regions"]
    assert cs.rank == ref["law"]["rank_hankel"]
    assert abs(law["volume"] - ref["law"]["volume"]) <= 1e-3 * ref["law"]["volume"]


def test_domain_over_X0(fresh):
    from certdeepc.deepc import area_X0, state_area
    cfg, cs, law, ref = fresh
    a0, dom = area_X0(cfg)[0], state_area(cs, 1e4, n=720)[0]
    assert abs(a0 - ref["area_X0"]) <= 1e-3 * ref["area_X0"]
    assert abs(dom / a0 - ref["domain_over_X0"]) <= 1e-3


def test_certificate_deepc(fresh):
    import multiprocessing as mp
    from certdeepc.laws import regions_of
    from certdeepc.verification import Domain, evaluate
    cfg, cs, law, ref = fresh
    dm = Domain(cfg, cs.f, np.zeros((cfg.D, cfg.D)), cs=cs)
    with mp.Pool(4) as p:
        ev = evaluate(law, regions_of(None, law), dm, p)
    r = ref["laws"]["DeePC"]
    assert ev["fail_without_level"] == 0 and ev["c"] >= 1e4
    assert ev["cells"] == r["cells"]
    assert abs(ev["alpha_origin"] - r["alpha_origin"]) <= 1e-3
