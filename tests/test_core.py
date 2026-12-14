import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import simcore as sc  # noqa: E402
import dataio as di  # noqa: E402

TPL = os.path.join(os.path.dirname(__file__), "..", "templates")


def test_limit_respected_by_managed_strategies():
    p = sc.defaults()
    p["day_seq"] = "S3"
    _, res = sc.run_all(p, strategies=["unc", "dlm", "mpc"])
    assert res["unc"]["kpi"]["over_min"] > 0
    for s in ("dlm", "mpc"):
        assert res[s]["kpi"]["peak"] <= p["p_grid_max"] + 1e-3


def test_mpc_solver_ok():
    p = sc.defaults()
    _, res = sc.run_all(p, strategies=["mpc0", "mpc"])
    assert res["mpc"]["kpi"]["mpc_fail"] == 0
    assert res["mpc0"]["kpi"]["mpc_fail"] == 0


def test_littles_law():
    p = sc.defaults()
    _, res = sc.run_all(p, strategies=["dlm"])
    k = res["dlm"]["kpi"]
    assert abs(k["little_L"] - k["little_lW"]) < 0.05 * max(k["little_L"], 1)


def test_ac_architecture_uses_more_grid_energy():
    p = sc.defaults()
    _, dc = sc.run_all(p, strategies=["unc"])
    p["arch"] = "AC bara (cihaz başına doğrultucu)"
    _, ac = sc.run_all(p, strategies=["unc"])
    assert ac["unc"]["kpi"]["e_grid"] > dc["unc"]["kpi"]["e_grid"]


def test_session_import_and_forecast():
    p = sc.defaults()
    r = di.load_file("sessions", os.path.join(TPL, "ornek_oturumlar_14gun.csv"), p)
    assert r["n"] > 100 and r["days"] == 14
    p["_sessions"] = r["sessions"]
    scn, res = sc.run_all(p, strategies=["dlm"])
    assert len(scn.evs) == r["n"] and len(scn.days) == 14
    fe = sc.demand_forecast_eval([s["t"] for s in r["sessions"]], r["dates"], 0.3)
    assert fe["ok"] and np.isfinite(fe["mA"]["nrmse"])


def test_templates_load():
    p = sc.defaults()
    for k in di.KINDS:
        r = di.load_file(k, os.path.join(TPL, f"sablon_{k}.csv"), p)
        assert r["n"] == 6


def test_dcbus_feedforward_keeps_band():
    p = sc.defaults()
    assert sc.dcbus_test(p)["inband"]
