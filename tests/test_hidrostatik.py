import numpy as np
import pytest

from oseanid.hidrostatik import RATIO_BISULFITE_O2, Hydrotest, do_saturation


def test_stoichiometry_ratio():
    assert RATIO_BISULFITE_O2 == pytest.approx(6.50, abs=0.01)


def test_do_saturation_reference():
    # Garcia & Gordon (1992): 206,3 umol/kg pada 25 C, S 35 -> sekitar 6,74 mg/L
    assert do_saturation(25.0, 35.0) == pytest.approx(6.74, abs=0.03)


def test_mix_limits_and_mass_balance():
    h = Hydrotest(temp_c=29.0)
    do0 = h.do_ambient
    m = h.mix(np.array([0.0, 1e-3, 1.0]))
    assert m["do"][0] == pytest.approx(do0)
    assert m["defisit_do"][0] == 0.0
    # campuran encer: semua bisulfit teroksidasi, defisit = f*(DO0 + residu/6,5)
    f = 1e-3
    expect = f * do0 + f * h.bisulfite_residual / RATIO_BISULFITE_O2
    assert m["defisit_do"][1] == pytest.approx(expect, rel=1e-6)
    assert m["bisulfit_sisa"][1] == 0.0
    # air buangan murni: tanpa O2, bisulfit residual tetap
    assert m["do"][2] == 0.0
    assert m["bisulfit_sisa"][2] == pytest.approx(h.bisulfite_residual)
    assert m["fluorescein"][2] == pytest.approx(50.0)


def test_ph_monotonic_decrease():
    h = Hydrotest(temp_c=29.0)
    f = np.array([0.0, 1e-4, 1e-3, 1e-2, 5e-2])
    ph = h.ph(f)
    assert ph[0] == pytest.approx(8.1, abs=1e-6)
    assert np.all(np.diff(ph) < 0)
