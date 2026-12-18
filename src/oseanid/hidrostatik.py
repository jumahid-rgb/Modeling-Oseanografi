"""Kimia air bekas uji hidrostatik pipa: bisulfit (oxygen scavenger), oksigen terlarut, pH, fluorescein.

Model sebaran menjalankan satu tracer konservatif: persen air buangan di tiap sel (100 = air buangan
murni). Karena sebaran linier, parameter kimia dihitung saat pascaproses dari fraksi pencampuran
``f`` (0-1) dengan asumsi berikut:

* Oxygen scavenger = natrium bisulfit (NaHSO3). Reaksi 2 HSO3- + O2 -> 2 SO4^2- + 2 H+, jadi
  2 x 104,06 / 32,00 = 6,50 mg NaHSO3 menghabiskan 1 mg O2.
* Air laut pengisi pipa semula jenuh oksigen; di dalam pipa seluruh O2 itu habis bereaksi, sisanya
  bisulfit residual. Air buangan tidak mengandung O2.
* Setelah bercampur, bisulfit residual bereaksi seketika dengan O2 air laut sekitar (batas atas
  defisit DO); reaerasi dari udara diabaikan (konservatif).
* pH dihitung dari sistem karbonat (PyCO2SYS) dengan DIC tetap dan alkalinitas berkurang sebesar H+
  yang dilepas reaksi oksidasi. Keasaman bisulfit yang belum teroksidasi diabaikan.
* Fluorescein konservatif (tanpa peluruhan foto), jadi hasilnya batas atas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

M_NAHSO3 = 104.06  # g/mol
M_O2 = 31.999  # g/mol
RATIO_BISULFITE_O2 = 2 * M_NAHSO3 / M_O2  # 6,50 mg NaHSO3 per mg O2
RHO_SW = 1.021  # kg/L, air laut sekitar 29 C, S 32


def do_saturation(temp_c: float, salinity: float) -> float:
    """Oksigen terlarut jenuh (mg/L), Garcia & Gordon (1992), koefisien Benson & Krause (umol/kg)."""
    ts = np.log((298.15 - temp_c) / (273.15 + temp_c))
    a = (5.80871, 3.20291, 4.17887, 5.10006, -9.86643e-2, 3.80369)
    b = (-7.01577e-3, -7.70028e-3, -1.13864e-2, -9.51519e-3)
    c0 = -2.75915e-7
    ln_c = sum(ai * ts**i for i, ai in enumerate(a)) + salinity * sum(bi * ts**i for i, bi in enumerate(b)) + c0 * salinity**2
    umol_kg = np.exp(ln_c)
    return float(umol_kg * 1e-6 * M_O2 * 1e3 * RHO_SW)


def alkalinity_lee2006(temp_c: float, salinity: float) -> float:
    """Alkalinitas total permukaan (umol/kg), Lee et al. (2006) zona (sub)tropis."""
    return 2305.0 + 58.66 * (salinity - 35) + 2.32 * (salinity - 35) ** 2 - 1.41 * (temp_c - 20) + 0.040 * (temp_c - 20) ** 2


@dataclass
class Hydrotest:
    bisulfite_dose: float = 500.0  # mg/L NaHSO3 dalam air uji
    dye_dose: float = 50.0  # mg/L fluorescein
    temp_c: float = 29.0
    salinity: float = 32.5
    ph_ambient: float = 8.1

    @property
    def do_ambient(self) -> float:
        return do_saturation(self.temp_c, self.salinity)

    @property
    def bisulfite_residual(self) -> float:
        """Bisulfit sisa di dalam pipa setelah menghabiskan O2 air pengisi (mg/L)."""
        return max(self.bisulfite_dose - RATIO_BISULFITE_O2 * self.do_ambient, 0.0)

    def mix(self, f: np.ndarray) -> dict[str, np.ndarray]:
        """Parameter air laut untuk fraksi air buangan ``f`` (0-1), reaksi seketika setelah bercampur."""
        f = np.clip(np.asarray(f, dtype=float), 0.0, 1.0)
        do0 = self.do_ambient
        s_av = f * self.bisulfite_residual / M_NAHSO3  # mmol/L S(IV)
        o2_av = (1 - f) * do0 / M_O2  # mmol/L O2
        ox = np.minimum(s_av, 2 * o2_av)  # mmol/L S(IV) teroksidasi di laut
        do = (o2_av - ox / 2) * M_O2
        s_left = s_av - ox
        # H+ dari oksidasi di dalam pipa (dibawa air buangan) + di laut; mmol/L -> umol/kg
        h_pipe = f * (self.bisulfite_dose - self.bisulfite_residual) / M_NAHSO3
        acid = (h_pipe + ox) * 1e3 / RHO_SW
        return {
            "fluorescein": f * self.dye_dose,
            "bisulfit_awal": f * self.bisulfite_residual,
            "bisulfit_sisa": s_left * M_NAHSO3,
            "cod_sulfit": s_left / 2 * M_O2,
            "do": do,
            "defisit_do": do0 - do,
            "acid_umol_kg": acid,
        }

    def ph(self, f: np.ndarray) -> np.ndarray:
        """pH campuran (skala total) dari alkalinitas yang berkurang, DIC tetap."""
        import PyCO2SYS as pyco2

        f = np.asarray(f, dtype=float)
        ta0 = alkalinity_lee2006(self.temp_c, self.salinity)
        base = pyco2.sys(par1=ta0, par2=self.ph_ambient, par1_type=1, par2_type=3,
                         temperature=self.temp_c, salinity=self.salinity)
        dic0 = float(base["dic"])
        # tabel f -> pH (monoton), lalu interpolasi agar cepat untuk jutaan sel
        ftab = np.concatenate([[0.0], np.logspace(-8, 0, 400)])
        ta = ta0 - self.mix(ftab)["acid_umol_kg"]
        res = pyco2.sys(par1=ta, par2=np.full_like(ta, dic0), par1_type=1, par2_type=2,
                        temperature=self.temp_c, salinity=self.salinity)
        phtab = np.asarray(res["pH"], dtype=float)
        good = np.isfinite(phtab)
        return np.interp(f, ftab[good], phtab[good])
