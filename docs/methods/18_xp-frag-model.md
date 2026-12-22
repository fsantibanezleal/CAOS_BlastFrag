# The xP-frag model

The arm `xp-frag-2017` (`blastfrag/xpfrag.py`, class `XpFrag2017` in `blastfrag/models.py`) is the published
**xP-frag** model of Sanchidrian and Ouchterlony 2017, with the P-functions of its Table 8 as printed. It predicts the
size $x_P$ at every fraction passing $P$ from 0.05 to 1 (so $x_{50}$ at $P=0.5$ and the whole curve) from the blast
geometry, the rock, the delay and the energy, by dimensional analysis. It is a published model, not a method of this
package, and it is not refitted. It is registered in the ladder (`LADDER["xp-frag-2017"]`), it is **not** in the
benchmark's default arm set, and on the 97-blast corpus it abstains on every blast, because the corpus prints none of
the rock, delay and energy inputs it needs. It is the sibling of [the fragment size-energy fan
model](17_fan-energy-model.md); the two differ in that $P$ here is a **fraction** and the energy is the **total**
powder factor.

---

## 1. The model

For a fraction passing $P$ (Eq. 42, with the delay function of Eq. 43):

$$
\frac{x_P}{L_c} \;=\; k\,\Big[\min\!\Big(\frac{s_j}{B},\,a_s\Big) + a_o\, j_o\Big]\; k_2^{\,h}\;
\Big(\frac{\bar\sigma}{q\,e}\Big)^{\kappa} L_c^{-\lambda\kappa}\; f_t(\Pi_t),
$$

$$
f_t(\Pi_t) \;=\; d_1 + (1 - d_1 - d_2\,\Pi_t)\, e^{-d_3 \Pi_t},\qquad
\Pi_t = \frac{c_P\,\Delta t}{S},\qquad
k_2 = \frac{B}{\sqrt{H S}\,\cos\theta}\ \text{(Eq. 44)},
$$

with $L_c=\sqrt{HS}$, $\bar\sigma=\sigma_c^2/(2E)$ and $j_o = J_O/40$. Here $k,a_s,a_o,\kappa,h,\lambda,d_1,d_2,d_3$ are
functions of $P$ (Table 8, Eqs. 45 to 53):

| Eq. | Parameter |
|---|---|
| 45 | $k = 4.873\,P^{1.280}$ |
| 46 | $a_s = 0.4539 + 0.1557\,P^{-1.123}(1-P)^{0.1}$ |
| 47 | $a_o = 0.05431 + 0.1737\,P^{-1.012}$ |
| 48 | $\kappa = 0.161 + 0.373\,(1/P-1)^{0.3648}$ |
| 49 | $h = 1.207\,(P-0.04744)^{0.3152\,(1-P)^{1.25}}$ |
| 50 | $\lambda = 0.8201 + 2.773P - 22.33P^2 + 59.62P^3 - 65.06P^4 + 25.79P^5$ |
| 51 | $d_1 = 0.7811 - 0.06989\,P$ |
| 52 | $d_2 d_3 = 0.000836 + 0.003832P - 0.0137P^2 + 0.0217P^3 - 0.012P^4$ |
| 53 | $d_2/d_3 = P^{-0.09161}(1.01-P)^{0.2062}\,e^{0.3034P}$ |

so $d_2=\sqrt{(d_2d_3)(d_2/d_3)}$ and $d_3=\sqrt{(d_2d_3)/(d_2/d_3)}$.

| Symbol | Meaning | Unit |
|---|---|---|
| $L_c$ | $\sqrt{HS}$, bench height and spacing | m |
| $s_j$, $B$ | mean joint spacing, burden | m |
| $j_o$ | Lilly's joint orientation index over 40 | - |
| $q$, $e$ | TOTAL powder factor, explosive energy | kg/m3, MJ/kg |
| $\bar\sigma$ | $\sigma_c^2/(2E)$, $E$ Young's modulus | MPa |
| $\Pi_t$ | P-wave velocity times in-row delay over spacing | - |
| $\theta$ | hole inclination from the vertical | degrees |
| $x_P$ | size at fraction passing $P$ | m |

Units at the interface: $E$ in GPa (converted to MPa once, inside), $\Delta t$ in milliseconds (converted to seconds
once, inside), $c_P$ in m/s, $\sigma_c$ in MPa, sizes in metres.

## 2. Inputs and where they travel

The arm reads `Blast.meta`, so the corpus contract does not change. The keys are the constant
`blastfrag.xpfrag.XP_FRAG_INPUTS`:

| Key | Unit |
|---|---|
| `burden_m`, `spacing_m`, `bench_height_m` | m |
| `joint_spacing_m` | m |
| `joint_orientation_index` | 10 to 40 |
| `total_powder_factor_kg_m3` | kg/m3 |
| `explosive_energy_MJ_kg` | MJ/kg |
| `p_wave_velocity_m_s` | m/s |
| `in_row_delay_ms` | ms (0 allowed: instantaneous initiation, $f_t=1$) |
| `ucs_MPa` | MPa |
| `youngs_modulus_GPa` | GPa |
| `hole_inclination_deg` | degrees (0 allowed, below 90) |

`total_energy_factor_MJ_m3` is an optional alternative: when present it replaces the product of the total powder factor
and the explosive energy, and those two keys are then not required. `youngs_modulus_GPa` falls back to `Blast.E_GPa`
when the key is absent and that value is finite and positive. The corpus's `Pf_kg_m3` and the above-grade keys of the
fan model are never used in place of the total powder factor.

## 3. When it abstains

The arm never imputes. It abstains, with a reason that names every key concerned, when:

- a required key is missing, `None`, not finite or negative, or zero where zero is not valid (only the delay and the
  inclination may be zero);
- $J_O$ is outside Lilly's index range, 10 to 40;
- the curve is not finite and strictly increasing in $P$ for the inputs;
- the $x_{50}$ is outside 0.001 to 3.0 m (the engine's plausibility guard).

On the 97-blast corpus it abstains on every blast and the reason names the missing keys (`tests/test_xpfrag.py`).

## 4. Output

The prediction carries $x_{50}$ and `detail` with `Pi_t`, `ft`, `curve` (`{"P": [0.05, ..., 1.0], "x_m": [...]}`) and
`source`. `XpFrag2017.distribution(blast)` returns the curve itself as a `SizeDistribution` (sizes $x_P$, passing $P$),
or `None` where the arm abstains. The grid is 96 points, $P=0.05,0.06,\dots,1.00$.

## 5. Parity numbers the tests check

`tests/test_xpfrag.py` checks:

- at $P=0.5$: $k$ 2.0067, $a_s$ 0.7703, $a_o$ 0.4046, $\kappa$ 0.5340, $h$ 1.0866, $\lambda$ 0.8163, $d_1$ 0.7462,
  $d_2$ 0.0373, $d_3$ 0.0346, each to $10^{-4}$;
- the delay function is 1 at $\Pi_t=0$ and has its minimum 0.432 (to 0.002) between $\Pi_t$ 35 and 36.5 (Fig. 7 reads
  about 0.45 near 35);
- the sample blast of the paper's Table 9 ($s_j$ 0.5 m, $J_O$ 20, $\sigma_c$ 100 MPa, $E$ 25 GPa, $c_P$ 4000 m/s, $H$ 10 m,
  $B$ 3.0 m, $S$ 3.2 m, vertical, $qe$ 1.0 MJ/m3): $x_{50}$ 0.4183 m and $x_{80}$ 0.7705 m at zero delay, $x_{50}$ 0.1810 m
  at 30 ms, each to 0.0005 m;
- El Aljibe 2018 blast B1 (out of sample, see below): $\ln(x_{50}/0.199)$ between $-0.151$ and $-0.147$, from the main
  session's reference computation of $-0.149$;
- $x_P$ strictly increases in $P$ on the 96-point grid for 27 combinations of $H$, $S$ and energy, at delays 0 and 25 ms.

## 6. Source, licence and fitting database

Sanchidrian, J.A. and Ouchterlony, F. (2017). A distribution-free description of fragmentation by blasting based on
dimensional analysis. *Rock Mechanics and Rock Engineering* 50:781-806, doi:10.1007/s00603-016-1131-9, CC BY 4.0.
Parameters of Table 8 as printed; nothing is refitted.

- The model was fitted on 169 sieved blasts (its Table 1), from sites that include Barap, Vandle, Langasen, Waterloo,
  Manitowoc and Granite Falls, and **do not include El Aljibe**, so El Aljibe is an out-of-sample test for it. Those 169
  blasts are not the 97-blast corpus, so `in_sample_corpus` is `False`; they are in sample for the paper's fit, which
  matters for any external site among them.
- It needs inputs the corpus does not print, so it is not in `default_arms()` and no benchmark artifact changes.
- Outside the paper's range of burden, spacing, strength and energy it is an extrapolation, and the guard on $x_{50}$ is
  the only check the arm adds.
