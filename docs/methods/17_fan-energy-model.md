# The fragment size-energy fan model

The arm `fan-energy-2023` (`blastfrag/fanmodel.py`, class `FanEnergy2023` in `blastfrag/models.py`) is the published
**fragment size-energy fan model** of Sanchidrian and Ouchterlony 2023, with the parameters of its Table 3 as printed.
It predicts the size $x_P$ at every percentage passing $P$ from 3 to 100 (so $x_{50}$ and the whole curve) from the
blast geometry, the rock and the energy. It is a published model, not a method of this package, and it is not refitted.
It is registered in the ladder (`LADDER["fan-energy-2023"]`), it is **not** in the benchmark's default arm set, and on the
97-blast corpus it abstains on every blast, because the corpus prints none of the rock, delay and energy inputs it needs.

---

## 1. The model

For a percentage passing $P$ (in percent), the size of a blast (the paper's Eq. 20):

$$
x_P \;=\; L_c\, J_S^{\xi}\, J_O^{\omega}\, x_0^{*}\,
\left(\frac{E\, f_C(\Pi)\, L_c^{\lambda}}{\sigma^{\beta}\, E_0^{*}}\right)^{-\alpha(P)} .
$$

The reduced energy is $E^{*}=E\,f_C\,L_c^{\lambda}/\sigma^{\beta}$ (Eq. 19c), so $x_P = L_c J_S^{\xi} J_O^{\omega}
x_0^{*} (E^{*}/E_0^{*})^{-\alpha(P)}$. The cooperation function between neighbouring holes is (Eq. 17)

$$
f_C(\Pi) \;=\; \frac{1}{d_1 + (1 - d_1 - d_2\,\Pi)\, e^{-d_3 \Pi}},\qquad \Pi = \frac{c_P\,\Delta t}{S}.
$$

| Symbol | Meaning | Unit |
|---|---|---|
| $L_c$ | $\sqrt{H S}$, bench height $H$ and spacing $S$ | m |
| $J_S$ | $\min(S_J, B)$: mean joint spacing capped at the burden | m |
| $J_O$ | Lilly's joint orientation index, 10 to 40 | - |
| $E$ | powder factor above grade times the explosive energy (or the energy factor above grade directly) | MJ/m3 (= MPa) |
| $\Pi$ | P-wave velocity $c_P$ times the in-row delay $\Delta t$ over the spacing | - |
| $f_C$ | cooperation function | - |
| $\sigma$ | $\sigma_c^2/(2Y)$: uniaxial compressive strength squared over twice Young's modulus | MPa |
| $x_P$ | size at $P$ percent passing | m |

Units at the interface: $Y$ in GPa (converted to MPa once, inside), $\Delta t$ in milliseconds (converted to seconds
once, inside), $c_P$ in m/s, $\sigma_c$ in MPa, sizes in metres.

### The exponent function, three variants

- **par-12**, Eq. 4: $\alpha(P) = a_{100} + (a_{50} - a_{100})\,(100/P - 1)^{1/b}$; at $P=50$, $\alpha = a_{50}$.
- **par-13**, Eq. 24: $\alpha(P) = a_{100} + (a_P^{*} - a_{100})\,\big[(100/P)^{\mu} - 1\big]^{1/b}$.
- **par-14**, Eqs. 25 and 26: as par-13 with $b = b_0\,(E^{*}/E_0^{*})^{\zeta}$. This is the arm's default variant.

### The parameters (Table 3)

| | par-12 | par-13 | par-14 |
|---|---|---|---|
| $\xi$ | 0.4194 | 0.4182 | 0.4175 |
| $\omega$ | 0.4988 | 0.5021 | 0.4982 |
| $x_0^{*}$ | 3434 | 4281 | 1773 |
| $E_0^{*}$ | 9.38e-07 | 6.54e-07 | 1.29e-06 |
| $\lambda$ | 1.5207 | 1.5270 | 1.5161 |
| $d_1$ | 0.7590 | 0.7575 | 0.7561 |
| $d_2$ | 0.0346 | 0.0342 | 0.0342 |
| $d_3$ | 0.0354 | 0.0353 | 0.0352 |
| $\beta$ | 0.5952 | 0.5874 | 0.5863 |
| $a_{100}$ | 0.5784 | 0.6067 | 0.5780 |
| $a_{50}$ (par-12), $a_P^{*}$ (par-13, par-14) | 0.6992 | 0.8405 | 0.8430 |
| $b$ (par-12, par-13), $b_0$ (par-14) | 3.0309 | 1.6078 | 1.0781 |
| $\zeta$ | - | - | 0.0230 |
| $\mu$ | - | 0.2775 | 0.2508 |

The paper reports, in sample on its 186 sieved blasts, a median absolute relative error of $x_P$ of 0.1855, 0.1853 and
0.1833 for the three variants.

## 2. Inputs and where they travel

The arm reads `Blast.meta`, so the corpus contract does not change. The keys are the constant
`blastfrag.fanmodel.FAN_ENERGY_INPUTS`:

| Key | Unit |
|---|---|
| `burden_m`, `spacing_m`, `bench_height_m` | m |
| `joint_spacing_m` | m |
| `joint_orientation_index` | 10 to 40 |
| `powder_factor_above_grade_kg_m3` | kg/m3 |
| `explosive_energy_MJ_kg` | MJ/kg |
| `p_wave_velocity_m_s` | m/s |
| `in_row_delay_ms` | ms |
| `ucs_MPa` | MPa |
| `youngs_modulus_GPa` | GPa |

`energy_factor_above_grade_MJ_m3` is an optional alternative: when present it replaces the product of the powder factor
and the explosive energy, and those two keys are then not required. `youngs_modulus_GPa` falls back to `Blast.E_GPa`
when the key is absent and that value is finite and positive. The corpus's total powder factor `Pf_kg_m3` is never used
in place of the above-grade one.

## 3. When it abstains

The arm never imputes. It abstains, with a reason that names every key concerned, when:

- a required key is missing, `None`, not finite or not positive;
- $J_O$ is outside Lilly's index range, 10 to 40;
- the curve is not finite and strictly increasing in $P$ for the inputs (it never returns a non-monotone curve);
- the $x_{50}$ is outside 0.001 to 3.0 m (the engine's plausibility guard).

On the 97-blast corpus it abstains on every blast and the reason names the missing keys (`tests/test_fan_energy.py`).

## 4. Output

The prediction carries $x_{50}$ and `detail` with `variant`, `Pi`, `fC`, `E_star` and `curve`
(`{"P": [3, ..., 100], "x_m": [...]}`). `FanEnergy2023.distribution(blast)` returns the fan curve itself as a
`SizeDistribution` (sizes $x_P$, passing $P/100$), not a Swebrec fit to it; it returns `None` where the arm abstains.
The variant is a constructor argument (`variant="par-14"` by default; `"par-12"` and `"par-13"` accepted, anything else
raises `ValueError`); the arm's name is `fan-energy-2023` for every variant.

## 5. Parity numbers the tests check

`tests/test_fan_energy.py` checks, from the paper:

- the cooperation function peaks at $\Pi$ between 30 and 40 with a value between 2.0 and 2.15, for each variant (Fig. 12,
  peak about 2.08 near $\Pi=35$);
- $\Pi$ for El Aljibe 2018 ($c_P$ 5564 m/s, $\Delta t$ 25 ms, $S$ 2.6 and 2.7 m) lies between 51.4 and 53.6 (Table 2 prints
  53.5 and 51.5);
- $\alpha(100)=a_{100}$ for every variant and $\alpha(50)=a_{50}$ for par-12, to $10^{-12}$; $\alpha$ is non-increasing in $P$;
- El Aljibe 2018 blast B1 ($B$ 2.6 m, $S$ 2.6 m, $H$ 16.5 m, energy factor 1.434 MJ/m3, $S_J$ 0.79 m, $J_O$ 28.3,
  $\sigma_c$ 171 MPa, $Y$ 75 GPa): par-12 gives $x_{50}=0.221$ m (measured 0.199 m), and over the six blasts of that site
  the mean absolute log error of par-12 is 0.177 (both within 0.001);
- $x_P$ strictly increases in $P$ for all three variants on a grid of 27 combinations of $H$, $S$ and energy each.

The paper prints no $x_{50}$ for par-13 and par-14 on these blasts, so those two are checked only for finiteness.

## 6. Source, licence and limits

Sanchidrian, J.A. and Ouchterlony, F. (2023). Blast-fragmentation prediction derived from the fragment size-energy fan
concept. *Rock Mechanics and Rock Engineering* 56:8869-8889, doi:10.1007/s00603-023-03496-9, CC BY 4.0. Parameters
of Table 3 as printed; nothing is refitted.

- The paper's 186 blasts are not the 97-blast corpus, so `in_sample_corpus` is `False`; they are in sample for the
  paper's fit, which matters for any external site that is among them.
- It needs five inputs the corpus does not print, so it is not in `default_arms()` and no benchmark artifact changes.
- The model is fitted on full-scale sieved blasts; outside the paper's range of burden, spacing, strength and energy it
  is an extrapolation and the guard on $x_{50}$ is the only check the arm adds.
