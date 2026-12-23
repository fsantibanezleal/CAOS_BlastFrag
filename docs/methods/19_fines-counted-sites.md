# The fines-counted external sites and the report of the two published sieve-fitted models

The package ships 32 blasts of five external sites whose fragment size was **counted**, not estimated: the whole or a
part of the muckpile was sieved, or a sieved or mass-balanced fraction below 120 mm was combined with image analysis
above it (`blastfrag/data/fines_counted_sites.csv`, loader `load_fines_counted_sites()`). They carry the absolute
pattern, the rock, the delay and the energy that [the size-energy fan model (2023)](17_fan-energy-model.md) and
[xP-frag](18_xp-frag-model.md) read from `Blast.meta`, so these are the rows those two arms can be scored on, and the
function `sieved_report()` (`blastfrag/sieved.py`) does the scoring and returns one JSON-ready document. Nothing is
fitted here and neither model is reimplemented: every number in the report is the output of the arm class
(`FanEnergy2023`, `XpFrag2017`).

The data and the models travel in one package on purpose. A model and the rows it is scored on must not drift apart,
and the product that shows the scores reads them from the report, not from its own copy.

---

## 1. The five sites

| Site | Where, rock | Blasts | Measurement | Source |
|---|---|---|---|---|
| Barap (`Barap`) | quarry, Sweden; granitic gneiss | 7 (`BA1` to `BA7`) | whole muckpile sieved | Ouchterlony, Sanchidrian and Moser 2017, doi:10.1007/s00603-016-1094-x, Tables 7 and 28 |
| Vandle (`Vandle`) | quarry, Sweden; granite | 4 (`VA1-L`, `VA1-H`, `VA2-H`, `VA2-L`) | a quarter of each pile sieved | same paper, Tables 8 and 29 |
| Langasen (`Langasen`) | quarry, Sweden; granodiorite | 4 (`LA1-N`, `LA1-H`, `LA2-H`, `LA2-N`) | in-pit sorting with laboratory sieving of the fines | same paper, Tables 9 and 30 |
| El Aljibe 2018 (`ElAljibe2018`) | quarry, Spain; mylonite | 6 (`EA18-B1` to `EA18-B6`) | belt-scale mass balance below 120 mm with image analysis above | Segarra et al. 2018, doi:10.1007/s00603-018-1470-9, Tables 1 and 3 |
| El Aljibe 2022 (`ElAljibe2022`) | the same quarry, one-row blasts | 11 (`EA22-B1`, `EA22-B2`, `EA22-B4` to `EA22-B12`) | mobile screen and laboratory sieving below 120 mm with image analysis above | Sanchidrian et al. 2022, doi:10.1007/s00603-022-02856-1, Tables 1 and 7 |

All five articles are CC BY 4.0. The numeric values are experimental facts reused with citation. `EA22-B3` is not
shipped: the rows used carry no measured size for it. The rock, delay and energy of the three Swedish sites come from
Sanchidrian and Ouchterlony 2017 (doi:10.1007/s00603-016-1131-9, Tables 3 and 4), and those of the two El Aljibe sites
from Sanchidrian and Ouchterlony 2023 (doi:10.1007/s00603-023-03496-9, Table 2).

### The excluded site

Zhenjiang (Wang and Zhu 2020, doi:10.11660/slfdxb.20200110, five sieved blasts) is **not shipped**: its source prints
no licence line. Its absence is recorded in the file header and in the report's top-level `excluded` list.

---

## 2. What the loader guarantees

- **Blank is blank.** A value the source does not print stays an empty cell and becomes an **absent** `meta` key, never
  0, never a site default and never a corpus value. The arm then abstains and names the key.
- **Every derived value names its rule.** `meta["derived"]` maps a field to `rule (source)`; the `derived` cell of the file
  holds the same pairs. A value that comes from another paper than the row's own is named there too.
- **Stemming.** Where no stemming is printed or derived (Vandle, El Aljibe 2022), `T_over_B` is the median of the 97
  corpus blasts and `meta["imputed"] == ["T_over_B"]`. The two arms never read it.
- **The block size `XB_m`** is the printed in-situ block size where there is one (El Aljibe 2022: 2.74 m for `B1` to `B6`,
  1.84 m for `B7` to `B12`), otherwise the mean joint spacing of the site.
- **A pinned file.** `FINES_COUNTED_DIGEST` is the SHA-256 of every cell of the canonical rows (numbers at six decimals,
  blanks and rule texts as they are). Loading a changed file raises `ContractViolation`. Unlike the corpus digest it
  covers the rock, delay and energy columns, because a changed delay moves a score without moving a ratio.
- `meta["in_fit"]` says, per arm, whether the arm's authors fitted it on the site (section 4).

---

## 3. The derivation rules

Each rule is in the file; this is the list.

| Field | Site | Rule |
|---|---|---|
| `T_m` | Barap | hole depth minus charge length (Table 7) |
| `T_m` | Langasen | the printed average uncharged length (Table 9) |
| `T_m` | El Aljibe 2018 | the uncharged length of 2.5 m stated in the text (Segarra 2018, p2177) |
| `H_m` | Vandle | hole depth minus subdrilling (Table 8) |
| `H_m` | Langasen | round volume divided by the number of holes times burden times spacing (Table 9) |
| `joint_orientation_index` | Barap, Langasen | 40 times the printed normalised index 0.5 (the 2017 paper prints $j_o=J_O/40$) |
| `joint_orientation_index` | Vandle | 40 times the printed normalised index 0.75 |
| `joint_spacing_m` | Langasen | the geometric middle of the printed range 0.75 to 4.5 m, 1.837 m |
| `joint_spacing_m` | El Aljibe 2022 | the geometric middle of the range 0.53 to 0.96 m of the 2023 paper, 0.7133 m (the per-blast value is not printed) |
| `XB_m` | Barap, Vandle, Langasen, El Aljibe 2018 | the mean joint spacing of the site |
| `explosive_energy_MJ_kg` | El Aljibe 2018 | the printed energy factor above grade divided by the printed mass factor above grade (Table 1); it reproduces the per-blast energy printed in Table 9 of the 2022 article |
| `hole_inclination_deg` | Vandle | 10 degrees, printed in the text of the Vandle section for the normal round of the quarry, applied to the four test rounds (expanded or shrunken variants of it) |
| `in_row_delay_ms` | El Aljibe 2018 | 25 ms as printed for these blasts in Table 2 of the 2023 paper |
| `E_GPa`, `ucs_MPa`, `p_wave_velocity_m_s`, `joint_spacing_m`, `joint_orientation_index` | El Aljibe 2018 | the value of the 2022 El Aljibe blasts, printed in Table 2 of the 2023 paper, whose footnote says these were not measured for the 2018 blasts (the index is a value rotated 90 degrees) |

Values left blank because the source does not print them: the Barap hole inclination and explosive energy (Table 4 prints
1.27 to 3.20 MJ/kg for decoupled and coupled charges, not per round), the Langasen in-row delay (Table 4 prints 5 to
25 ms, not per round) and inclination, the Vandle and Langasen above-grade powder factor, and the Barap and Vandle
energy factor above grade.

Two readings of the sources are worth stating. The text of Segarra 2018 (p2179) prints an in-row delay of 17 ms for the
El Aljibe 2018 blasts, while Table 2 of the 2023 paper, which fits the model, prints 25 ms; the file carries 25 ms and
names the difference in the rule. The text of the Langasen section (p764) describes Nonel initiation with two holes per
25 ms delay for these rounds, which is not a per-hole in-row delay, so the cell stays blank.

---

## 4. The fit flags and what an in-fit score can show

The size-energy fan model (2023) was fitted on 186 blasts that include all five sites (2023 paper, Table 2 and section
4), so `in_fit["fan-energy-2023"]` is true on every row. xP-frag was fitted on 169 blasts that include Barap, Vandle and
Langasen and not El Aljibe (2017 paper, Table 1), so `in_fit["xp-frag-2017"]` is false only on the two El Aljibe sites.

A score on a site a model was fitted on is a **reference**: it shows how close the published model, as the package
implements it, comes to blasts its authors had in their fit (about 0.18 to 0.22 in absolute log error at El Aljibe 2018
for the size-energy fan model, so even in fit the models are not exact). It does not show that the model transfers to a
new mine. Only the xP-frag rows at El Aljibe are a test the
model had not seen; the size-energy fan model has no out-of-fit site among these five.

---

## 5. The report

`sieved_report(corpus=None, external=None)` returns a document with `schema` `blastfrag.sieved/v1`:

- `sites`: per site `site`, `n`, `doi`, `licence`, `measurement` and `derived` (the union of its rules);
- `excluded`: the fines-counted sites not shipped, each with `site`, `doi` and `reason` (Zhenjiang);
- `arms`: four blocks, in order `fan-energy-2023` `par-12`, `par-13`, `par-14` and `xp-frag-2017` (`variant` null), each with
  `source`, `doi`, `licence`, `fitted_on`, `inputs`, `corpus` (`n`, `predicted`, `abstained`, `missing_inputs`: the key to the
  count of corpus blasts missing it) and `sites` (per site `in_fit`, `n`, `predicted`, `mean_log_error`, `mae_log` and the
  per-blast rows `blast_id`, `x50_measured_m`, `x50_predicted_m`, `log_error`, `reason`);
- `null`: the corpus-mean size and its error per site;
- `fixtures`: ten cases for a port of the models to check itself against, each with its inputs, `x50` and the size curve:
  xP-frag on the sample blast of the 2017 paper's Table 9 at 0 and at 30 ms, and every arm and variant on `EA18-B1` and
  `EA22-B8`.

The log error of a prediction is $\ln(\hat{x}_{50}/x_{50})$: positive means the model predicts too coarse. A blast the arm
abstains on has `x50_predicted_m` and `log_error` null and the arm's reason; a site where an arm predicts nothing has
`predicted` 0 and null errors. The report is deterministic and every float in it is finite or null.

### The numbers

From a run of `sieved_report()`. **Corpus coverage:** all four arms predict 0 of the 97 corpus blasts. The corpus carries
the Young modulus through `Blast.E_GPa` and none of the other inputs, so `missing_inputs` names the other ten keys of the
size-energy fan model (burden, spacing, bench height, joint spacing, joint orientation, the above-grade powder factor, the
explosive energy, the P-wave velocity, the delay, the compressive strength) and the other eleven of xP-frag (the total
powder factor in place of the above-grade one, and the hole inclination), each for 97 of 97.

**External sites.** Blasts predicted of the blasts in the site, then mean log error and absolute log error (MAE) over the
predicted blasts; a dash is an abstention on every blast of the site. The null is the corpus mean of $\ln x_{50}$, a
size of 0.2516 m.

| Site | in fit (fan, xP-frag) | fan `par-12` | fan `par-13` | fan `par-14` | xP-frag | null |
|---|---|---|---|---|---|---|
| Barap | yes, yes | - | - | - | - | -0.671, 0.671 |
| Vandle | yes, yes | - | - | - | 4 of 4: 0.259, 0.259 | 0.402, 0.402 |
| Langasen | yes, yes | - | - | - | - | 0.581, 0.581 |
| El Aljibe 2018 | yes, no | 6 of 6: 0.177, 0.177 | 6 of 6: 0.223, 0.223 | 6 of 6: 0.204, 0.204 | 6 of 6: -0.115, 0.118 | 0.307, 0.307 |
| El Aljibe 2022 | yes, no | 11 of 11: 0.273, 0.293 | 11 of 11: 0.320, 0.326 | 11 of 11: 0.301, 0.313 | 11 of 11: 0.420, 0.432 | 0.520, 0.541 |

Each cell is the mean log error, then the MAE. What it shows:

- The fan model abstains on every Swedish blast, naming `powder_factor_above_grade_kg_m3`: those sources print the total
  powder factor only, and the model reads the factor above grade; the report does not substitute one for the other.
- xP-frag reads the total factor, and answers Vandle (the one Swedish site with a printed delay, energy and inclination).
  It abstains on Barap and Langasen for the missing inclination and energy, and the delay at Langasen.
- On the two El Aljibe sites, where xP-frag is out of its fit, it is 0.118 (2018) and 0.432 (2022) in MAE; it predicts the
  2018 blasts slightly fine and the 2022 blasts coarse. The corpus-mean null is 0.307 and 0.541 there, so xP-frag beats the
  null at both, by a wide margin at the first and a narrow one at the second.
- The size-energy fan model is in fit on both sites, and its three variants differ by under 0.05 in MAE.

The corpus-fitted arms are not scored by this report, which is about the two published models and the null;
[the external report](20_external-report.md) scores them on these sites.

---

## 6. Limits

- The arms read the energy as printed: Barap used decoupled and coupled emulsion and Kemix charges whose energy per
  round is not printed, so no Barap row has an explosive energy and the arms abstain on it rather than assume one.
- Vandle's inclination is the text's value for the normal round applied to the test rounds, the one place where a
  printed value of the site stands in for the four rounds; the rule says so.
- El Aljibe 2018's rock values are those of the 2022 blasts (not measured in 2018), so its two sites share one rock
  description.
- Thirty-two blasts at five sites, two of them (Barap and Langasen) without a prediction from either model and a third
  (Vandle) with one from xP-frag only, is evidence of the arms' behaviour and of their abstentions, not of the models'
  accuracy at a new mine.
