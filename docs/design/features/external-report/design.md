# Design: the report of every benchmark arm on the fines-counted external sites

## Why

The 32 fines-counted external blasts print their hole diameter (`meta["absolute"]["hole_diameter_mm"]`), but the
package found a diameter only by site name in `SITE_GEOMETRY`, so every arm that needs one refused them and the
imputed anchor replaced a known diameter by the corpus mean (issue #64). The product that answers planners with
these arms has to say how they did at these five quarries, and it computes no score itself, so the engine does.

## What

- **One diameter rule** (`blastfrag/geometry.py`, `blast_diameter`): the registry's value where the site has one,
  else the finite positive value the blast prints, else none. The registry comes first, so no corpus or Granite-NE
  number moves. The resolution is per blast, never per site.
- **A training site of the imputed anchor** weighs one: its one diameter where the blasts agree, exp of the mean
  `ln D` where they differ.
- **`external_report()`** (`blastfrag/external.py`, schema `blastfrag.external/v1`): each arm of `default_arms()`
  except the controls `null` and `oracle` is fitted once on the corpus and asked twice, with the printed diameters
  (`printed`) and without them (`withheld`). The `withheld` case lists only the arms whose rows differ.
- **Calibration**: for the arms whose `predict` accepts `revealed` and answer at least one blast, every choice of
  k = 0, 1, 2, 3 blasts of a site is revealed and the rest are scored; nothing is drawn at random.
- **The null** is the geometric mean of the corpus sizes, as in `sieved_report()`, because the score is a log error.

## Limits

The scores describe; they test nothing. Five sites do not establish why the offset at four of them arises.
