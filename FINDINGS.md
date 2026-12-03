# Findings

What the data and the model showed while building this project, in the order it was found. Each entry
says what was observed, what it means, and what was done about it.

Data snapshot: Kepler KOI cumulative table from the NASA Exoplanet Archive, downloaded on 3 December 2026
(9,564 KOIs: 2,748 confirmed, 4,839 false positives, 1,977 candidates).

## 1. Averages were misleading; medians told a different story
- **Observed:** the mean planet radius of the CANDIDATE group was 98 Earth radii, which no planet has. Its median was 1.7.
- **Cause:** a small number of extreme values. 103 candidates (5.2%) have an estimated radius above 20 Earth radii.
- **Lesson:** look at medians and at the tails before trusting group averages.

| Disposition | Mean radius | Median radius | Mean depth (ppm) | Median depth (ppm) |
|---|---|---|---|---|
| Confirmed | 2.9 | 2.2 | 1,052 | 449 |
| False positive | 164.8 | 9.0 | 46,584 | 576 |
| Candidate | 98.0 | 1.7 | 1,371 | 242 |

## 2. There are two kinds of false positives
- **Observed:** 41% of false positives have a radius above 20 Earth radii (most likely eclipsing binary stars), against 0.6% of confirmed planets. But the median transit depth of false positives (576 ppm) is close to that of confirmed planets (449 ppm).
- **Meaning:** about half of the false positives are easy to reject on size alone; the rest look like planets in size and depth, and the model has to rely on other signals such as signal-to-noise ratio, impact parameter and transit duration.

## 3. Missing values leaked the label (fixed)
- **Observed:** in the labelled data, 259 rows have no signal-to-noise ratio; 257 of them are false positives. LightGBM handles missing values natively, so it learned "missing data means false positive".
- **Why this is leakage:** the missing values reflect how the catalog was processed, not the physics of the signal. Candidates can have missing values for other reasons. Before the fix, two candidates with no parameters except their period (K08011.01, K07928.01) received a score of 0.000 while NASA's own score for them is 1.0.
- **Fix:** rows with any missing feature are excluded from training and from scoring (260 labelled rows, 258 of them false positives). 104 candidates are reported as `insufficient_data` instead of getting a score, and the API rejects requests with missing features.
- **Effect:** LightGBM's overall metrics barely changed (the affected rows are 3.4% of the data), but for those rows the model's output had been decided entirely by the artifact. The logistic regression baseline improved (cross-validated PR-AUC 0.819 to 0.853).

## 4. Selection bias shows up through signal strength, not size
- **Expected:** confirmed planets are not a random sample. Easier ones were confirmed first, so a model trained on them could favour large planets.
- **Observed:** among candidates of plausible size, the score is not related to radius (Spearman correlation -0.05), but it is clearly related to signal-to-noise ratio (0.49).
- **Meaning:** part of this is legitimate (weak signals are more likely to be noise), part is bias (weak-signal planets are harder to confirm, so they are rare among the training positives). Candidates with weak signals may be ranked too low.

## 5. Weak agreement with NASA's own score, and why
- **Observed:** for the 1,370 candidates that have NASA's `koi_score` (never used in training), the Spearman correlation with our score is 0.32.
- **Hypothesis tested and rejected:** missing data (finding 3) was not the cause; the correlation was 0.33 before the fix.
- **Explanation:** the two methods use different information. NASA's vetting also uses light-curve shape and centroid tests; this model only sees 12 summary parameters.
- **Two disagreements, in opposite directions:**
  - **K00971.01** (NASA 1.0, ours 0.000): estimated radius 133.6 Earth radii and impact parameter 1.263 (a grazing transit). Physically this cannot be a planet of that size, so the model's objection is plausible, although radius estimates for grazing transits are unreliable.
  - **K03936.01** (NASA 0.0, ours 0.994): every summary parameter looks like a planet (radius 3.0, impact 0.40, SNR 43.3). NASA's tests probably found something in the light curve that this model cannot see.
- **Use:** disagreements between the two rankings are a good list of candidates that deserve a second look.

## 6. A column that looks numeric is not a number
- **Observed:** loading the table into SQLite failed with an integer overflow.
- **Cause:** `koi_quarters` is a 32-character string of 0/1 flags (one per Kepler observing quarter). pandas read it as a 32-digit integer, which does not fit in SQLite's 64-bit INTEGER.
- **Why the error was useful:** had the value fit, the leading zeros would have been silently dropped, shifting which flag belongs to which quarter. The column is now read as text.

## 7. Feature importance must be read with care
- **Observed:** planet radius has 28% of LightGBM's total gain, transit depth only 4%, although depth separates the groups strongly in finding 1.
- **Cause:** radius is computed from depth and stellar radius, so the two carry overlapping information and the model uses one of them. Importance shows what the model relied on, not which feature carries the most information.

## 8. The score is a ranking, not a probability
- **Observed:** 48% of the scored candidates (907 of 1,873) get a score below 0.1.
- **Cause:** candidates are not drawn from the same distribution as the training data; many have stayed unconfirmed for years because they are hard cases. The model's probabilities are calibrated for the training population, not for this one.
- **Decision:** the API and the results call it `planet_score` and state that it ranks candidates by similarity to confirmed planets.

## Measurement notes
- Model selection used 5-fold stratified cross-validation on the training split; the held-out test set (20%) was used once, at the end. Test and cross-validation results agree closely.
- The data snapshot matters: the archive updates dispositions as candidates are confirmed or rejected, so results will shift with a newer download.
