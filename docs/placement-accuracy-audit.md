# SignalPlan placement accuracy audit

## Measured tree models and band selection

Run `python -m training.tree_transfer` with the research dependencies to reproduce the comparison and write `logs/tree-transfer.json` and `checkpoints/tree-transfer.pt`. For a saved editor plan run `python -m training.tree_transfer --plan examples/apartment.json`. This offline model ignores transmit power and gain and rejects 6 GHz. The default app checkpoint is unchanged.

| Rule | UV | CampusRSSI | KAU | Combined |
|---|---:|---:|---:|---:|
| Coverage trees without WLAN-ObsNet | 91 | 7 | 7 | 105/208 |
| Coverage trees with WLAN-ObsNet | 107 | 9 | 7 | 123/208 |
| Direct LambdaRank | 79 | 8 | 6 | 93/208 |
| Trees for 2.4 GHz, centroid model otherwise | 112 | 9 | 11 | 132/208 |

LightGBM uses 75 boosting rounds for each threshold and constrains predicted coverage to decline or stay constant with range and obstruction. Each training environment has the same total weight. All 682 observed WLAN-ObsNet links enter the coverage fit. Missing links carry no labels. The ranking fit uses complete surveys only, with 60 rounds and binary relevance for the exact winners. Feng contributes only training grids. For each test environment all its records are excluded from both fits, and only UV training days can enter training. The 5 GHz branch retains the UV ensemble trained outside the test scene. Unknown KAU band uses that same branch for evaluation.

The band rule was selected after seeing the separate results, so 132/208 (63.5%) is exploratory. It got 101/160 unique winners and lost 2.24 coverage score points on average. The 2.4 GHz results are concentrated in the hall and medium office with zero hits in the other two rooms. The resulting checkpoint includes WLAN-ObsNet in its tree fit, so the previous independent WLAN-ObsNet check belongs to the earlier checkpoint only.

## Additional public measurements

Run `python -m training.public_surveys` after exporting the 2D weights. The check uses [WLAN-ObsNet v2](https://doi.org/10.17632/5s2hwchxrs.2) and the first test bed of [Indoor Environment WIFI-RSSI Data Set v2](https://doi.org/10.17632/dh7j28t5kg.2). Results are in `logs/public-surveys.json`. The Mendeley archive URLs end in `/public-api/zip/5s2hwchxrs/download/2` and `/public-api/zip/dh7j28t5kg/download/2`. Store the first archive's nested RAR member `WLAN-Dataset/Full Dataset FInal.csv` as `data/research/obsnet.csv` with its original bytes. The second archive and its publisher file manifest are stored as `data/research/kadir.zip` and `data/research/kadir-files.json`.

WLAN-ObsNet contains 682 measured links from five sites to 302 receiver coordinates. The largest jointly measured group is AP_1 through AP_4 at 117 common points. AP_5 has 18 points with no overlap. No values were filled in. Score the four shared sites using the frozen UV centroid weights, total obstacle count capped at two, and the publisher's average RSS at each link. These are published averages rather than raw scan medians. The model got 7/9 unique winners and the nearest-centre rule got 4/9. Omitting each point in turn and recomputing priorities gave 7/9 to 8/9. These are overlapping checks on one building. Together with the three Feng environments, the saved model matched 24/33 external decisions and 18/27 unique winners. These comparisons do not establish full-grid performance.

Kadir Has University's first trajectory provides 1,220 scans at 54 receiver positions. Each of the four corner sites exceeds both thresholds at every position after median aggregation. It provides no distinguishing placement choices. The second trajectory is archived but has not been scored.

## Full ESPARGOS coverage audit

Run `python -m training.espargos_coverage`. It reads and verifies all four original TFRecords against the recorded publisher MD5s. The 410,732 samples cover one lab. The 64 registrations per recording are shifts and rotations of that lab. Each registration has four receiver priorities and one whole-area case. The measured subset requires at least 20 packets within 36 cm of the cell centre. The installation grid is reconstructed separately from the original enclosing rectangle. This rectangle is an approximation of the lab.

| Recording | Samples | Supported cell occurrences / legal | Decisions with different coverage scores | Sole winners |
|---|---:|---:|---:|---:|
| diagonal2 | 95,744 | 584/1,152 | 60/320 | 0 |
| meanders_ns1 | 50,870 | 464/1,152 | 40/320 | 0 |
| diagonal1 | 89,083 | 584/1,152 | 0/320 | 0 |
| randomwalk1 | 175,035 | 572/1,152 | 20/320 | 0 |

Only 2,204 of 4,608 cell occurrences have support. No registration has support at every legal cell. Applying the app's −67 and −80 thresholds to the median array readings as a sensitivity check leaves 1,160/1,280 cases with identical scores across all supported sites. The remaining 120 have tied winners. This check assumes the raw RSSI scale is usable with the thresholds. It does not establish absolute calibration. Counting any tied winner would give even an arbitrary selection rule at least 90.6% on this subset, so the results cannot substantiate an 80% placement claim.

Separately, on the relative-ranking objective, the four recordings yield 672 distinct model inputs and 268 conflicting groups. A deterministic fixed rule can match at most 908/1,280 (70.94%). This extends the three-recording bound below. Results are in `logs/espargos-coverage.json`.

## Direct CNN and complete-grid evaluation

`python -m training.campus_direct` trains the 11-channel spatial CNN on measured CampusRSSI scores for 24 epochs per fit. Hold out each room before applying the eight rotation and reflection transforms. The full legal mask stays in the input. The loss compares candidate scores interpolated at the measured transmitter positions using legal neighbouring cells only. This uses the available 2.4 GHz label and encodes unavailable power and gain as zero on their normalized channels. The network cannot learn their effects here.

The interpolated first pick matched 0/38 measured choices. Exact grid accuracy is unknown. None of the 38 unconstrained first picks in the held-out rooms coincided with a measured transmitter. The four plans contain 358 legal grid locations and 48 measured transmitter positions. The final refit in `checkpoints/campus-direct.pt` passed a serialization check and returned legal locations through the isolated API in all four rooms. It was not installed as `placement.pt`. See `logs/campus-direct.json`.

For an independent real deployment check, use an editor plan with measured radio settings and a fixed set of receiver points inside its boundary. The following example uses two receivers. Choose coordinates appropriate to the actual plan.

```powershell
python -m training.grid_evaluation plan.json grid.csv --receiver 1 1 --receiver 2 2
python -m training.grid_evaluation plan.json grid.csv --checkpoint checkpoints/campus-direct.pt
```

The first command writes an empty RSSI column for every legal transmitter and receiver combination. Record the same router at each specified metre-grid centre with the same power, band, antenna, height and receiver device. Add repeated rows for additional scans. Use −200 only for an observed nondetection. Restrict the plan to physically eligible installation areas before measurement. Keep each building and its measurements separate from training. The second command runs the actual `/recommend` route in an isolated test client, taking the first prediction and comparing it to all measured optima. The CSV must cover every legal cell at every listed receiver. The tool checks completeness and geometry. Independent provenance and building separation still require verification. One case provides a hit or miss, not a population accuracy estimate.

## External check on an apartment, office and university floor

Run `python -m training.feng_transfer` after exporting the 2D model. The experiment uses [Feng, Nguyen and Luo's WiFi RTT RSS release](https://doi.org/10.5281/zenodo.11558192) and [pinned source files](https://github.com/Fx386483710/WiFi-RTT-RSS-dataset/tree/9becfa1b7614706630c70413af97d04297547adf/dataset). Their [RTT fingerprinting paper](https://doi.org/10.1080/17489725.2023.2239748) discusses the measurement method. Under `data/research/rtt-github` the six CSV files are named `rtt-{scene}-test.csv` for testing and `rtt-office.csv`, `rtt-apartment.csv`, `rtt-building-train.csv` for training. The evaluator verifies SHA-256 hashes, 120 samples per location and disjoint training and test coordinates.

The AP table lacks explicit IDs. Use grid spacings 0.455 m, 0.48 m and 0.6 m for office, apartment and building respectively. At training points only, compare each AP's median round-trip range with Euclidean distance to every candidate, dropping missing medians of 100,000 mm. All 20 columns correlate most strongly with the listed site in the same position. Mean correlations were 0.898, 0.907 and 0.985 respectively. This is empirical support for the mapping. The office CSV uses 28 training and 9 test positions, differing from the README's sample counts.

The saved 2D UV model took the published visibility labels as zero or one obstruction and assumed transmitters face the receiver centroid. Neither timing nor local RSSI entered its scores. Test points use median RSSI and the usual whole-area and occupied 3×3 priority zones. The frequency and power settings are unverified. The large floor exceeds the editor's 16 m limit.

| Site | Test points | Candidates | Model hits | Nearest to centroid |
|---|---:|---:|---:|---:|
| Office | 9 | 3 | 6/6 | 6/6 |
| Apartment | 29 | 4 | 4/8 | 1/8 |
| University floor | 159 | 13 | 7/10 | 6/10 |

Overall 17/24 (70.8%). All office decisions had the same two tied winners. The model matched 11/18 unique winners. Treating all obstructed links as severely blocked yielded 16/24. Removing visibility entirely yielded 12/24. The external check is separate from the 208 cases and does not evaluate every possible location.

For a subsequent adaptation test, run `python -m training.feng_adaptation`. It uses only the three training CSVs for a regularized update of the UV fit on each original fold. The CampusRSSI material branch is unchanged. The unchanged 2D reference achieved 128/208. Progressively weaker regularization gave 126, 118 and 115 hits. No updated model was promoted. Results are in `logs/feng-transfer.json` and `logs/feng-adaptation.json`.

## Wall materials and antenna direction

Run `python -m training.material_transfer` and `python -m training.facing_transfer`. These experiments retain the 208 original decisions, all candidate sites and the measured utility. Predictions receive no readings from the target environment. They compare several hypotheses on previously inspected data. The resulting scores are exploratory.

| Model | CampusRSSI | UVIndoorLoc | KAU | Combined | Mean score lost out of 100 |
|---|---:|---:|---:|---:|---:|
| Geometry baseline | 3/38 | 110/156 | 11/14 | 124/208 | 2.22 |
| Transmitter facing receiver centroid | 3/38 | 112/156 | 11/14 | 126/208 | 2.20 |
| Centroid with material model and detailed obstacles | 8/38 | 112/156 | 11/14 | 131/208 | 2.24 |
| Centroid with 2D coordinates and material model using walls only | 5/38 | 112/156 | 11/14 | 128/208 | 2.26 |

CampusRSSI supplies wall descriptions for its 2.4 GHz rooms. Each room is held out from fitting two monotone logistic models on the other three rooms, weighting them equally. Range, log range and total crossing loss in brick-wall equivalents enter each model. Relative material losses come from SignalPlan's existing constants. For the detailed version, the wooden lounge partition gets half weight and manually traced concrete columns count once per intersecting path. These are assumptions. The walls-only fit omits columns and counts the wood at full weight. Five of its hits come from one office. No local surveys enter either fit.

UVIndoorLoc supplies obstruction classes and measured endpoint heights. The 2D version drops height but still uses the published obstruction classes. The UV weights are trained on the other scenarios. KAU uses the UV model with approximate wall crossings because it lacks both reliable band labels and material data. Centroid direction uses the evaluated receiver coordinates with no knowledge of measured signal strengths. No actual antenna headings enter test predictions.

The saved `checkpoints/material-facing.pt` contains the 2D weights refitted on all four CampusRSSI rooms and the UV training grids. It is available through `backend.link_model.transfer_prediction` for offline experiments at 2.4 or 5 GHz. It has no power or gain conditioning, no 6 GHz weights and no independent full-grid verification. The app default is unchanged. Logs are in `logs/material-transfer.json` and `logs/facing-transfer.json`.

## Local survey calibration (additional input required)

Run `python -m training.local_calibration` to generate `logs/local-calibration.json`. This experiment preserves the same 208 priority decisions and candidate sets. The CampusRSSI evaluation labels change because the first half of each receiver's records is reserved for calibration and only the second half is scored. The halves follow file order and do not establish independence across days. Geometry alone matches 125/208 on this split. The original drawing-only benchmark remains 124/208.

| Maximum calibration points per survey | All target locations | Locations excluded from calibration |
|---|---:|---:|
| 8 | 110/208 | 106/208 |
| 24 | 145/208 | 139/208 |
| 64 | 136/208 | 143/208 |
| 256 | 150/208 | 137/208 |
| 512 | 153/208 | 141/208 |
| All available | 157/208 | No CampusRSSI locations left |

The full survey uses UVIndoorLoc's separate training grid for the same phone and APs (26–60 positions, 112/156 exact matches), CampusRSSI's first scan halves at all 764–1,109 points per room (34/38), and geometry alone for KAU (11/14). KAU has no independent calibration traces. Only 110/160 decisions with unique winners were correct. No survey-derived result is a pass for an unfamiliar building. These experiments were compared after inspecting the evaluation sets.

Smaller surveys start at the position closest to the centroid and add the farthest point from the current sample, using only coordinates. The spatial holdout reserves at least one CampusRSSI receiver near each occupied zone's centre and excludes sampled positions from both whole-area and priority scores. The two columns therefore differ in target points and sample selection. Every selected point requires a measurement of every candidate. Repeated scans of the same point enter as one median per site. At matching coordinates the calibrated model uses observed threshold indicators, otherwise it interpolates them with Gaussian weights and tapers toward geometry with distance from the nearest observation.

To use this method, include an optional `calibration` object in `POST /experimental/rank-sites`. Each row of `points` contains one unique [x,y] pair in the same metre coordinates as the receivers. Each matching row of `levels` contains median RSSI in dBm in the order of `sites`. Use −200 only for an actual nondetection. Use the same radio settings, sites and device as in the planned deployment. When calibration is supplied, heading features are disabled. This endpoint ranks supplied sites only.

## What tuning can recover

Run `python -m training.radio_ceiling` for a hindsight diagnostic on the 208 measured decisions. For each UV scenario, refit the radio table using only the other scenarios' designated training grids. For the two external sources, fit on the UV training grids. Give the selector access to the answers and let it choose any band and any allowed sum of transmit power and gain for each distinct priority layout. The choice must stay fixed across repetitions with the same inputs. This deliberately unrealistic advantage bounds what setting selection can achieve with these fits.

| Selection allowed | Exact hits out of 208 |
|---|---:|
| One integer setting across all cases | 124 |
| One integer setting per environment | 143 |
| One integer setting per layout | 153 |
| One continuous setting per layout, including tied predictions | 153 |

Scores are linear between adjacent integer sums because the API interpolates probabilities before applying the weighted coverage objective. The audit intersects all pairwise score inequalities on each interval. It counts any candidate that could tie for first, including intermediate candidates absent from both endpoints. The per-layout bound includes 123/156 UV, 17/38 CampusRSSI and 13/14 KAU. The pass mark is 156/208. This bound only covers the fitted threshold models, the given candidate sets and fixed geometry inputs. It does not limit other features, models or additional physical measurements. Results are in `logs/radio-ceiling.json`.

## Repeatability and winner probability

Run `python -m training.winner_probability`. On UVIndoorLoc, take the first measured optimum as the prediction on the other day for the same phone. It wins 121/156 times (77.6%). Comparing different phones on the same day gives 180/312 (57.7%). Counting any intersection between the two sets of winners gives 134/156 and 222/312 respectively. Pairs are evaluated in both directions and share measurements. These figures describe agreement and cannot establish the causal effect of a particular phone.

The experiment also tests selecting the most likely winner using a normal approximation for each candidate's coverage utility. Its variance accounts for nested signal thresholds at a receiver, assumes independence across receivers and ignores correlations across transmitters. Numerical integration gives 123/208 exact matches, or 121/208 when averaging winning probabilities over phone-specific fits. The original expected-coverage ranking gives 124/208. The experimental app keeps that ranking. Results are in `logs/winner-probability.json`.

## Radio-conditioned experiments

Run `python -m training.radio_transfer` for the ordered logistic models and `python -m training.threshold_transfer` for threshold-specific models. Both keep the 208-case protocol below. Results are written to `logs/radio-transfer.json` and `logs/threshold-transfer.json`. No measured site from the test environment enters its fit.

| Model | CampusRSSI | UVIndoorLoc | KAU | Combined |
|---|---:|---:|---:|---:|
| Pooled ordered logistic | 3 | 105 | 8 | 116/208 |
| Separate ordered logistic per band | 2 | 109 | 8 | 119/208 |
| UV threshold ensemble | 6 | 110 | 8 | 124/208 |
| UV threshold ensemble trained without angles | 6 | 109 | 8 | 123/208 |
| Local logit slope adjustment | 5 | 110 | 8 | 123/208 |

The UV raw files report 5180 MHz where usable frequency information exists. CampusRSSI documents 2.4 GHz. KAU does not identify frequencies, so both of its groups receive the same mean of 2.4 and 5 GHz probability estimates. This differs from the original geometry model, which has no band adjustment. The comparison confounds radio type, receiver type, and environment. There is no measured 6 GHz evaluation here.

The optional `POST /experimental/plan?radio=true` uses `checkpoints/threshold-placement.pt`, refitted on the UV training grids. For each of three bands and 31 integer sums of power and gain, move the two thresholds by the negative of `(tx_power - 20) + (gain - 3) - 20 log10(frequency / 5)` in dB. Fit the phone ensemble to binary outcomes from measured RSSI medians at those thresholds. The reference is an editor assumption. The source radios' absolute power and gain are unverified. No synthetic measurements were added.

For each band, anchor probabilities at 23 dBm combined power and gain, enforce monotonicity away from that anchor per link, then interpolate for fractional sums. Evaluation uses the anchor. An API smoke test on a 14 × 11 m two-wall plan at 15 dBm and 3 dBi selected (8.5, 6.5), (9.5, 6.5) and (10.5, 6.5) m at 2.4, 5 and 6 GHz respectively. This checks sensitivity only. Validating the offset requires repeated measured placements under controlled changes of power, antenna and frequency.

## Cross-dataset first-choice comparison

Run `python -m training.direct_transfer` with the three archives described below. Results are saved in `logs/direct-transfer.json`. Each test case includes every mapped candidate in its room or scenario. The model gets no signal readings from that test environment. CampusRSSI and KAU each use all measurements in the held-out room or floor for evaluation. For UV only the other scenarios' designated training grids may enter training. The geometry baseline uses the UV coefficient ensemble with both heading features disabled. UV still supplies 3D distances and obstruction classes. The two other datasets use 2D distances and traced partitions.

| First-choice model | CampusRSSI | UVIndoorLoc | KAU | Combined | Mean score lost |
|---|---:|---:|---:|---:|---:|
| Geometry | 3/38 | 110/156 | 11/14 | 124/208 (59.6%) | 2.22 points |
| Direct ranking | 4/38 | 77/156 | 8/14 | 89/208 (42.8%) | 7.92 points |
| Adjusted geometry | 4/38 | 85/156 | 6/14 | 95/208 (45.7%) | 6.87 points |
| Direct ranking trained only on other datasets | 1/38 | 79/156 | 8/14 | 88/208 (42.3%) | 9.32 points |

Direct ranking trains a regularized conditional logit model on the measured winners, splitting target weight equally across ties. Each training environment has equal weight. The adjusted variant adds the learned correction to 30 times the geometry score. Its training offsets exclude both the outer test scene and each example's own scene. The geometry model remains the strongest of these four.

The 208 cases include 71 distinct priority layouts from eight environments. UV contributes six readings per layout across phones and days, KAU contributes two radio groups, and CampusRSSI contributes one aggregate. This pooled percentage weights decisions, not buildings. In 14 UV layouts and one KAU layout no single choice wins every repetition. Even choosing with hindsight, a single fixed answer per layout could match at most 174/208. This is a diagnostic upper bound given those groupings. It says nothing about accuracy at previously unmeasured grid cells or changes in transmit power and gain.

## Geometry transfer and independent test days

The [UVIndoorLoc-RTT&RSSI release](https://zenodo.org/records/20051265) covers three settings, three phones and 20 candidate AP placements. Place the publisher's measurement ZIP at `data/research/uvindoor.zip`. Run `python -m training.link_placement` with the project and research dependencies installed. It saves the combined fit in `checkpoints/link-placement.pt` and the held-out predictions in `logs/link-placement.json`. The publisher trained no router-placement model here. The task below uses SignalPlan's own objective.

Each outer fold fits two logistic regressions for each phone on the other two scenarios' designated training points, then averages the three coefficient matrices. The features are distance, log distance, obstruction category and the cosines of the two endpoint angles relative to the link. Aggregate repeated readings by receiver, phone and day. The -200 missing marker counts as below the two thresholds, so a majority of missing observations is penalized. One absent S24U training trace at S03P020 was omitted. All official test locations are present.

Compare all instrumented AP locations per scenario using the 50/30/20 coverage score, whole-area and nonempty 3×3 priority zones. Receiver positions, orientation, height and obstruction labels come from the release. Some sites exceed the editor's 16 m domain. No test-day RSSI is needed as a feature.

| Check | Exact hits | Unique-winner hits |
|---|---:|---:|
| Day 1 | 59/78 | 45/63 |
| Day 2 | 58/78 | 39/55 |
| Both days | 117/156 | 84/118 |
| Closest to receiver centroid | 74/156 | 50/118 |
| Additional held-out scene training-grid points | 46/78 | 34/66 |
| CampusRSSI with approximate obstructions and unknown orientation | 3/38 | 3/28 |

The 75% result is exploratory. Phone-specific regressions gave 109/156, a joint fit 112/156, and averaging probabilities 106/156. The coefficient average was selected after viewing these results. The same geometry recurs across phones and days, with 26 distinct zone/scenario combinations. The exported model is refitted on all training scenes. A fresh evaluation is needed before promoting this model.

The experimental `POST /experimental/rank-sites` endpoint accepts pre-screened legal candidate locations in `sites`, intended user locations in `receivers`, and a receiver-by-site matrix in `obstruction` (0 clear, 1 partial, 2 blocked). Both coordinate lists contain [x, y, z, heading] in metres and degrees measured from positive x toward positive y. An optional boolean `priority` list flags important receivers. The model assumes the source radio configuration and scores supplied candidate locations only.

## Effect of additional ESPARGOS samples

Run `python -m training.route_transfer` and then add `--extra randomwalk1`. The additional [DaRUS measurement file](https://darus.uni-stuttgart.de/api/access/datafile/301219) contains 175,035 observations. This offline diagnostic uses query trajectory coordinates, but holds out all signal strengths of the evaluated route. It interpolates local readings on other trajectories at every query position, then reconstructs the original rankings. Both position and position-plus-motion obtained 404/960 with the original training routes and 412/960 with the extra data. Neither result demonstrates transfer to new floor plans.

## Identical inputs with contradictory targets

Run `python -m training.input_ceiling` to reconstruct all 960 cases from the three MD5-verified original recordings. Group by the exact bytes of the 11-channel raster and the full legal mask. For each group, count how many times each cell is an optimum, including ties within 0.000001. A deterministic fixed predictor can pick only one cell per group. Summing the largest count in each group gives an upper bound even if the predictor could inspect every label.

| Inputs | Distinct groups | Conflicting groups | Maximum first-choice hits |
|---|---:|---:|---:|
| Current V6 inputs | 564 | 216 | 704/960 (73.33%) |
| Plus absolute lab coordinates of candidates and priority receiver index | 600 | 208 | 716/960 (74.58%) |
| Plus per-candidate sampling counts instead | 960 | 0 | 960/960 (memorization only) |

Passing takes 720 hits. The first bound applies to one fixed predictor responding to the existing V6 inputs. Different models trained for different held-out folds can give different answers for identical inputs. These bounds do not limit that combined statistic. Sample counts can fingerprint a recording and are unavailable when drawing a new floor plan. They are unsuitable as a shortcut to passing.

## Independent real indoor data

Run `python -m training.campus` using the local archive `data/research/campus-rssi.zip` from [Yoon et al., CampusRSSI](https://github.com/jinyi-yoon/CampusRSSI/tree/ebec1ee0c5662d95f37d073101cedbd82b57f568). Archive SHA-256 is pinned in the script. There are 608,223 rows before removing 32 invalid coordinates in the high-obstruction office. The 3,848 remaining distinct receiver locations span a hall, lounge and two offices. Use the 12 lounge coordinate rows matching the 12 AP columns and floor-plan IDs 0–11 despite the README count of 11. Wall segments are approximate manual traces. Individual radios can differ. This tests available measured AP sites, not arbitrary unmeasured installations.

Evaluate each site across the entire room and each nonempty priority zone in a 3×3 partition. Use SignalPlan's 50/30/20 coverage objective at −67 and −80 dBm. No relative ESPARGOS ranks enter this test. Every measurement point has equal weight after aggregation. The first/last halves follow file order within each point, without assuming separate campaigns.

| Method | Exact first choices | Among cases with a unique winner |
|---|---:|---:|
| Train distance and wall model on three other rooms | 4/38 | 4/28 |
| Nearest site to receiver centroid | 0/38 | 0/28 |
| Predict later readings from earlier same-site readings | 35/38 | 25/28 |
| Pool cross-fitted maps before ranking | 32/38 | 22/28 |
| Hold out full spatial blocks for each decision, all five folds | 101/190 | 46/111 |

The pooled spatial estimate uses survey evidence elsewhere in the room including points that serve as targets in other folds. Each individual spatial test instead ranks sites using only the other four folds. The 1.5 m blocks are assigned by (column + 2 × row) modulo 5. Strong repeated-site results cannot establish accuracy for unfamiliar layouts. Results are in `logs/campus-evaluation.json`.

Run `python -m training.relocated_ap` for the [SIT relocation archive](https://doi.org/10.5281/zenodo.20411480). All 1,027 raw readings are ordered subsequences of the compiled 1,060 readings by setup. Dropping every ambiguous deletion leaves 44 common supported receivers for four repeated positions. Empty-to-occupied comparison returns 45/45, but the same AP site 18 wins all 45 decisions. This cannot demonstrate generalization. The test uses receiver IDs and ignores unverified metric registration.

## Survey-assisted comparison

The survey method requires observations at each candidate. The position split puts all rows at an identical XY coordinate on the same side. Both halves contain nearby points from the same route. The evaluation fixes candidate availability from the entire route, scores ties at the maximum as correct and counts missing candidate support as a miss. The 960 augmented cases share observations. These are retrospective checks with correlated examples.

| Input and held-out reference | First-choice matches |
|---|---:|
| Alternating distinct positions within each recording | 780/960 (81.25%) |
| Reversed position split | 784/960 (81.67%) |
| Alternate 10 cm checkerboard blocks | 564/960 (58.75%) |
| First half of distinct positions at each candidate predicting second half | 344/960 (35.83%) |
| Medians from the two other surveys predicting a held-out route | 436/960 (45.42%) |

The first two rows estimate repeatability when coverage is densely interleaved. The temporal check also changes where the robot sampled. For cross-route transfer the estimator uses the nearest 20 training observations if a candidate has fewer than 20 inside its disk. The measured test labels follow the original benchmark. The original 75% pass threshold remains unmet.

An additional Gaussian spatial interpolation check on the [Feng et al. data](https://zenodo.org/records/11558192) selected a strongest existing access point at 22/29 apartment and 7/9 office test coordinates (29/38, 76.3%). The corresponding fixed-AP baseline was 11/38. This uses the supplied train/test split, median RSS per coordinate, a Gaussian width of one source grid unit and -110 for an entirely missing signal. It evaluates receiver coverage among existing APs. It cannot validate relocating a router.

Run `python -m training.audit_surveys` from the project root. It reads the three local position/RSSI caches or parses the original recordings if the caches are missing. The saved V6 checkpoints are required for the in-sample checks. The analysis uses no new training.

## What the reported percentage measures

The 960 cases come from three trajectories, four rotations, sixteen translations and five priorities. Grouping by the unordered set of actual candidate coordinates rounded to 0.00001 m and the receiver priority gives 150 distinct combinations. They share positions, measurements and a room. Treating 960 as independent trials would overstate precision.

The three files contain 235,697 readings. Within recordings there are 14,340, 7,316 and 13,433 distinct XY positions respectively. The model sees no household diversity in these measurements. The [publisher](https://espargos.net/datasets/data/espargos-0001/) describes a moving transmitter and four fixed arrays with line of sight. Each array contributes a median over eight antennas. All 32 antennas supply signal readings at just four receiver sites.

In training/diagonal2.py, a candidate requires 20 observations within 36 cm. The label combines mean receiver rank (50%), priority rank (30%) and weakest rank (20%). These are project choices. The publisher provides no winning placement labels. Removing a candidate can change other candidates' ranks. In 544/960 cases the second-best score is within 0.05 of the winner. This score difference has no direct conversion to dBm or throughput.

## Repeatability experiment

Take four rotations and four half-metre grid alignments, restrict every survey to the same 6–9 supported candidates per alignment, and recompute the target. Each of the 80 alignment/priority cases yields three survey pairs. Any shared maximum counts as agreement.

| Diagnostic | Result |
|---|---:|
| Random halves within each recording, seed 42 | 225/240 agree |
| Different recordings, common sites | 85/240 agree |
| Best possible single choice per common case with all three labels visible | 148/240 correct |
| Restricted to candidates with at least three common 10 cm bins, original medians | 91/240 pairs agree |
| Same restricted sites, equal weighting of common bin medians | 64/240 pairs agree |

The 61.7% hindsight result applies only to a rule forced to choose one site across the three recordings on this common grid. The original benchmark uses different masks and therefore different inputs. Its upper bound is unknown. The matched-bin trial uses 261 shared bins. It changes aggregation and loses samples, so it cannot isolate a physical cause. Random halves share nearby readings and are a repeatability check only.

## Learning and generalization

| Rule or model | First-choice matches on 960 cases |
|---|---:|
| Uniform random, expected including ties | 12.4% |
| Nearest to candidate centroid | 296 (30.8%) |
| V3 with known lab coordinates, held-out recording | 448 (46.7%) |
| V6 original, held-out recording | 370 (38.5%) |
| V6 seed 307, held-out recording | 363 (37.8%) |
| V6 original final checkpoint, familiar recordings | 515 (53.6%) |
| V6 seed 307 final checkpoint, familiar recordings | 560 (58.3%) |

The last two checks use checkpoints fitted on all three recordings. The held-out runs fit on two. These gaps are consistent with sensitivity to the survey and training set size. They cannot isolate overfitting. V3 has access to precise survey registration. V6 receives a 32×32 raster, a constructed rectangular boundary, no measured wall structure, and an availability mask derived from the robot path. That mask has a different meaning in the app, where it represents legal installation sites.

The simulated objective in training/data.py counts area above -67 and -80 dBm. The measured objective ranks relative readings at four sites. The app also expects walls, power, gain and band variation that these recordings cannot validate. The [ICASSP indoor propagation challenge](https://indoorradiomapchallenge.github.io/) explains why construction materials and antenna patterns matter. Its benchmark uses ray tracing.

## Decision before another run

1. Preserve the existing exact-match metric and 75% pass threshold. Report score loss versus the best location alongside it. Evaluate the centre rule on every split.
2. Collect repeated measurements at identical router sites using fixed receiver points throughout multiple real rooms. Record actual walls, frequency, antenna orientation, transmit settings and calibrated signal or throughput. Compare repeat winners before training.
3. Use the same coverage objective and physical eligibility mask in training and deployment. Hold out entire buildings before augmentation, with an untouched final test. See [Roberts et al. on structured cross-validation](https://doi.org/10.1111/ecog.02881).
4. Compare measured-only and simulation-initialized models with the same architecture and splits. Compare checkpoint choices using equal optimizer steps. V6 transfers an epoch count selected on one survey to fits with two or three times as many examples per epoch. This changes the number of updates and is a confounder.

## Measured coverage follow-up

The ESPARGOS raster audit (`python -m training.input_ceiling`) found 564 different inputs in 960 cases. In 216 groups, identical inputs require conflicting choices. Even a perfect lookup table for one fixed model gets at most 704/960 (73.3%). This bound does not apply to different models fitted for different folds.

On [UVIndoorLoc](https://doi.org/10.5281/zenodo.20051265), run `python -m training.validate_links`. Within each outer split the two remaining scenarios select a pooling method by taking turns as validation data. Only the designated training grid participates in selection. The selected models match 117/156 official test choices (75.0%), including 84/118 with a unique best site (71.2%). The 156 decisions reuse 26 layouts of priorities across phones and days. Zeroing the two angle features yields 109/156, and zeroing obstruction as well yields 76/156. On the alternative receiver grid in each held-out scenario the result is 46/78. Model development has already used aggregate results on this dataset.

### Independent transfer protocol

For [Coverage@CS-KAU](https://doi.org/10.5281/zenodo.22681162) use the frozen UV ensemble, floor four, all mapped operating sites per band, median received levels per point, equal receiver weights and the existing whole-area and occupied 3×3 priority zones. Score each band separately. Treat absent detections as below both thresholds only for identifiable operating radios. Estimate obstructions from the plan, zero unknown headings and report the centre baseline and unique winners. No local fitting. These installed radios can differ in hardware and power, so this is a transfer diagnostic.

### Transfer results and protocol limitation

Run `python -m training.kau_transfer` with Bouzar et al.'s `Measurements.zip` at `data/research/zenodo-coverage/Measurements.zip` and the saved UV checkpoint. The release has no frequency column. Instead of claiming band identification, group radio addresses by the first 11 hexadecimal digits of the mapped base address and split suffixes 0–7 and 8–f. All 13 sites have detections in both groups. Use all 60 Wi-Fi points, including the lab and open space. Coordinates and approximate partitions were transcribed from Measurement_Map.pdf and WiFi_AP_Locations.pdf, page 2 of the latter.

The two groups have 5/7 and 6/7 exact matches (11/14, 78.6%). All winners were unique. The groups share seven priority layouts. The centre rule gets 0/14 and ignoring walls gets 2/14. Pooling the radio IDs yields 6/7. Assigning every missing link −79 dBm as a sensitivity check gives 12/14. Perturbing each site by up to half a metre on each axis in 100 seeded trials gives 9–11 hits with a mean of 10.2/14 (72.9%). These checks add no independent test examples.

The editor's **Try experimental geometry AI** button calls `POST /experimental/plan`. It uses the same 2D model with legal metre-grid sites, a 32×32 indoor receiver sample and optional priority polygon. The tests on measured buildings cover only installed sites and measured receiver points. They do not establish accuracy across every possible grid location. Materials, radio settings, antenna angles and elevation are unavailable to this model. The default recommendation path remains unchanged.

### Receiver density and calibration sensitivity

Run `python -m training.spatial_regression` and `python -m training.density_transfer` for the optional prior-survey experiment. UV uses the same phone on a separate training grid. CampusRSSI uses early readings at 512 locations per room and late readings only at other locations. KAU has no prior survey and uses geometry. The model needs readings from each candidate transmitter where calibration is used.

Ridge regression matched 139/208 and spatial residual correction matched 136/208. After inspecting these results, we chose smooth signal thresholds when median nearest survey distance was at most 0.5 m and the existing calibrated geometry blend elsewhere. This matched 156/208 on the centre-start farthest-first split, including 103/152 unique winners. Changing only the CampusRSSI sampling start gave 140–155 hits in 20 runs. Random subsets gave 140–152 in another 20. The UV and KAU cases stay fixed. These repeated splits reuse buildings and are not independent validation. No model was promoted.

### Relocated router transfer

The [SIT release](https://zenodo.org/records/20411480) provides 20 setups at 16 locations in one building. Run `python -m training.sit_transfer` with the original tree checkpoint and the pinned local raster export. The raw file lacks explicit receiver IDs. Assuming receiver ID order within each setup, earliest and latest subsequence matches agree on 1,002 of 1,027 readings. We exclude ambiguous matches and compiled-only values. This is inferred alignment. The office/corridor boundary is approximated with one partition. Channel changes and the two occupancy conditions limit interpretation.

The frozen tree matched 6/16 cases and 3/8 unique winners. We restrict scoring to the 44 empty and 46 occupied receiver points with readings for every candidate in their condition. The two conditions share a floor plan.

Run `python -m training.sit_training` to add all 1,002 aligned links as one training environment. On the four held-out CampusRSSI rooms, pooled training changed from 9/38 to 8/38. Training on 2.4 GHz only changed from 8/38 to 7/38. Both variants increased average coverage score loss. The original checkpoint remains unchanged.

### Can pooled surveys verify full-grid placement?

Run `python -m training.grid_support` against the four existing ESPARGOS caches. Pooling 410,732 observations in the same lab is a coverage diagnostic only. At four grid offsets, 7/20, 9/20, 9/16 and 12/16 legal cells have at least 20 measurements within 0.36 m. Even reducing the minimum to one point adds no cells. Every supported site clears the strong-signal cutoff for all four receivers after pooling. All 20 priority decisions tie across supported sites. Offsets reuse the same lab.

On the reconstructed CampusRSSI plans, 0/358 legal grid centres coincide with measured transmitters and only 18 are within 0.36 m. Neither source establishes full-grid first-choice accuracy. A separate measured survey with known radio settings and links from each legal site to common receivers is needed for direct evaluation via `training.grid_evaluation`.
