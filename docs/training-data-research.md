# SignalPlan: project audit and training-data research

Research date: 2026-12-17. Scope: the active project in `E:\SignalPlan`.

## Decision

The 2 GB requirement is met locally. The diagonal2 file and its specification passed MD5 verification. The remaining ESPARGOS measurement files have not been downloaded.

### Offline diagonal2 experiment

Adapted from Florian Euchner and Stephan ten Brink, [ESPARGOS-0001](https://doi.org/10.18419/DARUS-4352), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Place the raw file in `data/` and its specification at `data/research/large-source-metadata/espargos-0001-spec.json`. Run `python -m training.diagonal2 prepare` then `python -m training.diagonal2 train`.

All 95,744 records were parsed. Each receiver array contributes the median of eight antenna RSSI values. A candidate requires 20 or more records within 36 cm of the cell centre. Median readings per candidate are ranked separately for each array. The score weights average rank at 50%, priority rank at 30% and weakest rank at 20%. Whole-room priority uses average rank.

Four rotations, 16 translations and five priority choices produce 320 cases with 7–12 measured candidates each. These share one lab at 2.462 GHz. The rectangle bounds the survey, walls are omitted, and unknown power and gain channels are zeroed. The 20-epoch experiment has no independent building validation or calibrated dBm targets. Its checkpoint `checkpoints/diagonal2-128.pt` is separate from the app's home placement model.

## Large datasets verified after the 2 GB requirement

Sizes below use decimal GB (1 GB = 1,000,000,000 bytes), not the binary GiB sometimes displayed as GB by repositories. Exact bytes, file URLs, checksums where published and acquisition status are stored in `dataset-manifest.json` under `large_dataset_candidates`.

| Dataset | Verified download size | Data origin | Appropriate role |
|---|---:|---|---|
| [ESPARGOS-0001](https://espargos.net/datasets/data/espargos-0001/) | **23.945 GB** total; diagonal1 **2.695 GB**, diagonal2 **2.897 GB** individually | Real measured indoor Wi-Fi | Large measured propagation/position dataset; four arrays, a tracked moving transmitter, RSSI/CSI, geometry reference. First measured acquisition candidate. |
| [ESPARGOS-0005](https://espargos.net/datasets/data/espargos-0005/) | **61.264 GB** total; individual files from about 0.82 to 10.32 GB | Real measured indoor Wi-Fi | More measurements and globally synchronized arrays; calibration/validation and later richer propagation work. |
| [CAEZ-WIFI-OFFICE-2WEEKS](https://iip.ethz.ch/datasets/caez.html) | **10.733 GB** `.tar.zst` | Real measured indoor Wi-Fi CSI | Two-room geometry, tracked positions and temporal robustness; absolute-power calibration still needed. |
| [Qualcomm Wi3R](https://www.qualcomm.com/developer/software/wireless-indoor-simulations-dataset/downloads) | **2.929 GB** ZIP | Simulated | 5,000 small three-room layouts; strong geometry diversity, but 3.5 GHz does not match current bands. |
| [Qualcomm WiPTR](https://www.qualcomm.com/developer/software/wireless-indoor-simulations-dataset/downloads) | **3.577 GB** ZIP | Simulated | 12,000 varied layouts; geometry/teacher research after scale and frequency adaptation. |
| [DeepFIRP V2](https://zenodo.org/records/8092621) | **2.505 GB** `.7z` | Simulated 5 GHz | Indoor radio/cell maps and floor plans; 20 × 20 m scenes and multi-AP cases require adaptation. |
| [Automated WLAN design V3](https://zenodo.org/records/10564913) | **4.333 GB** `.rar` | Algorithm-generated 5 GHz designs | Floor plans, user distributions and AP coordinates; investigate single-AP cases, exact optimization objective and dataset overlap. |

ESPARGOS metadata were retrieved from the [DaRUS 0001 record](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-4352) and [0005 record](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-4754): public TFRecord files with MD5s and CC BY 4.0. Small publisher `spec.json` files were downloaded and hash-verified. They describe position, time, per-antenna RSSI and complex CSI; the official parser shapes CSI as `[4,2,4,117]`, RSSI as `[4,2,4]`, and transmitter XYZ as `[3]`. Nominal carrier is 2.462 GHz. This is real measurement data, but 0001 is line-of-sight in one lab and 0005 is also a lab setting. Their tens of GB must not be reported as tens of GB of diverse house-placement labels. Geometry/material recovery, absolute RSSI conventions, hardware/gain treatment and the candidate-label adapter remain necessary.

CAEZ and Qualcomm archive sizes were checked with HTTP HEAD responses; these are download lengths, not extraction sizes. Full disk requirements remain unknown until archive indexes are inspected. DeepFIRP and WLAN-design lengths and archive MD5s were checked against Zenodo API metadata. The older DeepFIRP V1 archive is 4.355 GB; it is a different version from V2's 2.505 GB. Do not combine versions or possibly related design datasets across train/test without auditing shared floor plans. V3's Zenodo metadata reports MIT; DeepFIRP's license was not established by the inspected API metadata.

**Recommended measured starting file:** `espargos-0001-diagonal2.tfrecords`, 2,896,926,208 bytes, 95,744 position-tagged records according to the publisher. It exceeds both 2 GB and 2 GiB without downloading the complete collection. It is a source-inspection/calibration starting point, not a ready-made 256-cell placement target set. For the eventual placement study, combine measured calibration evidence with substantially more independent layouts and preserve the source/modeled-label distinction. The raw-byte threshold is now met by verified candidate sources, not by padding small files.

## Original compatibility decision

Real measured data exists and three useful dataset families have been downloaded and inspected. **None currently provides a verified, complete training set for this exact placement CNN.** Use the measured sources first to validate geometry, calibrate propagation and evaluate restricted candidate sets. Then create placement labels with explicit provenance. Do not present simulated, interpolated or teacher-generated values as measured ground truth.

Keep the existing direct-placement output. A separate propagation teacher is a possible offline tool for producing better labels; it does not require replacing `/recommend` with a live search.

Prepared deliverables:

- `docs/dataset-manifest.json`: source URLs, licenses, download checksums, roles and compatibility gaps.
- `scripts/inspect_training_sources.py`: repeatable inspection and standardized observation tables; never trains a model.
- `data/research/inspection/summary.json`: observed file counts, coordinate ranges and unresolved issues.
- Local raw archives, spreadsheets, CSVs and three inspection tables under `data/research/`.

The inspection tables deliberately have `training_ready=False` and are not trainer-compatible NPZ files. No checkpoint, placement-label dataset or training run was produced. Raw data and generated datasets are recursively ignored by Git.

## 1. What the active application actually does

The source of truth is `backend/model.py`, `backend/placement.py`, `backend/main.py`, `backend/simulation.py`, all three training modules, the tests, frontend page/styles/configuration, setup/start/stop scripts and example JSONs. The archived source was inventoried separately. The older point-RSSI design is superseded by the direct-placement design; neither an old PDF status paragraph nor archived code describes the current implementation reliably.

The active system is one floor, one router, local CPU inference. Next.js/React/TypeScript renders SVG geometry, a Canvas heatmap and GSAP animation. FastAPI provides:

| Route | Input | Output / actual calculation |
|---|---|---|
| `GET /health` | None | Whether a trained checkpoint loaded; active parameter count |
| `POST /recommend` | Geometry, radio settings, priority and exclusions; no proposed router needed | One CNN forward pass, constraint filtering and up to three router coordinates |
| `POST /optimize` | Same plan | Separate brute-force search using the simple physics baseline |
| `POST /predict` | Plan plus a selected router | Physics RSSI grid, coverage, dead-zone share, priority coverage, mean RSSI and composite score |

Even after training, the visible dBm heatmap and before/after coverage are **physics estimates**. The placement CNN does not predict that heatmap. It predicts neither throughput nor internet speed, interference, a confidence percentage, wall detections or multiple-router layouts.

The editor accepts JSON and an image backdrop for manual tracing. The image is not automatically converted into walls or fed to an image recognition model. Materials must be supplied. JSON supports arbitrary priority/exclusion polygons; the current UI offers a sample priority region and rectangular exclusions. Changes clear previous suggestions; a new recommendation still requires pressing the button.

### External request contract

| Field | Required content / limits in current backend |
|---|---|
| `width`, `height` | Physical metres; each greater than 1 and at most 16 (UI minimum is 2) |
| `boundary` | 3-50 coordinate pairs, in metres from the top-left origin; indoor area at least 1 m² |
| `walls` | Up to 100 segments: `a`, `b`, material and thickness |
| Wall material | `concrete`, `brick`, `glass`, `wood` |
| Wall thickness | 0.02-1 m; doorway represented by a gap |
| `frequency` | Exactly 2.4, 5 or 6 GHz in the current API |
| `tx_power` | 10-30 dBm; keep conducted power distinct from EIRP |
| `gain` | 0-10 dBi; scalar horizontal gain assumption |
| `priority` | Empty or a polygon with 3-30 vertices |
| `excluded` | Up to 32 polygons, each with 3-30 vertices |
| `router` | Optional for placement; required for the physics heatmap |
| `size` | Physics receiver grid only, 8-64; does not change CNN resolution |

Coordinates must be finite and within the declared bounding rectangle. Current validation does not fully check polygon simplicity, holes or walls against the actual indoor polygon. Exclusions forbid installation; they do not remove people/receiver locations from the coverage objective. Router clearance is `max(0.18 m, wall_thickness/2)`.

### Exact neural input

`x`: float32, shape `[N, 11, 32, 32]`. It covers a fixed **16 × 16 m** canvas at 0.5 m spacing. Smaller plans occupy their real physical size and are padded; they are not stretched.

| Channel | Encoding |
|---|---|
| 0 | Indoor boundary occupancy |
| 1-4 | Concrete, brick, glass, wood wall masks, in that order |
| 5 | Maximum wall thickness at the pixel, in metres |
| 6 | Legal installation mask, expanded from 16 × 16 to 32 × 32 |
| 7 | Priority area clipped to indoors; whole indoor area when no priority supplied |
| 8 | Constant `(tx_power - 10) / 20` |
| 9 | Constant `(frequency - 2.4) / 3.6` |
| 10 | Constant `gain / 10` |

Wall rasterization uses at least 0.36 m distance from the segment centreline. Thin walls are therefore visually broadened in the network input. Final legality still uses original geometry. Antenna height, receiver hardware, furniture, occupancy and direction-dependent radiation patterns are absent from the representation. Unknown source materials cannot be silently assigned to brick.

### Exact neural and API output

Architecture: three stride-2 3 × 3 convolutions, `11→24→48→64`, ReLU, flatten 1,024 features, dense width 128 or 360, ReLU, then 256 linear outputs. Parameter counts are 204,752 and 501,944 respectively.

`logits`: float32 `[N, 256]`. For flattened cell `i`, row `r=i//16`, column `c=i%16`, installation coordinates are `(c+0.5, r+0.5)` metres. Thus the candidate lattice has 1 m spacing and the model does not output an arbitrary continuous coordinate. The decoder removes invalid positions and returns at most three choices, each at least 2 m from earlier choices.

Response shape illustration, not a trained prediction:

```json
{
  "results": [{"router": [7.5, 4.5], "cell": 71}],
  "source": "Placement CNN",
  "candidates": 100,
  "seconds": 0.01
}
```

The API does not return logits or a calibrated quality/confidence value. Without `checkpoints/placement.pt`, an otherwise valid AI request returns 503 and the UI disables AI placement.

## 2. Current training and labels

`training/data.py` makes random, synthetic 8-16 m rectangular or L-shaped homes, segmented axis-aligned walls with doorway gaps, and random radio/priority/exclusion settings. The main recipe is 160/20/20 train/validation/test homes × 12 cases, producing 1,920/240/240 cases. Pilot: 8/1/1 homes × 6 cases. Every variant of one generated home stays in one split.

Files are `data/{pilot,study}/{train,validation,test}.npz`. Required training keys:

| Array | Shape / dtype | Meaning |
|---|---|---|
| `x` | `[N,11,32,32]` float32 | Encoded plan and radio inputs |
| `mask` | `[N,256]` bool | Physically permitted candidate locations |
| `target` | `[N,256]` float32 | Reference placement utility for every permitted cell |
| `version` | Scalar string | `placement-11x32-v1` |
| `physics`, `centre`, `home` | Per-case baseline arrays, centre-cell index, group ID | Needed by current evaluation |

The teacher evaluates candidates on a shared indoor receiver grid. Its baseline subtracts a one-metre frequency loss, `25 log10(max(distance,1))`, and material penalties: concrete 18, brick 10, glass 3, wood 5 dB. The richer synthetic reference adds crossed-thickness/frequency and extra-wall penalties. These are code assumptions, not empirical constants established by the new datasets.

Utility is `0.5 × whole-home fraction ≥ -67 dBm + 0.3 × priority fraction ≥ -67 dBm + 0.2 × whole-home fraction ≥ -80 dBm`. If no priority exists, the first coverage fraction effectively gets weight 0.8. Scores range 0-1 and can tie or saturate.

Training uses a masked softmax of reference utility at temperature 0.03, cross-entropy, AdamW at 0.001, batches of 8 and up to 20 epochs, stopping after three stale validation epochs. It saves best validation-regret weights. Power and gain are separate channels but enter the present teacher only through their sum; the current teacher cannot establish independent power-vs-antenna-pattern effects.

## 3. Measured dataset shortlist

These are actual measurements. Download byte counts and checksums are in the manifest; counts marked "observed" below were computed from local source files.

### A. SIT / Jožef Stefan Institute: point clouds plus relocated-AP RSSI

[Dataset record](https://zenodo.org/records/20411480) · [peer-reviewed description](https://pmc.ncbi.nlm.nih.gov/articles/PMC13279763/).

Published description: 20 setups, 53 receiver points, 2.4 GHz, fixed 20 dBm, office/corridor geometry and occupied/empty conditions. HDF5, raw CSV and PLY geometry; CC BY 4.0. The approximately 10.8 MB archive was downloaded and its publisher MD5 verified.

Observed: 16 distinct AP point IDs; compiled array `[20,28,30]`; 1,060 nonzero cells versus 1,027 raw CSV records. Raw channel fields contain 2417, 2457 and 2462 MHz. The three PLY headers/spans differ substantially; some raw extents contain extreme outliers. Verify units separately for each file and register to the RSSI raster before extracting walls. The combined PLY has colour fields despite descriptions of XYZ-only files. Preserve the exact release and hashes because README citation/version links differ.

**Role:** strongest relocated-transmitter lead; calibration and restricted-candidate validation after raw/compiled reconciliation. Full scene exceeds the current canvas. Material labels, thickness, gain and provenance for extra compiled values remain unresolved. Not cleared for placement training.

### B. Feng et al.: WiFi RTT/RSS office and apartment

[Dataset record](https://zenodo.org/records/11558192) · [author repository](https://github.com/Fx386483710/WiFi-RTT-RSS-dataset).

CC BY 4.0 in Zenodo metadata. Four small author CSVs and the AP coordinate table were downloaded; source revision and file hashes are recorded. Raw files contain 4,440 office rows across 37 receiver positions, and 13,200 apartment rows across 110 positions, with repeated RSS/RTT readings. Office columns identify AP1/AP6/AP7; apartment columns AP2/AP3/AP4/AP5. The coordinate table lists ordered scene coordinates without those explicit mappings. It needs verification rather than positional guessing.

Observed office train/test counts are 3,360/1,080, differing from README counts. Apartment coordinate spans are 18 × 12 source units despite a nominal 7.7 × 9.4 m description. `-200` marks nondetection, not a physical RSSI of -200 dBm; 329 apartment RSS readings have this sentinel. Official receiver train/test positions are disjoint in the inspected files, but share buildings.

**Role:** measured repeated-observation calibration and spatial validation. Verify scale, wall layout, band, power, gain, AP identity and whether all APs are inside the target boundary. Keep original receiver splits; do not claim unseen-building validation.

### C. High-density 5 GHz IEEE 802.11ac heatmaps

[Mendeley Data V1](https://data.mendeley.com/datasets/6x9xnbn6yr/1), DOI `10.17632/6x9xnbn6yr.1`; published 2026-11-23, CC BY 4.0.

Two spreadsheets and README were downloaded; SHA-256 matches publisher metadata. Observed valid rows: 812 for AP1, 816 for AP2, with 810 common receiver coordinates. Fields provide AP/receiver positions, distance and RSS. Both receiver sets span 31.2 × 18.5 m. The source describes 5 GHz and 80 MHz bandwidth.

**Role:** dense measured 5 GHz propagation calibration and two-existing-AP comparison on shared points. Only two APs do not establish optimal placement over 256 cells; hardware/power differences can confound comparison. No verified machine-readable wall map, power or gain was found in the downloaded documents. A source analysis-code download failed its expected hash and was rejected; only inspected data were used. Do not shrink the building to fit the model or reuse the source's -65 dBm objective without explicitly changing this project's thresholds.

### D. Coverage@CS-KAU

[Dataset record](https://zenodo.org/records/22681162) · [Scientific Data paper](https://www.nature.com/articles/s41597-026-08929-y).

Measured Wi-Fi alongside cellular and UWB; the deposit supplies floor maps, AP-location maps and measurements. Zenodo reports CC BY 4.0. The 5.23 MB auxiliary archive was downloaded and MD5-verified; it contains a one-page measurement map and three-page AP map. The 312 MB measurement archive was not downloaded.

**Role:** secondary real-building validation source. APs on multiple floors and sparse Wi-Fi survey coverage do not match the single-floor placement task directly. Restrict to verified same-floor APs and common receiver support; obtain actual band/power/gain and metric registration before use. No measured-data readiness claim is made from inspecting the maps alone.

### E. ETH Zurich CAEZ-WIFI

[Official datasets and license](https://iip.ethz.ch/datasets/caez.html).

Real CSI, position logs and testbed metadata. OFFICE-2WEEKS covers approximately 10 × 8 m with 115,716 and 98,170 samples across two campaigns; the L-shaped dataset is another small indoor geometry. The custom license permits use and modification with attribution but prohibits redistribution of original data. No bulk files were downloaded.

**Role:** optional robust propagation/temporal validation research. CSI amplitudes require receive-gain and radio calibration to derive absolute received power; they cannot simply replace RSSI labels. Moving-UE-to-fixed-sniffer links are not automatically downlink-router coverage. Verify antenna reciprocity, orientation, heights, frequency and transmitter settings before any role reversal.

### Other measured leads and rejected shortcuts

| Source | Assessment |
|---|---|
| [UCI 2.4 GHz Indoor Channel Measurements](https://archive.ics.uci.edu/dataset/480/2%2B4%2Bghz%2Bindoor%2Bchannel%2Bmeasurements) | Real VNA S21 measurements in four environments, 7,840 instances, floor-plan PDFs, CC BY 4.0. Useful propagation reference; complex S21 needs calibrated conversion, not a direct RSSI or placement label. Small receiver patches and few transmitter configurations limit placement supervision. No bulk download. |
| [NeRF²](https://github.com/XPengZhao/NeRF2) | BLE RSSI, MIMO CSI and RFID collections are separate tasks. BLE is not Wi-Fi; frequency overlap alone does not make their radio/hardware labels interchangeable. Not a priority for this CNN. |
| [UJIIndoorLoc](https://archive.ics.uci.edu/dataset/310/ujiindoorloc) | Real location fingerprints, but the standard release's target is receiver location, without the verified transmitter/geometry/radio pairing needed here. 520 AP columns are not 520 optimal-router examples. |
| [Long-term Wi-Fi dataset](https://zenodo.org/records/6928554) | Useful for drift, with millions of repeated scans; repetition does not create new floor plans or counterfactual AP placements. Lower priority than sources with known AP geometry. |
| [U6G-WISE lead](https://doi.org/10.57760/sciencedb.01a31) | A [research-lab catalogue](https://github.com/SJTU-WirelessAI-Lab/Low-Altitude-Dataset) lists measured upper-6-GHz multimodal indoor CSI. The primary dataset page was inaccessible during this review. Exact band, power, units, license and download contents remain unverified here. Research lead only; not evidence that the app's 6 GHz mode has measured training coverage. |
| [Wi-Fi 7 tri-band measurement paper](https://www.mdpi.com/2079-9292/15/11/2324) | Real 2.4/5/6 GHz experiments, but data availability points to article-contained results rather than a reusable dense placement dataset. Useful physical cross-check, not sufficient training data. |

## 4. Useful simulated datasets, clearly separated

| Source | Why it matters / mismatch |
|---|---|
| [Qualcomm WiInSim: Wi3R/WiPTR](https://www.qualcomm.com/developer/software/wireless-indoor-simulations-dataset) | 5,000 small three-room scenes and 12,000 more diverse scenes; geometry and Tx/Rx channel data. Ray tracing, not real measurements. Wi3R fits the canvas size better; WiPTR includes larger buildings. |
| [Official WiInSim loader](https://github.com/Qualcomm-AI-research/WiInSim) and [paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/70596d70542c51c8d9b4e423f4bf2736-Paper-Conference.pdf) | The reported simulated frequency is 3.5 GHz, not one of this API's supported bands. Selected Tx positions are sparse. Code BSD licensing must not be assumed to license separately downloaded datasets. Check dataset distribution terms before bulk use. Potential geometry/pretraining/teacher resource, not direct multi-band measured supervision. |
| [Indoor Radio Map Dataset / ICASSP 2025](https://indoorradiomapchallenge.github.io/dataset.html) | Indoor ray-traced pathloss with material-dependent inputs and directional patterns. The [organizers' paper](https://api.repository.cam.ac.uk/server/api/core/bitstreams/c041c8c0-0db9-472f-9e5a-0d59f39d3bc5/content) describes 868 MHz, 1.8 GHz and 3.5 GHz. None matches the current API bands. Directional antennas and electromagnetic coefficient maps cannot be encoded faithfully by one scalar gain plus four material channels. DataPort access failed; Google Drive alternatives exist. Confirm exact release/license rather than treating challenge accessibility as permission. |
| [3DiRM3200](https://github.com/lighttime2023/3DiRM3200) | Indoor synthetic radio-map resource with height-dependent data. Candidate for further geometry/teacher investigation; actual archive, units, frequency and dataset rights not audited here. No training-ready recommendation. |
| [RadioMapSeer](https://radiomapseer.github.io/) | Primarily urban outdoor simulated radio maps. Building footprints are not indoor room/wall plans. Not the main dataset for this project. |

There is no verified measured dataset in this review that jointly covers varied homes, complete wall material/thickness labels, many movable Wi-Fi AP candidates, and controlled sweeps across **2.4/5/6 GHz × 10-30 dBm × 0-10 dBi**.

## 5. Required adaptation before real-data training

1. **Recover a valid physical scene.** Verify source coordinate units, origin, axis direction, AP ID mapping, wall positions, materials, thickness and radio settings. Missing values remain unknown. Current `Plan` cannot represent unknown gain/material; extend versioned encoding with missingness or exclude unsupported records. Do not fill unknowns with UI defaults.
2. **Respect physical size.** Never resize a 31 m building to 16 m; that changes propagation distances. Either extend the model canvas/output with a new version and retrain, or use independently meaningful small indoor subscenes. Crops must keep the correct geometry along every evaluated Tx-Rx path, all participating APs, and the intended receiver support. Cropping changes the coverage task.
3. **Separate legal from observed candidates.** A new `install_mask` denotes physical legality; a distinct `label_mask` denotes candidates with trustworthy targets. An unmeasured legal position is unknown, not zero-quality and not forbidden. Current loss/evaluator use one mask and cannot correctly represent that distinction. Partial-candidate ranking trains comparisons among measured candidates only; it does not justify ranking all other cells at inference.
4. **Handle off-grid transmitters.** Real AP coordinates rarely fall at half-integer cell centres. Do not silently snap and claim observations at the snapped point. Options include a candidate-conditioned training head, explicitly weighted soft assignment with a displacement bound and error analysis, or label generation at the exact output lattice using a separately validated teacher. Each needs a new dataset/checkpoint contract.
5. **Use equivalent receiver support.** Compare candidate utilities on the same indoor samples and priorities. Sparse measured-point fractions are not whole-floor area percentages. Use area/quadrature weights only when geometry and sample support justify them. Repeated readings are measurement repeats, not additional homes. Handle nondetection using recorded sensitivity/censoring; distinguish missing, nondetected, interpolated and simulated observations.
6. **Keep radio claims supported.** Preserve exact channel MHz, band, conducted power/EIRP, Tx/Rx antenna properties, heights and hardware. The current scalar gain cannot encode directional patterns. Fixed-power measurements cannot identify the response to a complete power/gain sweep. A deterministic RSSI offset or frequency correction is modeled augmentation, not new measured data. Do not label 3.5 GHz examples as 5 GHz.
7. **Split by original building before processing.** Keep all APs, repeats, crops, bands and augmentations of a building together. Source receiver train/test splits answer a different question. Fit geometry corrections, calibration and teachers on training/development buildings only. A teacher built from test-site measurements cannot support an unseen-building claim on that site. The present measured selection covers too few independent sites for a persuasive generalization study on its own.
8. **Freeze evaluation and provenance.** Record source/version/license/hash, geometry transform, label origin, receiver/candidate masks, thresholds, group IDs and teacher/checkpoint version. Select model size, temperature and settings on development data before examining final held-out results.

### Suggested intermediate record

Store plans separately from link observations. A link record should include:

```text
dataset_id, release, source_hash, license, building_id, floor_id, session_id,
source_split, ap_id, tx_x_m, tx_y_m, tx_z_m, rx_x_m, rx_y_m, rx_z_m,
frequency_mhz, band_ghz, tx_power_dbm, power_definition, tx_gain_dbi,
receiver_device, receiver_gain_dbi, antenna_orientation,
rssi_dbm, detected, sensitivity_dbm, repeats, timestamp,
coordinate_transform_id, geometry_verified, observation_origin
```

Use nulls for unavailable metadata, not plausible-looking defaults. Add separate placement-case records for objective settings, exact candidate coordinates, utility, `install_mask`, `label_mask` and per-label origin. The existing inspection CSVs preserve source coordinates/raster indices and unknowns rather than pretending this complete contract has been recovered.

## 6. Training-readiness audit

| Finding | Consequence / next work |
|---|---|
| Trainer reads only fixed `pilot`/`study` NPZ paths | No external real-data loader or calibration stage exists yet. Build a versioned adapter after resolving source issues. |
| `mask` conflates legal locations and known labels | Add independent supervision support and evaluation rules before sparse measured training. |
| Small, axis-aligned synthetic home family | Expand geometry diversity, room counts, materials, rotations, wall thickness, constraints and hard/tied cases. Keep variants grouped. |
| Frequency/power/gain are present, but real sweeps missing | Perform band-specific held-out tests and radio ablations; report unsupported regions instead of inferring coverage from channel presence. |
| Dataset validation checks only version and nonempty masks | Before external NPZ use, validate shapes/dtypes/finiteness, bounds, label provenance, group overlap, candidate support, all-tie rates and wall/exclusion legality. |
| No optimizer-state resume, experiment ledger or automatic best-size selection | Add reproducibility/resume metadata before long studies. Current reruns can overwrite same-named experiment files. |
| Evaluation is explicitly simulation-only | It reports regret, best-of-three, centre/physics regret and timings; it does not implement measured evaluation, dB error, coverage-gain reporting, uncertainty, tie rates or full end-to-end latency. |
| Checkpoint version covers architecture, not a complete data/label recipe | Store source groups, preprocessing, normalization, thresholds, labels and model-selection history with future weights. |
| Visible heatmap remains the simple baseline | Better learned placement does not automatically improve displayed RSSI. Evaluate these components separately. |
| Previous Git rule ignored only top-level NPZ files | Added `data/**` so raw archives, nested NPZs and inspection outputs remain local, per `NOTES.md`. |

The current six core pytest tests passed during this review. They validate shape, parameter count, basic geometry/physics, masking, radio channels and route behavior; they do not demonstrate learned accuracy or data suitability. The new inspector passed a changed-source rejection check and checks for preserved unknown metadata, nondetection counts, compiled-label provenance and unready status across every output row. All 12 pinned local inputs passed integrity checks. No UI changes were made and no browser/visual acceptance is claimed.

## 7. Recommended sequence

**First: clear the measured-source issues.** Start with SIT raw/HDF5 reconciliation and office-only geometric registration, RTT AP-ID/scale recovery, and 5 GHz wall/radio metadata. Treat Coverage@CS-KAU as a secondary acquisition candidate. Do not spend time downloading many unrelated fingerprint archives.

**Second: build measured propagation baselines.** On approved development scenes, evaluate calibrated distance/wall models against actual RSSI on spatially held-out regions. Keep occupancy/device/session effects explicit. Do not fit and evaluate on the same points. If data remain insufficient for a learned teacher, use a calibrated physics teacher and retain that origin label.

**Third: assemble direct-placement supervision.** Combine diversified valid floor geometry and independently calibrated/simulated RF labels at the actual candidate lattice. Keep measured restricted-candidate labels distinguishable from dense modeled labels. Use external synthetic geometry only under its dataset terms and at supported scales; re-simulate at supported Wi-Fi bands where needed. This preserves fast direct placement while using real observations to constrain the teacher.

**Fourth: train and compare the two CNN sizes.** Begin with a small timing/integrity pilot after adapters and masks are ready. Model selection uses validation regret and CPU latency. Then freeze and evaluate on withheld buildings, comparing centre, legal random, physics search and CNN with identical candidate/receiver support.

Report first-choice and best-of-three regret, measured sampled-point coverage difference, zero illegal placements, ties/degenerate cases, per-building results and median/p95 latency. If a propagation teacher is used, separately report its RSSI MAE/RMSE in dB on genuinely held-out measurements. No accuracy target or timing promise has been established.

**Finally: add independent local measurements.** Public data alone does not validate arbitrary Iraqi apartment materials or every supported band. A useful initial collection is multiple homes, several feasible router placements per home, common marked receiver points, repeated readings and fully recorded radio settings. Measure all supported bands only where the equipment supports them; keep power/orientation/height fixed for each comparison. Reserve entire homes for final evaluation. The number of homes needed should be determined from learning curves and between-building variation, not raw scan count.

## 8. Reproduce the inspection

The raw files are already local under `data/research`. The following performs inspection only, with research packages isolated from the application environment:

```powershell
uv --cache-dir .cache/uv pip install --python .venv/Scripts/python.exe --target .cache/research-tools -r requirements-research.txt
$env:PYTHONPATH = "$PWD\.cache\research-tools"
.\.venv\Scripts\python.exe scripts/inspect_training_sources.py
```

Outputs:

- `rtt_receiver_ap_summary.csv`: 551 per-position/AP summaries with nondetection counts, source splits and unknown AP coordinates/radio metadata preserved.
- `mendeley_5ghz_observations.csv`: 1,628 measured links in the original metre frame.
- `sit_compiled_raster_observations.csv`: 1,060 compiled raster entries explicitly marked unreconciled with the raw CSV.
- `summary.json`: source integrity and compatibility findings.

The manifest provides original download URLs and hashes for restoring the local inputs. GitHub files use the pinned source revision. Zenodo may rate-limit downloads; retain the verified local archive rather than repeatedly fetching it. Do not execute downloaded notebooks/scripts as part of ingestion. No commit or push was performed.
