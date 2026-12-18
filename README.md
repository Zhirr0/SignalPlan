# SignalPlan | Direct Wi-Fi router placement

Open http://127.0.0.1:3000. Run these commands from E:\SignalPlan if the app is stopped.

    powershell -ExecutionPolicy Bypass -File scripts/start.ps1
    powershell -ExecutionPolicy Bypass -File scripts/stop.ps1

Use one command at a time. The frontend uses Next.js, SVG, Canvas and GSAP. FastAPI runs locally on port 8000. For a new installation use scripts/setup.ps1 with uv and Node.js 24. The installed environment already includes CPU PyTorch.

## Placement

The current pin previews a possible location. Enter the actual floor dimensions and set power (10 to 30 dBm), band (2.4, 5 or 6 GHz) and gain (0 to 10 dBi). Draw walls with two clicks. Exclude a rectangle by clicking its opposite corners. The priority toggle uses the sample office area. JSON supports a custom priority polygon and excluded polygons, in metres from the top left. Image tracing needs manual scaling and wall entry.

POST /recommend accepts a plan without a router. It encodes indoor geometry, four wall materials, thickness, the allowed area, priority, transmit power, frequency and antenna gain into 11 channels. A single CPU forward pass ranks 256 one-metre cells. The decoder drops illegal positions, selects the best remaining cell and up to two alternatives at least two metres apart. A score is a ranking value. The model does not need a proposed router coordinate. Maximum plan size is 16 by 16 metres.

POST /optimize provides a separate physics search for comparison. POST /predict calculates the signal map for any selected pin with a simple propagation formula. The displayed coverage always comes from physics. Without checkpoints/placement.pt the AI control stays disabled and /recommend returns 503 for an otherwise valid request.

## Experimental placement

Open **Experimental placement** under Router settings. The geometry model uses distances, wall crossings, indoor receiver cells and the priority polygon. Enable **Adjust for band, power and gain** to try the radio model. Run **Try experimental geometry AI** again after changing the plan. These models ignore wall material and thickness for signal estimation. The radio adjustment extrapolates from fixed-radio measurements. Neither model has reached the 75% cross-dataset pass mark.

With the UVIndoorLoc archive and research dependencies installed, run `python -m training.link_placement` to build the geometry weights. Run `python -m training.threshold_transfer` with the additional CampusRSSI and KAU data for evaluation and radio weights. See the [accuracy audit](docs/placement-accuracy-audit.md).

## Compare measured locations

Under Router settings, open **Compare measured locations** and choose **Rank survey CSV**. For a local demonstration on the default plan use `data/diagonal2-demo.csv`. This is a translated lab survey from Euchner and ten Brink's [ESPARGOS-0001](https://doi.org/10.18419/DARUS-4352), CC BY 4.0. Its signals describe the lab. The apartment is only the display background.

Use a CSV headed `x,y,r1,r2,r3,r4`. The first two columns give the transmitter coordinates in metres from the plan's upper left. The next four are simultaneous negative signal readings from the same four fixed receivers in consistent order. Keep the radio settings fixed. Collect repeated samples at each of two or more legal grid centres such as (1.5, 1.5) and (3.5, 1.5). Keep samples within 36 cm of their centre. Omit incomplete rows. Choose a particular receiver to prioritize before loading, or leave all receivers equally weighted.

The survey tool compares medians at measured sites using each receiver's relative signal ranks. It weights average rank at 50%, priority rank at 30% and weakest receiver rank at 20%. The heatmap and coverage statistics still use physics. POST /survey accepts a plan, samples as arrays of six numbers and optional priority_receiver from 1 to 4.

Run `python -m training.check_survey` for the [evaluation protocol](docs/placement-accuracy-audit.md). Detailed results go to `logs/survey-check.json`.

## Offline simulation experiments

No training occurs on launch, setup, build or test. Run these only when ready to generate data and train.

    .\.venv\Scripts\python.exe -m training.data --pilot
    .\.venv\Scripts\python.exe -m training.train --pilot --width 128 --epochs 1
    .\.venv\Scripts\python.exe -m training.data
    .\.venv\Scripts\python.exe -m training.train --width 128
    .\.venv\Scripts\python.exe -m training.train --width 360

The pilot uses 10 homes. The main study uses 160 training, 20 validation and 20 test homes, with 12 configurations each. Each home stays in one split. The simulator uses material losses plus thickness, band and extra-wall corrections. The objective weights whole-home coverage 50%, priority area 30% and avoiding severe weak spots 20%. The trainer uses masked soft labels, temperature 0.03, AdamW, batches of 8 and validation regret for early stopping. Regret is the reference score lost compared with the best allowed position.

Choose the study checkpoint by validation regret and CPU timing before inspecting the test set. For example, if the 360-unit version wins, copy it as follows and restart both services.

    Copy-Item checkpoints/study-360.pt checkpoints/placement.pt
    .\.venv\Scripts\python.exe -m training.evaluate

Use study-128.pt instead if the compact version wins. Regeneration and repeated training overwrite files with the same experiment names. The evaluation writes results/placement.json. It compares first and top-three choices, centre and physics search on simulation data. Its timings cover inference and ranking only. Physical performance requires independent measurements. No accuracy has been established.

## Checks

    .\.venv\Scripts\python.exe -m pytest -q
    npm.cmd --prefix frontend run build

See docs/SignalPlan_Direct_AI_Placement_Plan.pdf for the current plan. docs/pre-placement-source.zip preserves the previous implementation.
