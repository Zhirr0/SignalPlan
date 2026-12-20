# SignalPlan | Direct Wi-Fi router placement

Open http://127.0.0.1:3000. Run these commands from E:\SignalPlan if the app is stopped.

    powershell -ExecutionPolicy Bypass -File scripts/start.ps1
    powershell -ExecutionPolicy Bypass -File scripts/stop.ps1

Use one command at a time. The frontend uses Next.js, SVG, Canvas and GSAP. FastAPI runs locally on port 8000. For a new installation use scripts/setup.ps1 with uv and Node.js 24. The installed environment already includes CPU PyTorch.

## Placement

The current pin previews a possible location. Enter the actual floor dimensions and set power (10 to 30 dBm), band (2.4, 5 or 6 GHz) and gain (0 to 10 dBi). Draw walls with two clicks. Exclude a rectangle by clicking its opposite corners. The priority toggle uses the sample office area. JSON supports a custom priority polygon and excluded polygons, in metres from the top left. Image tracing needs manual scaling and wall entry.

Spatial Mixture V10 is the only placement engine. Install the eight verified weights from the private Drive ZIP before starting the server.

    .\.venv\Scripts\python.exe -m scripts.install_v10 "E:\system-design-lab\vq0.zip"

Keep checkpoints, the archive and the private notebook outside Git. The backend checks all eight hashes on startup. If the set is missing or incompatible, AI placement is disabled. Check GET /health for readiness.

Uploading through **Trace an image** clears the sample and detects long horizontal and vertical wall strokes locally in the browser. Orange lines are included in V10 recommendation requests. Set the actual width and height in metres, check the mapped segments, and use Draw wall or Remove wall to correct them. Detection assumes a clean, upright floor plan with dark wall strokes. It cannot infer real dimensions or materials. Detected walls use the selected material.

Run the detector regressions with npm.cmd --prefix frontend run test:walls.

POST /recommend ranks legal one-metre cells over a 16 by 16 receiver grid and returns up to three positions at least two metres apart. A new plan has no held-out survey identity. At 2.4 GHz the editor averages four Campus forecasts and their calibration factors before applying the V10 decision rule. At 5 GHz it averages the three UV and one KAU forecasts. The 6 GHz option reuses the 5 GHz models. These are deployment assumptions. POST /predict uses physics to draw the map. Power and gain affect that map only.

## V10 survey benchmark

Open **V10 survey benchmark** and choose **Run benchmark**. POST /benchmark reads the checksum-verified measurement payload in data/mixture_v10/SignalPlan-Mixture-v10.ipynb without running notebook code. Each of eight locations uses the checkpoint trained without it. First-choice picks are scored against measured coverage, including ties. The development result was 158/208 (76.0%). This reused benchmark does not establish accuracy on new editor plans.

The old survey, geometry, physics search and CNN routes are isolated in backend/research.py for offline tests. The development server does not expose them.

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
