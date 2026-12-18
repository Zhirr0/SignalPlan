"""Inspect downloaded research sources without training or generating placement labels.

Requires numpy, h5py and openpyxl. See docs/training-data-research.md.
Outputs are deliberately not accepted by training/train.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import zipfile

import h5py
import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(base, manifest):
    """Refuse changed source files before producing any inspection outputs."""
    entries = json.loads(manifest.read_text(encoding="utf-8"))["local_files"]
    for entry in entries:
        relative = Path(entry["path"]).relative_to(Path("data/research"))
        path = (base / relative).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError(f"Missing or invalid source path: {entry['path']}")
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Pinned source integrity check failed: {entry['path']}")
    return len(entries)


def inspect_rtt(base, dest):
    summaries, measurements = [], []
    for scene in ("office", "apartment"):
        split_points = {}
        for split, suffix in (("train", ""), ("test", "-test")):
            path = base / "rtt-github" / f"rtt-{scene}{suffix}.csv"
            with path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                raise ValueError(f"Empty source: {path}")
            columns = [k for k in rows[0] if k.endswith(" RSS(dBm)")]
            if not columns:
                raise ValueError(f"Missing RSS columns: {path}")
            grouped = {}
            for row in rows:
                for column in columns:
                    key = (float(row["X"]), float(row["Y"]), column.split()[0])
                    value = float(row[column])
                    if not np.isfinite(value) or not np.isfinite(key[:2]).all():
                        raise ValueError(f"Nonfinite data: {path}")
                    grouped.setdefault(key, []).append(value)
            coords = {(x, y) for x, y, _ in grouped}
            split_points[split] = coords
            for (x, y, ap), readings in sorted(grouped.items()):
                detected = [v for v in readings if v != -200]
                measurements.append(dict(
                    dataset="wifi-rtt-rss", building=scene, source_split=split,
                    ap_id=ap, rx_x_source=x, rx_y_source=y,
                    tx_x_m="", tx_y_m="", frequency_ghz="", tx_dbm="", gain_dbi="",
                    attempts=len(readings), nondetections=len(readings)-len(detected),
                    median_detected_rssi_dbm=statistics.median(detected) if detected else "",
                    coordinate_frame="source_frame_unverified", training_ready=False,
                ))
            summaries.append(dict(
                scene=scene, source_split=split, raw_rows=len(rows),
                receiver_points=len(coords), ap_columns=columns,
                x_range=[min(x for x, y in coords), max(x for x, y in coords)],
                y_range=[min(y for x, y in coords), max(y for x, y in coords)],
                nondetection_readings=sum(float(r[k]) == -200 for r in rows for k in columns),
                sha256=sha256(path),
            ))
        overlap = split_points["train"] & split_points["test"]
        if overlap:
            raise ValueError(f"Source receiver split overlap in {scene}: {len(overlap)}")
    write_csv(dest / "rtt_receiver_ap_summary.csv", measurements)
    return dict(files=summaries, aggregate_rows=len(measurements), training_ready=False,
                blockers=["AP column IDs and coordinate list mapping need verification",
                          "Radio settings and building wall geometry are not verified",
                          "Source receiver splits are not independent-building splits"])


def inspect_mendeley(base, dest):
    metadata = json.loads((base / "mendeley-5ghz/files.json").read_text(encoding="utf-8"))
    summaries, observations, points = [], [], []
    for ap in (1, 2):
        name = f"Final-ap-{ap} dataset.xlsx"
        path = base / "mendeley-5ghz" / name
        published = next(f for f in metadata if f["filename"] == name)["content_details"]
        if sha256(path) != published["sha256_hash"]:
            raise ValueError(f"Publisher checksum mismatch: {path}")
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheet = workbook[f"Final-ap{ap}-data"]
        records = list(sheet.values)
        columns = list(records[0])
        rows = [dict(zip(columns, row)) for row in records[1:] if any(v is not None for v in row)]
        coords = set()
        for row in rows:
            values = [float(row[k]) for k in ("AP-X", "AP-Y", "Client-X", "Client-Y", "RSS (dBm)")]
            if not np.isfinite(values).all() or values[-1] >= 0:
                raise ValueError(f"Invalid measurement: {path}")
            tx_x, tx_y, rx_x, rx_y, rssi = values
            coords.add((rx_x, rx_y))
            observations.append(dict(
                dataset="mendeley-5ghz", building="single_site", ap_id=f"AP{ap}",
                tx_x_source=tx_x, tx_y_source=tx_y, rx_x_source=rx_x, rx_y_source=rx_y,
                frequency_band_ghz=5, tx_dbm="", gain_dbi="", rssi_dbm=rssi,
                observation_type="measured", coordinate_frame="source_metres_unregistered",
                source_file=name, training_ready=False,
            ))
        points.append(coords)
        summaries.append(dict(file=name, measured_rows=len(rows), sha256=sha256(path),
                              x_range=[min(x for x, y in coords), max(x for x, y in coords)],
                              y_range=[min(y for x, y in coords), max(y for x, y in coords)]))
        workbook.close()
    write_csv(dest / "mendeley_5ghz_observations.csv", observations)
    return dict(files=summaries, total_rows=len(observations),
                common_receiver_positions=len(points[0] & points[1]), training_ready=False,
                blockers=["Only two fixed APs; hardware differences confound placement comparison",
                          "31.2 x 18.5 metre receiver span exceeds current model domain",
                          "Wall geometry, transmit power and gain need source verification"])


def inspect_sit(base, dest):
    path = base / "zenodo-indoor/pcd_rssi_toolbox.zip"
    metadata = json.loads((base / "zenodo-indoor/record.json").read_text(encoding="utf-8"))
    entry = next(f for f in metadata["files"] if f["key"] == path.name)
    with path.open("rb") as stream:
        if "md5:" + hashlib.file_digest(stream, "md5").hexdigest() != entry["checksum"]:
            raise ValueError("Publisher archive checksum mismatch")
    with zipfile.ZipFile(path) as archive:
        raw_rows = list(csv.DictReader(io.StringIO(
            archive.read("data - RSSI/RSSI_raw_data.csv").decode("utf-8-sig"))))
        frequencies = sorted({r["Primary Frequency"] for r in raw_rows})
        ply = []
        for name in archive.namelist():
            if not name.endswith(".ply"):
                continue
            raw = archive.read(name)
            header_end = raw.index(b"end_header\n") + len(b"end_header\n")
            header = raw[:header_end].decode("ascii")
            count = int(next(line.split()[-1] for line in header.splitlines()
                             if line.startswith("element vertex")))
            if "format binary_little_endian 1.0" not in header:
                raise ValueError("Unexpected PLY encoding")
            dtype = [(k, "<f8") for k in "xyz"]
            if "property uchar red" in header:
                dtype += [(k, "u1") for k in "rgb"]
            vertices = np.frombuffer(raw[header_end:], dtype=dtype, count=count)
            ply.append(dict(file=name, points=count,
                            raw_axis_spans={k:float(np.ptp(vertices[k])) for k in "xyz"},
                            units="unverified_per_file", sha256=hashlib.sha256(raw).hexdigest()))
        with h5py.File(io.BytesIO(archive.read(
                "data - RSSI/WiFi_RSSI_data2025-06-25_11-32-25.h5"))) as dataset:
            data, indices = dataset["data"][:], dataset["indices"][:]
            aps, setups = dataset["ap_locations"][:], dataset["setup"][:]
            observations = []
            for k, setup in enumerate(setups):
                ap = np.argwhere(indices[k] == aps[k])
                if len(ap) != 1:
                    raise ValueError(f"Ambiguous AP raster index: setup {setup}")
                for row, column in np.argwhere((data[k] != 0) & (indices[k] > 0)):
                    observations.append(dict(
                        dataset="sit-pointcloud-rssi", building="single_site", setup=int(setup),
                        ap_point_id=int(aps[k]), receiver_point_id=int(indices[k, row, column]),
                        rx_row=int(row), rx_column=int(column),
                        tx_row=int(ap[0, 0]), tx_column=int(ap[0, 1]),
                        rssi_dbm=float(data[k, row, column]),
                        coordinate_frame="source_raster_not_registered_metres",
                        provenance="compiled_h5_unreconciled_with_raw_csv", training_ready=False,
                    ))
            shape = list(data.shape)
    write_csv(dest / "sit_compiled_raster_observations.csv", observations)
    return dict(raw_csv_rows=len(raw_rows), compiled_populated_cells=len(observations),
                h5_shape=shape, setups=len(setups), unique_ap_point_ids=len(set(map(int, aps))),
                exact_raw_frequencies=frequencies, point_clouds=ply, sha256=sha256(path),
                training_ready=False,
                blockers=[f"Reconcile {len(raw_rows)} raw CSV rows with {len(observations)} populated compiled cells",
                          "Verify per-file point-cloud units, outliers and raster registration",
                          "Recover wall materials/thickness and confirm antenna gain",
                          "Full scene exceeds 16 x 16 metre model domain"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/research")
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/dataset-manifest.json")
    args = parser.parse_args()
    base = args.root.resolve()
    verified_files = verify_inputs(base, args.manifest)
    dest = base / "inspection"
    dest.mkdir(parents=True, exist_ok=True)
    report = dict(schema="signalplan-source-inspection-v1", training_started=False,
                  placement_training_ready=False, verified_source_files=verified_files, sources={})
    for name, inspect in (("wifi-rtt-rss", inspect_rtt), ("mendeley-5ghz", inspect_mendeley),
                          ("sit-pointcloud-rssi", inspect_sit)):
        report["sources"][name] = inspect(base, dest)
    (dest / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
