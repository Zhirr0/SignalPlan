"""Independent floor-four diagnostic for the frozen UVIndoorLoc model."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from backend.link_model import load_weights, planar_prediction
from training.campus import ROOT, measured
from training.link_placement import summarize
from training.uv_transfer import assess

SOURCE = ROOT / "data/research/zenodo-coverage/Measurements.zip"
# WiFi_AP_Locations.pdf page 2 at width 1000. Group virtual radios by
# their common first 11 hex digits. The release does not list frequencies.
SITES = {
    "70b317d6f96": (488,59), "70b317f5336": (607,64), "70b317ec324": (803,64),
    "70b317f535e": (413,153), "70b317ec958": (616,156), "70b317ec490": (818,155),
    "70b317e869c": (573,221), "70b317f5408": (420,313), "70b317e866c": (622,312),
    "70b317d6df2": (823,332), "f4dbe6996c6": (367,419), "6cb2aee3e20": (568,418),
    "6cb2aefbed8": (708,410),
}


def receiver(name):
    # Measurement_Map.pdf at width 1000, then register the three wings
    # to the AP map using the outer corners and floor grid scale.
    room = Path(name).stem.lower().split("_")[0][2:]
    match = re.search(r"point_(\d+)", name.lower())
    i = int(match[1]) if match else None
    if room.startswith("a"):
        x,y = {2:(391,439),8:(407,455),14:(422,473),17:(391,489),23:(422,508),
               25:(392,526),30:(392,542),37:(422,556),39:(352,473),43:(352,542)}[i]
    elif room == "d404":
        x,y = {1:(611,219),2:(598,219),4:(560,219),6:(570,212),7:(598,202),
               8:(579,202),10:(588,192),12:(598,182),14:(561,182),16:(570,170)}[i]
    elif room in ("c405","d406"):
        x,y = (383 if room=="c405" else 614), {1:90,2:134}[i]
    elif room.startswith("f4") and 410 <= int(room[1:4]) <= 426:
        x,y = 563+21*(int(room[1:])-410),22
    elif room.startswith("e4") and 407 <= int(room[1:]) <= 414:
        j = int(room[1:])
        x,y = (797 if j<=410 else 898), 90+21*min(410-j if j<=410 else j-411,3)
    else:
        x,y = {"c406":(382,154),"d403":(586,258),"d407":(611,154),
               "e402":(821,321),"e403":(821,257),"e404":(821,195),"e406":(842,154),
               "f437a":(771,68),"f437b":(751,68),"f437c":(732,68),"f438":(690,68)}[room]
    return 342+(x-320)*.876,26+(y-6)*1.016


def partitions():
    # Approximate major walls. Ignore doors and furniture.
    yield from [(342,55,455,55),(545,55,861,55),(342,100,861,100),
                (342,376,861,376),(363,450,454,450),(363,450,363,597),
                (454,450,454,597),(569,70,861,70)]
    for x in range(563,861,19):
        yield x,26,x,55
    for x in (342,545,748):
        for offset in (0,113):
            yield x+offset,100,x+offset,376
        for offset in (25,88):
            yield x+offset,100,x+offset,185
        for y in (121,142,163):
            yield x,y,x+25,y
            yield x+88,y,x+113,y
        yield x,185,x+113,185
        yield x+66,185,x+66,376
        for y in (249,313):
            yield x,y,x+66,y


def read():
    with SOURCE.open("rb") as stream:
        if hashlib.file_digest(stream,"md5").hexdigest() != "321ebd7a113e2ce826915079d64173a8":
            raise ValueError("Unexpected measurement archive")
    points, rows = [], []
    with zipfile.ZipFile(SOURCE) as archive:
        for name in sorted(archive.namelist()):
            if not name.lower().endswith("_wifi.txt"):
                continue
            points.append(receiver(name))
            groups = {}
            for block in archive.read(name).decode().split("AP MAC Address:")[1:]:
                address, levels = block.split("RSSI Values:")
                mac = address.strip().lower().replace(":","")
                if mac[:-1] in SITES:
                    groups.setdefault((mac[:-1],int(mac[-1],16)//8),[]).extend(map(int,levels.split()))
            rows.append(groups)
    if len(set(points)) != 60 or len(rows) != 60:
        raise ValueError("Incomplete Wi-Fi map")
    return np.array(points), rows


def evaluate():
    weights = load_weights()
    points, rows = read()
    results = {}
    scale = [8.125,9.34]
    for group in (0,1):
        ids = [s for s in SITES if any((s,group) in row for row in rows)]
        ap = np.array([SITES[s] for s in ids])
        levels = np.array([[np.median(row.get((s,group),[-200])) for s in ids] for row in rows])
        walls = np.array(list(partitions())) / (scale*2)
        pred = planar_prediction(ap/scale,points/scale,walls,weights)
        clear = planar_prediction(ap/scale,points/scale,[],weights)
        distance = np.linalg.norm((points[:,None]-ap)/scale,axis=-1)
        centre = np.broadcast_to(-np.mean(distance**2,axis=0)[None,:,None],pred.shape)
        pooled = np.array([[np.median(row.get((s,0),[])+row.get((s,1),[]) or [-200])
                            for s in ids] for row in rows])
        result = dict(sites=ids, detected_points=(levels>-200).sum(0).tolist())
        rng = np.random.default_rng(2026)
        jitter = []
        for _ in range(100):
            shifted = ap/scale + rng.uniform(-.5,.5,ap.shape)
            noisy = planar_prediction(shifted,points/scale,walls,weights)
            jitter.append(summarize(assess(points/scale,noisy,measured(levels)))["hits"])
        result["half_metre_jitter_hits"] = jitter
        # Conditional sensitivity check only. Missing measurements near
        # threshold cannot be distinguished from absent transmissions.
        uncertain = np.where(levels==-200,-79,levels)
        for label, scores, truth in (("model",pred,levels),("centre",centre,levels),
                                     ("clear",clear,levels),("pooled",pred,pooled),
                                     ("missing_at_minus79",pred,uncertain)):
            if group and label=="pooled":
                continue
            cases = assess(points/scale,scores,measured(truth))
            result[label] = dict(summary=summarize(cases),cases=cases)
            stats = result[label]["summary"]
            print(f"Group {group}  {label:22} {stats['hits']}/{stats['cases']}  {stats['accuracy']:.1%}")
        results[group] = result
    hits = np.sum([r["half_metre_jitter_hits"] for r in results.values()],axis=0)
    print(f"Half-metre location perturbation, mean {hits.mean():.2f}/14, range {hits.min()} to {hits.max()}")
    return results


if __name__ == "__main__":
    report = evaluate()
    path = ROOT/"logs/kau-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))
