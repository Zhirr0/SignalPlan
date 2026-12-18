"""Upper bounds for one deterministic recommendation rule on fixed input bytes."""
from collections import defaultdict
import json
import numpy as np
from training.diagonal2 import DATA, ROOT, examples, measurements
from training.survey_field import SURVEYS


def bound(rows):
    groups = defaultdict(list)
    for key, winners in rows:
        groups[key].append(winners)
    # One prediction per identical input. Credit every tied optimum.
    hits = [int(np.sum(group, axis=0).max()) for group in groups.values()]
    conflicts = sum(hit < len(group) for hit,group in zip(hits,groups.values()))
    return dict(cases=len(rows), inputs=len(groups), conflicting_inputs=conflicts,
                maximum_hits=sum(hits), maximum_accuracy=sum(hits)/len(rows))


def main():
    meta = json.loads((DATA/"research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    rx = np.array([a["location"][:2] for a in meta["antennas"]])
    rows, registered, counts, by_survey = [], [], [], {}
    for name in SURVEYS:
        xyz, db = measurements(name)
        local = []
        args = xyz[:,:2], rx, db, meta["frequency"]/1e9
        for x, y, mask, support in examples(*args):
            assert np.array_equal(x[6,::2,::2].ravel().astype(bool),mask)
            winners = mask & (y.max(where=mask,initial=-np.inf)-y <= 1e-6)
            key = x.tobytes(),mask.tobytes()
            local.append((key,winners))
            counts.append(((*key,support[mask].tobytes()),winners))
        for x, y, mask, centers, priority in examples(*args,registered=True):
            key = x.tobytes(),mask.tobytes(),centers.round(6).tobytes(),priority
            registered.append((key, mask & (y.max()-y <= 1e-6)))
        by_survey[name] = bound(local)
        rows.extend(local)
    report = dict(plan=bound(rows), by_survey=by_survey,
                  with_registered_coordinates=bound(registered), with_counts=bound(counts))
    print(json.dumps(report))
    (ROOT/"logs/input-ceiling.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
