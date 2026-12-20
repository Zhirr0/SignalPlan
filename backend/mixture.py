"""Spatial Mixture V10 inference and first-choice policy, ported from the Colab runner."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .link_model import centre_design, wall_depth
from .placement import CELLS, distance
from .simulation import inside, MATERIALS

def coverage(values, masks):
    good = values[:,:,0]
    overall = .5*good.mean(0) + .2*values[:,:,1].mean(0)
    focus = (masks @ good) / masks.sum(1,keepdim=True)
    return overall + .3*focus

def geometry(x, campus):
    if campus:
        return x[...,0], x[...,1]
    return x[...,1], x[...,3]+2*x[...,4]

WIDTH=544
HIDDEN=448
FEATURES=14
EXPERTS=16
class SpatialMixture(nn.Module):
    """All branches contribute. The routing unit observes geometry per candidate."""
    def __init__(self,campus,recipe="geometry"):
        super().__init__()
        self.campus=campus
        assert recipe in ("geometry","extra","heading")
        self.experts=nn.ModuleList(nn.Linear(WIDTH,WIDTH,bias=False) for _ in range(EXPERTS))
        self.shared=nn.ModuleDict(dict(
            encode=nn.Linear(FEATURES,WIDTH),
            router=nn.Sequential(nn.Linear(3*FEATURES,64),nn.SiLU(),nn.Linear(64,EXPERTS)),
            output=nn.Sequential(nn.Linear(WIDTH,HIDDEN),nn.SiLU(),nn.Linear(HIDDEN,2))))
        nn.init.normal_(self.shared["output"][-1].weight,std=.002)
        nn.init.zeros_(self.shared["output"][-1].bias)
        self.register_buffer("curve",torch.zeros(3))
        self.register_buffer("thresholds",torch.tensor([-67.,-80.]))
        self.register_buffer("support_m",torch.ones(()))
        self.register_buffer("shifts",torch.zeros(3))
        self.register_buffer("cuts",torch.tensor(EXTRA_CUTS))
        self.register_buffer("feature_scale",torch.tensor([3.,3.,4.,1.,1.,1.,20.] if campus else [1.,3.,3.,1.,1.,1.,1.]))

    def encode(self,x):
        # Geometry alone. A permutation of candidates permutes the predictions.
        d,w=geometry(x,self.campus)
        f=torch.cat((x[...,:7]/self.feature_scale,x[...,7:12],
                     (1/(1+w)).unsqueeze(-1),
                     (torch.exp(-d.expm1()/10)/(1+w)).unsqueeze(-1)),-1)
        summary=torch.cat([f.mean(0),f.std(0,unbiased=False),f.amax(0)],-1)
        weights=.85*F.softmax(self.shared["router"](summary),-1)+.15/EXPERTS
        return f,weights,summary

    def route(self,x):
        f,weights,_=self.encode(x)
        return f,weights

    def distribution(self,features):
        f,weights,summary=self.encode(features)
        dist,wall=geometry(features,self.campus)
        emb=self.shared["encode"](f)
        h=F.silu(emb).transpose(0,1)
        # Apply the weighted sum of linear maps once per candidate.
        # This is algebraically identical to computing all 16 linear outputs.
        bank=torch.stack([layer.weight for layer in self.experts]).flatten(1)
        combined=(weights@bank).reshape(-1,WIDTH,WIDTH)
        mixed=torch.bmm(h,combined.transpose(1,2))
        correction=self.shared["output"](h+4*mixed).transpose(0,1)
        # x[...,12] is excess wall count on mapped paths beyond the two
        # obstruction classes available to UV. The 3 dB prior is an assumption.
        base=self.curve[0]+dist*self.curve[1]+wall*self.curve[2]-3.*features[...,12]
        taper=self.taper(dist.expm1())
        mu=base+8*taper*torch.tanh(correction[...,0])
        scale=4.+taper*5*(correction[...,1].sigmoid()-.5)
        return mu,scale

    def taper(self,distance_m):
        # For links beyond train p95, reduce both the correction and its effect
        # on uncertainty. No distance limit comes from a held-out grid.
        return (1+4*F.relu(distance_m/self.support_m-1.)).reciprocal()

    def forward(self,features):
        mu,scale=self.distribution(features)
        # Average across training devices. No test phone identity or RSSI.
        raw=(mu[...,None,None]+self.shifts[:,None]-self.thresholds)/scale[...,None,None]
        # Equal-weight probability mixture in log space, including near saturation.
        logits=torch.logsumexp(F.logsigmoid(raw),dim=-2)-torch.logsumexp(F.logsigmoid(-raw),dim=-2)
        return logits,mu

EXTRA_CUTS=(-50.,-55.,-60.,-63.,-65.,-69.,-71.,-75.,-85.)

def campus_adjust(x,scores,cal):
    # Apply to predicted utility only. The target, tolerance and zone weights
    # used to evaluate the decision are unchanged. Never read held-out levels.
    if cal is None:
        return scores,None
    x=x.detach().cpu().numpy().astype(np.float64)
    attenuation=20/np.log(10)*x[...,0]+10*x[...,1]-18*x[...,10]
    tail=np.quantile(attenuation,.9,axis=0)
    lead=float(np.diff(np.sort(tail)[:2])[0])
    # Weak separation between best and second limits trust in the path
    # model. Use the network's nominal 4 dB scale, with a one-scale cap.
    spread=4.
    trust=min(1.,lead/spread)
    shift=np.clip((np.median(tail)-tail)*trust/spread,-1.,1.)
    local=scores[:1]+cal["local_trust"]*(scores-scores[:1])
    def adjust(u):
        odds=np.exp(shift)
        return u*odds/(1-u+u*odds)
    return adjust(local),dict(q90_loss_db=tail.tolist(),lead_db=lead,trust=trust,log_odds_shift=shift.tolist(),
                               raw=scores.tolist(),local_only=local.tolist(),path_only=adjust(scores).tolist())

def robust_placement(geometry,masks,predicted,calibrated):
    """Return a decision and a trace for each Campus mask. First mask covers the room."""
    x=np.asarray(geometry,dtype=np.float64)
    masks=np.asarray(masks,dtype=bool)
    raw=np.asarray(predicted,dtype=np.float64)
    scores=np.asarray(calibrated,dtype=np.float64)
    n,k=x.shape[:2]
    assert scores.shape==raw.shape==(len(masks),k) and masks.shape[1]==n
    assert masks[0].all() and masks.any(1).all() and np.isfinite(x).all()
    assert np.isfinite(scores).all() and np.isfinite(raw).all() and scores.min()>=0 and scores.max()<=1
    # Spread terms are heuristics. Adjacent links and coverage scores are not independent trials.
    whole=scores[0]
    spread=np.sqrt(whole*(1-whole)/n)
    incumbent=int(whole.argmax())
    close=whole+spread>=whole[incumbent]
    gain=18*x[...,10]
    loss=(20/np.log(10))*x[...,0]+10*x[...,1]-gain
    comparable=(gain>.1)&(gain<=3)
    assert np.allclose(x[...,7],x[:1,:,7])
    clearance=1-x[0,:,7]
    routes=comparable.mean(0)*clearance
    def route_margin(a,b,count):
        return 2*np.sqrt((a*(1-a)+b*(1-b))/count)
    contender=int(np.where(close,routes,-np.inf).argmax())
    if routes[contender]-routes[incumbent]>route_margin(routes[contender],routes[incumbent],n):
        incumbent=contender
    risk=np.quantile(loss,.9,axis=0)
    group_losses=(masks @ loss)/masks.sum(1,keepdims=True)
    picks=[]
    trace=[]
    for i,focus in enumerate(masks):
        local=int(scores[i].argmax())
        margin=np.hypot(spread[local],spread[incumbent])
        stable=scores[i,local]-scores[i,incumbent]<=margin
        g=incumbent if stable else local
        pick=g
        reason="whole" if stable else "local"
        j=int(group_losses[i].argmin())
        high_loss=bool(group_losses[i,g]>risk[g])
        clear=bool(j==raw[i].argmax() and not x[focus][:,[g,j],1].any() and raw[i,j]-raw[0,j]>=.25*(1-raw[0,j]))
        feasible=[]
        if high_loss:
            pick,reason=j,"weak_path"
        elif clear:
            pick,reason=j,"clear_path"
        else:
            overlap=routes+route_margin(routes,routes[g],n)>=routes[g]
            valid=np.flatnonzero(close & overlap)
            feasible=valid.tolist()
            if len(valid):
                h=int(valid[raw[i,valid].argmax()])
                support=comparable[focus].mean(0)*clearance
                if (x[focus,g,1]>0).all():
                    pick,reason=h,"obstructed"
                elif support[h]-support[g]>route_margin(support[h],support[g],focus.sum()):
                    pick,reason=h,"alternative_paths"
        picks.append(pick)
        trace.append(dict(pick=pick,decision=reason,room=incumbent,local=local,margin=float(margin),
                          stable_pick=g,risk_pick=j if high_loss else g,
                          clear_pick=j if high_loss or clear else g,
                          closed_links=int((x[focus,g,1]>0).sum()),focus_count=int(focus.sum()),
                          risk_threshold_db=float(risk[g]),mean_loss_db=float(group_losses[i,g]),
                          eligible=feasible,raw_pick=int(raw[i].argmax()),
                          lowest_loss=j,lowest_loss_db=float(group_losses[i,j]),
                          utility_before=float(scores[i,local]),utility_after=float(scores[i,pick])))
    return picks,dict(route_support=routes.tolist(),spread=spread.tolist(),close=close.tolist(),
                      q90_loss_db=risk.tolist(),trace=trace)

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints" / "mixture-v10"
CHECKSUM = "859e3256814738cf085397bae4fd7f26b38f62d9a58ce2689a7f09a1fce6a8b1"
DIGESTS = {
    "campus_free.pt": "ee1d649aa45fd50ba3b7f6beaa59d7ff9cd36749aa96555ddf4d1b57a43e9856",
    "campus_high.pt": "8d77b79090f7c9cf0b53d3023c8716858645f4693a5098b0ef1766cefd1a463a",
    "campus_low.pt": "7311a9f6cf56eb5d66d1d0cd7d8810c5c571c3aff15cc72e19877910c2bb0a91",
    "campus_medium.pt": "6c2b1b0e2b5d519ba42c3351f6a07cf85d973d4f07455e179081e9ea9f61f189",
    "kau_floor4.pt": "122b262a13e6f0362261dfa130c5b7a2f8f3742064698bef4cfd72dfcf5653aa",
    "uv_1.pt": "c46a421bd987031899ccb6c69ce941e29a1d2ab4e9c6e8a4f070f654d7372edd",
    "uv_2.pt": "c849ed47ce24006353cee13e5715b0639ffd7aebd6cdcbf11c78e82d175390e6",
    "uv_3.pt": "dbf5a613861b435bcb4fd4bc729cd8a0fab0060f6c2c0e27ee8faaa6212c61b7"
}


def plan_features(plan, sites, points, campus):
    walls = [(*w["a"], *w["b"]) for w in plan["walls"]]
    if not campus:
        count = wall_depth(sites, points, walls)
        x = centre_design(sites, points, count.clip(max=2))
        return np.concatenate([x, np.zeros((*count.shape, 5)),
                               np.maximum(count-2, 0)[..., None]], -1)

    materials = [w["material"] for w in plan["walls"]]
    def barriers(p, a):
        return 10 * wall_depth(a, p, walls, materials)

    def near(p):
        closest = np.full(len(p), np.inf)
        for w in plan["walls"]:
            closest = np.minimum(closest, distance(p, w["a"], w["b"]))
        return np.exp(-closest / 1.5)

    delta = points[:, None] - sites
    d = np.linalg.norm(delta, axis=-1)
    angle = np.zeros_like(d)
    turns = []
    for line in walls:
        edge = np.array(line[2:]) - line[:2]
        unit = edge / np.linalg.norm(edge)
        normal = np.array([-unit[1], unit[0]])
        dot = np.abs(delta @ normal) / np.maximum(d, .01)
        angle += wall_depth(sites, points, [line]) * (1 - dot.clip(0, 1))
        for end in (line[:2], line[2:]):
            turns.extend(end + .08*(u+v) for u in (unit,-unit) for v in (normal,-normal))

    direct = barriers(points, sites)
    cost = 20*np.log10(1+d) + direct
    best = cost.copy()
    if turns:
        nodes = np.unique(np.round(turns, 5), axis=0)
        nodes = nodes[inside(nodes, plan["boundary"])]
        first, second = barriers(nodes, sites), barriers(points, nodes)
        for k, node in enumerate(nodes):
            u, v = node-sites, points-node
            a = np.linalg.norm(u, axis=1)[None, :]
            b = np.linalg.norm(v, axis=1)[:, None]
            theta = np.arccos(np.clip((v @ u.T)/np.maximum(a*b, 1e-6), -1, 1))
            via = 20*np.log10(1+a+b) + first[k] + second[:, k, None] + 10*theta/np.pi
            best = np.minimum(best, via)
    extent = max(np.linalg.norm(np.ptp(points, axis=0)), 1e-8)
    depth = direct/10
    return np.stack(np.broadcast_arrays(
        np.log1p(d), depth, np.log1p(d)+.35*depth,
        centre_design(sites, points, np.zeros_like(d))[..., 5], d/extent, 1., extent,
        near(sites)[None, :], near(points)[:, None], (angle/2).clip(0, 1),
        np.minimum(1., (cost-best)/18), 0., 0.), axis=-1)


@torch.inference_mode()
def forecast(model, x, masks):
    # Each candidate pools all receivers. Only split the candidate dimension.
    logits = torch.cat([model(batch)[0] for batch in x.split(8, dim=1)], dim=1)
    return coverage(logits.double().sigmoid(), masks.double()).numpy()


class PlacementV10(nn.Module):
    def __init__(self, folder=WEIGHTS):
        super().__init__()
        self.calibration = {}
        self.folds = nn.ModuleDict()
        for name, digest in DIGESTS.items():
            path = folder / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Invalid V10 checkpoint {name}")
            state = torch.load(path, map_location="cpu", weights_only=True)
            site = state["held"]
            if (site.replace("/", "_") != path.stem or site in state["training"]
                    or state["checksum"] != CHECKSUM):
                raise ValueError(f"Invalid V10 split {name}")
            model = SpatialMixture(site.startswith("campus/"))
            model.load_state_dict(state["state"])
            self.folds[site] = model
            self.calibration[site] = state.get("calibration")
        self.eval()

    def decide(self, x, masks, campus, *, held_out=None):
        # A benchmark uses the fit that excluded its site. New plans have no
        # fold identity, so pool forecasts before applying the decision rule.
        sites = [k for k, net in self.folds.items() if net.campus == campus]
        if held_out is not None:
            if held_out not in sites:
                raise ValueError("Unknown V10 evaluation fold")
            sites = [held_out]
        raw = np.mean([forecast(self.folds[k], x, masks) for k in sites], axis=0)
        if not np.isfinite(raw).all():
            raise ValueError("Invalid V10 model scores")
        if not campus or x.shape[1] == 1:
            return raw.argmax(1).tolist(), raw
        trust = np.mean([self.calibration[k]["local_trust"] for k in sites])
        scores, _ = campus_adjust(x, raw, {"local_trust": trust})
        picks, _ = robust_placement(x.numpy(), masks.numpy(), raw, scores)
        return picks, scores

    def recommend(self, plan, valid, points):
        campus = plan["frequency"] == 2.4
        x = plan_features(plan, CELLS[valid], points, campus)
        masks = [np.ones(len(points), dtype=bool)]
        if plan["priority"]:
            focus = inside(points, plan["priority"])
            if not focus.any():
                raise ValueError("Priority area contains no indoor receiver points")
            masks.append(focus)
        picks, scores = self.decide(torch.tensor(x, dtype=torch.float32),
                               torch.from_numpy(np.stack(masks)), campus)
        # Preserve V10's first choice even when its stability rule overrides the maximum.
        values = np.zeros(len(valid))
        values[valid] = scores[-1]
        values[np.flatnonzero(valid)[picks[-1]]] = 2.
        return values
