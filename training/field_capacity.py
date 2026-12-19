"""Compare network width on the four measured ESPARGOS lab scans."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/field-capacity.json"
JOURNAL = ROOT / "logs/field-capacity.jsonl"
WIDTHS = (64, 2224)
EPOCHS = 16
BATCH = 2048
SEED = 142


def retry_permission_error(operation):
    for attempt in range(10):
        try:
            return operation()
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.2 * (attempt + 1))


def append_progress(state, path=JOURNAL):
    record = json.dumps(state, separators=(",", ":"))

    def append():
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\n" + record + "\n")

    try:
        retry_permission_error(append)
    except OSError as exc:
        # Reporting must never interrupt model optimization.
        print(f"Progress journal unavailable: {exc}\n{record}", flush=True)


def read_progress(journal=JOURNAL, legacy=LOG):
    if journal.exists():
        for line in reversed(journal.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
    if legacy.exists():
        return json.loads(legacy.read_text())
    return None


def status():
    state = retry_permission_error(read_progress)
    if state is None:
        print("No capacity test recorded.")
        return
    label = state["status"]
    if label == "Running" and os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, state["pid"])
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
        else:
            label = "Process unavailable. Check logs/field-capacity*.err"
    print("ESPARGOS   /   MODEL SIZE TEST")
    print("-"*43)
    print(f"Status         {label}")
    print(f"Stage          {state['stage']}")
    print(f"Training       {state['epochs']} of {10*EPOCHS} total epochs")
    print(f"Records read   {state['records']:,} of 410,732")
    print("Lab placement accuracy on held-out scans")
    for w in WIDTHS:
        r = state['models'][str(w)]
        hits = sum(v['exact'] for v in r['folds'].values())
        n = sum(v['cases'] for v in r['folds'].values())
        result = f"{hits/n:.1%} ({hits}/{n})" if n else "Pending"
        print(f"{r['params']:>9,} params   {result}   [{len(r['folds'])}/4 scans]")
    if 'difference' in state:
        print(f"5M change      {state['difference']:+.2f} percentage points")
    if 'error' in state:
        print(state['error'])


if __name__ == "__main__" and sys.argv[1:]==["--status"]:
    status()
    sys.exit()

import numpy as np
import torch
from torch import nn
from training import survey_field as field

NAMES = (*field.SURVEYS,"randomwalk1")


def network(w):
    return nn.Sequential(nn.Linear(18,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,4))


def metadata():
    meta = json.loads((field.DATA/"research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    return torch.tensor([a["location"][:2] for a in meta["antennas"]],dtype=torch.float32),meta["frequency"]/1e9


def fit(data,rx,width,progress,epochs=EPOCHS,model_factory=network,learning_rate=.001):
    xy,db = [torch.tensor(np.concatenate(v),dtype=torch.float32) for v in zip(*data)]
    x = field.encode_positions(xy,rx)
    y = (db+60)/10
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = model_factory(width)
    opt = torch.optim.AdamW(net.parameters(),lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    for epoch in range(1,epochs+1):
        loss_sum = 0.
        for ids in torch.randperm(len(x),generator=rng).split(BATCH):
            loss = nn.functional.l1_loss(net(x[ids]),y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item()*len(ids)
        if not np.isfinite(loss_sum):
            raise ValueError("Training diverged")
        schedule.step()
        progress(epoch,loss_sum*10/len(x))
    return net.eval()


@torch.inference_mode()
def error(net,survey,rx):
    xy,y = map(lambda a:torch.as_tensor(a,dtype=torch.float32),survey)
    values = torch.cat([net(field.encode_positions(chunk,rx)) for chunk in xy.split(BATCH)])
    return (values*10-60-y).abs().mean().item()


def run():
    torch.set_num_threads(6)
    state = dict(status="Running",stage="Starting",pid=os.getpid(),records=0,epochs=0,
                 models={w:dict(params=sum(p.numel() for p in network(w).parameters()),folds={}) for w in WIDTHS})
    LOG.parent.mkdir(exist_ok=True)
    def save(stage):
        state['stage'] = stage
        append_progress(state)
    try:
        save("Reading survey metadata")
        rx,freq = metadata()
        surveys = {}
        for name in NAMES:
            save("Verifying "+name)
            xyz,db = field.measurements(name)
            surveys[name] = xyz[:,:2],db
            state['records'] += len(db)
        if state['records'] != 410732:
            raise ValueError("Incomplete surveys")
        for held in (*NAMES,None):
            train = [v for k,v in surveys.items() if k!=held]
            for w in WIDTHS:
                entry = state['models'][w]
                prefix = f"{entry['params']:,} params / "+("hold out "+held if held else "all scans")
                save(prefix)
                def progress(epoch,mae):
                    state['epochs'] += 1
                    state['last_train_mae_db'] = mae
                    save(f"{prefix} / epoch {epoch}/{EPOCHS}")
                net = fit(train,rx,w,progress)
                if held:
                    result = field.evaluate(net,surveys[held],rx,freq)
                    result['mae_db'] = error(net,surveys[held],rx)
                    if result['cases']!=320:
                        raise ValueError("Unexpected placement count")
                    entry['folds'][held] = result
                    save(prefix+" scored")
                else:
                    dest = ROOT/f"checkpoints/field-capacity-{w}.pt"
                    tmp = dest.with_suffix(".tmp.pt")
                    torch.save(dict(state=net.state_dict(),width=w,receivers=rx,records=410732,
                                    surveys=NAMES,epochs=EPOCHS,version="field-capacity-v1"),tmp)
                    check = network(w)
                    check.load_state_dict(torch.load(tmp,weights_only=True)["state"])
                    x = field.encode_positions(rx,rx)
                    torch.testing.assert_close(check(x),net(x))
                    retry_permission_error(lambda: tmp.replace(dest))
                    entry['checkpoint'] = dest.name
        hits = [sum(v['exact'] for v in state['models'][w]['folds'].values()) for w in WIDTHS]
        state['difference'] = (hits[1]-hits[0])*100/1280
        state['status'] = "Finished"
        save("Both checkpoints verified")
    except BaseException as exc:
        state.update(status="Failed",error=repr(exc))
        save(state['stage'])
        raise


if __name__=="__main__":
    run()
