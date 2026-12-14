import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from backend.model import ROOT,VERSION,PlacementCNN

def loss(logits,target,mask):
    labels=torch.softmax((target/.03).masked_fill(~mask,-torch.inf),dim=1)
    return torch.nn.functional.cross_entropy(logits.masked_fill(~mask,-1e9),labels)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--width",choices=[128,360],type=int,default=360)
    p.add_argument("--epochs",type=int,default=20)
    args=p.parse_args()
    if not 1<=args.epochs<=20:p.error("Choose 1 to 20 epochs")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    folder=ROOT/"data"/("pilot" if args.pilot else "study")
    def read(split):
        with np.load(folder/(split+".npz")) as d:
            if str(d["version"])!=VERSION or not d["mask"].any(1).all():raise ValueError("Invalid placement dataset")
            return tuple(torch.from_numpy(d[k]) for k in ("x","target","mask"))
    batches=DataLoader(TensorDataset(*read("train")),batch_size=8,shuffle=True)
    vx,vy,vm=read("validation")
    net=PlacementCNN(args.width)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    best=float("inf")
    for epoch in range(1,args.epochs+1):
        net.train()
        for x,y,m in batches:
            opt.zero_grad()
            loss(net(x),y,m).backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            pick=net(vx).masked_fill(~vm,-torch.inf).argmax(1)
            regret=float((vy.masked_fill(~vm,-torch.inf).amax(1)-vy[torch.arange(len(vy)),pick]).mean())
        print(epoch,"validation regret",regret)
        if regret<best:
            best=regret
            stale=0
            torch.save(dict(version=VERSION,width=args.width,state=net.state_dict(),epoch=epoch,regret=best),
                       ROOT/"checkpoints"/f"{folder.name}-{args.width}.pt")
        else:
            stale+=1
            if stale>=3:break
if __name__=="__main__":main()
