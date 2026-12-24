import pandas as pd, torch, torch.nn as nn, random, time, json, os
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance
import numpy as np
torch.set_num_threads(4)
CHARS=" %()-./012345678:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
C2I={c:i+1 for i,c in enumerate(CHARS)}  # 0=blank
IMG_W,IMG_H=192,48
def load_img(path, aug=False):
    im=Image.open(path).convert('L')
    # crop to ink bounding box
    a=np.array(im)
    mask=a<200
    if mask.any():
        ys,xs=np.where(mask)
        y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
        pad=8
        im=im.crop((max(0,x0-pad),max(0,y0-pad),min(im.width,x1+pad),min(im.height,y1+pad)))
    im=im.resize((IMG_W,IMG_H))
    if aug:
        if random.random()<0.5: im=im.rotate(random.uniform(-4,4), fillcolor=255)
        if random.random()<0.5: im=ImageEnhance.Contrast(im).enhance(random.uniform(0.7,1.4))
        if random.random()<0.3: im=ImageEnhance.Brightness(im).enhance(random.uniform(0.8,1.15))
    x=np.array(im,dtype=np.float32)/255.0
    x=(x-0.5)/0.5
    return torch.tensor(x).unsqueeze(0)
class DS(Dataset):
    def __init__(self,df,aug=False):
        self.df=df.reset_index(drop=True); self.aug=aug
        self.cache=[load_img(f"hidden/data/Dataset/Train_Set/{f}") for f in self.df.Images]
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; x=self.cache[i].clone()
        if self.aug:
            if random.random()<0.5: x=torch.roll(x,shifts=random.randint(-6,6),dims=2)
            if random.random()<0.5: x=torch.roll(x,shifts=random.randint(-2,2),dims=1)
            if random.random()<0.5: x=x*random.uniform(0.8,1.2)+random.uniform(-0.1,0.1)
            if random.random()<0.3: x=x+torch.randn_like(x)*0.05
        y=torch.tensor([C2I[c] for c in str(r.Text) if c in C2I],dtype=torch.long)
        return x,y,str(r.Text),r.Images
def collate(batch):
    xs=torch.stack([b[0] for b in batch]); ys=[b[1] for b in batch]
    return xs, torch.cat(ys), torch.tensor([len(y) for y in ys]), [b[2] for b in batch], [b[3] for b in batch]
class CRNN(nn.Module):
    def __init__(self,nclass):
        super().__init__()
        def blk(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2,2))
        self.cnn=nn.Sequential(blk(1,32),blk(32,64),blk(64,128),
            nn.Conv2d(128,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.MaxPool2d((2,1),(2,1)),
            nn.Conv2d(128,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU(),nn.MaxPool2d((2,1),(2,1)))
        # H:48->24->12->6->3->1? pools: 2,2,2,(2,1),(2,1) => 48/16=3
        self.rnn=nn.LSTM(256,256,num_layers=2,bidirectional=True,batch_first=True,dropout=0.2)
        self.fc=nn.Linear(512,nclass)
    def forward(self,x):
        f=self.cnn(x)  # B,256,3,W'
        b,c,h,w=f.shape
        f=f.permute(0,3,1,2).reshape(b,w,c*h)
        out,_=self.rnn(f)
        return self.fc(out).log_softmax(2)  # B,T,C
def decode(logits):
    idx=logits.argmax(2).cpu().numpy(); res=[]
    for row in idx:
        s=''; prev=0
        for i in row:
            if i!=0 and i!=prev: s+=CHARS[i-1]
            prev=i
        res.append(s.strip())
    return res
@torch.no_grad()
def evaluate(model,df,ds=None):
    model.eval(); rows=[]
    dl=DataLoader(ds or DS(df),batch_size=32,collate_fn=collate)
    for xs,_,_,truths,files in dl:
        preds=decode(model(xs))
        rows+= [{'filename':f,'truth':t,'pred_raw':p} for f,t,p in zip(files,truths,preds)]
    return pd.DataFrame(rows)
def main():
    train=pd.read_csv('hidden/train_split.csv'); val=pd.read_csv('hidden/val_split.csv')
    model=CRNN(len(CHARS)+1)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=28)
    lossf=nn.CTCLoss(blank=0,zero_infinity=True)
    best=0
    train_ds=DS(train,aug=True); val_ds_cache=DS(val)
    print('preloaded',flush=True)
    for ep in range(28):
        model.train(); t0=time.time(); tot=0
        dl=DataLoader(train_ds,batch_size=32,shuffle=True,collate_fn=collate,num_workers=0)
        for xs,ys,ylens,_,_ in dl:
            logits=model(xs)  # B,T,C
            T=logits.shape[1]
            loss=lossf(logits.permute(1,0,2),ys,torch.full((len(xs),),T,dtype=torch.long),ylens)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
            tot+=loss.item()
        sched.step()
        if ep%4==3 or ep==27:
            ev=evaluate(model,val,val_ds_cache)
            acc=(ev.truth.str.lower()==ev.pred_raw.str.lower()).mean()
            print(f"ep{ep+1} loss{tot/len(dl):.3f} val_exact_ci {acc:.3f} {time.time()-t0:.0f}s",flush=True)
            ev.to_csv(f'results/crnn_val_ep{ep+1}.csv',index=False)
            if acc>=best:
                best=acc; torch.save({'state':model.state_dict(),'chars':CHARS,'val_acc_ci':float(acc)},'crnn_best.pt')
        else:
            print(f"ep{ep+1} loss{tot/len(dl):.3f} {time.time()-t0:.0f}s",flush=True)
    print('best',best)
if __name__=='__main__': main()
