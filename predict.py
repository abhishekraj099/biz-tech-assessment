#!/usr/bin/env python3
"""Handwritten medicine-name reader.
Usage: python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
Model: CRNN (CNN+BiLSTM+CTC) trained on the provided training split,
weights in crnn_best.pt next to this file. Optional lexicon correction
with a high similarity threshold (default 90) because snapping to a
*different* real medicine is the dangerous error; below threshold the
raw reading is kept. Set --lex-threshold 101 to disable correction.
"""
import argparse, csv, os
import numpy as np, torch, torch.nn as nn
from PIL import Image
CHARS=" %()-./012345678:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
IMG_W,IMG_H=192,48
class CRNN(nn.Module):
    def __init__(self,nclass):
        super().__init__()
        def blk(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2,2))
        self.cnn=nn.Sequential(blk(1,32),blk(32,64),blk(64,128),
            nn.Conv2d(128,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.MaxPool2d((2,1),(2,1)),
            nn.Conv2d(128,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU(),nn.MaxPool2d((2,1),(2,1)))
        self.rnn=nn.LSTM(256,256,num_layers=2,bidirectional=True,batch_first=True,dropout=0.2)
        self.fc=nn.Linear(512,nclass)
    def forward(self,x):
        f=self.cnn(x); b,c,h,w=f.shape
        f=f.permute(0,3,1,2).reshape(b,w,c*h)
        out,_=self.rnn(f)
        return self.fc(out).log_softmax(2)
def load_img(path):
    im=Image.open(path).convert('L'); a=np.array(im); mask=a<200
    if mask.any():
        ys,xs=np.where(mask); pad=8
        im=im.crop((max(0,xs.min()-pad),max(0,ys.min()-pad),min(im.width,xs.max()+pad),min(im.height,ys.max()+pad)))
    im=im.resize((IMG_W,IMG_H))
    x=np.array(im,dtype=np.float32)/255.0; x=(x-0.5)/0.5
    return torch.tensor(x).unsqueeze(0)
def decode(logits):
    res=[]
    for row in logits.argmax(2).cpu().numpy():
        s=''; prev=0
        for i in row:
            if i!=0 and i!=prev: s+=CHARS[i-1]
            prev=i
        res.append(s.strip())
    return res
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--images',required=True); ap.add_argument('--lexicon',required=True)
    ap.add_argument('--out',default='preds.csv'); ap.add_argument('--lex-threshold',type=float,default=90)
    ap.add_argument('--weights',default=os.path.join(os.path.dirname(os.path.abspath(__file__)),'crnn_best.pt'))
    a=ap.parse_args()
    lex=[l.strip() for l in open(a.lexicon) if l.strip()]
    model=CRNN(len(CHARS)+1)
    ck=torch.load(a.weights,map_location='cpu'); model.load_state_dict(ck['state']); model.eval()
    files=sorted(f for f in os.listdir(a.images) if f.lower().endswith(('.jpg','.jpeg','.png')))
    rows=[]
    with torch.no_grad():
        for i in range(0,len(files),32):
            batch=files[i:i+32]
            xs=torch.stack([load_img(os.path.join(a.images,f)) for f in batch])
            for f,p in zip(batch,decode(model(xs))): rows.append([f,p])
    if a.lex_threshold<=100 and lex:
        from rapidfuzz import fuzz, process
        for r in rows:
            if r[1]:
                m=process.extractOne(r[1],lex,scorer=fuzz.ratio)
                if m and m[1]>=a.lex_threshold: r[1]=m[0]
    with open(a.out,'w',newline='') as fh:
        w=csv.writer(fh); w.writerow(['filename','prediction']); w.writerows(rows)
    print(f"wrote {len(rows)} predictions to {a.out}")
if __name__=='__main__': main()
