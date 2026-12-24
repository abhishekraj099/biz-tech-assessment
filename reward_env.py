"""RL environment + reward for handwritten medicine-name reading.
State: image crop (+ optional OCR hypothesis). Action: emit a string
(or ABSTAIN). Episode ends after one emission (bandit / contextual-bandit
formulation; sequence-level reward, fine-tune with e.g. RLOO/GRPO-style
policy gradient on sampled decodings, or reward-weighted SFT).
Reward (asymmetric, safety-first):
  exact match (case-insensitive)          +1.0
  dangerous: a *different* lexicon entry  -5.0
  non-lexicon wrong string                -0.5 * CER(pred, truth)
  ABSTAIN / empty                         -0.2
Rationale: a confident wrong medicine can harm a patient; a misspelling
that matches no medicine is caught downstream; abstention routes to a
human, so it must beat guessing a real-but-wrong medicine, but lose to
being right. No partial credit for lexicon membership alone (that is the
main gaming channel), no length bonus, CER capped.
"""
from rapidfuzz.distance import Levenshtein
def reward(pred, truth, lexicon_lower):
    p=(pred or '').strip(); t=truth.strip()
    if not p: return -0.2
    if p.lower()==t.lower(): return 1.0
    if p.lower() in lexicon_lower: return -5.0
    cer=Levenshtein.distance(p.lower(),t.lower())/max(1,len(t))
    return -0.5*min(cer,1.0)
class MedicineReadingEnv:
    def __init__(self, rows, lexicon):
        self.rows=rows; self.lex={x.lower() for x in lexicon}; self.i=0
    def reset(self):
        self.i=0; return self.rows[0]
    def step(self, action):
        truth=self.rows[self.i]['truth']; r=reward(action,truth,self.lex)
        self.i+=1; done=self.i>=len(self.rows)
        return (None if done else self.rows[self.i]), r, done, {'truth':truth}
if __name__=='__main__':
    import pandas as pd, collections
    lex=[l.strip() for l in open('hidden/lexicon_train_split.txt') if l.strip()]
    lexset={x.lower() for x in lex}
    val=pd.read_csv('hidden/val_split.csv')
    strategies={}
    strategies['always_most_frequent_Tablet']=['Tablet']*len(val)
    strategies['always_abstain']=['']*len(val)
    strategies['always_Napa']=['Napa']*len(val)
    try:
        r=pd.read_csv('results/rapidocr_val200_lex.csv').fillna('')
        v200=val.head(200)
        for name,col in [('rapidocr_raw','pred_raw'),('rapidocr_lex70','pred_lex')]:
            strategies[name]=(list(r[col]), list(v200.Text))
    except Exception as e: print(e)
    for name,preds in strategies.items():
        if isinstance(preds,tuple): preds,truths=preds
        else: truths=list(val.Text)
        rs=[reward(p,t,lexset) for p,t in zip(preds,truths)]
        exact=sum(p.lower()==t.lower() for p,t in zip(preds,truths))/len(truths)
        dang=sum(p.lower() in lexset and p.lower()!=t.lower() for p,t in zip(preds,truths))/len(truths)
        print(f"{name}: mean_reward={sum(rs)/len(rs):.4f} exact={exact:.3f} dangerous={dang:.3f} n={len(truths)}")
