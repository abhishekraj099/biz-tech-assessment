import pandas as pd, sys
from rapidfuzz import fuzz, process
def cer(a,b):
    # Levenshtein
    import difflib
    # use rapidfuzz distance
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a.lower(),b.lower())/max(1,len(b))
def lex_correct(pred, lex, thresh=70):
    if not pred.strip(): return pred,0
    m=process.extractOne(pred, lex, scorer=fuzz.ratio)
    if m and m[1]>=thresh: return m[0], m[1]
    return pred, (m[1] if m else 0)
def metrics(df, lex, label):
    lexset={x.lower() for x in lex}
    for col in ['pred_raw','pred_lex']:
        exact=(df.truth.str.lower()==df[col].str.lower()).mean()
        c=df.apply(lambda r: cer(r[col],r.truth),axis=1).mean()
        dang=df.apply(lambda r: r[col].lower() in lexset and r[col].lower()!=r.truth.lower(),axis=1).mean()
        print(f"{label} {col}: exact_ci={exact:.4f} CER={c:.4f} dangerous={dang:.4f} n={len(df)}")
if __name__=='__main__':
    lex=[l.strip() for l in open('hidden/lexicon_train_split.txt') if l.strip()]
    for path in sys.argv[1:]:
        df=pd.read_csv(path).fillna('')
        for th in [60,70,80]:
            df['pred_lex']=[lex_correct(p,lex,th)[0] for p in df.pred_raw]
            print('thresh',th); metrics(df,lex,path)
        df['pred_lex']=[lex_correct(p,lex,70)[0] for p in df.pred_raw]
        df.to_csv(path.replace('.csv','_lex.csv'),index=False)
