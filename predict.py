import re, math, argparse, json, os
import numpy as np
import pandas as pd
import joblib
import torch
from collections import Counter
from sentence_transformers import SentenceTransformer

EMBED_MODEL = 'intfloat/multilingual-e5-small'
MAX_CHARS = 10000

def crop(t):
    return t if len(t) <= MAX_CHARS else t[:7000] + '\n' + t[-3000:]

def feature(t):
    t = crop(t)
    n = max(len(t), 1)
    words = re.findall(r'\b\w+\b', t.lower())
    w = max(len(words), 1)
    lens = [len(s.split()) for s in re.split(r'[.!?]+',t) if s.strip()] or [0]
    freq = Counter(words)
    char = Counter(t)
    entropy = -sum((v/n)*math.log(v/n) for v in char.values())
    lines = t.splitlines() or ['']
    return [
        len(set(words))/w, np.mean([len(x) for x in words] or [0]),
        np.mean(lens), np.std(lens), entropy,
        sum(v==1 for v in freq.values())/w, sum(v for v in freq.values() if v>=3)/w,
        len(set(lines))/len(lines), np.mean([len(x) for x in lines]),
        sum(c.isupper() for c in t)/n, sum(c.isdigit() for c in t)/n,
        sum(c.isspace() for c in t)/n,
        *[t.count(c)/n for c in '.,:;!?-—()[]*#/"«»'],
        t.count('\n')/n, t.count('\n\n')/n,
        len(re.findall(r'https?://|www\.',t))/n,
        len(re.findall(r'(?m)^\s*(?:[-*•]|\d+\.)\s',t))/len(lines),
        len(re.findall(r'(?m)^\s*#{1,6}\s',t))/len(lines),
        len(re.findall(r'[А-Яа-яЁё]',t))/n,
        len(re.findall(r'[A-Za-z]',t))/n,
    ]

def features(texts):
    return np.array([feature(t) for t in texts],dtype=np.float32)

def load_encoder():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = SentenceTransformer(EMBED_MODEL, device=device)
    enc.max_seq_length = 256
    if device == 'cuda':
        enc.half()
    return enc

def embeddings(texts, enc):
    texts = list(texts)
    a = ['passage: '+t[:1600] for t in texts]
    b = ['passage: '+t[-1600:] for t in texts]
    z = enc.encode(a+b,batch_size=48,normalize_embeddings=True,
                   show_progress_bar=True,convert_to_numpy=True).astype('float32')
    return np.concatenate([z[:len(texts)],z[len(texts):]],axis=1)

def predict_scores(texts, pack, enc):
    texts = list(texts)
    parts = np.column_stack([
        pack['tfidf'].predict_proba([crop(t) for t in texts])[:,1],
        pack['style'].predict_proba(features(texts))[:,1],
        pack['embedding'].predict_proba(embeddings(texts,enc))[:,1],
    ])
    return parts @ pack['weights']

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--model',default=os.path.join(os.path.dirname(__file__),'model.joblib'))
    args = p.parse_args()
    torch.manual_seed(42)
    df = pd.read_json(args.input,lines=True,dtype={'id':str})
    pack = joblib.load(args.model)
    enc = load_encoder()
    s = predict_scores(df.text.fillna('').astype(str),pack,enc)
    assert np.isfinite(s).all()
    pd.DataFrame({'id':df.id,'score':s,'pred':(s>=pack['threshold']).astype(int)}).to_csv(args.output,index=False)

if __name__ == '__main__':
    main()
