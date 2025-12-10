from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import numpy as np
from scipy import signal
from sklearn.linear_model import LogisticRegression
import pandas as pd

app = FastAPI()

# Gelen veri formatı
class Answers(BaseModel):
    values: List[int] # 54 sorunun cevabı (0-4 arası)

# Ağırlıkları yükle (Basitleştirilmiş, dosya yoksa default)
def get_weights():
    try:
        df = pd.read_excel("divorce_data excel.xltx")
        X = df.iloc[:, 0:54].values
        y = df.iloc[:, -1].values
        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)
        weights = np.abs(model.coef_[0])
    except:
        weights = np.ones(54) * 0.5
    return weights

weights = get_weights()

@app.post("/analyze")
def analyze_relationship(data: Answers):
    user_answers = np.array(data.values)
    Qn = user_answers / 4.0
    
    # Grupları tanımla
    groups_idx = {
        'A': list(range(9, 20)), 'B': list(range(4, 9)), 'C': list(range(20, 30)),
        'D': list(range(0, 4)),  'E': list(range(30, 41)), 'F': list(range(41, 47)),
        'G': list(range(47, 54))
    }
    
    # Grup Ağırlıklarını Hesapla
    group_weights = {}
    for key, idxs in groups_idx.items():
        group_weights[key] = np.mean(weights[idxs])
    w_total = sum(group_weights.values())
    for key in group_weights:
        group_weights[key] /= w_total
        
    # Skorları Hesapla
    scores = {key: np.mean(Qn[idxs]) for key, idxs in groups_idx.items()}
    An, Bn, Cn = scores['A'], scores['B'], scores['C']
    Dn, En, Fn, Gn = scores['D'], scores['E'], scores['F'], scores['G']
    
    # Parametreler
    w = group_weights
    sum_neg = w['E'] + w['F'] + w['G'] + w['C']
    score_neg = (w['E']*En + w['F']*Fn + w['G']*Gn + w['C']*Cn) / sum_neg
    
    sum_pos = w['A'] + w['B'] + w['D']
    score_pos = (w['A']*An + w['B']*Bn + w['D']*Dn) / sum_pos
    
    zeta = 0.6 + (0.7 * (score_pos - score_neg))
    zeta = max(0.1, min(zeta, 1.5))
    
    wn = 1.5 + (2.5 * score_neg)
    wn = max(0.5, min(wn, 4.0))
    
    # 5. Derece Sistem Oluşturma
    num_core = [wn**2]
    den_core = [1, 2*zeta*wn, wn**2]
    
    pA = 2 + (3 * An)
    pB = 3 + (3 * Bn)
    
    is_unstable = False
    if Gn > 0.8:
        den_G = [1, -0.5]
        is_unstable = True
    else:
        den_G = [0.1, 1]
        
    den_slow = np.convolve([1/pA, 1], [1/pB, 1])
    den_slow = np.convolve(den_slow, den_G)
    
    num_zero = [-1/(1.5/Cn), 1] if Cn > 0.6 else [0.5, 1]
    
    num_final = np.convolve(num_core, num_zero)
    den_final = np.convolve(den_core, den_slow)
    
    # Step Response Hesapla (Grafik verisi için)
    system = signal.TransferFunction(num_final, den_final)
    t, y = signal.step(system, N=200)
    
    # Frontend'e gönderilecek veri
    return {
        "zeta": round(zeta, 2),
        "wn": round(wn, 2),
        "is_unstable": is_unstable,
        "happiness_score": round(score_pos - (0.5 * score_neg), 2),
        "plot_data": {
            "time": t.tolist(),
            "amplitude": y.tolist()
        }
    }