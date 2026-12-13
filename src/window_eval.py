"""Сравнение скоринга «только начало» и «начало + конец» на OOF-фолдах public."""
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from train_enc import load_model, predict_windows

rows = []
for k in range(5):
    ev = pd.read_parquet(f"data/sets/public_f{k}.parquet")
    tok, model = load_model(f"runs/m/xlmr_pub_f{k}/model", "eager")
    model.cuda().eval()
    s = predict_windows(model, tok, ev.text.tolist(), 512, 32)
    pd.DataFrame({"id": ev.id, "score": s}).to_parquet(f"runs/m/xlmr_pubwin/public_f{k}_scores.parquet", index=False)
    del model
    torch.cuda.empty_cache()
    print(k, flush=True)
