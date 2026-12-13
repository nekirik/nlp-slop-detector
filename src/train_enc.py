"""Дообучение трансформера (энкодер или LLM с головой классификации) на бинарную метку."""
import argparse
import json
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_model(name, attn, lora=0):
    if os.path.exists(os.path.join(name, "adapter_config.json")):
        from peft import PeftModel
        base = json.load(open(os.path.join(name, "adapter_config.json")))["base_model_name_or_path"]
        tok, model = load_model(base, attn)
        return tok, PeftModel.from_pretrained(model, name)
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"num_labels": 1, "torch_dtype": torch.bfloat16 if "qwen" in name.lower() else torch.float32}
    if attn:
        kw["attn_implementation"] = attn
    model = AutoModelForSequenceClassification.from_pretrained(name, **kw)
    model.config.pad_token_id = tok.pad_token_id
    if lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(task_type="SEQ_CLS", r=lora, lora_alpha=2 * lora, lora_dropout=0.05,
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    return tok, model


def tail_texts(tok, texts, max_len):
    """Последние max_len токенов документа длиннее max_len токенов; для коротких — None."""
    out = []
    for t in texts:
        ids = tok(t[-max_len * 8:], add_special_tokens=False)["input_ids"]
        full = len(tok(t[:max_len * 8], add_special_tokens=False)["input_ids"]) > max_len - 2
        out.append(tok.decode(ids[-(max_len - 2):]) if full else None)
    return out


def predict_windows(model, tok, texts, max_len, bs):
    """Среднее логитов по началу и концу документа (для длинных), иначе логит начала."""
    head = predict(model, tok, texts, max_len, bs)
    tails = tail_texts(tok, texts, max_len)
    idx = [i for i, t in enumerate(tails) if t is not None]
    if idx:
        tail = predict(model, tok, [tails[i] for i in idx], max_len, bs)
        head[idx] = (head[idx] + tail) / 2
    return head


@torch.no_grad()
def predict(model, tok, texts, max_len, bs, device="cuda"):
    model.eval()
    order = np.argsort([-len(t) for t in texts], kind="stable")
    out = np.zeros(len(texts), dtype=np.float64)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([texts[i][:max_len * 8] for i in idx], truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[idx] = model(**enc).logits[:, 0].float().cpu().numpy()
        if (b // bs) % 100 == 0:
            print(f"predict {b}/{len(texts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="parquet: text, label, split")
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    ap.add_argument("--attn", default="")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", nargs="*", default=[], help="parquet-файлы для скоринга после обучения")
    ap.add_argument("--train_splits", default="train")
    ap.add_argument("--exclude_generator", default="")
    ap.add_argument("--ckpt_every", type=int, default=200)
    ap.add_argument("--lora", type=int, default=0, help="ранг LoRA; 0 — полное дообучение")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()

    set_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_parquet(a.train)
    tr = df[df.split.isin(a.train_splits.split(","))].sample(frac=1, random_state=a.seed).reset_index(drop=True)
    if a.exclude_generator:
        tr = tr[tr.generator != a.exclude_generator].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    final = f"{a.out_dir}/model"
    if os.path.exists(f"{final}/config.json"):
        tok, model = load_model(final, a.attn)
        model.cuda()
    else:
        tok, model = train(a, tr)
        model.save_pretrained(final, safe_serialization=True)
        tok.save_pretrained(final)
    sets = ([("val", va)] if len(va) else []) + [(os.path.basename(p).replace(".parquet", ""), p) for p in a.eval]
    metrics = {}
    for name, ev in sets:
        out = f"{a.out_dir}/{name}_scores.parquet"
        ev = ev if isinstance(ev, pd.DataFrame) else pd.read_parquet(ev)
        if not os.path.exists(out):
            s = predict(model, tok, ev.text.tolist(), a.max_len, a.bs * 2)
            pd.DataFrame({"id": ev.id, "score": s}).to_parquet(out, index=False)
        sc = ev[["id"] + (["label"] if "label" in ev else [])].merge(pd.read_parquet(out), on="id")
        if "label" in sc and sc.label.nunique() == 2:
            metrics[name] = {"roc_auc": roc_auc_score(sc.label, sc.score),
                             "pr_auc": average_precision_score(sc.label, sc.score)}
    print(json.dumps(metrics, indent=1))
    json.dump(metrics, open(f"{a.out_dir}/metrics.json", "w"), indent=1)
    shutil.rmtree(ckpt_dir(a), ignore_errors=True)


def ckpt_dir(a):
    return os.path.join("/dev/shm/koionko/ckpt", a.out_dir.strip("/").replace("/", "_"))


def train(a, tr):
    tok, model = load_model(a.model, a.attn, a.lora)
    model.cuda()
    if "qwen" in a.model.lower():
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if a.lora:
            model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = int(len(tr) / a.bs * a.epochs)
    sch = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
    step = 0
    ck = ckpt_dir(a)
    if os.path.exists(f"{ck}/state.pt"):
        st = torch.load(f"{ck}/state.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"])
        step = st["step"]
        print(f"resume from step {step}", flush=True)
    lossf = torch.nn.BCEWithLogitsLoss()
    texts, labels = tr.text.tolist(), tr.label.values.astype(np.float32)
    per_epoch = len(tr) // a.bs
    t0 = time.time()
    model.train()
    while step < steps:
        epoch, pos = divmod(step, per_epoch)
        perm = np.random.RandomState(a.seed + epoch).permutation(len(tr))
        idx = perm[pos * a.bs:(pos + 1) * a.bs]
        enc = tok([texts[i][:a.max_len * 8] for i in idx], truncation=True, max_length=a.max_len,
                  padding=True, return_tensors="pt").to("cuda")
        y = torch.tensor(labels[idx], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(**enc).logits[:, 0].float()
        loss = lossf(logit, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 100 == 0:
            print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if step % a.ckpt_every == 0 and step < steps:
            os.makedirs(ck, exist_ok=True)
            trainable = {n for n, p in model.named_parameters() if p.requires_grad}
            torch.save({"model": {k: v for k, v in model.state_dict().items() if k in trainable or not a.lora}, "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "step": step}, f"{ck}/state.tmp")
            os.replace(f"{ck}/state.tmp", f"{ck}/state.pt")
    return tok, model


if __name__ == "__main__":
    main()
