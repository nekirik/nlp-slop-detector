"""Признаки правдоподобия от пары causal LM (observer/performer): perplexity, Binoculars, энтропия, ранги."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FEATS = ["lp_obs", "lp_perf", "xent", "ent_obs", "ent_perf", "bino", "bino_rev", "lrank_obs", "top1_obs",
         "lp_obs_std", "lp_obs_q10", "lp_obs_q90", "lp_diff", "n_tok"]


class PairScorer:
    def __init__(self, observer, performer, max_tokens=1024, batch_size=16, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(observer)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(torch_dtype=torch.bfloat16, attn_implementation="eager")
        self.obs = AutoModelForCausalLM.from_pretrained(observer, **kw).to(device).eval()
        self.perf = AutoModelForCausalLM.from_pretrained(performer, **kw).to(device).eval()
        self.max_tokens, self.bs, self.device = max_tokens, batch_size, device

    @torch.no_grad()
    def _one(self, lo, lp, tgt):
        lso, lsp = lo.float().log_softmax(-1), lp.float().log_softmax(-1)
        tok_lo = lso.gather(-1, tgt[:, None])[:, 0]
        tok_lp = lsp.gather(-1, tgt[:, None])[:, 0]
        pp = lsp.exp()
        xent = -(pp * lso).sum(-1)
        ent_p = -(pp * lsp).sum(-1)
        del pp
        ent_o = -(lso.exp() * lso).sum(-1)
        rank = (lso > tok_lo[:, None]).sum(-1).float()
        v = tok_lo.cpu().numpy()
        f = {"lp_obs": tok_lo.mean(), "lp_perf": tok_lp.mean(), "xent": xent.mean(), "ent_obs": ent_o.mean(),
             "ent_perf": ent_p.mean(), "lrank_obs": torch.log1p(rank).mean(), "top1_obs": (rank == 0).float().mean()}
        f = {k: float(x) for k, x in f.items()}
        f["bino"] = -f["lp_obs"] / max(f["xent"], 1e-3)
        f["bino_rev"] = -f["lp_perf"] / max(f["ent_perf"], 1e-3)
        f["lp_obs_std"] = float(v.std())
        f["lp_obs_q10"] = float(np.quantile(v, 0.1))
        f["lp_obs_q90"] = float(np.quantile(v, 0.9))
        f["lp_diff"] = f["lp_perf"] - f["lp_obs"]
        f["n_tok"] = float(len(v))
        return [f[k] for k in FEATS]

    @torch.no_grad()
    def _batch(self, texts):
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_tokens)
        # У текста из одного токена нет следующего токена для оценки. Добавляем EOS.
        if enc["input_ids"].shape[1] < 2:
            enc["input_ids"] = torch.nn.functional.pad(enc["input_ids"], (0, 1), value=self.tok.eos_token_id)
            enc["attention_mask"] = torch.nn.functional.pad(enc["attention_mask"], (0, 1), value=0)
        short = enc["attention_mask"].sum(1) < 2
        enc["input_ids"][short, 1] = self.tok.eos_token_id
        enc["attention_mask"][short, 1] = 1
        enc = {k: v.to(self.device) for k, v in enc.items()}
        lo = self.obs(**enc).logits[:, :-1]
        lp = self.perf(**enc).logits[:, :-1]
        tgt = enc["input_ids"][:, 1:]
        n = enc["attention_mask"][:, 1:].sum(1).tolist()
        rows = []
        for i, k in enumerate(n):
            k = max(int(k), 1)
            rows.append(self._one(lo[i, :k], lp[i, :k], tgt[i, :k]))
        return np.array(rows, dtype=np.float32)

    def score(self, texts, log_every=0):
        texts = [t if t.strip() else "." for t in texts]
        lens = np.array([len(t) for t in texts])
        order = np.argsort(-lens, kind="stable")
        out = np.zeros((len(texts), len(FEATS)), dtype=np.float32)
        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            out[idx] = self._batch([texts[i][:self.max_tokens * 8] for i in idx])
            if log_every and (b // self.bs) % log_every == 0:
                print(f"lmfeat {b}/{len(texts)}", flush=True)
        return out
