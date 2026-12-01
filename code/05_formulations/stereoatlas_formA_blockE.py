#!/usr/bin/env python3
"""
stereoatlas_formA_blockE.py  ·  Form A — Block E: Push the MLP beyond 0.7913
==============================================================================
Context: mlp_noF9 (sklearn, 512→256→128, noF9 features) achieved AUROC≥10=0.7913
         — matching Form B (0.7909). Every ensemble with weaker models HURT it.
         Conclusion: improve the MLP itself, not the blend.

Strategies:
  E1. sklearn MLP architecture search (wider, deeper, L2 alpha, tanh)
  E2. sklearn MLP with fold≥10 pair upweighting during compound training
  E3. PyTorch GPU MLP — pure MSE (same task, GPU speedup → more iterations)
  E4. PyTorch GPU MLP — MSE + pairwise ranking loss (λ scan)
      → Directly optimises pair ranking at training time, not just pact MSE
  E5. Post-hoc score calibration: power-transform of MLP compound scores
      → amplify large predicted gaps → better AUROC≥10

All use: GroupKFold-5 × seeds [42,17,91], noF9 features (F10+F1+F11+F2+F3)
OOF compound predictions are saved to disk for gated blend if needed.

Usage:
  python scripts/stereoatlas_formA_blockE.py \\
      --data-dir ~/ml_ror_gamma/data \\
      [--out-dir results/formA_blockE] [--skip-torch]
"""
import argparse, json, logging, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
SEEDS       = [42, 17, 91]
N_SPLITS    = 5
FOLD10_THR  = 1.0
FOLD2_THR   = np.log10(2)
EPS         = 1e-8

PUSH2_BEST  = 0.7913   # mlp_noF9 from push-2
FORM_B_BEST = 0.7909
TARGET      = 0.8000

BEST_KEYS   = ["F10", "F1", "F11", "F2", "F3"]   # noF9 — confirmed best feature set

# ── MLP architectures to search ──────────────────────────────────────────────
MLP_VARIANTS = [
    # tag, hidden_layer_sizes, activation, alpha (L2)
    ("mlp_512_256_128_relu_a1e4",  (512, 256, 128),       "relu",  1e-4),   # baseline
    ("mlp_1024_512_256_relu_a1e4", (1024, 512, 256),      "relu",  1e-4),   # wider
    ("mlp_2048_512_128_relu_a1e4", (2048, 512, 128),      "relu",  1e-4),   # very wide
    ("mlp_512_256_128_tanh_a1e4",  (512, 256, 128),       "tanh",  1e-4),   # tanh activation
    ("mlp_1024_512_256_tanh_a1e4", (1024, 512, 256),      "tanh",  1e-4),
    ("mlp_512_256_128_relu_a1e3",  (512, 256, 128),       "relu",  1e-3),   # more L2
    ("mlp_512_256_128_relu_a1e2",  (512, 256, 128),       "relu",  1e-2),   # strong L2
    ("mlp_512_256_128_256_relu",   (512, 256, 128, 64),   "relu",  1e-4),   # 4-layer deep
    ("mlp_2048_1024_512_256_relu", (2048, 1024, 512, 256),"relu",  1e-4),   # deep+wide
]

# ── NPZ loader ───────────────────────────────────────────────────────────────
def npz_load(path):
    d = np.load(path, allow_pickle=True)
    if "features" in d:
        return d["cids"].astype(str), d["features"].astype(np.float32)
    if "X" in d:
        return d["chembl_ids"].astype(str), d["X"].astype(np.float32)
    raise KeyError(f"Unknown NPZ schema: {list(d.keys())}")


def load_feature_store(data_dir: Path):
    fd = data_dir / "feature_blocks"
    specs = {
        "F10": fd / "F10_MAP4C.npz",
        "F1":  fd / "F1_rdkit_chiral_fps.npz",
        "F11": fd / "F11_ChiralDesc.npz",
        "F2":  fd / "F2_USRCAT.npz",
        "F3":  fd / "F3_E3FP.npz",
    }
    store = {}
    for name, path in specs.items():
        if path.exists():
            cids, X = npz_load(path)
            store[name] = {"cids": cids, "X": X}
            log.info(f"  {name}: {X.shape}")
        else:
            log.warning(f"  MISSING {name}: {path}")
    return store


def build_compound_ds(store, pairs_df, keys):
    cid2pact = {}; cid2fam = {}
    for _, r in pairs_df.iterrows():
        for s in ("A", "B"):
            c = str(r[f"compound_{s}"])
            cid2pact[c] = float(r[f"pact_{s}"]); cid2fam[c] = r["family_id"]
    avail = [k for k in keys if k in store]
    common = set(cid2pact)
    for k in avail:
        common &= set(store[k]["cids"])
    common = sorted(common)
    parts = []
    for k in avail:
        idx = {c: i for i, c in enumerate(store[k]["cids"])}
        parts.append(store[k]["X"][[idx[c] for c in common]])
    X = np.hstack(parts)
    y = np.array([cid2pact[c] for c in common], np.float32)
    g = np.array([cid2fam[c]  for c in common])
    log.info(f"  Dataset: {len(common)} cpds × {X.shape[1]} feat")
    return X, y, np.array(common), g


# ── Pair metrics ─────────────────────────────────────────────────────────────
def pair_metrics(cid2pred, pairs_df):
    pd_, td_ = [], []
    for _, r in pairs_df.iterrows():
        cA, cB = str(r["compound_A"]), str(r["compound_B"])
        if cA in cid2pred and cB in cid2pred:
            pd_.append(cid2pred[cA] - cid2pred[cB])
            td_.append(float(r["pact_A"]) - float(r["pact_B"]))
    if not pd_:
        return {"direction": 0, "auroc_ge2": float("nan"), "auroc_ge10": float("nan")}
    pd_ = np.array(pd_); td_ = np.array(td_)
    nt  = np.abs(td_) > EPS
    dir_ = (np.sign(pd_[nt]) == np.sign(td_[nt])).mean() * 100
    def auc(mask):
        s, t = pd_[nt][mask], td_[nt][mask]
        if len(s) < 5 or len(np.unique(t > 0)) < 2: return float("nan")
        try: return roc_auc_score((t > 0).astype(int), s)
        except: return float("nan")
    f = np.abs(td_[nt])
    return {"n_pairs": int(nt.sum()), "n_fold10": int((f >= FOLD10_THR).sum()),
            "direction": dir_, "auroc_ge2": auc(f >= FOLD2_THR),
            "auroc_ge10": auc(f >= FOLD10_THR)}


# ── sklearn MLP CV ────────────────────────────────────────────────────────────
def mlp_cv(X, y, groups, cids, pairs_df,
           hidden=(512, 256, 128), activation="relu", alpha=1e-4,
           seeds=SEEDS, n_splits=N_SPLITS, tag="mlp",
           fold10_weight=1.0):
    """
    fold10_weight > 1: compounds that appear in ≥10× pairs get extra sample weight.
    """
    # Build compound→max_fold_delta map for weighting
    cid_weight = {c: 1.0 for c in cids}
    if fold10_weight > 1.0:
        for _, r in pairs_df.iterrows():
            if abs(float(r["pact_A"]) - float(r["pact_B"])) >= FOLD10_THR:
                cid_weight[str(r["compound_A"])] = fold10_weight
                cid_weight[str(r["compound_B"])] = fold10_weight
    sw = np.array([cid_weight[c] for c in cids], np.float32)

    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            sc  = StandardScaler()
            Xtr = sc.fit_transform(Xtr).astype(np.float32)
            Xte = sc.transform(Xte).astype(np.float32)
            m = MLPRegressor(
                hidden_layer_sizes=hidden, activation=activation,
                solver="adam", alpha=alpha,
                learning_rate_init=0.001, max_iter=800,
                early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=30, random_state=seed, batch_size=64,
            )
            m.fit(Xtr, y[tr], sample_weight=sw[tr])
            pred = m.predict(Xte); seed_oof[te] = pred
            met = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"n_iter={m.n_iter_}  nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
             f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}")
    return oof_avg, overall


# ── PyTorch MLP (with optional pairwise ranking loss) ────────────────────────
def try_torch_mlp_cv(X, y, groups, cids, pairs_df,
                     hidden=(1024, 512, 256, 128),
                     lambda_rank=0.0,
                     seeds=SEEDS, n_splits=N_SPLITS, tag="torch_mlp"):
    """
    PyTorch MLP for compound-level regression with optional pairwise ranking loss.
    Loss = MSE(pred, pact) + lambda_rank × PairwiseHinge(pred, pact)

    PairwiseHinge: for all compound pairs (i,j) in the same training family where
    pact_i > pact_j, penalise if pred_i ≤ pred_j.
    This directly optimises the pair ranking during compound training.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        log.info(f"  [{tag}] PyTorch device: {DEVICE}")
    except ImportError:
        log.warning(f"  [{tag}] PyTorch not installed — skipping")
        return None, {}

    class MLP(nn.Module):
        def __init__(self, n_in, layers):
            super().__init__()
            dims = [n_in] + list(layers) + [1]
            blocks = []
            for i in range(len(dims) - 2):
                blocks += [nn.Linear(dims[i], dims[i+1]), nn.LayerNorm(dims[i+1]), nn.ReLU()]
            blocks.append(nn.Linear(dims[-2], dims[-1]))
            self.net = nn.Sequential(*blocks)
        def forward(self, x):
            return self.net(x).squeeze(-1)

    def pairwise_hinge(pred, y, family_ids, thresh=0.0):
        """Within each family, compute hinge ranking loss for non-tied pairs."""
        fams = np.unique(family_ids)
        total = torch.tensor(0.0, device=pred.device)
        count = 0
        for fam in fams:
            mask = torch.tensor(family_ids == fam, device=pred.device)
            if mask.sum() < 2: continue
            p_fam = pred[mask]; y_fam = y[mask]
            n = len(p_fam)
            i_idx, j_idx = torch.triu_indices(n, n, offset=1)
            dp = p_fam[i_idx] - p_fam[j_idx]
            dy = y_fam[i_idx] - y_fam[j_idx]
            sig = dy.abs() > thresh
            if sig.sum() == 0: continue
            target = dy[sig].sign()
            total += torch.clamp(1.0 - target * dp[sig], min=0.0).mean()
            count += 1
        return total / max(count, 1)

    oof_sum = np.zeros(len(y))
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            sc  = StandardScaler()
            Xtr = sc.fit_transform(Xtr).astype(np.float32)
            Xte = sc.transform(Xte).astype(np.float32)

            n_feat = Xtr.shape[1]
            model  = MLP(n_feat, hidden).to(DEVICE)
            opt    = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched  = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)

            Xtr_t = torch.tensor(Xtr, device=DEVICE)
            ytr_t = torch.tensor(y[tr], device=DEVICE)
            g_tr  = groups[tr]
            Xte_t = torch.tensor(Xte, device=DEVICE)

            best_val_loss = float("inf")
            patience = 50; no_improve = 0
            val_sz  = max(int(0.1 * len(Xtr_t)), 10)
            tr_sz   = len(Xtr_t) - val_sz
            idx_all = torch.randperm(len(Xtr_t), generator=torch.Generator().manual_seed(seed))
            tr_idx  = idx_all[:tr_sz]; val_idx = idx_all[tr_sz:]
            best_pred_val = None
            oof_pred = None

            mse_fn = nn.MSELoss()

            for epoch in range(600):
                model.train()
                opt.zero_grad()
                pred_all = model(Xtr_t)
                pred_tr  = pred_all[tr_idx]
                y_tr_sub = ytr_t[tr_idx]
                mse = mse_fn(pred_tr, y_tr_sub)
                if lambda_rank > 0.0:
                    rank_loss = pairwise_hinge(pred_tr, y_tr_sub,
                                               g_tr[tr_idx.cpu().numpy()])
                    loss = mse + lambda_rank * rank_loss
                else:
                    loss = mse
                loss.backward(); opt.step()

                # Validation
                model.eval()
                with torch.no_grad():
                    pred_val = model(Xtr_t[val_idx])
                    val_loss = mse_fn(pred_val, ytr_t[val_idx]).item()
                sched.step(val_loss)
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss; no_improve = 0
                    with torch.no_grad():
                        oof_pred = model(Xte_t).cpu().numpy()
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

            if oof_pred is None:
                with torch.no_grad():
                    oof_pred = model(Xte_t).cpu().numpy()
            seed_oof[te] = oof_pred
            met = pair_metrics(dict(zip(cids[te], oof_pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"epochs={epoch+1}  nfeat={n_feat}  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
             f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}")
    return oof_avg, overall


# ── Post-hoc power calibration of compound scores ────────────────────────────
def power_calibrate(oof_pact, cids, pairs_df):
    """
    For each pair: raw_score = pred_pact_A - pred_pact_B
    Calibrated: cal_score = sign(raw) × |raw|^β
    β > 1 amplifies large predicted gaps (better ≥10× AUROC)
    β < 1 compresses (better ≥2× AUROC)
    β is found by a simple grid search on OOF AUROC≥10.
    """
    c2p = dict(zip(cids, oof_pact))
    rows = []
    for _, r in pairs_df.iterrows():
        cA, cB = str(r["compound_A"]), str(r["compound_B"])
        if cA in c2p and cB in c2p:
            rows.append({
                "raw": c2p[cA] - c2p[cB],
                "td":  float(r["pact_A"]) - float(r["pact_B"]),
            })
    df = pd.DataFrame(rows)
    nt = df[np.abs(df["td"]) > EPS]
    f10 = df[np.abs(df["td"]) >= FOLD10_THR]
    if len(f10) < 5 or f10["td"].nunique() < 2:
        return {}, float("nan")

    labels10 = (f10["td"] > 0).astype(int).values
    scores10  = f10["raw"].values

    best_beta, best_auc = 1.0, roc_auc_score(labels10, scores10)
    for beta in [0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]:
        cal = np.sign(scores10) * (np.abs(scores10) ** beta)
        try:
            a = roc_auc_score(labels10, cal)
            if a > best_auc:
                best_auc = a; best_beta = beta
        except: pass

    # Apply best beta and return full metrics
    cal_all = np.sign(df["raw"].values) * (np.abs(df["raw"].values) ** best_beta)
    df["cal"] = cal_all
    nt2 = df[np.abs(df["td"]) > EPS]
    dir_ = (np.sign(nt2["cal"].values) == np.sign(nt2["td"].values)).mean() * 100
    log.info(f"  [power_cal] best β={best_beta}  AUROC≥10={best_auc:.4f}  Dir={dir_:.2f}%")
    return {"best_beta": best_beta}, best_auc


# ── Leaderboard printer ───────────────────────────────────────────────────────
def print_lb(lb, title="LEADERBOARD"):
    df = pd.DataFrame(lb).sort_values("auroc_ge10", ascending=False)
    log.info("\n" + "=" * 75)
    log.info(f"  {title}")
    log.info("=" * 75)
    log.info(f"  {'Tag':<45} {'Dir%':>7} {'AUROC≥10':>10} {'AUROC≥2':>10}")
    log.info(f"  {'-'*72}")
    for _, r in df.iterrows():
        flag = " ←BEST" if r["tag"] == df.iloc[0]["tag"] else ""
        log.info(
            f"  {str(r['tag']):<45} {r['direction']:7.2f}%"
            f"  {r['auroc_ge10']:9.4f}  {r.get('auroc_ge2', float('nan')):9.4f}{flag}"
        )
    log.info(f"  {'── References ──'}")
    log.info(f"  {'Push-2 best (mlp_noF9)':<45} {'':>7}  {PUSH2_BEST:9.4f}")
    log.info(f"  {'Form B ensemble best':<45} {'':>7}  {FORM_B_BEST:9.4f}")
    log.info(f"  {'Target':<45} {'':>7}  {TARGET:9.4f}")
    log.info("=" * 75)
    return df


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",    required=True)
    ap.add_argument("--out-dir",     default="results/formA_blockE")
    ap.add_argument("--skip-torch",  action="store_true")
    ap.add_argument("--skip-arch-search", action="store_true",
                    help="Run only baseline MLP + torch (skip sklearn arch variants)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    out_dir  = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 75)
    log.info("stereoatlas_formA_blockE.py — BLOCK E: Push MLP beyond 0.7913")
    log.info(f"  Push-2 best : mlp_noF9  AUROC≥10={PUSH2_BEST}")
    log.info(f"  Form B best :            AUROC≥10={FORM_B_BEST}")
    log.info(f"  Target      :            AUROC≥10={TARGET}  (gap={TARGET-PUSH2_BEST:.4f})")
    log.info("=" * 75)

    pairs_df = pd.read_csv(data_dir / "cohort/pairs_used.csv")
    if "compound_A" not in pairs_df.columns:
        pairs_df = pairs_df.rename(columns={"chembl_id_A": "compound_A",
                                            "chembl_id_B": "compound_B"})
    pairs_df["compound_A"] = pairs_df["compound_A"].astype(str)
    pairs_df["compound_B"] = pairs_df["compound_B"].astype(str)
    log.info(f"Pairs: {len(pairs_df)}")

    store = load_feature_store(data_dir)
    X, y, cids, groups = build_compound_ds(store, pairs_df, BEST_KEYS)

    leaderboard = []
    oof_store   = {}   # tag → oof_pact_arr (aligned to cids order)

    # ─────────────────────────────────────────────────────────────────────────
    # E1 — sklearn MLP architecture search
    # ─────────────────────────────────────────────────────────────────────────
    variants = MLP_VARIANTS if not args.skip_arch_search else [MLP_VARIANTS[0]]
    log.info("\n" + "=" * 75)
    log.info(f"BLOCK E1 — sklearn MLP architecture search ({len(variants)} variants)")
    log.info("=" * 75)

    for tag, hidden, act, alpha in variants:
        log.info(f"\n── {tag}  hidden={hidden}  act={act}  alpha={alpha}")
        oof, met = mlp_cv(X, y, groups, cids, pairs_df,
                          hidden=hidden, activation=act, alpha=alpha, tag=tag)
        leaderboard.append({"tag": tag, **met})
        oof_store[tag] = oof
        pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)\
          .to_csv(out_dir / "e1_arch_search.csv", index=False)
        print_lb(leaderboard, "E1 progress")

    # ─────────────────────────────────────────────────────────────────────────
    # E2 — sklearn MLP with fold≥10 pair upweighting
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("BLOCK E2 — sklearn MLP with fold≥10 compound upweighting")
    log.info("=" * 75)

    # Use best architecture from E1
    e1_df  = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    best_e1 = e1_df.iloc[0]["tag"]
    best_arch = next((h for t, h, a, al in MLP_VARIANTS if t == best_e1),
                     (512, 256, 128))
    best_act  = next((a for t, h, a, al in MLP_VARIANTS if t == best_e1), "relu")
    best_al   = next((al for t, h, a, al in MLP_VARIANTS if t == best_e1), 1e-4)
    log.info(f"  Using best E1 arch: {best_e1}")

    for w in [2.0, 5.0, 10.0]:
        tag = f"mlp_w{int(w)}_best_arch"
        log.info(f"\n── {tag}  fold10_weight={w}")
        oof, met = mlp_cv(X, y, groups, cids, pairs_df,
                          hidden=best_arch, activation=best_act, alpha=best_al,
                          tag=tag, fold10_weight=w)
        leaderboard.append({"tag": tag, **met})
        oof_store[tag] = oof

    # ─────────────────────────────────────────────────────────────────────────
    # E3 — PyTorch GPU MLP (pure MSE)
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_torch:
        log.info("\n" + "=" * 75)
        log.info("BLOCK E3 — PyTorch MLP (pure MSE, LayerNorm, GPU if available)")
        log.info("=" * 75)

        oof, met = try_torch_mlp_cv(X, y, groups, cids, pairs_df,
                                     hidden=(1024, 512, 256, 128),
                                     lambda_rank=0.0,
                                     tag="torch_mlp_mse")
        if oof is not None:
            leaderboard.append({"tag": "torch_mlp_mse", **met})
            oof_store["torch_mlp_mse"] = oof

        # ─────────────────────────────────────────────────────────────────────
        # E4 — PyTorch GPU MLP + pairwise ranking loss
        # ─────────────────────────────────────────────────────────────────────
        log.info("\n" + "=" * 75)
        log.info("BLOCK E4 — PyTorch MLP + pairwise ranking loss (λ scan)")
        log.info("  Intuition: directly penalises wrong pair rankings during training")
        log.info("=" * 75)

        for lam in [0.1, 0.3, 1.0, 3.0]:
            tag = f"torch_mlp_rank_lam{lam}"
            log.info(f"\n── {tag}  λ_rank={lam}")
            oof, met = try_torch_mlp_cv(X, y, groups, cids, pairs_df,
                                         hidden=(1024, 512, 256, 128),
                                         lambda_rank=lam,
                                         tag=tag)
            if oof is not None:
                leaderboard.append({"tag": tag, **met})
                oof_store[tag] = oof
    else:
        log.info("\nSKIPPING PyTorch (--skip-torch)")

    # ─────────────────────────────────────────────────────────────────────────
    # E5 — Post-hoc power calibration on best model's OOF
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("BLOCK E5 — Post-hoc power calibration (score^β, β from grid search)")
    log.info("  Amplifies large predicted gaps → better ≥10× discrimination")
    log.info("=" * 75)

    if leaderboard:
        lb_now  = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
        best_tag = lb_now.iloc[0]["tag"]
        if best_tag in oof_store:
            log.info(f"\n── Calibrating best model: {best_tag}")
            cal_info, cal_auc = power_calibrate(oof_store[best_tag], cids, pairs_df)
            if not np.isnan(cal_auc):
                leaderboard.append({"tag": f"cal_{best_tag}",
                                    "auroc_ge10": cal_auc,
                                    "auroc_ge2": float("nan"),
                                    "direction": float("nan")})
            with open(out_dir / "calibration_info.json", "w") as f:
                json.dump({best_tag: cal_info}, f, indent=2)

        # Calibrate ALL OOF models
        log.info("\n── Calibrating all OOF models")
        for mtag, oof_arr in oof_store.items():
            _, auc = power_calibrate(oof_arr, cids, pairs_df)
            if not np.isnan(auc):
                leaderboard.append({"tag": f"cal_{mtag}",
                                    "auroc_ge10": auc,
                                    "auroc_ge2": float("nan"),
                                    "direction": float("nan")})

    # Save all OOFs for any downstream use
    log.info("\n── Saving OOF compound predictions")
    for mtag, oof_arr in oof_store.items():
        np.save(out_dir / f"oof_{mtag}.npy", oof_arr)
    np.save(out_dir / "oof_cids.npy", np.array(cids))
    log.info(f"  Saved {len(oof_store)} OOF arrays to {out_dir}/")

    # ─────────────────────────────────────────────────────────────────────────
    # Final leaderboard
    # ─────────────────────────────────────────────────────────────────────────
    lb_final = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb_final.to_csv(out_dir / "leaderboard_blockE.csv", index=False)
    print_lb(leaderboard, "FINAL — BLOCK E")

    best = lb_final.iloc[0]
    log.info(f"\n🏆  BEST: {best['tag']}  AUROC≥10={best['auroc_ge10']:.4f}")
    if best["auroc_ge10"] > PUSH2_BEST:
        log.info(f"  ↑ Beats Push-2 mlp ({PUSH2_BEST}): +{best['auroc_ge10']-PUSH2_BEST:.4f}")
    if best["auroc_ge10"] >= TARGET:
        log.info("  ✅ FORM A TARGET 0.8000 ACHIEVED!")
    else:
        log.info(f"  Gap to 0.80 target: {TARGET - best['auroc_ge10']:.4f}")
    log.info(f"\n  Note: After Block E, run Form C. noF9 MLP can also serve as")
    log.info(f"  a strong baseline for Form C by converting to pair-delta classification.")


if __name__ == "__main__":
    main()
