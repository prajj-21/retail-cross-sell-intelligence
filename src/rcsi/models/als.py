"""Implicit-feedback collaborative filtering (ALS, Hu, Koren & Volinsky 2008).

Why a NumPy implementation instead of ``pyspark.ml.recommendation.ALS``?
  * the learned model is just two factor matrices, so it can be packaged into an MLflow
    pyfunc and executed in a standard (non-Spark) Model Serving container;
  * at POC scale (10k x 500) a single node trains in seconds.
  The algorithm and hyper-parameters are identical in meaning to Spark ALS
  (rank, regParam, alpha, implicitPrefs=True); docs/low_level_design.md describes the
  switch to Spark ALS for client-scale data (factors are exported the same way).

Model
-----
r_ui  = interaction strength (decayed purchases + engagement)       (implicit signal)
p_ui  = 1 if r_ui > 0 else 0                                         (preference)
c_ui  = 1 + alpha * r_ui                                             (confidence)
minimise  sum_ui c_ui (p_ui - x_u·y_i)^2 + lambda (|x_u|^2 + |y_i|^2)

Alternating closed-form updates (one small linear system per user / item):
x_u = (YᵀY + Yᵀ(C_u − I)Y + λI)⁻¹ Yᵀ C_u p_u
The YᵀY term is shared, so each update only touches the items the user interacted with.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .base import Recommender, TrainingData


def _als_half_step(fixed: np.ndarray, conf: sparse.csr_matrix, reg: float) -> np.ndarray:
    """Solve for all rows of the free factor matrix given the fixed one."""
    n_rows, k = conf.shape[0], fixed.shape[1]
    out = np.zeros((n_rows, k))
    gram = fixed.T @ fixed
    eye = reg * np.eye(k)
    indptr, indices, data = conf.indptr, conf.indices, conf.data
    for u in range(n_rows):
        s, e = indptr[u], indptr[u + 1]
        if s == e:
            continue
        idx = indices[s:e]
        c = data[s:e]                         # confidence values c_ui (>1)
        Yi = fixed[idx]
        A = gram + (Yi.T * (c - 1.0)) @ Yi + eye
        b = Yi.T @ c                          # p_ui = 1 for observed items
        out[u] = np.linalg.solve(A, b)
    return out


class ALSRecommender(Recommender):
    name = "als"

    def __init__(self, factors: int = 32, regularization: float = 0.1, alpha: float = 20.0,
                 iterations: int = 12, seed: int = 7):
        self.factors = int(factors)
        self.regularization = float(regularization)
        self.alpha = float(alpha)
        self.iterations = int(iterations)
        self.seed = int(seed)
        self.user_ids: np.ndarray = np.array([])
        self.item_ids: np.ndarray = np.array([])
        self.user_factors: np.ndarray = np.zeros((0, 0))
        self.item_factors: np.ndarray = np.zeros((0, 0))
        self.loss_history: list[float] = []

    @property
    def params(self) -> dict:
        return dict(factors=self.factors, regularization=self.regularization, alpha=self.alpha,
                    iterations=self.iterations, seed=self.seed)

    def fit(self, td: TrainingData) -> "ALSRecommender":
        inter = td.interactions[td.interactions["strength"] > 0]
        self.item_ids = td.products["product_id"].to_numpy()       # whole catalogue
        self.user_ids = np.sort(inter["customer_id"].unique())
        u_idx = pd.Index(self.user_ids).get_indexer(inter["customer_id"])
        i_idx = pd.Index(self.item_ids).get_indexer(inter["product_id"])
        keep = i_idx >= 0
        conf = sparse.csr_matrix((1.0 + self.alpha * inter["strength"].to_numpy()[keep], (u_idx[keep], i_idx[keep])),
                                 shape=(len(self.user_ids), len(self.item_ids)))
        rng = np.random.default_rng(self.seed)
        X = rng.normal(0, 0.01, (conf.shape[0], self.factors))
        Y = rng.normal(0, 0.01, (conf.shape[1], self.factors))
        conf_t = conf.T.tocsr()
        self.loss_history = []
        for _ in range(self.iterations):
            X = _als_half_step(Y, conf, self.regularization)
            Y = _als_half_step(X, conf_t, self.regularization)
            self.loss_history.append(self._loss(conf, X, Y))
        self.user_factors, self.item_factors = X, Y
        return self

    def _loss(self, conf: sparse.csr_matrix, X: np.ndarray, Y: np.ndarray) -> float:
        """Weighted squared error on observed entries + regularisation (monitoring only)."""
        coo = conf.tocoo()
        pred = np.einsum("ij,ij->i", X[coo.row], Y[coo.col])
        return float((coo.data * (1 - pred) ** 2).sum() + self.regularization * ((X ** 2).sum() + (Y ** 2).sum()))

    def known(self, customer_ids) -> np.ndarray:
        return pd.Index(self.user_ids).get_indexer(pd.Series(list(customer_ids))) >= 0

    def candidates(self, customer_ids, top_n: int = 100, owned: pd.DataFrame | None = None) -> pd.DataFrame:
        cols = ["customer_id", "product_id", "score", "evidence_type"]
        ids = pd.unique(pd.Series(list(customer_ids)))
        uidx = pd.Index(self.user_ids).get_indexer(ids)
        ids, uidx = ids[uidx >= 0], uidx[uidx >= 0]
        if len(ids) == 0:
            return pd.DataFrame(columns=cols)
        owned_idx = None
        if owned is not None and len(owned):
            o = owned[owned["customer_id"].isin(ids)]
            owned_idx = (pd.Index(ids).get_indexer(o["customer_id"]), pd.Index(self.item_ids).get_indexer(o["product_id"]))
        n = min(top_n, len(self.item_ids))
        frames = []
        for s in range(0, len(ids), 4096):
            sl = slice(s, s + 4096)
            scores = self.user_factors[uidx[sl]] @ self.item_factors.T
            if owned_idx is not None:
                m = (owned_idx[0] >= s) & (owned_idx[0] < s + scores.shape[0]) & (owned_idx[1] >= 0)
                scores[owned_idx[0][m] - s, owned_idx[1][m]] = -np.inf
            top = np.argpartition(-scores, n - 1, axis=1)[:, :n]
            rows = np.repeat(np.arange(scores.shape[0]), n)
            vals = scores[rows, top.ravel()]
            df = pd.DataFrame({"customer_id": np.repeat(ids[sl], n), "product_id": self.item_ids[top.ravel()],
                               "score": vals})
            frames.append(df[np.isfinite(df["score"])])
        out = pd.concat(frames, ignore_index=True)
        out["evidence_type"] = "collaborative_filtering"
        return out.sort_values(["customer_id", "score"], ascending=[True, False]).reset_index(drop=True)[cols]

    def _save(self, path: Path) -> None:
        np.savez_compressed(path / "factors.npz", user_ids=self.user_ids.astype(str), item_ids=self.item_ids.astype(str),
                            user_factors=self.user_factors, item_factors=self.item_factors,
                            loss_history=np.array(self.loss_history))

    def _load(self, path: Path) -> None:
        z = np.load(path / "factors.npz", allow_pickle=False)
        self.user_ids, self.item_ids = z["user_ids"].astype(object), z["item_ids"].astype(object)
        self.user_factors, self.item_factors = z["user_factors"], z["item_factors"]
        self.loss_history = z["loss_history"].tolist()
