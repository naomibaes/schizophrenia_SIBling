# s3_model.py
# Static + Dynamic S³ (Semantic Signal Separation) for offline/TDM setups
# Naomi Baes & ChatGPT — 2025-11-06
# Patch: robust dynamic binning (no out-of-bounds), safe angular props, debug prints.

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Union, Literal, Tuple
import warnings
import numpy as np

from sklearn.decomposition import FastICA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.base import TransformerMixin
from sklearn.linear_model import LinearRegression

from sentence_transformers import SentenceTransformer
from rich.console import Console

NOT_MATCHING_ERROR = (
    "Embedding dim mismatch: doc embeddings have {n_dims} dims, "
    "vocab embeddings have {n_word_dims} dims."
)

def default_vectorizer() -> CountVectorizer:
    return CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w[\w\-']+\b",
        min_df=5,
    )

class NotFittedError(RuntimeError):
    pass

@dataclass
class _TopDocs:
    positive: List[List[Tuple[int, float]]]
    negative: List[List[Tuple[int, float]]]

class SemanticSignalSeparation:
    def __init__(
        self,
        n_components: int = 10,
        encoder: Union[str, SentenceTransformer] = "sentence-transformers/all-MiniLM-L6-v2",
        vectorizer: Optional[CountVectorizer] = None,
        decomposition: Optional[TransformerMixin] = None,
        max_iter: int = 200,
        feature_importance: Literal["axial", "angular", "combined"] = "combined",
        random_state: Optional[int] = None,
        device: Optional[str] = None,
        batch_size: int = 64,
        normalize: bool = True,
        tol: Optional[float] = None,
    ):
        self.n_components = int(n_components)
        self.feature_importance = feature_importance
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.device = device
        self.batch_size = int(batch_size)
        self.normalize = bool(normalize)
        self.tol = tol

        if isinstance(encoder, str):
            self.encoder_ = SentenceTransformer(
                encoder, device=(device or ("cuda" if self._has_cuda() else "cpu"))
            )
        else:
            self.encoder_ = encoder

        self.vectorizer = vectorizer if vectorizer is not None else default_vectorizer()

        if decomposition is None:
            ica_kwargs = dict(
                n_components=self.n_components,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
            if self.tol is not None:
                ica_kwargs["tol"] = self.tol
            self.decomposition = FastICA(**ica_kwargs)
        else:
            self.decomposition = decomposition

        # state
        self.embeddings: Optional[np.ndarray] = None
        self.vocab_embeddings: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.axial_components_: Optional[np.ndarray] = None
        self.topic_names_: Optional[List[str]] = None
        self._vocab: Optional[np.ndarray] = None
        self._top_docs: Optional[_TopDocs] = None

        # dynamic state
        self.time_bin_edges: Optional[List[datetime]] = None
        self.temporal_importance_: Optional[np.ndarray] = None
        self.axial_temporal_components_: Optional[np.ndarray] = None
        self.temporal_components_: Optional[np.ndarray] = None

    # ---------- utils ----------
    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def _encode(self, texts: List[str]) -> np.ndarray:
        X = self.encoder_.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return X.astype(np.float32, copy=False)

    def get_vocab(self) -> np.ndarray:
        if self._vocab is None:
            raise NotFittedError("Vectorizer not fitted yet.")
        return self._vocab

    # ---------- fit (static) ----------
    def fit_transform(
        self,
        raw_documents: List[str],
        y=None,
        embeddings: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        console = Console()
        self.embeddings = embeddings

        with console.status("S³: fitting"):
            if self.embeddings is None:
                console.log("Encoding documents (local model).")
                self.embeddings = self._encode(raw_documents)

            console.log("Decomposing embeddings with ICA.")
            if isinstance(self.decomposition, FastICA) and (y is not None):
                warnings.warn("FastICA ignores y; supervision is not used in static S³.")
            doc_topic = self.decomposition.fit_transform(self.embeddings)

            console.log("Extracting vocabulary.")
            self.vectorizer.fit(raw_documents)
            self._vocab = self.vectorizer.get_feature_names_out()
            console.log(f"Vocab size: {len(self._vocab)}")

            console.log("Encoding vocabulary (local model).")
            self.vocab_embeddings = self._encode(self._vocab.tolist())
            if self.vocab_embeddings.shape[1] != self.embeddings.shape[1]:
                raise ValueError(
                    NOT_MATCHING_ERROR.format(
                        n_dims=self.embeddings.shape[1],
                        n_word_dims=self.vocab_embeddings.shape[1],
                    )
                )

            console.log("Projecting vocabulary into topic space.")
            vocab_topic = self.decomposition.transform(self.vocab_embeddings)  # (|V|, K)
            self.axial_components_ = vocab_topic.T                              # (K, |V|)
            self.estimate_components(self.feature_importance)

            self._top_docs = self._collect_top_documents(doc_topic, top_k=10)
            console.log("Done.")

        return doc_topic

    # ---------- fit (dynamic) ----------
    def fit_transform_dynamic(
        self,
        raw_documents: List[str],
        timestamps: List[datetime],
        embeddings: Optional[np.ndarray] = None,
        bins: Union[int, List[datetime]] = 10,
    ) -> np.ndarray:
        doc_topic = self.fit_transform(raw_documents, embeddings=embeddings)

        time_labels, self.time_bin_edges = self.bin_timestamps(timestamps, bins)
        n_comp, n_vocab = self.components_.shape
        n_bins = len(self.time_bin_edges) - 1

        # debug (kept lightweight)
        # print("n_bins:", n_bins, "labels_min:", time_labels.min(), "labels_max:", time_labels.max())

        self.axial_temporal_components_ = np.full(
            (n_bins, n_comp, n_vocab), np.nan, dtype=self.components_.dtype
        )
        self.temporal_importance_ = np.zeros((n_bins, n_comp))

        whitened_embeddings = np.copy(self.embeddings)
        if getattr(self.decomposition, "whiten", False) and hasattr(self.decomposition, "mean_"):
            whitened_embeddings -= self.decomposition.mean_

        for i_timebin in range(n_bins):                 # safe, index is 0..n_bins-1
            if i_timebin >= n_bins:                     # extra guard (paranoia)
                continue
            mask = (time_labels == i_timebin)
            if not np.any(mask):
                continue
            t_doc_topic = doc_topic[mask]
            t_embeddings = whitened_embeddings[mask]
            linreg = LinearRegression().fit(t_embeddings, t_doc_topic)
            self.axial_temporal_components_[i_timebin, :, :] = np.dot(
                self.vocab_embeddings, linreg.coef_.T
            ).T
            self.temporal_importance_[i_timebin, :] = t_doc_topic.mean(axis=0)

        self.estimate_components(self.feature_importance)
        return doc_topic

    # ---------- binning ----------
    @staticmethod
    def bin_timestamps(
        timestamps: List[datetime],
        bins: Union[int, List[datetime]] = 10
    ) -> Tuple[np.ndarray, List[datetime]]:
        """
        Accepts timestamps as datetimes OR integer years (e.g., 1984),
        and bins as an int (auto) or a list of datetimes/years.
        Returns (labels, python_datetime_edges).
        """
        import numpy as _np
        from datetime import datetime as _dt

        def _to_npdt(obj) -> _np.datetime64:
            # int-like year (1984), or "1984"
            if isinstance(obj, (int, _np.integer)) or (isinstance(obj, str) and obj.isdigit() and len(obj) in (2, 4)):
                return _np.datetime64(int(obj), "Y")   # year precision
            if isinstance(obj, _np.datetime64):
                return obj.astype("datetime64[ns]")
            if isinstance(obj, _dt):
                return _np.datetime64(obj, "ns")
            # last resort: let numpy try; default to ns
            try:
                return _np.datetime64(obj, "ns")
            except Exception:
                raise ValueError(f"Unsupported timestamp type: {type(obj)} -> {obj!r}")

        # ---- normalize timestamps to numpy datetime64 ----
        ts = _np.array([_to_npdt(t) for t in timestamps], dtype="datetime64[ns]")
        if ts.size == 0:
            raise ValueError("timestamps is empty.")

        # ---- build bin edges ----
        if isinstance(bins, int):
            tmin = ts.min().astype("datetime64[ns]").astype(_np.int64)
            tmax = ts.max().astype("datetime64[ns]").astype(_np.int64)
            if tmin == tmax:
                edges_ns = _np.array([tmin - 86_400_000_000_000, tmax + 86_400_000_000_000], dtype=_np.int64)  # ±1 day in ns
            else:
                edges_ns = _np.linspace(tmin, tmax, num=bins + 1, dtype=_np.int64)
            edges = edges_ns.astype("datetime64[ns]")
            
        else:
            edges = _np.array([_to_npdt(b) for b in bins], dtype="datetime64[ns]")

            if edges.ndim != 1 or edges.size < 2:
                raise ValueError("bins (list) must contain at least two datetimes.")
            if not _np.all(edges[1:] > edges[:-1]):
                raise ValueError("bins must be strictly increasing.")

        # ---- digitize ----
        ts_ns    = ts.astype("datetime64[ns]").astype(_np.int64)
        edges_ns = edges.astype("datetime64[ns]").astype(_np.int64)

        labels  = _np.digitize(ts_ns, edges_ns[1:])       # 0..n_bins
        n_bins  = len(edges_ns) - 1
        labels  = _np.clip(labels, 0, n_bins - 1)         # clamp

        # python datetime edges for downstream formatting/plots
        py_edges = [datetime.utcfromtimestamp(int(e // 1_000_000_000)) for e in edges_ns]
        return labels, py_edges


    # ---------- refit (static/dynamic) ----------
    def refit_transform(
        self,
        raw_documents: List[str],
        y=None,
        embeddings: Optional[np.ndarray] = None,
        n_components: Optional[int] = None,
        max_iter: Optional[int] = None,
        random_state: Optional[int] = None,
        tol: Optional[float] = None,
    ) -> np.ndarray:
        if self.embeddings is None or self.vocab_embeddings is None or self.axial_components_ is None:
            raise NotFittedError("Call fit_transform() once before refitting.")

        if n_components is not None:
            self.n_components = int(n_components)
        if max_iter is not None:
            self.max_iter = int(max_iter)
        if random_state is not None:
            self.random_state = random_state
        if tol is not None:
            self.tol = tol

        ica_kwargs = dict(n_components=self.n_components, max_iter=self.max_iter, random_state=self.random_state)
        if self.tol is not None:
            ica_kwargs["tol"] = self.tol
        self.decomposition = FastICA(**ica_kwargs)

        console = Console()
        with console.status("S³: refitting"):
            doc_topic = self.decomposition.fit_transform(self.embeddings)
            vocab_topic = self.decomposition.transform(self.vocab_embeddings)
            self.axial_components_ = vocab_topic.T
            self.estimate_components(self.feature_importance)
            self._top_docs = self._collect_top_documents(doc_topic, top_k=10)
        return doc_topic

    def refit_transform_dynamic(
        self,
        raw_documents: List[str],
        timestamps: List[datetime],
        embeddings: Optional[np.ndarray] = None,
        bins: Union[int, List[datetime]] = 10,
        n_components: Optional[int] = None,
        max_iter: Optional[int] = None,
        random_state: Optional[int] = None,
        tol: Optional[float] = None,
    ) -> np.ndarray:
        doc_topic = self.refit_transform(
            raw_documents,
            embeddings=embeddings,
            n_components=n_components,
            max_iter=max_iter,
            random_state=random_state,
            tol=tol,
        )

        time_labels, self.time_bin_edges = self.bin_timestamps(timestamps, bins)
        n_comp, n_vocab = self.components_.shape
        n_bins = len(self.time_bin_edges) - 1

        self.axial_temporal_components_ = np.full(
            (n_bins, n_comp, n_vocab), np.nan, dtype=self.components_.dtype
        )
        self.temporal_importance_ = np.zeros((n_bins, n_comp))

        whitened_embeddings = np.copy(self.embeddings)
        if getattr(self.decomposition, "whiten", False) and hasattr(self.decomposition, "mean_"):
            whitened_embeddings -= self.decomposition.mean_

        for i_timebin in range(n_bins):               # range loop + guard
            if i_timebin >= n_bins:
                continue
            mask = (time_labels == i_timebin)
            if not np.any(mask):
                continue
            t_doc_topic = doc_topic[mask]
            t_embeddings = whitened_embeddings[mask]
            linreg = LinearRegression().fit(t_embeddings, t_doc_topic)
            self.axial_temporal_components_[i_timebin, :, :] = np.dot(
                self.vocab_embeddings, linreg.coef_.T
            ).T
            self.temporal_importance_[i_timebin, :] = t_doc_topic.mean(axis=0)

        self.estimate_components(self.feature_importance)
        return doc_topic

    # ---------- angular helpers ----------
    def _compute_angular_static(self) -> np.ndarray:
        if self.axial_components_ is None:
            raise NotFittedError("Model has not been fitted yet.")
        word_vectors = self.axial_components_.T
        n_topics = self.axial_components_.shape[0]
        axis_vectors = np.eye(n_topics)
        return cosine_similarity(axis_vectors, word_vectors)

    def _compute_angular_temporal_components(self) -> np.ndarray:
        if self.axial_temporal_components_ is None:
            raise NotFittedError("Model has not been fitted dynamically.")
        chunks = []
        for axial_components in self.axial_temporal_components_:
            word_vectors = axial_components.T
            n_topics = axial_components.shape[0]
            axis_vectors = np.eye(n_topics)
            chunks.append(cosine_similarity(axis_vectors, word_vectors))
        return np.stack(chunks)

    def estimate_components(self, feature_importance: Literal["axial","angular","combined"]) -> np.ndarray:
        if self.axial_components_ is None:
            raise NotFittedError("Model has not been fitted yet.")

        if feature_importance == "axial":
            self.components_ = self.axial_components_
        elif feature_importance == "angular":
            self.components_ = self._compute_angular_static()
        elif feature_importance == "combined":
            self.components_ = np.square(self.axial_components_) * self._compute_angular_static()
        else:
            raise ValueError("feature_importance must be one of {'axial','angular','combined'}")

        if self.axial_temporal_components_ is not None:
            if feature_importance == "axial":
                self.temporal_components_ = self.axial_temporal_components_
            elif feature_importance == "angular":
                self.temporal_components_ = self._compute_angular_temporal_components()
            elif feature_importance == "combined":
                self.temporal_components_ = (
                    np.square(self.axial_temporal_components_) *
                    self._compute_angular_temporal_components()
                )
        return self.components_

    @property
    def angular_components_(self):
        return self._compute_angular_static()

    @property
    def angular_temporal_components_(self):
        return self._compute_angular_temporal_components()

    # ---------- exports ----------
    def _collect_top_documents(self, document_topic_matrix: np.ndarray, top_k: int = 5) -> _TopDocs:
        pos: List[List[Tuple[int, float]]] = []
        neg: List[List[Tuple[int, float]]] = []
        K = document_topic_matrix.shape[1]
        for k in range(K):
            col = document_topic_matrix[:, k]
            pos_idx = np.argpartition(-col, top_k)[:top_k]
            pos_idx = pos_idx[np.argsort(-col[pos_idx])]
            pos.append([(int(i), float(col[i])) for i in pos_idx])

            neg_idx = np.argpartition(col, top_k)[:top_k]
            neg_idx = neg_idx[np.argsort(col[neg_idx])]
            neg.append([(int(i), float(col[i])) for i in neg_idx])
        return _TopDocs(positive=pos, negative=neg)

    def export_topics(self, top_k: int = 10, show_scores: bool = False, show_negative: bool = True, as_csv: bool = True) -> str:
        if self.components_ is None:
            raise NotFittedError("Model has not been fitted yet.")
        vocab = self.get_vocab()
        rows = ["topic,importance,terms" + (",scores" if show_scores else "")]
        K, V = self.components_.shape
        for k in range(K):
            comp = self.components_[k]
            imp = float(np.linalg.norm(comp, ord=2))
            if imp < 0:
                comp = -comp
            idx = np.argpartition(-comp, top_k)[:top_k]
            values = comp[idx]
            order = np.argsort(-values)
            idx = idx[order]
            terms = [vocab[j] for j in idx]
            if show_scores:
                scores = [f"{comp[j]:.4f}" for j in idx]
                rows.append(f"{k},{imp:.6f},\"{', '.join(terms)}\",\"{', '.join(scores)}\"")
            else:
                rows.append(f"{k},{imp:.6f},\"{', '.join(terms)}\"")
        return "\n".join(rows)

    def export_topics_over_time_csv(self, top_k: int = 6, show_scores: bool = False, date_format: str = "%Y") -> str:
        if self.temporal_components_ is None or self.temporal_importance_ is None:
            raise NotFittedError("Model not fitted dynamically.")
        vocab = self.get_vocab()
        n_bins, n_topics, _ = self.temporal_components_.shape
        rows = ["slice_start,topic,importance,terms" + (",scores" if show_scores else "")]
        for i_bin in range(n_bins):
            slice_start = self.time_bin_edges[i_bin].strftime(date_format)
            comps = self.temporal_components_[i_bin]
            imps = self.temporal_importance_[i_bin]
            for t in range(n_topics):
                comp = comps[t]
                imp = float(imps[t])
                if imp < 0:
                    comp = -comp
                idx = np.argpartition(-comp, top_k)[:top_k]
                values = comp[idx]
                order = np.argsort(-values)
                idx = idx[order]
                terms = [vocab[j] for j in idx]
                if show_scores:
                    scores = [f"{comp[j]:.4f}" for j in idx]
                    rows.append(f"\"{slice_start}\",{t},{imp:.6f},\"{', '.join(terms)}\",\"{', '.join(scores)}\"")
                else:
                    rows.append(f"\"{slice_start}\",{t},{imp:.6f},\"{', '.join(terms)}\"")
        return "\n".join(rows)

    def plot_topics_over_time(self, top_k: int = 6):
        try:
            import plotly.graph_objects as go
        except (ImportError, ModuleNotFoundError) as e:
            raise ModuleNotFoundError("Please install plotly if you intend to use plots.") from e
        if self.temporal_components_ is None or self.temporal_importance_ is None:
            raise NotFittedError("Model not fitted dynamically.")

        fig = go.Figure()
        vocab = self.get_vocab()
        n_topics = self.temporal_components_.shape[1]
        topic_names = getattr(self, "topic_names_", None) or [f"Topic {i}" for i in range(n_topics)]

        times = self.time_bin_edges[:-1]
        for i_topic, topic_imp_t in enumerate(self.temporal_importance_.T):
            name_over_time = []
            for component, importance in zip(self.temporal_components_[:, i_topic, :], topic_imp_t):
                if importance < 0:
                    component = -component
                top = np.argpartition(-component, top_k)[:top_k]
                values = component[top]
                if np.all(values == 0) or np.all(np.isnan(values)):
                    name_over_time.append("<not present>")
                    continue
                top = top[np.argsort(-values)]
                name_over_time.append(", ".join(vocab[top]))
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=topic_imp_t,
                    mode="markers+lines",
                    text=name_over_time,
                    name=topic_names[i_topic],
                    hovertemplate="<b>%{text}</b>",
                )
            )
        fig.add_hline(y=0, line_dash="dash", opacity=0.5)
        fig.update_layout(template="plotly_white", hovermode="x",
                          xaxis_title="Time Slice Start", yaxis_title="Topic Importance")
        return fig
