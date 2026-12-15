#!/usr/bin/env python3
"""
Build per-complex protein ESM residue embeddings as a *sidecar* file (drop-in).

Main cache layout (unchanged):
  <cache_root>/<complex_id>/graph.pt
  <cache_root>/<complex_id>/meta.json
  <cache_root>/<complex_id>/qc.json

This script adds (sidecar):
  <cache_root>/<complex_id>/protein_esm_sidecar.pt
  <cache_root>/<complex_id>/protein_esm_sidecar_meta.json
  <cache_root>/<complex_id>/protein_esm_sidecar_qc.json

Key guarantees
--------------
- Does NOT modify main cache.
- Embeddings are aligned to graph.pt residue order (prot_res_*), and the sidecar
  stores prot_res_ids + prot_res_ids_sha1 for verification.
- Supports long chains via sliding-window chunking with *weighted overlap*.

Backends
--------
- esm2: implemented (requires `esm` / `fair-esm`)
- esm3: placeholder (NotImplementedError)

Example
-------
python scripts/build_protein_esmembedding_sidecar_v2.py \
  --cache_root /data1/wuzheyu/datasets/cache/MultiFlowDock_CASF2016_anchor512_poolfps \
  --backend esm2 \
  --esm_model_path /data1/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt \
  --device cuda \
  --dtype fp16 \
  --layer -1 \
  --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch


SIDECAR_VERSION = "esm_sidecar_v0.3"


AA3_TO_AA1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # common "protein-like" residues mapped in preprocessing
    "MSE": "M", "SEC": "U", "PYL": "O",
    # fallback
    "UNK": "X",
}


def _as_list(x):
    if isinstance(x, list):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    return list(x)


def _sha1_str_list(xs: List[str]) -> str:
    h = hashlib.sha1()
    for x in xs:
        h.update((str(x) + "\n").encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _infer_cache_ids(cache_root: Path) -> List[str]:
    ids = []
    for p in cache_root.iterdir():
        if not p.is_dir():
            continue
        if (p / "graph.pt").exists():
            ids.append(p.name)
    ids.sort()
    return ids


def _make_chain_index(graph: Dict) -> Tuple[List[str], Dict[str, List[int]]]:
    """Return (chains_in_order, chain_to_res_indices_in_graph_order)."""
    chains = _as_list(graph.get("prot_res_chain", []))
    resnames = _as_list(graph.get("prot_res_resname", []))
    if len(chains) == 0 or len(resnames) == 0:
        raise ValueError("graph.pt missing prot_res_chain / prot_res_resname")
    if len(chains) != len(resnames):
        raise ValueError("prot_res_chain and prot_res_resname length mismatch")

    chain_to_idx: Dict[str, List[int]] = {}
    chain_order: List[str] = []
    for i, ch in enumerate(chains):
        ch = str(ch)
        if ch not in chain_to_idx:
            chain_to_idx[ch] = []
            chain_order.append(ch)
        chain_to_idx[ch].append(i)
    return chain_order, chain_to_idx


def _build_chain_seq(resnames: List[str], idxs: List[int]) -> str:
    chars = []
    for i in idxs:
        aa3 = str(resnames[i]).upper()
        chars.append(AA3_TO_AA1.get(aa3, "X"))
    return "".join(chars)


@dataclass
class EmbedResult:
    emb: torch.Tensor  # [L, D] on CPU, float32 recommended
    dim: int


class BaseProteinEmbedder:
    dim: int

    def embed(self, seq: str) -> EmbedResult:
        raise NotImplementedError


class ESM2Embedder(BaseProteinEmbedder):
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        layer: int = -1,
        model_dtype: str = "fp16",
        chunk_len: int = 1022,
        overlap: int = 128,
    ) -> None:
        try:
            import esm  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "ESM backend not available. Install fair-esm (`pip install fair-esm`) or ensure `import esm` works."
            ) from e

        self.esm = esm
        self.model_path = str(model_path)

        dev = torch.device(device)
        if dev.type == "cuda" and (not torch.cuda.is_available()):
            raise RuntimeError("device=cuda requested but torch.cuda.is_available() is False")
        self.device = dev

        self.chunk_len = int(chunk_len)
        self.overlap = int(overlap)
        if self.chunk_len <= 0:
            raise ValueError("--chunk_len must be > 0")
        if self.overlap < 0 or self.overlap >= self.chunk_len:
            raise ValueError("--overlap must satisfy 0 <= overlap < chunk_len")

        # fair-esm 2.0 predates PyTorch 2.6 and calls torch.load without an
        # explicit weights_only argument.  Its official local checkpoints
        # contain argparse.Namespace metadata, so load this user-selected,
        # trusted model with the legacy full-payload behavior only for the
        # duration of this call.
        model_file = Path(self.model_path)
        regression_file = model_file.with_suffix("").with_name(
            model_file.stem + "-contact-regression.pt"
        )
        if regression_file.is_file():
            force_key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
            previous_force = os.environ.get(force_key)
            os.environ[force_key] = "1"
            try:
                model, alphabet = esm.pretrained.load_model_and_alphabet_local(self.model_path)
            finally:
                if previous_force is None:
                    os.environ.pop(force_key, None)
                else:
                    os.environ[force_key] = previous_force
        else:
            # Residue embeddings do not use the contact head.  fair-esm's core
            # loader explicitly supports absent contact-regression weights.
            model_data = torch.load(model_file, map_location="cpu", weights_only=False)
            model, alphabet = esm.pretrained.load_model_and_alphabet_core(
                model_file.stem, model_data, regression_data=None
            )
        model.eval().to(self.device)

        self.model_dtype = str(model_dtype)
        if self.device.type == "cuda" and self.model_dtype == "fp16":
            model = model.half()
        else:
            model = model.float()

        self.model = model
        self.alphabet = alphabet
        self.batch_converter = alphabet.get_batch_converter()

        if layer is None or int(layer) == -1:
            self.layer = int(getattr(model, "num_layers", 33))
        else:
            self.layer = int(layer)

        self.dim = int(getattr(model, "embed_dim", 1280))

    @torch.no_grad()
    def _forward_tokens(self, tokens: torch.Tensor, L: int) -> torch.Tensor:
        out = self.model(tokens, repr_layers=[self.layer], return_contacts=False)
        rep = out["representations"][self.layer]  # [B, T, D]
        rep = rep[0, 1 : L + 1].contiguous()  # strip BOS/EOS
        return rep

    @staticmethod
    def _make_overlap_weights(subL: int, start: int, end: int, L: int, overlap: int) -> torch.Tensor:
        w = torch.ones((subL,), dtype=torch.float32)
        if overlap <= 0:
            return w

        if start > 0:
            left = min(overlap, subL)
            w_left = torch.linspace(0.0, 1.0, steps=left, dtype=torch.float32)
            w[:left] = torch.minimum(w[:left], w_left)

        if end < L:
            right = min(overlap, subL)
            w_right = torch.linspace(1.0, 0.0, steps=right, dtype=torch.float32)
            w[-right:] = torch.minimum(w[-right:], w_right)

        return torch.clamp(w, min=1e-6)

    @torch.no_grad()
    def embed(self, seq: str) -> EmbedResult:
        seq = str(seq)
        L = len(seq)
        if L == 0:
            return EmbedResult(emb=torch.zeros((0, self.dim), dtype=torch.float32), dim=self.dim)

        if L <= self.chunk_len:
            data = [("protein", seq)]
            _, _, tokens = self.batch_converter(data)
            tokens = tokens.to(self.device)
            rep = self._forward_tokens(tokens, L).detach().to("cpu").float()
            return EmbedResult(emb=rep, dim=int(rep.shape[-1]))

        stride = max(1, self.chunk_len - self.overlap)
        full = torch.zeros((L, self.dim), dtype=torch.float32, device="cpu")
        wsum = torch.zeros((L, 1), dtype=torch.float32, device="cpu")

        start = 0
        while start < L:
            end = min(L, start + self.chunk_len)
            sub = seq[start:end]
            subL = len(sub)

            data = [("protein", sub)]
            _, _, tokens = self.batch_converter(data)
            tokens = tokens.to(self.device)
            rep = self._forward_tokens(tokens, subL).detach().to("cpu").float()

            w = self._make_overlap_weights(subL=subL, start=start, end=end, L=L, overlap=self.overlap).view(subL, 1)
            full[start:end] += rep * w
            wsum[start:end] += w

            if end == L:
                break
            start += stride

        full = full / torch.clamp(wsum, min=1e-6)
        return EmbedResult(emb=full, dim=int(full.shape[-1]))


class ESM3Embedder(BaseProteinEmbedder):
    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "ESM3 backend placeholder. Implement later by modifying ONLY this class; keep the rest stable."
        )


@dataclass
class BuildQC:
    ok: bool = False
    code: str = "UNKNOWN"
    message: str = ""
    sidecar_version: str = SIDECAR_VERSION
    n_res: int = 0
    n_chain: int = 0
    prot_res_ids_sha1: str = ""


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_pt(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _build_sidecar_for_complex(
    complex_dir: Path,
    embedder: BaseProteinEmbedder,
    sidecar_name: str,
    overwrite: bool,
    out_dtype: str,
    strict_align: bool,
) -> BuildQC:
    qc = BuildQC()

    sidecar_path = complex_dir / sidecar_name
    meta_path = complex_dir / (Path(sidecar_name).stem + "_meta.json")
    qc_path = complex_dir / (Path(sidecar_name).stem + "_qc.json")

    if sidecar_path.exists() and (not overwrite):
        qc.ok = True
        qc.code = "SKIP"
        qc.message = f"{sidecar_name} exists (use --overwrite to rebuild)"
        _atomic_write_json(qc_path, qc.__dict__)
        return qc

    graph_path = complex_dir / "graph.pt"
    if not graph_path.exists():
        qc.ok = False
        qc.code = "MISSING_GRAPH"
        qc.message = "graph.pt missing"
        _atomic_write_json(qc_path, qc.__dict__)
        return qc

    g = torch.load(graph_path, map_location="cpu", weights_only=False)
    prot_res_ids = g.get("prot_res_ids", None)
    if prot_res_ids is None:
        qc.ok = False
        qc.code = "MISSING_FIELD"
        qc.message = "graph.pt missing prot_res_ids"
        _atomic_write_json(qc_path, qc.__dict__)
        return qc

    prot_res_ids_list = _as_list(prot_res_ids)
    qc.n_res = int(len(prot_res_ids_list))
    qc.prot_res_ids_sha1 = _sha1_str_list([str(x) for x in prot_res_ids_list])

    chain_order, chain_to_idx = _make_chain_index(g)
    qc.n_chain = int(len(chain_order))
    resnames = _as_list(g.get("prot_res_resname", []))

    out_dtype = str(out_dtype).lower().strip()
    if out_dtype == "fp16":
        torch_out_dtype = torch.float16
    elif out_dtype == "fp32":
        torch_out_dtype = torch.float32
    else:
        raise ValueError("--dtype must be fp16 or fp32")

    D = int(getattr(embedder, "dim", 0) or 0)
    if D <= 0:
        test = embedder.embed("A")
        D = int(test.dim)

    out = torch.zeros((qc.n_res, D), dtype=torch_out_dtype)

    chain_lens: Dict[str, int] = {}
    for ch in chain_order:
        idxs = chain_to_idx[ch]
        seq = _build_chain_seq(resnames=resnames, idxs=idxs)
        chain_lens[str(ch)] = int(len(seq))

        res = embedder.embed(seq)  # float32 on CPU
        emb = res.emb
        if strict_align and emb.shape[0] != len(idxs):
            raise RuntimeError(
                f"ESM output length mismatch: cid={complex_dir.name} chain={ch} got={emb.shape[0]} expect={len(idxs)}"
            )

        if torch_out_dtype == torch.float16:
            emb = emb.to(torch.float16)
        else:
            emb = emb.to(torch.float32)

        out[idxs] = emb

    payload = {
        "sidecar_version": SIDECAR_VERSION,
        "backend": "esm2" if isinstance(embedder, ESM2Embedder) else "esm3",
        "esm_res_emb": out,
        "prot_res_ids": prot_res_ids_list,
        "prot_res_ids_sha1": qc.prot_res_ids_sha1,
    }

    if isinstance(embedder, ESM2Embedder):
        payload.update(
            {
                "esm_model_path": str(embedder.model_path),
                "esm_layer": int(embedder.layer),
                "esm_dim": int(D),
                "model_dtype": str(embedder.model_dtype),
                "chunk_len": int(embedder.chunk_len),
                "overlap": int(embedder.overlap),
            }
        )

    _atomic_write_pt(sidecar_path, payload)

    graph_meta_path = complex_dir / "meta.json"
    graph_meta = {}
    if graph_meta_path.exists():
        try:
            graph_meta = json.loads(graph_meta_path.read_text(encoding="utf-8"))
        except Exception:
            graph_meta = {}

    meta_out = {
        "sidecar_version": SIDECAR_VERSION,
        "complex_id": graph_meta.get("complex_id", complex_dir.name),
        "graph_version": graph_meta.get("graph_version", None),
        "backend": payload["backend"],
        "esm_model_path": payload.get("esm_model_path", None),
        "esm_layer": payload.get("esm_layer", None),
        "esm_dim": payload.get("esm_dim", int(D)),
        "dtype": "fp16" if torch_out_dtype == torch.float16 else "fp32",
        "device": str(getattr(embedder, "device", "cpu")),
        "chunking": {
            "chunk_len": payload.get("chunk_len", None),
            "overlap": payload.get("overlap", None),
            "mode": "weighted_overlap",
        },
        "alignment": {
            "prot_res_ids_sha1": qc.prot_res_ids_sha1,
            "prot_res_order": "matches graph.pt prot_res_* order",
        },
        "chains": {
            "order": [str(x) for x in chain_order],
            "lengths": chain_lens,
        },
        "created_at_unix": int(time.time()),
    }
    _atomic_write_json(meta_path, meta_out)

    qc.ok = True
    qc.code = "OK"
    qc.message = ""
    _atomic_write_json(qc_path, qc.__dict__)
    return qc


def main() -> None:
    p = argparse.ArgumentParser(description="Build protein ESM residue embedding sidecar for cached complexes.")
    p.add_argument("--cache_root", required=True, type=str, help="Cache root containing <cid>/graph.pt etc.")
    p.add_argument("--sidecar_name", default="protein_esm_sidecar.pt", type=str, help="Sidecar filename under each cid.")

    p.add_argument("--backend", default="esm2", choices=["esm2", "esm3"], help="Embedding backend.")
    p.add_argument("--esm_model_path", required=False, type=str, default=None, help="Path to local ESM checkpoint (esm2).")
    p.add_argument("--layer", type=int, default=-1, help="Representation layer. -1 means last.")
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    p.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"], help="Output dtype for esm_res_emb.")

    p.add_argument("--overwrite", action="store_true", help="Overwrite existing sidecar files.")
    p.add_argument("--limit", type=int, default=0, help="If >0, process only first N complexes.")
    p.add_argument("--require_ok", action="store_true", help="Only process complexes with qc.json ok=true.")
    p.add_argument("--id_list", type=str, default=None, help="Optional text file: one complex_id per line.")
    p.add_argument("--strict_align", action="store_true", help="Hard fail if ESM length != residue count per chain.")
    p.add_argument("--verbose", action="store_true", help="Print one line for every successful complex.")
    p.add_argument("--log_every", type=int, default=100, help="Print compact progress every N complexes. 0 disables periodic progress.")

    p.add_argument("--chunk_len", type=int, default=1022, help="Max residues per forward pass (esm2).")
    p.add_argument("--overlap", type=int, default=128, help="Overlap for long-chain chunking (esm2).")

    args = p.parse_args()

    cache_root = Path(args.cache_root)
    if not cache_root.exists():
        raise FileNotFoundError(f"cache_root not found: {cache_root}")

    ids = _infer_cache_ids(cache_root)

    if args.id_list:
        wanted = set([x.strip() for x in Path(args.id_list).read_text().splitlines() if x.strip()])
        ids = [cid for cid in ids if cid in wanted]

    if args.require_ok:
        kept = []
        for cid in ids:
            qc_path = cache_root / cid / "qc.json"
            try:
                qc = json.loads(qc_path.read_text(encoding="utf-8"))
                if bool(qc.get("ok", False)):
                    kept.append(cid)
            except Exception:
                continue
        ids = kept

    if args.limit and int(args.limit) > 0:
        ids = ids[: int(args.limit)]

    if len(ids) == 0:
        raise RuntimeError(f"No complexes found under: {cache_root}")

    if args.backend == "esm2":
        if not args.esm_model_path:
            raise ValueError("--esm_model_path is required for --backend esm2")
        embedder = ESM2Embedder(
            model_path=str(args.esm_model_path),
            device=str(args.device),
            layer=int(args.layer),
            model_dtype="fp16" if (str(args.device).startswith("cuda") and str(args.dtype) == "fp16") else "fp32",
            chunk_len=int(args.chunk_len),
            overlap=int(args.overlap),
        )
    else:
        embedder = ESM3Embedder()  # pragma: no cover

    n_ok = 0
    n_skip = 0
    n_fail = 0

    for i, cid in enumerate(ids, 1):
        d = cache_root / cid
        try:
            qc = _build_sidecar_for_complex(
                complex_dir=d,
                embedder=embedder,
                sidecar_name=args.sidecar_name,
                overwrite=bool(args.overwrite),
                out_dtype=str(args.dtype),
                strict_align=bool(args.strict_align),
            )
            if qc.code == "SKIP":
                n_skip += 1
            elif qc.ok:
                n_ok += 1
                if args.verbose:
                    print(f"[OK] {cid}: {d / args.sidecar_name}")
            else:
                n_fail += 1
                print(f"[FAIL] {cid}: {qc.code} {qc.message}")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            n_fail += 1
            print(f"[FAIL] {cid}: {type(e).__name__}: {e}")

        if int(args.log_every) > 0 and (i % int(args.log_every) == 0 or i == len(ids)):
            print(f"[PROGRESS] {i}/{len(ids)} ok={n_ok} skip={n_skip} fail={n_fail}")

    print(f"[DONE] total={len(ids)} ok={n_ok} skip={n_skip} fail={n_fail}")


if __name__ == "__main__":
    main()
