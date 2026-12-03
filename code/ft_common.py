"""
Full-tile FP32 restoration protocol (FT): shared, frozen definitions.

Used by ft_02 (feature manifest), ft_03 (trainer), ft_04 (queue), ft_05 (run verifier),
ft_06 (Phase 0) and ft_07 (analysis). Nothing here reads the fp16 caches of the original
(capped) protocol (outputs/e4*/cache/tiles_fp16.npy); `assert_no_fp16_cache` enforces that at
runtime for every path the FT code opens.

Reference: TANGLE, github.com/mahmoodlab/TANGLE @ 266a756a2574e18baab0b56a6809b5b274d48f14
(train_tangle.py, core/models/mmssl.py, core/models/abmil.py, core/loss/tangle_loss.py,
core/utils/learning.py). Parity is tested function by function in ft_06 / tests (T7).
"""
import hashlib, json, os, platform, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ = Path(__file__).resolve().parents[1]
TANGLE_COMMIT = "266a756a2574e18baab0b56a6809b5b274d48f14"

# ── frozen configuration (primary protocol; any other value marks a run TEST_ONLY) ──────────────
FROZEN = {
    "epochs": 100, "batch": 64, "n_tokens": 2048, "temperature": 0.01,
    "lr": 1e-4, "end_lr": 1e-8, "warmup_epochs": 5, "warmup_start_factor": 1e-5,
    "weight_decay": 0.01,                       # torch AdamW default, as the reference (passes lr only)
    "dim": 1024, "attn_hidden": 768, "n_genes": 4999,
    "pool_size": 735, "rna": "minmax", "seeds": [1234, 1235, 1236], "folds": [0, 1, 2, 3, 4],
    "rank_round_decimals": 2,                   # reference smooth_rank_measure rounds to 2 decimals
    "precision": "fp32", "tf32": False, "deterministic_algorithms": True,
    "sampling": "patient_balanced", "tiles_train": "all_with_replacement", "tiles_infer": "all",
}
INPUT_DIM = {"uni": 1024, "uni2h": 1536}
FEATURE_DIR = {"uni": PROJ / "data/fast/uni_tcga", "uni2h": PROJ / "data/fast/uni2h_tcga"}
FEATURE_EXT = {"uni": ".pt", "uni2h": ".h5"}
ARMS = ("disjoint", "exposed", "exposed_shuffled")
E4 = PROJ / "outputs/e4"                        # original fold / pool / RNA definitions (read only)

# exit codes of ft_03 (used by the queue to classify failures)
EXIT_OK, EXIT_TECHNICAL, EXIT_NONFINITE, EXIT_CONFIG, EXIT_VERIFY = 0, 1, 3, 4, 5


# ── hashing / provenance ────────────────────────────────────────────────────────────────────────
def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def code_version():
    """Code identity. In a git checkout: commit + clean flag for code/ and scripts/. In a server
    package (no .git): PACKAGE_INFO.json commit + every packaged file re-hashed (clean = all match)."""
    info = PROJ / "PACKAGE_INFO.json"
    if (PROJ / ".git").exists():
        git = lambda *a: subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
        return {"source": "git", "commit": git("rev-parse", "HEAD"),
                "clean": git("status", "--porcelain", "--", "code", "scripts") == ""}
    if info.exists():
        meta = json.loads(info.read_text())
        bad = [p for p, h in meta["files"].items() if not (PROJ / p).exists() or sha256(PROJ / p) != h]
        return {"source": "package", "commit": meta["commit"], "clean": not bad, "modified_files": bad[:20]}
    return {"source": "none", "commit": None, "clean": False}


def assert_server_tmpdir(code):
    """Server package (code['source'] == 'package'): temporary files must not go to the system /tmp
    (full on the server); scripts/ft_server_vars.sh points TMPDIR into temp_cache. Laptop: no check."""
    import tempfile
    if code.get("source") != "package":
        return
    t = Path(tempfile.gettempdir()).resolve()
    if t == Path("/tmp") or Path("/tmp") in t.parents:
        raise RuntimeError(f"temporary directory {t} is under /tmp; source scripts/ft_server_vars.sh (TMPDIR in temp_cache)")


def assert_no_fp16_cache(path):
    p = str(path)
    if "tiles_fp16" in p or "/cache/" in p:
        raise RuntimeError(f"FT code must not open capped/fp16 cache files: {p}")


# ── precision ───────────────────────────────────────────────────────────────────────────────────
def set_precision(deterministic=True):
    """FP32 throughout, TF32 off, deterministic kernels. Returns the verified flag record."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(deterministic)
    return precision_record()


def precision_record():
    rec = {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
           "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
           "float32_matmul_precision": torch.get_float32_matmul_precision(),
           "cudnn_deterministic": torch.backends.cudnn.deterministic,
           "cudnn_benchmark": torch.backends.cudnn.benchmark,
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
           "autocast": "none"}
    ok = (not rec["matmul_allow_tf32"] and not rec["cudnn_allow_tf32"]
          and rec["float32_matmul_precision"] == "highest")
    if not ok:
        raise RuntimeError(f"precision flags not in effect: {rec}")
    return rec


def env_record(dev=None):
    r = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
         "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
         "host": platform.node(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
         "tmpdir": __import__("tempfile").gettempdir(), "xdg_cache_home": os.environ.get("XDG_CACHE_HOME")}
    if dev is not None and dev.type == "cuda":
        p = torch.cuda.get_device_properties(dev)
        r |= {"gpu_name": p.name, "gpu_total_gb": round(p.total_memory / 1e9, 2),
              "gpu_uuid": str(getattr(p, "uuid", "")), "gpu_driver": _driver()}
    return r


def _driver():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception:
        return None


# ── model: TANGLE MMSSL (ABMILEmbedder + BatchedABMIL, MLP) ──────────────────────────────────────
class ABMIL(nn.Module):
    """= reference ABMILEmbedder(pre_attention input_dim->embedding_dim, attention hidden 768,
    softmax, dropout True, aggregation 'regular' = sum). Parameter names differ; ft_06 maps them."""

    def __init__(self, d_in=1024, d=FROZEN["dim"], h=FROZEN["attn_hidden"]):
        super().__init__()
        self.pre_attn = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.attention_a = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Dropout(0.25))
        self.attention_b = nn.Sequential(nn.Linear(d, h), nn.Sigmoid(), nn.Dropout(0.25))
        self.attention_c = nn.Linear(h, 1)

    def forward(self, x):                                   # x: (B, N, d_in); exact, no chunking
        e = self.pre_attn(x)
        a = F.softmax(self.attention_c(self.attention_a(e).mul(self.attention_b(e))), dim=1)
        return (e * a).sum(1)


class RNAMLP(nn.Module):
    """= reference MLP(input 4999, hidden 4999, output embedding_dim 1024)."""

    def __init__(self, g=FROZEN["n_genes"], out=FROZEN["dim"]):
        super().__init__()
        blk = lambda: nn.Sequential(nn.Linear(g, g), nn.LayerNorm(g), nn.ReLU(), nn.Dropout(0.2))
        self.blocks = nn.Sequential(blk(), blk(), nn.Linear(g, out))

    def forward(self, x):
        return self.blocks(x)


def info_nce_sym(q, k, t):
    """= reference InfoNCE(temperature=t)(query=wsi, positive_key=rna, symmetric=True)."""
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    y = torch.arange(len(q), device=q.device)
    return 0.5 * F.cross_entropy((q @ k.T) / t, y) + 0.5 * F.cross_entropy((k @ q.T) / t, y)


def smooth_rank(E, eps=1e-7):
    """= reference smooth_rank_measure without the final rounding; returns the float rank."""
    S = torch.linalg.svdvals(E.float().cpu())
    p = S / torch.norm(S, p=1) + eps
    p = p[: E.shape[1]]
    return float(torch.exp(-torch.sum(p * torch.log(p))))


def rank_for_selection(r):
    return round(r, FROZEN["rank_round_decimals"])


def build_optim(params, steps_per_epoch, cfg):
    """Reference order: AdamW(lr) ; CosineAnnealingLR(T_max=(E-W)*steps, eta_min) ; LinearLR(1e-5, W*steps)."""
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=(cfg["epochs"] - cfg["warmup_epochs"]) * steps_per_epoch, eta_min=cfg["end_lr"])
    warm = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=cfg["warmup_start_factor"], total_iters=cfg["warmup_epochs"] * steps_per_epoch)
    return opt, warm, cos


def scheduler_step(epoch, warm, cos, cfg):
    """Reference rule, kept verbatim: `if epoch <= warmup_epochs: warmup.step() else: scheduler.step()`.
    Consequence (reference behaviour, documented, not 'fixed'): warm-up is stepped during epochs
    0..5 (6 epochs; LinearLR holds lr at base after its 5*steps iterations), cosine is stepped
    94*steps times of its T_max=95*steps, so the final lr stays above end_lr."""
    (warm if epoch <= cfg["warmup_epochs"] else cos).step()


# ── features: exact zero-copy access to the ORIGINAL fp32 files ─────────────────────────────────
def open_features(encoder, slide):
    """Memory-mapped float32 (n_tiles, dim) array of one slide's ORIGINAL feature file.
    uni  : torch zipfile .pt, mmap=True (uncompressed storage; verified bitwise in ft_02)
    uni2h: .h5 'features' (1, N, 1536), one uncompressed chunk; np.memmap at its byte offset
           (layout verified in ft_02). Returns a numpy array (read-only)."""
    p = FEATURE_DIR[encoder] / f"{slide}{FEATURE_EXT[encoder]}"
    assert_no_fp16_cache(p)
    if encoder == "uni":
        t = torch.load(p, mmap=True, map_location="cpu", weights_only=True)
        if t.dtype != torch.float32 or t.ndim != 2 or not t.is_contiguous():
            raise RuntimeError(f"{p}: unexpected tensor {t.dtype} {tuple(t.shape)}")
        return t.numpy()
    import h5py
    with h5py.File(p, "r") as h:
        d = h["features"]
        if d.dtype != np.float32 or d.compression is not None:
            raise RuntimeError(f"{p}: dtype {d.dtype}, compression {d.compression}")
        shape = d.shape
        if d.chunks is None:
            off = d.id.get_offset()
        else:
            if d.id.get_num_chunks() != 1:
                raise RuntimeError(f"{p}: {d.id.get_num_chunks()} chunks")
            ci = d.id.get_chunk_info(0)
            if ci.filter_mask != 0 or ci.size != int(np.prod(shape)) * 4:
                raise RuntimeError(f"{p}: chunk filters/size unexpected {ci}")
            off = ci.byte_offset
    n = shape[1] if len(shape) == 3 else shape[0]
    return np.memmap(p, dtype=np.float32, mode="r", offset=off, shape=(n, shape[-1]))


def load_features_reference(encoder, slide):
    """Independent full read through the standard library path (torch.load / h5py), for checks."""
    p = FEATURE_DIR[encoder] / f"{slide}{FEATURE_EXT[encoder]}"
    if encoder == "uni":
        return torch.load(p, map_location="cpu", weights_only=True).numpy()
    import h5py
    with h5py.File(p, "r") as h:
        x = h["features"][...]
    return x[0] if x.ndim == 3 else x


# ── cohort: eligible slides, pools, RNA ─────────────────────────────────────────────────────────
def eligible_slides():
    """1,123 eligible diagnostic slides (manifests/slides.csv minus the 'not primary tumour' slide)."""
    s = pd.read_csv(PROJ / "manifests/slides.csv")
    s = s[s.exclusion_reason.fillna("") != "not primary tumour"].copy()
    s["slide"] = s.slide_file.str.replace(r"\.pt$", "", regex=True)
    return s[["slide", "patient_id", "selected", "n_tiles"]].reset_index(drop=True)


def feature_manifest_path(encoder):
    return PROJ / f"outputs/ft_server/features/{encoder}/manifest.csv"


def load_feature_manifest(encoder, path=None):
    m = pd.read_csv(path or feature_manifest_path(encoder))
    if not m.bitwise_equal.all():
        raise RuntimeError("feature manifest contains unverified slides")
    return m


def pool_members(pools, arm):
    if arm == "disjoint":
        return (pools.in_common | pools.in_extra_tr).to_numpy()
    if arm in ("exposed", "exposed_shuffled"):
        return (pools.in_common | pools.in_exposed_t).to_numpy()
    raise ValueError(arm)


def shuffle_permutation(pools, fold, seed):
    """Historical control rule (unchanged from e4_03): derangement of RNA among the substituted
    test patients (half A), generator seed 10_000 + 100*fold + seed. Returns (rows, perm)."""
    sub = np.flatnonzero(pools.in_exposed_t.to_numpy())
    prng = np.random.default_rng(10_000 + 100 * fold + seed)
    while True:
        perm = prng.permutation(len(sub))
        if not (perm == np.arange(len(sub))).any():
            return sub, perm


# ── stateless counter-based sampling (independent of workers / process RNG) ─────────────────────
_STREAM_ORDER, _STREAM_SLIDE, _STREAM_TILES = 0x0D1, 0x51D, 0x711


def _rng(seed, epoch, key, stream):
    return np.random.Generator(np.random.Philox(np.random.SeedSequence([seed, epoch, key, stream])))


def epoch_order(seed, epoch, pool_rows):
    """Random order of the pool's patients for one epoch (= DataLoader shuffle=True)."""
    return np.asarray(pool_rows)[_rng(seed, epoch, 0, _STREAM_ORDER).permutation(len(pool_rows))]


def draw_slide(seed, epoch, patient_row, n_slides):
    """Patient-balanced sampling: one of the patient's eligible slides, uniform."""
    return int(_rng(seed, epoch, patient_row, _STREAM_SLIDE).integers(0, n_slides))


def draw_tiles(seed, epoch, patient_row, n_tiles, n_tokens):
    """n_tokens tile indices uniform over ALL tiles [0, n_tiles), with replacement
    (= reference torch.randint(0, n, (n_tokens,)))."""
    return _rng(seed, epoch, patient_row, _STREAM_TILES).integers(0, n_tiles, n_tokens)


class EpochPlan:
    """Everything random about one epoch's data, computed in the main process from (seed, epoch)."""

    def __init__(self, seed, epoch, pool_rows, patient_slides, slide_ntiles, n_tokens):
        self.order = epoch_order(seed, epoch, pool_rows)
        self.slide = {}
        for r in self.order:
            sl = patient_slides[r]
            self.slide[int(r)] = sl[draw_slide(seed, epoch, int(r), len(sl))]
        self.seed, self.epoch, self.n_tokens, self.slide_ntiles = seed, epoch, n_tokens, slide_ntiles

    def tiles(self, r):
        return draw_tiles(self.seed, self.epoch, int(r), self.slide_ntiles[self.slide[int(r)]], self.n_tokens)


class EpochDataset(torch.utils.data.Dataset):
    """Item i = (tiles float32 (n_tokens, d), rna float32, patient row, slide). Deterministic given
    the plan; workers only read memory-mapped bytes."""

    def __init__(self, plan, encoder, rna):
        self.plan, self.encoder, self.rna = plan, encoder, rna

    def __len__(self):
        return len(self.plan.order)

    def __getitem__(self, i):
        r = int(self.plan.order[i])
        slide = self.plan.slide[r]
        x = open_features(self.encoder, slide)
        idx = self.plan.tiles(r)
        return torch.from_numpy(np.ascontiguousarray(x[idx])), torch.from_numpy(self.rna[r]), r, slide


def collate(batch):
    x, r, rows, slides = zip(*batch)
    return torch.stack(x), torch.stack(r), list(rows), list(slides)
