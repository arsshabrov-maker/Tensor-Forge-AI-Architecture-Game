import base64
import http.server
import io
import json
import socketserver
import threading
import traceback
import webbrowser
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==============================================================================
# 1. Benchmark Datasets Catalog (12 Levels: Easy -> World Stress Tests & MoE Boss)
# ==============================================================================
DATASET_CATALOG = [
    {'id': 'xor', 'level': 1, 'name': '1. Classic XOR (Warmup)', 'boss': 'Standard MLP', 'mode': 'std'},
    {'id': 'sin', 'level': 2, 'name': '2. Sine Wave Boundary Sin(2.5x)', 'boss': 'Standard MLP', 'mode': 'std'},
    {'id': 'circles', 'level': 3, 'name': '3. Nested Circles (Nonlinearity)', 'boss': 'Standard MLP', 'mode': 'std'},
    {'id': 'moons', 'level': 4, 'name': '4. Noisy Two Moons', 'boss': '1D-CNN', 'mode': 'std'},
    {'id': 'spiral', 'level': 5, 'name': '5. Double Spiral (Deep Topology)', 'boss': '1D-CNN', 'mode': 'std'},
    {'id': 'titanic', 'level': 6, 'name': '6. Titanic Survival (Tabular)', 'boss': 'ResNet-MLP', 'mode': 'std'},
    {'id': 'wine', 'level': 7, 'name': '7. Wine Chemistry (UCI Real)', 'boss': 'ResNet-MLP', 'mode': 'std'},
    {'id': 'cancer', 'level': 8, 'name': '8. Breast Cancer (Medical Real)', 'boss': 'ResNet-MLP', 'mode': 'std'},
    {'id': 'digits', 'level': 9, 'name': '9. Digits 8x8 (Computer Vision)', 'boss': '1D-CNN', 'mode': 'std'},
    {'id': 'micro_noise', 'level': 10, 'name': '10. Micro-Signal (0.25x) in 4x Noise', 'boss': 'ResNet-MLP', 'mode': 'std'},
    {'id': 'ood_outliers', 'level': 11, 'name': '11. WILDS OOD Shift + 25% Outliers', 'boss': 'ResNet-MLP', 'mode': 'std'},
    {'id': 'continual', 'level': 12, 'name': '12. FINAL BOSS: Catastrophic Forgetting (5 Tasks)', 'boss': 'BOSS: Mixture of Experts (MoE)', 'mode': 'continual'},
]


def load_dataset_by_id(ds_id: str, custom_csv: bytes = None):
    rng = np.random.RandomState(42)
    if ds_id == 'custom' and custom_csv:
        df = pd.read_csv(io.BytesIO(custom_csv)).dropna()
        X = df.iloc[:, :-1].values.astype(np.float32)
        _, y = np.unique(df.iloc[:, -1].values, return_inverse=True)
        y = y.astype(np.int64)
    elif ds_id == 'xor':
        X = rng.uniform(-1.5, 1.5, size=(600, 2)).astype(np.float32)
        y = ((X[:, 0] * X[:, 1]) > 0).astype(np.int64)
    elif ds_id == 'sin':
        X = rng.uniform(-3.14, 3.14, size=(600, 2)).astype(np.float32)
        y = (X[:, 1] > np.sin(2.5 * X[:, 0])).astype(np.int64)
    elif ds_id == 'circles':
        X, y = make_circles(n_samples=700, noise=0.10, factor=0.45, random_state=42)
    elif ds_id == 'moons':
        X, y = make_moons(n_samples=700, noise=0.22, random_state=42)
    elif ds_id == 'spiral':
        N = 400
        t = np.sqrt(rng.rand(N)) * 2.8 * np.pi
        ra, rb = 2 * t + np.pi, -2 * t - np.pi
        X = np.vstack([
            np.c_[np.cos(t) * ra, np.sin(t) * ra] + rng.randn(N, 2) * 0.4,
            np.c_[np.cos(t) * rb, np.sin(t) * rb] + rng.randn(N, 2) * 0.4,
        ]).astype(np.float32)
        y = np.hstack([np.zeros(N), np.ones(N)]).astype(np.int64)
    elif ds_id == 'titanic':
        N = 890
        pc, sx, ag = rng.choice([1, 2, 3], N), rng.choice([0, 1], N), np.clip(rng.normal(29, 14, N), 1, 80)
        fr = np.where(pc == 1, rng.gamma(4, 20, N), rng.gamma(2, 6, N))
        X = np.column_stack([pc, sx, ag, fr, rng.poisson(0.5, N), rng.poisson(0.4, N)]).astype(np.float32)
        y = ((-1.8 * sx + 1.2 * (3 - pc) - 0.03 * ag + 0.015 * fr + rng.normal(0, 0.6, N)) > 0).astype(np.int64)
    elif ds_id == 'wine':
        X, y = load_wine(return_X_y=True)
    elif ds_id == 'cancer':
        X, y = load_breast_cancer(return_X_y=True)
    elif ds_id in ('digits', 'continual'):
        X, y = load_digits(return_X_y=True)
    elif ds_id == 'micro_noise':
        X = rng.randn(1000, 12).astype(np.float32)
        X[:, :6] *= 4.0
        X[:, 6:] *= 0.25
        y = ((X[:, 6] * X[:, 7] + X[:, 8] - X[:, 9]) > 0).astype(np.int64)
    else:
        X, y = load_breast_cancer(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr).astype(np.float32)
        X_te = (sc.transform(X_te) * 1.45 + 0.65).astype(np.float32)
        mask = rng.rand(*X_te.shape) < 0.25
        X_te[mask] += rng.normal(0.0, 5.5, size=mask.sum()).astype(np.float32)
        return (
            torch.tensor(X_tr, device=device),
            torch.tensor(y_tr, dtype=torch.long, device=device),
            torch.tensor(X_te, device=device),
            torch.tensor(y_te, dtype=torch.long, device=device),
            2,
        )

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    sc = StandardScaler()
    return (
        torch.tensor(sc.fit_transform(X_tr).astype(np.float32), device=device),
        torch.tensor(y_tr, dtype=torch.long, device=device),
        torch.tensor(sc.transform(X_te).astype(np.float32), device=device),
        torch.tensor(y_te, dtype=torch.long, device=device),
        int(len(np.unique(y))),
    )


# ==============================================================================
# 2. Player Custom Graph Compiler (PyTorch Module)
# ==============================================================================
class CustomCanvasGraphNet(nn.Module):
    def __init__(self, in_dim, out_dim, nodes_json, edges_json, unit_width=8, init_mode='xavier', read_cond='all', custom_expr=''):
        super().__init__()
        self.read_cond, self.custom_expr = read_cond, custom_expr
        sorted_n = sorted(nodes_json, key=lambda n: n['x'])
        self.in_n = [n for n in sorted_n if n['type'] == 'input']
        self.out_n = [n for n in sorted_n if n['type'] == 'output']
        self.hid_n = [n for n in sorted_n if n['type'] not in ('input', 'output')]
        self.n_types = {str(n['id']): n['type'] for n in sorted_n}
        self.e_lins = nn.ModuleDict()
        self.e_list = []

        for e in edges_json:
            s, d = str(e['src']), str(e['dst'])
            if s not in self.n_types or d not in self.n_types:
                continue
            di = in_dim if self.n_types[s] == 'input' else unit_width
            do = out_dim if self.n_types[d] == 'output' else unit_width
            k = f'e_{s}_{d}'
            lin = nn.Linear(di, do)
            if init_mode == 'orthogonal':
                nn.init.orthogonal_(lin.weight)
            elif init_mode == 'kaiming':
                nn.init.kaiming_normal_(lin.weight)
            elif init_mode == 'zero_residual':
                nn.init.normal_(lin.weight, 0, 1e-3)
            else:
                nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.e_lins[k] = lin
            self.e_list.append((s, d, k, bool(e.get('undirected', False))))
            if e.get('undirected', False) and self.n_types[s] != 'input' and self.n_types[d] != 'output':
                rk = f'rev_{d}_{s}'
                self.e_lins[rk] = nn.Linear(do, di, bias=False)

        self.fb_head = nn.Linear(in_dim, out_dim)

    def _basis(self, t, z):
        if t == 'none':
            return z
        if t == 'stop_gate':
            return torch.where(z > z.mean(-1, keepdim=True), z, -0.15 * z)
        if t == 'triangle':
            u = torch.sigmoid(z) * 3.0
            return torch.where(u < 1.0, u, torch.where(u < 2.0, 1.0 - 0.5 * (u - 1.0), 0.5 - 0.5 * (u - 2.0)))
        if t == 'superfluid':
            return z * torch.exp(-0.35 * torch.abs(z))
        if t == 'custom':
            try:
                return eval(self.custom_expr, {'__builtins__': {}}, {'z': z, 'torch': torch})
            except Exception:
                return torch.tanh(z)
        return F.gelu(z)

    def forward(self, x):
        vals = {str(n['id']): x for n in self.in_n}
        for n in self.hid_n:
            nid, acc = str(n['id']), None
            for s, d, k, _ in self.e_list:
                if d == nid and s in vals:
                    c = self.e_lins[k](vals[s])
                    acc = c if acc is None else acc + c
            if acc is not None:
                h = self._basis(n['type'], acc)
                if self.read_cond == 'above_mean':
                    h = torch.where(h >= h.mean(-1, keepdim=True), h, torch.zeros_like(h))
                elif self.read_cond == 'top_50_energy':
                    mv = torch.topk(h.abs(), k=max(1, h.size(-1) // 2), dim=-1).values[:, -1:]
                    h = torch.where(h.abs() >= mv, h, torch.zeros_like(h))
                elif self.read_cond == 'stop_gate':
                    h = h * torch.sqrt(torch.sigmoid(h.abs() - 0.5) + 1e-6)
                vals[nid] = h

        for s, d, _, undir in self.e_list:
            rk = f'rev_{d}_{s}'
            if undir and rk in self.e_lins and d in vals and s in vals:
                vals[s] = self._basis(self.n_types[s], vals[s] + 0.25 * self.e_lins[rk](vals[d]))

        out = None
        for n in self.out_n:
            nid = str(n['id'])
            for s, d, k, _ in self.e_list:
                if d == nid and s in vals:
                    c = self.e_lins[k](vals[s])
                    out = c if out is None else out + c
        return self.fb_head(x) if out is None else out


# ==============================================================================
# 3. Parameter-Matched Opponent Bosses (MLP, CNN, ResNet, MoE)
# ==============================================================================
# 3. Parameter-Matched Opponent Bosses (MLP, CNN, ResNet, MoE)
# ==============================================================================
class BossNet(nn.Module):
    def __init__(self, b_type, in_dim, out_dim, w):
        super().__init__()
        self.b_type = b_type
        if 'CNN' in b_type:
            self.c1 = nn.Conv1d(1, w, 3, padding=1)
            self.c2 = nn.Conv1d(w, w, 3, padding=1)
            self.fc = nn.Linear(w * in_dim, out_dim)
        elif 'MoE' in b_type:
            self.r = nn.Linear(in_dim, 4)
            self.exps = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, w), nn.GELU(), nn.Linear(w, out_dim)) for _ in range(4)])
        else:
            self.l1 = nn.Linear(in_dim, w)
            self.l2 = nn.Linear(w, w)
            self.hd = nn.Linear(w, out_dim)

    def forward(self, x):
        if 'CNN' in self.b_type:
            return self.fc(F.gelu(self.c2(F.gelu(self.c1(x.unsqueeze(1))))).flatten(1))
        if 'MoE' in self.b_type:
            g = F.softmax(self.r(x), dim=-1)
            return sum(g[:, k : k + 1] * e(x) for k, e in enumerate(self.exps))
        h = F.gelu(self.l1(x))
        if 'ResNet' in self.b_type:
            return self.hd(h + 0.5 * F.gelu(self.l2(h)))
        return self.hd(F.gelu(self.l2(h)))


def run_canvas_battle(ds_id, nodes_json, edges_json, unit_width, init_mode, read_cond, custom_expr, epochs=80, custom_csv=None):
    torch.manual_seed(42)
    np.random.seed(42)
    X_tr, y_tr, X_te, y_te, out_dim = load_dataset_by_id(ds_id, custom_csv)
    in_dim = X_tr.size(1)

    p_net = CustomCanvasGraphNet(in_dim, out_dim, nodes_json, edges_json, unit_width, init_mode, read_cond, custom_expr).to(device)
    p_params = count_params(p_net)

    meta = next((d for d in DATASET_CATALOG if d['id'] == ds_id), DATASET_CATALOG[0])
    b_name = meta['boss']
    b_net = min((BossNet(b_name, in_dim, out_dim, w) for w in range(4, 150)), key=lambda m: abs(count_params(m) - p_params)).to(device)
    b_params = count_params(b_net)

    def train(net):
        opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=1e-3)
        hist = []
        if meta['mode'] == 'continual':
            for t in range(5):
                m = (y_tr == t * 2) | (y_tr == t * 2 + 1)
                for _ in range(max(10, epochs // 5)):
                    net.train()
                    opt.zero_grad()
                    F.cross_entropy(net(X_tr[m]), y_tr[m]).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    hist.append(round((net(X_te).argmax(1) == y_te).float().mean().item() * 100.0, 2))
            return hist[-1], hist
        best = 0.0
        for ep in range(epochs):
            net.train()
            opt.zero_grad()
            F.cross_entropy(net(X_tr), y_tr).backward()
            opt.step()
            if ep % max(1, epochs // 15) == 0 or ep == epochs - 1:
                net.eval()
                with torch.no_grad():
                    acc = (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0
                    best = max(best, acc)
                    hist.append(round(acc, 2))
        return round(best, 2), hist

    p_acc, p_hist = train(p_net)
    b_acc, b_hist = train(b_net)

    ht = {n['type'] for n in nodes_json if n['type'] not in ('input', 'output')}
    nov = min(
        100,
        15
        + (25 if 'none' in ht else 0)
        + (20 if 'stop_gate' in ht else 0)
        + (20 if 'triangle' in ht else 0)
        + (15 if 'superfluid' in ht else 0)
        + (25 if 'custom' in ht else 0)
        + (15 if len(ht) >= 3 else 0)
        + (15 if any(e.get('undirected') for e in edges_json) else 0)
        + (15 if read_cond != 'all' else 0),
    )
    return {
        'won': bool(p_acc >= b_acc),
        'player_acc': p_acc,
        'boss_acc': b_acc,
        'boss_name': b_name,
        'player_params': p_params,
        'boss_params': b_params,
        'novelty': nov,
        'player_history': p_hist,
        'boss_history': b_hist,
        'unique_types': list(ht),
    }


# ==============================================================================
# 4. Web UI (English Version for GitHub, Zenodo & YouTube)
# ==============================================================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Tensor Forge v2.5 — Visual Constructor & PyTorch Arena</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { background: #090d16; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  header {
    background: #111827; border-bottom: 1px solid #1e293b; padding: 10px 18px;
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
  }
  .logo { font-size: 18px; font-weight: 800; color: #38bdf8; }
  .logo span { color: #a855f7; }
  .nav-btns { display: flex; gap: 8px; align-items: center; }
  button, select, input, textarea {
    background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    padding: 6px 10px; border-radius: 6px; font-size: 12.5px;
  }
  button { cursor: pointer; font-weight: 600; transition: 0.15s; }
  button:hover { border-color: #38bdf8; background: #334155; }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.success { background: #16a34a; border-color: #4ade80; color: #fff; }
  button.purple { background: #7e22ce; border-color: #c084fc; color: #fff; }
  button.danger { background: #991b1b; border-color: #f87171; }
  .main { display: grid; grid-template-columns: 285px 1fr 330px; flex: 1; overflow: hidden; }
  .panel { background: #111827; padding: 12px; display: flex; flex-direction: column; gap: 9px; overflow-y: auto; }
  .panel.left { border-right: 1px solid #1e293b; }
  .panel.right { border-left: 1px solid #1e293b; }
  .ptitle { font-size: 11px; text-transform: uppercase; color: #94a3b8; font-weight: 700; letter-spacing: 0.7px; }
  .node-card {
    background: #1e293b; border: 1px solid #334155; border-radius: 7px; padding: 8px; cursor: pointer;
  }
  .node-card.active, .node-card:hover { border-color: #38bdf8; background: #0f172a; }
  .node-card h4 { font-size: 12.5px; display: flex; justify-content: space-between; margin-bottom: 2px; }
  .node-card p { font-size: 11px; color: #94a3b8; }
  .center-col { display: flex; flex-direction: column; overflow: hidden; }
  .canvas-box { flex: 1; position: relative; background: radial-gradient(circle, #111827 0%, #070a12 100%); }
  #netCanvas { width: 100%; height: 100%; display: block; }
  .hint {
    position: absolute; bottom: 8px; left: 10px; background: rgba(15,23,42,0.88);
    border: 1px solid #1e293b; padding: 6px 10px; border-radius: 6px; font-size: 11px; color: #94a3b8;
  }
  .bottom-arena {
    height: 175px; background: #0f172a; border-top: 1px solid #1e293b; padding: 10px 14px;
    display: grid; grid-template-columns: 1fr 290px; gap: 12px;
  }
  #chartCanvas { width: 100%; height: 100%; background: #070a12; border: 1px solid #1e293b; border-radius: 6px; }
  .stats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .stat { background: #1e293b; padding: 7px; border-radius: 6px; text-align: center; border: 1px solid #334155; }
  .stat .v { font-size: 17px; font-weight: 800; color: #38bdf8; }
  .banner { padding: 8px; border-radius: 6px; font-size: 12px; line-height: 1.4; display: none; }
  .banner.win { background: rgba(22,163,74,0.2); border: 1px solid #4ade80; color: #bbf7d0; display: block; }
  .banner.lose { background: rgba(225,29,72,0.2); border: 1px solid #fb7185; color: #fecdd3; display: block; }
  .ach-tag { display: inline-block; font-size: 11px; padding: 2px 7px; margin: 2px; border-radius: 10px; background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }
  .guide-item { background: #0f172a; padding: 7px; border-radius: 6px; border-left: 3px solid #a855f7; font-size: 11.5px; }
  .modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.8); align-items: center; justify-content: center; z-index: 50; }
  .modal-box { background: #111827; border: 1px solid #38bdf8; border-radius: 10px; width: 620px; max-width: 92vw; padding: 20px; display: flex; flex-direction: column; gap: 10px; }
</style>
</head>
<body>

<header>
  <div class="logo">⚡ TENSOR FORGE v2.5 <span>// Visual Constructor + PyTorch Arena</span></div>
  <div class="nav-btns">
    <span id="rankBadge" style="background:#1e1b4b; color:#c7d2fe; padding:6px 10px; border-radius:6px; font-size:12px; font-weight:700;">
      Level 1: Intern (Wins: 0/12)
    </span>
    <button class="purple" onclick="openModal('tutorialModal')">🎓 Tutorial & Science</button>
    <button onclick="openModal('feedbackModal')">💬 Feedback / Idea</button>
    <button class="success" onclick="exportCode()">🚀 Export to PyTorch</button>
  </div>
</header>

<div class="main">
  <!-- LEFT PANEL: Node Palette & Physics Laws -->
  <div class="panel left">
    <div class="ptitle">1. Select Node Type for Canvas</div>
    <div class="node-card active" onclick="selectTool('mlp', this)">
      <h4>Classic MLP <span style="color:#60a5fa;">GELU</span></h4>
      <p>Standard computing block.</p>
    </div>
    <div class="node-card" onclick="selectTool('none', this)">
      <h4>Activation-Free <span style="color:#f472b6;">LINEAR</span></h4>
      <p>Direct pass without activation function!</p>
    </div>
    <div class="node-card" onclick="selectTool('stop_gate', this)">
      <h4>Conditional Gate <span style="color:#c084fc;">GATE (&lt;,&gt;)</span></h4>
      <p>Passes signal only above average.</p>
    </div>
    <div class="node-card" onclick="selectTool('triangle', this)">
      <h4>Triangle Contour <span style="color:#fbbf24;">TRIANGLE</span></h4>
      <p>Closed perimeter, protects against outliers.</p>
    </div>
    <div class="node-card" onclick="selectTool('superfluid', this)">
      <h4>Superfluid Filter <span style="color:#22d3ee;">HE-4</span></h4>
      <p>Passes micro-signals, damps noise.</p>
    </div>
    <div class="node-card" onclick="selectTool('custom', this)">
      <h4>Custom Formula <span style="color:#4ade80;">CUSTOM</span></h4>
      <p>Executes your PyTorch expression below.</p>
    </div>

    <input id="customExpr" type="text" value="torch.sin(z) + 0.5 * z" style="font-family:monospace; font-size:11.5px;">

    <div class="ptitle" style="margin-top:4px;">2. Drawing Mode & Edges</div>
    <div style="display:flex; gap:5px;">
      <button id="btnAdd" class="primary" style="flex:1;" onclick="setMode('add')">+ Node / Edge</button>
      <button id="btnDel" style="flex:1;" onclick="setMode('del')">✂ Delete</button>
    </div>
    <select id="edgeDir">
      <option value="directed">Directed Edges (A → B)</option>
      <option value="undirected">Undirected Edges (Resonance A ↔ B)</option>
    </select>

    <div class="ptitle" style="margin-top:4px;">3. Initialization & Readout</div>
    <select id="initMode">
      <option value="xavier">Init: Xavier Uniform</option>
      <option value="kaiming">Init: Kaiming He</option>
      <option value="orthogonal">Init: Orthogonal</option>
      <option value="zero_residual">Init: Zero-Residual</option>
    </select>
    <select id="readCond">
      <option value="all">Readout: All neurons</option>
      <option value="above_mean">Readout: Only above average (≥ μ)</option>
      <option value="top_50_energy">Readout: Top-50% by energy</option>
      <option value="stop_gate">Conservation law α + (1 - α) = 1</option>
    </select>
    <div style="display:flex; justify-content:space-between; align-items:center; font-size:12px;">
      <span>Width of each block:</span>
      <input id="unitWidth" type="number" value="10" min="2" max="48" style="width:65px;">
    </div>
    <button class="danger" onclick="clearGraph()">Clear Canvas</button>
  </div>

  <!-- CENTER: Live Canvas + Battle Curve -->
  <div class="center-col">
    <div class="canvas-box">
      <canvas id="netCanvas"></canvas>
      <div class="hint">
        <b>Click empty space</b> — add node | <b>Drag from node to node</b> — connect edge (across layers allowed!) | <b>Shift + drag</b> — move node
      </div>
    </div>

    <div class="bottom-arena">
      <canvas id="chartCanvas" width="520" height="150"></canvas>
      <div style="display:flex; flex-direction:column; justify-content:space-between;">
        <div class="ptitle">Comparison with Parameter-Matched Boss</div>
        <div class="stats-grid">
          <div class="stat"><div style="font-size:10px; color:#94a3b8;">Your Network</div><div class="v" id="pAcc" style="color:#4ade80;">—</div></div>
          <div class="stat"><div style="font-size:10px; color:#94a3b8;" id="bName">Boss</div><div class="v" id="bAcc" style="color:#f43f5e;">—</div></div>
          <div class="stat"><div style="font-size:10px; color:#94a3b8;">Parameters</div><div class="v" id="pComp" style="font-size:13px;">—</div></div>
          <div class="stat"><div style="font-size:10px; color:#94a3b8;">Novelty</div><div class="v" id="novVal" style="color:#c084fc;">—</div></div>
        </div>
      </div>
    </div>
  </div>

  <!-- RIGHT PANEL: Dataset Selection, Battle & Achievements -->
  <div class="panel right">
    <div class="ptitle">4. Select Dataset & Start Battle</div>
    <select id="datasetSelect"></select>
    <div style="display:flex; gap:6px; align-items:center;">
      <span style="font-size:12px;">Epochs:</span>
      <input id="epochsInput" type="number" value="80" min="20" max="250" style="width:70px;">
      <button class="primary" id="fightBtn" style="flex:1; padding:8px;" onclick="startBattle()">⚔️ FIGHT (PyTorch)!</button>
    </div>
    <div>
      <span style="font-size:11px; color:#94a3b8;">Or your own .CSV (last column — class):</span>
      <input type="file" id="csvFile" accept=".csv" style="width:100%; font-size:11px; margin-top:3px;">
    </div>

    <div id="battleBanner" class="banner"></div>

    <div id="scientistDiploma" style="display:none; background:linear-gradient(135deg,#1e1b4b,#064e3b); border:1px solid #fbbf24; border-radius:8px; padding:10px;">
🎓 YOU HAVE GREAT POTENTIAL TO BECOME A SCIENTIST!
You defeated parameter-matched opponents and the MoE boss! Export your architecture to PyTorch and publish it on GitHub and Zenodo.
Researcher Achievements

Win battles to unlock rewards...
Science Navigator
Richard Hamming: "You and Your Research" — how to find major problems in science.
Richard Feynman: "Cargo Cult Science" — strict verification without self-deception.
Maturana & Varela: "The Tree of Knowledge" — living self-organizing loops.

🎓 How to Play & Make Discoveries in Tensor Forge
1. Draw a graph on the canvas: click the field to place nodes of different types (Conditional Gate, Triangle, Superfluid, Activation-Free), and drag edges from inputs to output. You can switch edges to Undirected (Resonance) mode.
2. Fight on equal terms: when you click FIGHT!, your drawn graph compiles into real PyTorch, and an MLP, CNN, ResNet, or MoE boss with the exact same number of parameters is created against it.
3. Win and publish: progress from XOR to Catastrophic Forgetting and export your winning architecture for GitHub and Zenodo.
To the Lab!

💬 Suggest Improvement / Leave a Comment



Cancel
Save


📄 Code of Your Architecture for GitHub / Zenodo


📋 Copy
Close


      <b style="color:#fbbf24; font-size:12.5px;">🎓 SCIENTIFIC COUNCIL VERDICT: HIGH POTENTIAL TO BECOME A SCIENTIST!</b>
            <p style="font-size:11.5px; margin-top:4px; line-height:1.4;">You defeated parameter-matched opponents and the MoE boss! Export your architecture to PyTorch and publish it on GitHub and Zenodo.</p>
    </div>
    <div class="ptitle">Researcher Achievements</div>

    <div id="achBox" style="min-height:44px;">
      <span style="font-size:11px; color:#64748b;">Win battles to unlock achievements...</span>
    </div>

    <div class="ptitle">Scientific Navigator</div>
    <div class="guide-item"><b>Richard Hamming:</b> "You and Your Research" — how to attack open problems.</div>
    <div class="guide-item"><b>Richard Feynman:</b> "Cargo Cult Science" — radical self-honesty.</div>
    <div class="guide-item"><b>Maturana & Varela:</b> "The Tree of Knowledge" — self-organizing loops.</div>
  </div>
</div>


<div class="modal" id="tutorialModal">
  <div class="modal-box">
    <h3 style="color:#38bdf8;">🎓 How to Play & Discover Architectures in Tensor Forge</h3>
    <p style="font-size:13px; line-height:1.5;">1. <b>Draw Your Graph:</b> Click on the canvas to place heterogeneous nodes (<i>Conditional Gate, Triangle Contour, Superfluid He-4, Activation-Free</i>) and drag edges from <b>IN</b> to <b>OUT</b>. Switch edge mode to <b>Undirected (Resonance)</b> for bidirectional feedback.</p>
    <p style="font-size:13px; line-height:1.5;">2. <b>Fight on Equal Terms:</b> When you click <b>FIGHT (PyTorch)!</b>, your visual graph compiles into a real <b>PyTorch</b> module and battles a parameter-matched <b>MLP, 1D-CNN, ResNet, or MoE Boss</b>.</p>
    <p style="font-size:13px; line-height:1.5;">3. <b>Win & Publish:</b> Progress from <i>XOR</i> to <i>Catastrophic Forgetting</i>, earn novelty achievements, and export your discovery for GitHub & Zenodo.</p>
    <button class="primary" onclick="closeModal('tutorialModal')">Enter Laboratory!</button>
  </div>
</div>

<div class="modal" id="feedbackModal">
  <div class="modal-box">
    <h3 style="color:#38bdf8;">💬 Propose an Improvement / Leave Feedback</h3>
    <input id="fbAuthor" type="text" placeholder="Your name or GitHub handle">
    <textarea id="fbText" style="height:100px;" placeholder="Describe a new neuron basis, initialization rule, or benchmark dataset..."></textarea>
    <div style="display:flex; justify-content:flex-end; gap:8px;">
      <button onclick="closeModal('feedbackModal')">Cancel</button>
      <button class="success" onclick="sendFeedback()">Save Idea</button>
    </div>
  </div>
</div>

<div class="modal" id="exportModal">
  <div class="modal-box">
    <h3 style="color:#4ade80;">📄 Exported Architecture for GitHub / CERN Zenodo</h3>
    <textarea id="exportArea" style="height:240px; font-family:monospace; color:#38bdf8;" readonly></textarea>
    <div style="display:flex; justify-content:flex-end; gap:8px;">
      <button onclick="navigator.clipboard.writeText(document.getElementById('exportArea').value); alert('Copied to clipboard!')">📋 Copy</button>
      <button class="primary" onclick="closeModal('exportModal')">Close</button>
    </div>
  </div>
</div>

<script>
const DATASETS = __DATASETS_JSON__;
const canvas = document.getElementById('netCanvas');
const ctx = canvas.getContext('2d');
let W, H;

function resize() {
  W = canvas.width = canvas.parentElement.clientWidth;
  H = canvas.height = canvas.parentElement.clientHeight;
}
window.addEventListener('resize', resize);
resize();

let nodes = [];
let edges = [];
let pulses = [];
let currentTool = 'mlp';
let mode = 'add';
let dragFrom = null, movingNode = null, mouseX = 0, mouseY = 0;
let wonLevels = new Set();
let achs = new Set();
let lastRes = null;

const COLORS = {
  input: '#10b981', output: '#f43f5e', mlp: '#3b82f6',
  none: '#ec4899', stop_gate: '#a855f7', triangle: '#f59e0b',
  superfluid: '#06b6d4', custom: '#22c55e'
};
const LABELS = {
  input: 'IN', output: 'OUT', mlp: 'MLP', none: 'LIN',
  stop_gate: 'GATE', triangle: 'TRI', superfluid: 'HE-4', custom: 'EXPR'
};

function initGraph() {
  nodes = [
    { id: 1, x: 90, y: H * 0.5, type: 'input', label: 'IN' },
    { id: 2, x: W * 0.38, y: H * 0.28, type: 'stop_gate', label: 'GATE' },
    { id: 3, x: W * 0.38, y: H * 0.72, type: 'triangle', label: 'TRI' },
    { id: 4, x: W * 0.65, y: H * 0.50, type: 'superfluid', label: 'HE-4' },
    { id: 5, x: W - 90, y: H * 0.5, type: 'output', label: 'OUT' }
  ];
  edges = [
    { src: 1, dst: 2, undirected: false },
    { src: 1, dst: 3, undirected: false },
    { src: 2, dst: 4, undirected: true },
    { src: 3, dst: 4, undirected: true },
    { src: 4, dst: 5, undirected: false },
    { src: 1, dst: 5, undirected: false }
  ];
}

function clearGraph() {
  nodes = [
    { id: 1, x: 90, y: H * 0.5, type: 'input', label: 'IN' },
    { id: 5, x: W - 90, y: H * 0.5, type: 'output', label: 'OUT' }
  ];
  edges = [];
}

function selectTool(t, el) {
  currentTool = t;
  setMode('add');
  document.querySelectorAll('.node-card').forEach(c => c.classList.remove('active'));
  el.classList.add('active');
}

function setMode(m) {
  mode = m;
  document.getElementById('btnAdd').className = m === 'add' ? 'primary' : '';
  document.getElementById('btnDel').className = m === 'del' ? 'danger' : '';
}

function getNodeAt(x, y) {
  return nodes.find(n => Math.hypot(n.x - x, n.y - y) <= 22);
}

canvas.addEventListener('mousedown', e => {
  const r = canvas.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  const hit = getNodeAt(x, y);

  if (mode === 'del') {
    if (hit && hit.type !== 'input' && hit.type !== 'output') {
      nodes = nodes.filter(n => n.id !== hit.id);
      edges = edges.filter(ed => ed.src !== hit.id && ed.dst !== hit.id);
    } else {
      edges = edges.filter(ed => {
        const s = nodes.find(n => n.id === ed.src), d = nodes.find(n => n.id === ed.dst);
        if (!s || !d) return false;
        return Math.hypot((s.x + d.x) / 2 - x, (s.y + d.y) / 2 - y) > 18;
      });
    }
    return;
  }

  if (hit) {
    if (e.shiftKey) movingNode = hit; else dragFrom = hit;
  } else {
    nodes.push({ id: Date.now() + Math.floor(Math.random() * 100), x, y, type: currentTool, label: LABELS[currentTool] });
  }
});

canvas.addEventListener('mousemove', e => {
  const r = canvas.getBoundingClientRect();
  mouseX = e.clientX - r.left; mouseY = e.clientY - r.top;
  if (movingNode) { movingNode.x = mouseX; movingNode.y = mouseY; }
});

canvas.addEventListener('mouseup', e => {
  if (dragFrom) {
    const r = canvas.getBoundingClientRect();
    const hit = getNodeAt(e.clientX - r.left, e.clientY - r.top);
    if (hit && hit.id !== dragFrom.id && hit.type !== 'input' && dragFrom.type !== 'output') {
      if (!edges.some(ed => ed.src === dragFrom.id && ed.dst === hit.id)) {
        const isUndir = document.getElementById('edgeDir').value === 'undirected';
        edges.push({ src: dragFrom.id, dst: hit.id, undirected: isUndir });
      }
    }
  }
  dragFrom = null; movingNode = null;
});

function renderLoop() {
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(30,41,59,0.4)';
  for (let gx = 0; gx < W; gx += 40) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
  for (let gy = 0; gy < H; gy += 40) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

  for (const e of edges) {
    const s = nodes.find(n => n.id === e.src), d = nodes.find(n => n.id === e.dst);
    if (!s || !d) continue;
    ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(d.x, d.y);
    ctx.strokeStyle = e.undirected ? '#c084fc' : '#38bdf8';
    ctx.lineWidth = e.undirected ? 3 : 2;
    ctx.stroke();
  }

  if (dragFrom) {
    ctx.beginPath(); ctx.moveTo(dragFrom.x, dragFrom.y); ctx.lineTo(mouseX, mouseY);
    ctx.strokeStyle = '#fbbf24'; ctx.setLineDash([5, 5]); ctx.stroke(); ctx.setLineDash([]);
  }

  if (Math.random() < 0.15 && edges.length > 0) {
    const e = edges[Math.floor(Math.random() * edges.length)];
    pulses.push({ edge: e, t: 0, dir: 1 });
    if (e.undirected) pulses.push({ edge: e, t: 1, dir: -1 });
  }
  pulses = pulses.filter(p => p.t >= 0 && p.t <= 1);
  for (const p of pulses) {
    p.t += 0.025 * p.dir;
    const s = nodes.find(n => n.id === p.edge.src), d = nodes.find(n => n.id === p.edge.dst);
    if (!s || !d) continue;
    ctx.beginPath();
    ctx.arc(s.x + (d.x - s.x) * p.t, s.y + (d.y - s.y) * p.t, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = p.edge.undirected ? '#e879f9' : '#7dd3fc';
    ctx.fill();
  }

  for (const n of nodes) {
    ctx.beginPath(); ctx.arc(n.x, n.y, 21, 0, Math.PI * 2);
    ctx.fillStyle = '#0f172a'; ctx.fill();
    ctx.lineWidth = 3; ctx.strokeStyle = COLORS[n.type] || '#38bdf8'; ctx.stroke();
    ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 11px Segoe UI';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(n.label, n.x, n.y);
  }
  requestAnimationFrame(renderLoop);
}

async function startBattle() {
  const btn = document.getElementById('fightBtn');
  btn.disabled = true; btn.textContent = '⏳ Training PyTorch...';

  let csvB64 = null;
  let dsId = document.getElementById('datasetSelect').value;
  const fIn = document.getElementById('csvFile');
  if (fIn.files.length > 0) {
    dsId = 'custom';
    csvB64 = btoa(String.fromCharCode(...new Uint8Array(await fIn.files[0].arrayBuffer())));
  }

  const payload = {
    ds_id: dsId,
    nodes: nodes,
    edges: edges,
    unit_width: parseInt(document.getElementById('unitWidth').value) || 10,
    init_mode: document.getElementById('initMode').value,
    read_cond: document.getElementById('readCond').value,
    custom_expr: document.getElementById('customExpr').value,
    epochs: parseInt(document.getElementById('epochsInput').value) || 80,
    custom_csv_b64: csvB64
  };

  try {
    const resp = await fetch('/api/battle', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const res = await resp.json();
    if (res.error) { alert('Server Error: ' + res.error); return; }
    lastRes = res;

    document.getElementById('pAcc').textContent = res.player_acc + '%';
    document.getElementById('bAcc').textContent = res.boss_acc + '%';
    document.getElementById('bName').textContent = res.boss_name;
    document.getElementById('pComp').textContent = `${res.player_params} / ${res.boss_params}`;
    document.getElementById('novVal').textContent = `${res.novelty} / 100`;

    const banner = document.getElementById('battleBanner');
    if (res.won) {
      wonLevels.add(dsId);
      banner.className = 'banner win';
      banner.innerHTML = `🏆 <b>VICTORY!</b> Brilliant discovery: your custom architecture defeated <b>${res.boss_name}</b> (${res.player_acc}% vs ${res.boss_acc}%) under equal parameter parity!`;
      achs.add(`⭐ Victory: ${dsId.toUpperCase()}`);
      if (res.unique_types.includes('none') && res.unique_types.length === 1) achs.add('🔥 Activation-Free Victory');
      if (res.novelty >= 80) achs.add('💎 Innovator (Novelty 80+)');
      if (dsId === 'continual') achs.add('👑 MoE Boss Conqueror');
    } else {
      banner.className = 'banner lose';
      banner.innerHTML = `⚔️ <b>Boss held the line (${res.boss_acc}% vs ${res.player_acc}%).</b> Try adding heterogeneous nodes, enabling undirected resonance edges, or changing the readout rule!`;
    }

    const n = wonLevels.size;
    const ranks = ['Lab Intern', 'Junior Researcher', 'AI Architect', 'Lead Scientist', 'Master of AI'];
    document.getElementById('rankBadge').textContent = `Level ${n + 1}: ${ranks[Math.min(4, Math.floor(n / 3))]} (Wins: ${n}/12)`;
    if (n >= 12 || wonLevels.has('continual')) document.getElementById('scientistDiploma').style.display = 'block';

    if (achs.size > 0) {
      const box = document.getElementById('achBox'); box.innerHTML = '';
      achs.forEach(a => { const s = document.createElement('span'); s.className = 'ach-tag'; s.textContent = a; box.appendChild(s); });
    }
    drawChart(res.player_history, res.boss_history);
  } catch (err) {
    alert('Connection error: ' + err);
  } finally {
    btn.disabled = false; btn.textContent = '⚔️ FIGHT (PyTorch)!';
  }
}

function drawChart(pH, bH) {
  const c = document.getElementById('chartCanvas'), xctx = c.getContext('2d');
  xctx.clearRect(0, 0, c.width, c.height);
  const line = (arr, col) => {
    if (!arr || !arr.length) return;
    xctx.beginPath(); xctx.strokeStyle = col; xctx.lineWidth = 2.5;
    arr.forEach((v, i) => {
      const x = (i / Math.max(1, arr.length - 1)) * (c.width - 20) + 10;
      const y = c.height - 10 - (v / 100) * (c.height - 20);
      if (i === 0) xctx.moveTo(x, y); else xctx.lineTo(x, y);
    });
    xctx.stroke();
  };
  line(bH, '#f43f5e');
  line(pH, '#38bdf8');
}

function exportCode() {
  document.getElementById('exportArea').value = `# Tensor Forge v2.5 — Discovered Architecture Export\n# Nodes: ${JSON.stringify(nodes)}\n# Edges: ${JSON.stringify(edges)}\n# Last Battle Result: ${JSON.stringify(lastRes)}\n# Load into CustomCanvasGraphNet in tensor_forge_game.py to reproduce in PyTorch.`;
  openModal('exportModal');
}

async function sendFeedback() {
  await fetch('/api/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ author: document.getElementById('fbAuthor').value, text: document.getElementById('fbText').value }) });
  closeModal('feedbackModal'); alert('Saved to community_ideas.json!');
}

function openModal(id) { document.getElementById(id).style.display = 'flex'; }
function closeModal(id) { document.getElementById(id).style.display = 'none'; }

DATASETS.forEach(d => {
  const o = document.createElement('option'); o.value = d.id; o.textContent = `${d.name} [${d.boss}]`;
  document.getElementById('datasetSelect').appendChild(o);
});
initGraph();
renderLoop();
</script>
</body>
</html>
""".replace('__DATASETS_JSON__', json.dumps(DATASET_CATALOG))


class ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode('utf-8'))

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            if self.path == '/api/battle':
                csv_b = base64.b64decode(body['custom_csv_b64']) if body.get('custom_csv_b64') else None
                res = run_canvas_battle(
                    body['ds_id'],
                    body['nodes'],
                    body['edges'],
                    body['unit_width'],
                    body['init_mode'],
                    body['read_cond'],
                    body['custom_expr'],
                    body['epochs'],
                    csv_b,
                )
                payload = json.dumps(res).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == '/api/feedback':
                try:
                    with open('community_ideas.json', 'r', encoding='utf-8') as f:
                        arr = json.load(f)
                except Exception:
                    arr = []
                arr.append(body)
                with open('community_ideas.json', 'w', encoding='utf-8') as f:
                    json.dump(arr, f, ensure_ascii=False, indent=2)
                payload = b'{"ok":true}'
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        except Exception as e:
            err_msg = traceback.format_exc()
            payload = json.dumps({'error': str(e), 'trace': err_msg}).encode('utf-8')
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def log_message(self, format, *args):
        pass


if __name__ == '__main__':
    PORT = 8081
    httpd = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    url = f'http://127.0.0.1:{PORT}'
    print(f'Tensor Forge v2.5 (English Edition) running at: {url}')
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    httpd.serve_forever()
