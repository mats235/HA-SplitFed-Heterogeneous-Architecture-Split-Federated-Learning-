"""
compare_results.py — Ablation comparison graph for HA-SplitFed thesis

Loads results from three runs and generates side-by-side comparison:
  1. HA-SplitFed (full system) — logs/round_logs.json
  2. Fixed cut layer (no UCB)  — logs/fixed_cut/round_logs.json
  3. Sync aggregation (no async) — logs/sync/round_logs.json

Usage:
    python compare_results.py
"""

import json
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

_ROOT = os.path.dirname(os.path.abspath(__file__))


def load_logs(path):
    if not os.path.exists(path):
        print(f"[WARN] Not found: {path} — run the baseline first.")
        return None
    with open(path) as f:
        return json.load(f)


def extract(logs, dataset):
    if logs is None:
        return [], []
    rounds = [r['round'] for r in logs]
    vals   = [r['accuracy'].get(dataset, 0) * 100 for r in logs]
    return rounds, vals


def extract_loss(logs):
    if logs is None:
        return [], []
    return [r['round'] for r in logs], [r['avg_loss'] for r in logs]


# ── Load all three result sets ────────────────────────────────────────────────
ha_logs   = load_logs(os.path.join(_ROOT, "logs", "round_logs.json"))
fc_logs   = load_logs(os.path.join(_ROOT, "logs", "fixed_cut", "round_logs.json"))
sync_logs = load_logs(os.path.join(_ROOT, "logs", "sync", "round_logs.json"))

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('HA-SplitFed Ablation Study — Component Contribution Analysis',
             color='white', fontsize=14, fontweight='bold', y=0.98)

gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.32)

COLORS = {
    'ha':   '#4fc3f7',   # blue  — full system
    'fc':   '#ffb74d',   # amber — fixed cut
    'sync': '#ef9a9a',   # red   — sync
}
LABELS = {
    'ha':   'HA-SplitFed (UCB + Async)',
    'fc':   'Fixed Cut Layer (no UCB)',
    'sync': 'Sync Aggregation (no Async)',
}


def plot_dataset(ax, dataset, title):
    ax.set_facecolor('#1a1d27')
    for key, logs in [('ha', ha_logs), ('fc', fc_logs), ('sync', sync_logs)]:
        rnds, vals = extract(logs, dataset)
        if rnds:
            ax.plot(rnds, vals, '-o', color=COLORS[key], lw=2.0, ms=3,
                    label=LABELS[key])
            peak = max(vals)
            ax.annotate(f'{peak:.1f}%', xy=(rnds[vals.index(peak)], peak),
                        xytext=(2, 1.5), textcoords='offset points',
                        color=COLORS[key], fontsize=7.5, fontweight='bold')
    ax.axhline(80, color='#888', lw=1.0, ls='--', alpha=0.5)
    ax.set_title(title, color='white', fontsize=11, pad=8)
    ax.set_ylabel('Accuracy (%)', color='#ccc', fontsize=10)
    ax.set_xlabel('Round', color='#ccc', fontsize=10)
    ax.tick_params(colors='#aaa')
    ax.spines[:].set_color('#444')
    ax.grid(True, color='#2e3145', lw=0.6)
    ax.legend(fontsize=8, facecolor='#2a2d3a', edgecolor='#555',
              labelcolor='white', loc='lower right')


# CIFAR-10
ax1 = fig.add_subplot(gs[0, 0])
plot_dataset(ax1, 'cifar10', 'CIFAR-10 Accuracy (ResNet-wider)')

# SVHN
ax2 = fig.add_subplot(gs[0, 1])
plot_dataset(ax2, 'svhn', 'SVHN Accuracy (MobileNet)')

# MNIST
ax3 = fig.add_subplot(gs[1, 0])
plot_dataset(ax3, 'mnist', 'MNIST Accuracy (SimpleCNN)')

# Loss comparison
ax4 = fig.add_subplot(gs[1, 1])
ax4.set_facecolor('#1a1d27')
for key, logs in [('ha', ha_logs), ('fc', fc_logs), ('sync', sync_logs)]:
    rnds, vals = extract_loss(logs)
    if rnds:
        ax4.plot(rnds, vals, '-', color=COLORS[key], lw=2.0, label=LABELS[key])
ax4.set_title('Training Loss Comparison', color='white', fontsize=11, pad=8)
ax4.set_ylabel('Avg Loss', color='#ccc', fontsize=10)
ax4.set_xlabel('Round', color='#ccc', fontsize=10)
ax4.tick_params(colors='#aaa')
ax4.spines[:].set_color('#444')
ax4.grid(True, color='#2e3145', lw=0.6)
ax4.legend(fontsize=8, facecolor='#2a2d3a', edgecolor='#555',
           labelcolor='white', loc='upper right')

# ── Summary table as text ─────────────────────────────────────────────────────
summary_lines = ["Peak Accuracy Summary\n"]
for key, logs, name in [
    ('ha',   ha_logs,   'HA-SplitFed (full)'),
    ('fc',   fc_logs,   'Fixed Cut (no UCB)'),
    ('sync', sync_logs, 'Sync (no Async)'),
]:
    if logs:
        c = max(r['accuracy'].get('cifar10', 0) for r in logs) * 100
        s = max(r['accuracy'].get('svhn',    0) for r in logs) * 100
        m = max(r['accuracy'].get('mnist',   0) for r in logs) * 100
        summary_lines.append(f"{name}\n  CIFAR={c:.1f}%  SVHN={s:.1f}%  MNIST={m:.1f}%\n")
    else:
        summary_lines.append(f"{name}: not yet run\n")

props = dict(boxstyle='round', facecolor='#1a2a3a', edgecolor='#4fc3f7', alpha=0.9)
fig.text(0.5, 0.01, "\n".join(summary_lines), ha='center', va='bottom',
         color='#e0e0e0', fontsize=8.5, family='monospace', bbox=props)

out = os.path.join(_ROOT, "logs", "ablation_comparison.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"Saved: {out}")

# ── Print text summary ────────────────────────────────────────────────────────
print("\n" + "="*55)
print("ABLATION STUDY RESULTS")
print("="*55)
for key, logs, name in [
    ('ha',   ha_logs,   'HA-SplitFed (UCB + Async)'),
    ('fc',   fc_logs,   'Fixed Cut Layer (no UCB)'),
    ('sync', sync_logs, 'Sync Aggregation (no Async)'),
]:
    if logs:
        c = max(r['accuracy'].get('cifar10', 0) for r in logs) * 100
        s = max(r['accuracy'].get('svhn',    0) for r in logs) * 100
        m = max(r['accuracy'].get('mnist',   0) for r in logs) * 100
        l = logs[-1]['avg_loss']
        n = len(logs)
        print(f"\n{name} ({n} rounds)")
        print(f"  CIFAR-10 : {c:.1f}%")
        print(f"  SVHN     : {s:.1f}%")
        print(f"  MNIST    : {m:.1f}%")
        print(f"  Final loss: {l:.4f}")
    else:
        print(f"\n{name}: not yet run — execute the baseline script first")
print("="*55)
