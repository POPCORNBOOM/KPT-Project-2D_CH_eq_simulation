"""Fourier series toy demo.

Generates a real Fourier series on (-L, L) with random coefficients in [0, 1]:
	f(x) = a0 + sum_{n=1..N} a_n cos(n*pi*x/L) + b_n sin(n*pi*x/L)

For a chosen N and L, saves 2N+1 images:
  - one image for each individual term (a0, cos terms, sin terms)
  - one image for the full sum

All plots share y-limits [-1.1, 1.1] for easy comparison.
"""

from __future__ import annotations

import argparse
import datetime
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def ensure_dir(folder: str) -> None:
	os.makedirs(folder, exist_ok=True)


def build_coefficients(N: int, rng: np.random.Generator) -> Tuple[List[int], np.ndarray]:
	"""Return (k_list, amp) where k runs over negative and positive integers, amps in [0, 1]."""
	n_list = list(range(-N, 0)) + list(range(1, N + 1))
	amp = rng.random(len(n_list))
	return n_list, amp


def generate_series(x: np.ndarray, L: float, n_list: List[int], amp: np.ndarray) -> np.ndarray:
	"""Compute sine-only series values for all x using integer wavenumbers in k_list."""
	f = np.zeros_like(x)
	for n, a in zip(n_list, amp):
		phase = n * np.pi * x / L
		f += a * np.sin(phase)
	return f


def plot_term(
	x: np.ndarray,
	y: np.ndarray,
	path: str,
	*,
	ylim: Tuple[float, float] | None,
	label: str | None = None,
	label_info: Tuple[float, int, int] | None = None,
) -> None:
	# If label_info is provided, build a simple table layout with headers: |A_n| n | k | Image |
	if label_info is not None:
		fig = plt.figure(figsize=(12, 3))
		gs = fig.add_gridspec(2, 4, height_ratios=[0.6, 2.4], width_ratios=[1, 1, 1, 8])

		headers = ["A_n", "n", "k", "Image"]
		for i, txt in enumerate(headers):
			ax_h = fig.add_subplot(gs[0, i])
			ax_h.text(0.5, 0.5, txt, ha="center", va="center", fontweight="bold", fontsize=36)
			ax_h.set_xticks([])
			ax_h.set_yticks([])
			for spine in ax_h.spines.values():
				spine.set_visible(False)

		a_val, n_val, k_val = label_info
		cells = [f"{a_val:.3f}", f"{n_val}", f"{k_val:+d}"]
		for i, txt in enumerate(cells):
			ax_c = fig.add_subplot(gs[1, i])
			ax_c.text(0.5, 0.5, txt, ha="center", va="center", fontsize=36)
			ax_c.set_xticks([])
			ax_c.set_yticks([])
			for spine in ax_c.spines.values():
				spine.set_visible(False)

		ax = fig.add_subplot(gs[1, 3])
	else:
		# fallback for sum plot
		fig, ax = plt.subplots(figsize=(10, 2))

	ax.plot(x, y, lw=1.2)
	ax.set_xlim([x.min(), x.max()])
	if ylim is not None:
		ax.set_ylim(ylim)

	if label and label_info is None:
		ax.text(0.01, 0.98, label, transform=ax.transAxes, ha="left", va="top", fontsize=36)

	ax.set_xticklabels([])
	ax.set_yticklabels([])
	ax.tick_params(length=0)
	for spine in ax.spines.values():
		spine.set_visible(False)
	fig.tight_layout(pad=0.1)
	fig.savefig(path, dpi=150)
	plt.close(fig)


def plot_combined(
	x: np.ndarray,
	curves: List[Tuple[np.ndarray, str]],
	path: str,
	*,
	ylim: Tuple[float, float] | None,
) -> None:
	rows = len(curves)
	fig, axes = plt.subplots(rows, 1, figsize=(10, 2 * rows), sharex=True)
	if rows == 1:
		axes = [axes]

	for ax, (y, label) in zip(axes, curves):
		ax.plot(x, y, lw=1.2)
		ax.set_xlim([x.min(), x.max()])
		if ylim is not None:
			ax.set_ylim(ylim)
		if label:
			ax.text(0.01, 0.98, label, transform=ax.transAxes, ha="left", va="top")
		ax.set_xticklabels([])
		ax.set_yticklabels([])
		ax.tick_params(length=0)
		for spine in ax.spines.values():
			spine.set_visible(False)

	fig.tight_layout(pad=0.1, h_pad=0.2)
	fig.savefig(path, dpi=150)
	plt.close(fig)


def plot_combined_table(
	x: np.ndarray,
	entries: List[Tuple[np.ndarray, float, int, float]],
	path: str,
	*,
	ylim: Tuple[float, float] | None,
) -> None:
	rows = 1 + len(entries)  # header + each term
	fig = plt.figure(figsize=(12, 2 * rows))
	gs = fig.add_gridspec(rows, 4, width_ratios=[1, 1, 1, 8])

	headers = ["$A_n$", "$n$", "$k= \\frac{2\\pi n}{L} $", "Image"]
	for i, txt in enumerate(headers):
		ax_h = fig.add_subplot(gs[0, i])
		ax_h.text(0.5, 0.5, txt, ha="center", va="center", fontweight="bold", fontsize=36)
		ax_h.set_xticks([])
		ax_h.set_yticks([])
		for spine in ax_h.spines.values():
			spine.set_visible(False)

	for row, (y, a_val, n_val, k_val) in enumerate(entries, start=1):
		cells = [f"{a_val:.3f}", f"{n_val}", f"{k_val:+.1f}"]
		for col, txt in enumerate(cells):
			ax_c = fig.add_subplot(gs[row, col])
			ax_c.text(0.5, 0.5, txt, ha="center", va="center", fontsize=36)
			ax_c.set_xticks([])
			ax_c.set_yticks([])
			for spine in ax_c.spines.values():
				spine.set_visible(False)

		ax = fig.add_subplot(gs[row, 3])
		ax.plot(x, y, lw=1.2)
		ax.set_xlim([x.min(), x.max()])
		if ylim is not None:
			ax.set_ylim(ylim)
		ax.set_xticklabels([])
		ax.set_yticklabels([])
		ax.tick_params(length=0)
		for spine in ax.spines.values():
			spine.set_visible(False)

	fig.tight_layout(pad=0.4, h_pad=0.3)
	fig.savefig(path, dpi=150)
	plt.close(fig)


def main(N: int, L: float, seed: int | None, num_points: int) -> None:
	rng = np.random.default_rng(seed)
	n_list, amp = build_coefficients(N, rng)
	n_arr = np.array(n_list, dtype=float)
	k_coeff = np.pi / L
	k_phys = n_arr * k_coeff

	x = np.linspace(-L, L, num_points)

	timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
	out_root = os.path.join(os.path.dirname(__file__), "..", "fourier_outputs")
	out_dir = os.path.abspath(os.path.join(out_root, f"fourier_demo_{timestamp}_N{N}_L{L:g}"))
	ensure_dir(out_dir)

	print(f"Saving outputs to: {out_dir}")
	print(f"N = {N}, L = {L}, seed = {seed}")
	print("Using sine modes with n in [-N..-1, 1..N], k = n*pi/L (discrete grid demo).")

	idx = 0
	entries: List[Tuple[np.ndarray, float, int, float]] = []
	entries_d2: List[Tuple[np.ndarray, float, int, float]] = []

	# individual sine terms, negative k first then positive
	for n, a, kph in zip(n_list, amp, k_phys):
		y = a * np.sin(n * np.pi * x / L)
		tag = f"n{int(n):+d}"
		label = f"A_n={a:.3f}, n={n:+d}, k={kph:+.3f}"
		entries.append((y, a, n, kph))
		idx += 1

	# second-derivative-scaled terms: multiply Amp by (-k^2)
	amp_d2 = amp * (-(k_phys**2))
	for n, a2, kph in zip(n_list, amp_d2, k_phys):
		y2 = a2 * np.sin(n * np.pi * x / L)
		entries_d2.append((y2, a2, n, kph))

	# combined table figure only
	plot_combined_table(x, entries, os.path.join(out_dir, "stack_terms_table.png"), ylim=(-1.1, 1.1))
	plot_combined_table(x, entries_d2, os.path.join(out_dir, "stack_terms_table_d2.png"), ylim=(-1.1, 1.1))

	# sum plot (auto y-scale)
	full = generate_series(x, L, n_list, amp)
	plot_term(x, full, os.path.join(out_dir, "sum_all.png"), ylim=None)
	full_d2 = generate_series(x, L, n_list, amp_d2)
	plot_term(x, full_d2, os.path.join(out_dir, "sum_all_d2.png"), ylim=None)

	print(f"Generated 2 table figures (original and d2-scaled) with {idx} sine terms, and 2 sum plots.")


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Fourier series demo with random coefficients in [0, 1].")
	parser.add_argument("--N", type=int, default=5, help="Number of Fourier modes")
	parser.add_argument("--L", type=float, default=np.pi, help="Half-interval length; domain is (-L, L)")
	parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
	parser.add_argument("--num-points", type=int, default=2000, help="Sampling points on x")
	args = parser.parse_args()

	main(N=args.N, L=args.L, seed=args.seed, num_points=args.num_points)
