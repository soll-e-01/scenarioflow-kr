"""구간별 시나리오 경로를 만들고, 요인 14개의 수평선 1·5·30일 수준만 저장한다.

사용:
  PYTORCH_ENABLE_MPS_FALLBACK=1 third_party/ScenarioFlow/.venv/bin/python \
      experiments/us_stage1/generate.py --model sf_released --period B5 --device mps
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/generate.py --model filtered_hs --period B5

모델: sf_released, sf_seed_1001, sf_seed_1002, sf_seed_1003, filtered_hs, historical_sim, garch_ccc
저장: runs/us_stage1/decks/<모델>/<구간>.npz
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common as C


def _factor_positions(names: list[str]) -> list[int]:
    return [names.index(f) for f in C.FACTORS]


def sf_generate(model_name, block, samples, seed, device, window_batch, chunk_size):
    import torch
    from scenarioflow.reproduction.inference import generate_deck, load_checkpoint_strict
    from scenarioflow.reproduction.panel import select_normalized_innovation_scope

    dev = torch.device(device)
    model, payload = load_checkpoint_strict(C.checkpoint_for(model_name), dev)
    norm = payload.get("normalization", {})
    for key, expected in (
        ("iv_transform", C.BLOCK_KWARGS["iv_transform"]),
        ("iv_lower_bound", C.BLOCK_KWARGS["iv_lower_bound"]),
        ("iv_upper_bound", C.BLOCK_KWARGS["iv_upper_bound"]),
    ):
        got = norm.get(key, payload.get(key))
        if got is not None and got != expected:
            raise ValueError(f"checkpoint {key}={got} differs from block setting {expected}")
    if int(model.cfg.history_len) != C.HISTORY_LEN or int(model.cfg.future_len) != C.FUTURE_LEN:
        raise ValueError("checkpoint window lengths differ from 30/30")
    half_life = norm.get("scale_half_life")
    selected = select_normalized_innovation_scope(
        block,
        payload.get("state_scope", "joint38"),
        int(payload.get("iv_count", C.IV_COUNT)),
        scale_half_life=None if half_life is None or float(half_life) <= 0 else float(half_life),
        scale_floor=float(norm.get("scale_floor", 1e-4)),
        center_mode=norm.get("center_mode", "zero"),
        drift_feature_mode=norm.get("drift_feature_mode", "none"),
    )
    h_level, h_norm, _fl, _fn, center, scale, drift, h_raw, specs = selected
    fpos = _factor_positions([s.name for s in specs])
    hsel = [h - 1 for h in C.HORIZONS]
    n_windows = h_level.shape[0]
    out = np.empty((n_windows, samples, len(hsel), len(fpos)), dtype=np.float32)
    started = time.time()
    for group, start in enumerate(range(0, n_windows, window_batch)):
        end = min(n_windows, start + window_batch)
        deck = generate_deck(
            model,
            h_level[start:end],
            h_norm[start:end],
            center[start:end],
            scale[start:end],
            drift[start:end],
            h_raw[start:end],
            specs,
            samples=samples,
            n_steps=30,
            batch_size=window_batch,
            chunk_size=chunk_size,
            temperature=1.0,
            seed=seed * 1000 + group,
            device=dev,
        )
        out[start:end] = deck[:, :, hsel][:, :, :, fpos]
        elapsed = time.time() - started
        print(
            json.dumps({"windows_done": end, "of": n_windows, "elapsed_s": round(elapsed, 1)}),
            flush=True,
        )
    return out


def baseline_generate(name, train, block, samples, seed, window_batch):
    from scenarioflow.benchmark.baselines.classical import (
        JointFilteredHistoricalSimulation,
        JointGaussianGARCHCCC,
        WindowHistoricalSimulation,
    )
    from scenarioflow.state import reconstruct_state_from_increments

    daily = train.history_increment[:, -1].astype(np.float32)
    if name == "filtered_hs":
        model = JointFilteredHistoricalSimulation(daily, C.FUTURE_LEN)
    elif name == "garch_ccc":
        model = JointGaussianGARCHCCC(daily, C.FUTURE_LEN)
    elif name == "historical_sim":
        model = WindowHistoricalSimulation(
            train.history_increment,
            train.future_increment,
            train.history_state,
            iv_count=C.IV_COUNT,
        )
    else:
        raise ValueError(name)
    fpos = _factor_positions([s.name for s in block.specs])
    hsel = [h - 1 for h in C.HORIZONS]
    n_windows = block.history_increment.shape[0]
    out = np.empty((n_windows, samples, len(hsel), len(fpos)), dtype=np.float32)
    rng = np.random.default_rng(seed)
    started = time.time()
    for start in range(0, n_windows, window_batch):
        end = min(n_windows, start + window_batch)
        kwargs = {"rng": rng}
        if name == "historical_sim":
            kwargs["history_state"] = block.history_state[start:end]
        increments = model.sample_joint(block.history_increment[start:end], n_samples=samples, **kwargs)
        raw = reconstruct_state_from_increments(block.history_state[start:end, -1], increments, block.specs)
        out[start:end] = raw[:, :, hsel][:, :, :, fpos]
        print(
            json.dumps({"windows_done": end, "of": n_windows, "elapsed_s": round(time.time() - started, 1)}),
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--period", required=True, choices=sorted(C.PERIODS))
    parser.add_argument("--samples", type=int, default=C.N_SAMPLES)
    parser.add_argument("--seed", type=int, default=C.SAMPLE_SEED)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--window-batch", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--max-windows", type=int, default=0, help="점검용. 0이면 전부")
    parser.add_argument("--out", default=None, help="저장 경로 (기본 runs/us_stage1/decks/<모델>/<구간>.npz)")
    args = parser.parse_args()

    panel, columns, dates = C.load_panel()
    indices = C.PERIODS[args.period]
    if args.max_windows > 0:
        indices = indices[: args.max_windows]
    block = C.build_block(panel, columns, indices)
    names = [s.name for s in block.specs]
    fpos = _factor_positions(names)
    hsel = [h - 1 for h in C.HORIZONS]

    if args.model.startswith("sf_"):
        levels = sf_generate(
            args.model, block, args.samples, args.seed, args.device, args.window_batch, args.chunk_size
        )
    else:
        levels = baseline_generate(
            args.model, C.train_block(), block, args.samples, args.seed, min(args.window_batch, 16)
        )

    out = C.RUNS / "decks" / args.model / f"{args.period}.npz" if args.out is None else C.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    origin_pos = indices + C.HISTORY_LEN - 1
    np.savez_compressed(
        out,
        levels=levels,
        origin=block.history_state[:, -1][:, fpos].astype(np.float64),
        realized=block.future_state[:, hsel][:, :, fpos].astype(np.float64),
        window_indices=indices,
        origin_dates=np.asarray([str(dates[i])[:10] for i in origin_pos]),
        horizons=np.asarray(C.HORIZONS),
        variables=np.asarray(C.FACTORS),
        meta=np.asarray(
            json.dumps(
                {"model": args.model, "period": args.period, "samples": args.samples,
                 "seed": args.seed, "device": args.device}
            )
        ),
    )
    print(json.dumps({"saved": str(out), "shape": list(levels.shape)}), flush=True)


if __name__ == "__main__":
    main()
