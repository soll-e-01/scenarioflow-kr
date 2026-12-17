"""꼬리 학습: ScenarioFlow 2단계 미세조정 목적함수에 연금형(P1, 헤지 0%) 30거래일 수익률의 FZ0 손실(α = 5%)을 더한다.

사전 등록 8절. 세부 설정은 사전 등록 변경 기록 참고.
- 시작점: 시드별 2단계 체크포인트(stage2/best_model.pt). 원 2단계 명령과 같은 설정으로 1 epoch 더 학습
- 목적함수: 원 2단계 손실 + λ · FZ0
- FZ0 항 (tail_every 배치마다, 배치의 창 W개)
  - 창마다 30일 경로 K개(기본 32)를 기울기 없이 만들고 30일째 요인 수준으로 P1 수익률 계산
  - VaR = K개 중 k = round(αK)번째 작은 값, ES = 하위 k개 평균(채점과 같은 정의, common.var_es)
  - 기울기: VaR·ES를 정하는 하위 k개 경로만 같은 잡음으로 다시 만들어 역전파(값이 같으므로 정렬을 거친 역전파와 같은 기울기).
    두 번 모두 드롭아웃을 끔(eval 모드). 원 코드의 미분 가능한 생성(differentiable_rollout_paths)과 같은 계산을 잡음을 넘겨받게 옮김
  - 실제값: 학습 창의 실제 30일 P1 수익률. 구간 A·B 미사용
  - 수익률을 창별 σ(직전 30일 P1 일간 수익률 표준편차 × √30, 데이터에서 계산)로 나눠 계산.
    FZ0는 척도를 바꾸면 창마다 상수(−log σ)만 더해지므로 기울기는 원 FZ0와 같음
  - 하한: 표준화 VaR·ES ≤ −0.05 (정상 분포에선 약 −1.6·−2.1). ES가 0으로 붕괴하며 점수가 발산하는 것 방지
- 안정화: 꼬리 항 기울기 크기(λ 곱한 뒤)를 기본 손실 기울기 크기의 tail_cap배 이하로 자름. 그 뒤 원 코드와 같이 전체 기울기 1.0으로 자름
- 원 코드(finetune_rollouts)는 고치지 않고, 학습 반복(_run_epoch)·인자만 이 파일에서 덧씌움

사용:
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/tail_finetune.py --seed 1001 --weight 0.02 --tag 1
  점검: --max-train-batches 4 --max-val-batches 1 --tail-every 1 --verbose --out /tmp/tail_probe
저장: runs/us_stage1/models/scenarioflow_tail<tag>_seed_<seed>/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import common as C  # noqa: F401  (원 저장소 src 경로 등록)
import torch
from scenarioflow.reproduction import finetune_rollouts as ft

HORIZON = 30
P1_WEIGHTS = (0.20, 0.35, 0.45)  # 국내주식(S&P 500), 해외주식(닛케이, 헤지 0%), 채권(미 10년)
NEEDED = {"spx": "log_level", "nikkei": "log_level", "usdjpy": "log_level", "us10y": "diff_level"}
FLOOR = -0.05  # 표준화 VaR·ES 상한(이보다 0에 가까우면 고정)
SIGMA_MIN = 0.005  # 창별 σ 하한 (30일 기준 0.5%)

# 원 2단계 명령(train_seeds.sh)과 같은 인자. 시작점·epoch·저장 위치·장치만 바꿈
STAGE2_ARGS = [
    "--state_scope", "joint38", "--history_len", "30", "--future_len", "30", "--test_start", "4511",
    "--val_size", "441", "--iv_count", "25", "--positive_level_policy", "reference_based",
    "--iv_transform", "bounded_logit", "--iv_lower_bound", "0.0001", "--iv_upper_bound", "1.0",
    "--scale_half_life", "0.0", "--scale_floor", "0.0001", "--center_mode", "zero",
    "--drift_feature_mode", "none", "--batch_size", "8", "--lr", "2e-5", "--weight_decay", "1e-5",
    "--clip_grad", "1.0", "--train_sample_count", "2", "--rollout_flow_steps", "4",
    "--energy_weight", "0.2", "--marginal_crps_weight", "0.0", "--variogram_weight", "0.0",
    "--variogram_power", "0.5", "--level_energy_weight", "0.0", "--channel_level_energy_weight", "0.05",
    "--channel_level_energy_coordinate", "level", "--condition_rollout_contrast_weight", "0.0",
    "--condition_rollout_contrast_margin", "0.0", "--condition_rollout_negative_mode", "roll",
    "--risk_state_weight", "0.0", "--risk_state_rank_weight", "0.0", "--dispersion_calibration_weight", "0.0",
    "--dispersion_calibration_mode", "window", "--velocity_readout_mode", "shared", "--fm_anchor_weight", "1.0",
    "--horizon_end_weight", "1.2", "--energy_eps", "1e-6", "--temperature", "1.0",
    "--base_noise_scale_min", "0.5", "--base_noise_scale_max", "2.0", "--max_train_windows", "0",
]

_STATE: dict = {"specs": None, "device": None, "verbose": False}


# ---------------------------------------------------------------- 포트폴리오·점수 (torch)


def _channel_index(specs) -> dict[str, int]:
    names = [s.name for s in specs]
    out = {}
    for key, transform in NEEDED.items():
        i = names.index(f"factor:{key}")
        if specs[i].transform != transform:
            raise ValueError(f"{key}: 변환 {specs[i].transform}, 기대 {transform}")
        out[key] = i
    return out


def _duration_convexity(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """common.bond_duration_convexity의 torch판. y: 소수 금리 (임의 모양)."""
    j = torch.arange(1, 21, dtype=y.dtype, device=y.device)
    t = j / 2.0
    yy = y[..., None]
    cash = torch.where(j == 20, yy / 2.0 + 1.0, yy / 2.0)
    disc = (1.0 + yy / 2.0) ** (-j)
    price = (cash * disc).sum(-1)
    d_price = -(cash * t * disc / (1.0 + yy / 2.0)).sum(-1)
    d2_price = (cash * t * (t + 0.5) * disc / (1.0 + yy / 2.0) ** 2).sum(-1)
    return -d_price / price, d2_price / price


def _p1(d: torch.Tensor, y0: torch.Tensor, idx: dict[str, int], horizon: int) -> torch.Tensor:
    """인코딩 수준 변화 d [..., C], 시작 금리 y0 [...](소수) → P1(헤지 0%) 수익률."""
    us = torch.expm1(d[..., idx["spx"]])
    jp = torch.expm1(d[..., idx["nikkei"]] - d[..., idx["usdjpy"]])
    dur, conv = _duration_convexity(y0)
    dy = d[..., idx["us10y"]] / 100.0
    bond = -dur * dy + 0.5 * conv * dy**2 + y0 * horizon / 252.0
    w_us, w_jp, w_bond = P1_WEIGHTS
    return w_us * us + w_jp * jp + w_bond * bond


def p1_return(end: torch.Tensor, base: torch.Tensor, idx: dict[str, int], horizon: int = HORIZON) -> torch.Tensor:
    """common.asset_returns·portfolio_return(P1_h0)의 torch판.

    end [B, ..., C] 보유기간 끝 인코딩 수준, base [B, C] 평가 시점 인코딩 수준.
    가격·환율은 로그 수준, 금리는 % 수준.
    """
    shape = (base.shape[0],) + (1,) * (end.ndim - 2)
    b = base.reshape(*shape, base.shape[-1])
    y0 = (base[:, idx["us10y"]] / 100.0).reshape(shape).expand(end.shape[:-1])
    return _p1(end - b, y0, idx, horizon)


def history_sigma(h_level: torch.Tensor, idx: dict[str, int]) -> torch.Tensor:
    """직전 30일 P1 일간 수익률 표준편차 × √30 [B] (데이터에서만 계산, 기울기 없음)."""
    d = h_level[:, 1:] - h_level[:, :-1]
    y0 = h_level[:, :-1, idx["us10y"]] / 100.0
    daily = _p1(d, y0, idx, 1)
    return (daily.std(dim=1) * math.sqrt(HORIZON)).clamp_min(SIGMA_MIN).detach()


def fz0_from_low(x_low: torch.Tensor, y: torch.Tensor, sigma: torch.Tensor, alpha: float):
    """x_low [B, k] 하위 k개(오름차순), y [B] 실제, sigma [B] → (창별 표준화 FZ0 [B], 하한 적용 여부 [B])."""
    xs = x_low / sigma[:, None]
    yy = y / sigma
    v_raw = xs[:, -1]
    e_raw = xs.mean(-1)
    v = torch.clamp(v_raw, max=FLOOR)
    e = torch.clamp(torch.minimum(e_raw, v), max=FLOOR)
    hit = (yy <= v).to(x_low.dtype)
    score = -hit * (v - yy) / (alpha * e) + v / e + torch.log(-e) - 1.0
    return score, (v_raw > FLOOR) | (e_raw > FLOOR)


def fz0_standardized(x: torch.Tensor, y: torch.Tensor, sigma: torch.Tensor, alpha: float):
    """x [B, K] 전체 표본에서 하위 k개를 골라 fz0_from_low (점검용)."""
    k = max(1, int(round(alpha * x.shape[-1])))
    xs, _ = torch.sort(x, dim=-1)
    return fz0_from_low(xs[:, :k], y, sigma, alpha)


# ---------------------------------------------------------------- 경로 생성 (원 differentiable_rollout_paths와 같은 계산, 잡음을 받음)


def rollout_end_level(model, hl, hn, center, scale, drift, noise, flow_steps: int) -> torch.Tensor:
    """경로별 직전 30일(hl·hn·center·scale·drift, 첫 축 = 경로)과 잡음 noise [N, T, C] → T일째 인코딩 수준 [N, C]."""
    prefix_level_values = hl.clone()
    prefix_level_scores = model.level_values_to_scores(hl)
    prefix_norm = model._to_flow_coordinate(hn)
    _risk, risk_context = model._risk_state_from_history(prefix_level_scores, prefix_norm, center, scale, drift)
    n = int(hl.shape[0])
    dt = 1.0 / float(max(1, int(flow_steps)))
    for step in range(int(noise.shape[1])):
        memory_state = model._encode_prefix(prefix_level_scores, prefix_norm, center, scale, drift)[:, -1]
        if risk_context is not None:
            memory_state = memory_state + risk_context
        current_level_score = prefix_level_scores[:, -1]
        x = noise[:, step]
        noise_scale = model._conditional_base_noise_scale(memory_state)
        if noise_scale is not None:
            x = x * noise_scale
        for flow_step in range(max(1, int(flow_steps))):
            t = torch.full((n,), (flow_step + 0.5) * dt, device=x.device, dtype=x.dtype)
            x = x + dt * model.velocity(x, current_level_score, memory_state, t)
        next_norm = model._from_flow_coordinate(x)
        next_level = prefix_level_values[:, -1] + next_norm * scale + center
        prefix_level_values = torch.cat([prefix_level_values, next_level[:, None, :]], dim=1)
        prefix_level_scores = torch.cat(
            [prefix_level_scores, model.level_values_to_scores(next_level)[:, None, :]], dim=1
        )
        prefix_norm = torch.cat([prefix_norm, x[:, None, :]], dim=1)
    return prefix_level_values[:, -1]


def tail_scores(model, batch, args, start: int, end: int, need_grad: bool):
    """창 [start, end)의 표준화 FZ0. 반환: 점수 [n], 하한 적용 [n], 중앙값/σ [n], 재생성 오차."""
    h_level, h_norm, f_level, _f_norm, center, scale, drift = batch[:7]
    sl = slice(start, end)
    hl, hn, c, s, d = h_level[sl], h_norm[sl], center[sl], scale[sl], drift[sl]
    n_w = int(hl.shape[0])
    big_k = int(args.tail_samples)
    alpha = float(args.tail_alpha)
    k = max(1, int(round(alpha * big_k)))
    idx = _channel_index(_STATE["specs"])
    base = hl[:, -1]
    win = torch.arange(n_w, device=hl.device).repeat_interleave(big_k)
    noise = float(args.temperature) * model._base_noise_like(
        torch.empty(n_w * big_k, HORIZON, hl.shape[-1], device=hl.device, dtype=hl.dtype)
    )
    flow_steps = int(args.rollout_flow_steps)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            end_all = rollout_end_level(model, hl[win], hn[win], c[win], s[win], d[win], noise, flow_steps)
            x_all = p1_return(end_all.view(n_w, big_k, -1), base, idx)  # [n_w, K]
        order = torch.argsort(x_all, dim=1)[:, :k]  # 창별 하위 k개, 오름차순
        x_low_ng = torch.gather(x_all, 1, order)
        if need_grad:
            sel = (torch.arange(n_w, device=hl.device)[:, None] * big_k + order).reshape(-1)
            ws = win[sel]
            end_sel = rollout_end_level(model, hl[ws], hn[ws], c[ws], s[ws], d[ws], noise[sel], flow_steps)
            x_low = p1_return(end_sel.view(n_w, k, -1), base, idx)  # [n_w, k], 기울기 있음
        else:
            x_low = x_low_ng
    finally:
        model.train(was_training)
    y = p1_return(f_level[sl, HORIZON - 1][:, None], base, idx)[:, 0].detach()
    sigma = history_sigma(hl, idx)
    score, floored = fz0_from_low(x_low, y, sigma, alpha)
    median_z = x_all.median(dim=1).values / sigma
    regen_err = float((x_low.detach() - x_low_ng).abs().max())
    return score, floored, median_z, regen_err


# ---------------------------------------------------------------- 원 코드에 덧씌우기


_orig_build_parser = ft.build_parser
_orig_loss = ft._loss
_orig_select = ft.select_normalized_innovation_scope
_orig_load_model = ft.load_model


def _build_parser():
    p = _orig_build_parser()
    p.add_argument("--tail_weight", type=float, default=0.0)
    p.add_argument("--tail_samples", type=int, default=32)
    p.add_argument("--tail_windows", type=int, default=8)
    p.add_argument("--tail_every", type=int, default=4)
    p.add_argument("--tail_cap", type=float, default=5.0)
    p.add_argument("--tail_alpha", type=float, default=0.05)
    return p


def _select(*a, **kw):
    out = _orig_select(*a, **kw)
    if _STATE["specs"] is None:
        _STATE["specs"] = out[8]
    return out


def _norm(grads) -> float:
    return math.sqrt(sum(float((g.detach() ** 2).sum()) for g in grads if g is not None))


VERBOSE_KEYS = ("total", "fm_loss", "tail_fz0", "tail_floor_rate", "tail_median_z", "grad_base", "grad_tail",
                "tail_scale", "regen_err")


def _run_epoch(model, loader, optimizer, *, args, device, max_batches):
    """원 _run_epoch와 같되, 꼬리 항 기울기를 따로 구해 크기를 제한한 뒤 더한다."""
    dev = _STATE["device"]
    training = optimizer is not None
    model.train(training)
    params = [p for p in model.parameters() if p.requires_grad]
    lam = float(args.tail_weight)
    totals: dict[str, float] = {}
    count = 0
    for batch_index, values in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        started = time.time()
        batch = tuple(value.to(dev) for value in values)
        if training:
            optimizer.zero_grad(set_to_none=True)
        base, metrics = _orig_loss(model, batch, args)
        metrics = {k: float(v) for k, v in metrics.items()}
        g_base = torch.autograd.grad(base, params, allow_unused=True) if training else None
        total = float(base.detach())
        do_tail = lam > 0.0 and batch_index % max(1, int(args.tail_every)) == 0
        if do_tail:
            w = min(int(args.tail_windows), int(batch[0].shape[0]))
            score, floored, med, regen = tail_scores(model, batch, args, 0, w, training)
            tail = score.mean()
            total += lam * float(tail.detach())
            metrics.update(
                tail_fz0=float(tail.detach()),
                tail_floor_rate=float(floored.float().mean()),
                tail_median_z=float(med.mean()),
                regen_err=regen,
            )
            if training:
                g_tail = torch.autograd.grad(tail, params, allow_unused=True)
                nb, nt = _norm(g_base), lam * _norm(g_tail)
                factor = min(1.0, float(args.tail_cap) * nb / nt) if nt > 0 else 1.0
                metrics.update(grad_base=nb, grad_tail=nt, tail_scale=factor)
                for p, gb, gt in zip(params, g_base, g_tail):
                    g = gb if gb is not None else torch.zeros_like(p)
                    if gt is not None:
                        g = g + (lam * factor) * gt
                    p.grad = g
        elif training:
            for p, gb in zip(params, g_base):
                p.grad = gb
        metrics["total"] = total
        if training:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
        if _STATE["verbose"]:
            print(
                json.dumps(
                    {
                        "batch": batch_index,
                        "train": training,
                        "step_s": round(time.time() - started, 2),
                        **{k: round(v, 5) for k, v in metrics.items() if k in VERBOSE_KEYS},
                    }
                ),
                flush=True,
            )
        count += 1
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
    return {key: value / max(count, 1) for key, value in totals.items()}


def _load_model(checkpoint, device):
    return _orig_load_model(checkpoint, _STATE["device"])


def install(device: str, verbose: bool) -> None:
    _STATE["device"] = torch.device(device)
    _STATE["verbose"] = bool(verbose)
    ft.build_parser = _build_parser
    ft.select_normalized_innovation_scope = _select
    ft.load_model = _load_model
    ft._run_epoch = _run_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--weight", type=float, required=True, help="λ")
    parser.add_argument("--tag", required=True, help="저장 이름 구분자 (예: 1, 2)")
    parser.add_argument("--samples", type=int, default=32, help="창당 경로 수 K")
    parser.add_argument("--windows", type=int, default=8, help="꼬리 항에 쓰는 배치당 창 수 W")
    parser.add_argument("--tail-every", type=int, default=4, help="몇 배치마다 꼬리 항을 계산할지")
    parser.add_argument("--cap", type=float, default=5.0, help="꼬리 기울기 ≤ cap × 기본 기울기")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--verbose", action="store_true", help="배치마다 손실·기울기 크기 출력")
    parser.add_argument("--out", default=None)
    a = parser.parse_args()

    src = C.RUNS / "models" / f"scenarioflow_seed_{a.seed}" / "stage2" / "best_model.pt"
    out = C.Path(a.out) if a.out else C.RUNS / "models" / f"scenarioflow_tail{a.tag}_seed_{a.seed}"
    argv = [
        "--checkpoint", str(src), "--data_dir", str(C.UPSTREAM / "data"), *STAGE2_ARGS,
        "--epochs", str(a.epochs), "--seed", str(a.seed), "--device", "cpu", "--output_dir", str(out),
        "--max_train_batches", str(a.max_train_batches), "--max_val_batches", str(a.max_val_batches),
        "--tail_weight", str(a.weight), "--tail_samples", str(a.samples), "--tail_windows", str(a.windows),
        "--tail_every", str(a.tail_every), "--tail_cap", str(a.cap), "--tail_alpha", "0.05",
    ]
    install(a.device, a.verbose)
    started = time.time()
    print(json.dumps({"start": time.strftime("%F %T"), "seed": a.seed, "weight": a.weight, "out": str(out)}), flush=True)
    ft.main(argv)
    print(json.dumps({"done_s": round(time.time() - started, 1)}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
