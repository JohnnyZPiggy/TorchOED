"""Exact-exchange solver family: Fedorov 1-swap, two-swap scoring, and k=2 VND."""
import torch

from .._validation import budget, integer
from ..certificates.rounding import efficient_rounding
from ..criteria import _cholesky, d_optimality
from ..information import exact_information, weighted_information
from ..operators.spectral import _cholesky_logdet


def _exchange_ratios(R, T):
    """Whitened selected/incoming columns; only bounded tiles, no inverse."""
    u = R.square().sum(dim=0)
    v = T.square().sum(dim=0)
    c = R.mT @ T
    return (1 - u[:, None]) * (1 + v[None, :]) + c.square()


def _tolerance(old_score, new_score, old_condition, new_condition, p):
    # Heuristic error policy, not an interval bound or rigorous certificate.
    return (128 * torch.finfo(torch.float64).eps * p
            * max(1., abs(old_score), abs(new_score))
            * max(1., old_condition, new_condition))


@torch.no_grad()
def fedorov_exchange(F: torch.Tensor, ids: torch.Tensor, *, max_iter: int = 100, tile_size: int = 64,
                     allow_repeats: bool = False, max_elements: int = 1_000_000) -> dict[str, object]:
    """Search from provided IDs. See docs/MILESTONE_API_HISTORY.md for stop/error policies."""
    if not isinstance(F, torch.Tensor) or F.dtype != torch.float64:
        raise TypeError("F must be a float64 torch.Tensor")
    if F.device.type != "cpu" or F.ndim != 2:
        raise ValueError("M3-A supports unbatched CPU features only")
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64:
        raise TypeError("ids must be an int64 torch.Tensor")
    if ids.device.type != "cpu" or ids.ndim != 1:
        raise ValueError("ids must be a CPU vector")
    if type(allow_repeats) is not bool:
        raise TypeError("allow_repeats must be bool")
    integer(max_iter, "max_iter", 0)
    integer(tile_size, "tile_size")
    integer(max_elements, "max_elements")
    m, p = F.shape
    n = ids.numel()
    if not (n >= p >= 1 and m >= p and (allow_repeats or m >= n)):
        raise ValueError("require n>=p>=1 and m>=p" if allow_repeats else "require m>=n>=p>=1")
    budget(F.shape, max_elements)
    budget((max_iter + 1, 8), max_elements)
    # Conservative major-tensor workspace estimate, excluding caller-owned F.
    fixed = 4*n*p + 8*p*p + 2*m + 4*n
    per_column = 6*n + 4*p + 8
    capacity = (max_elements - fixed) // per_column
    if capacity < 1:
        raise ValueError("insufficient max_elements for one score tile/workspace")
    width = min(tile_size, capacity)
    current = ids.clone()
    M = exact_information(F, current, allow_repeats=allow_repeats, max_elements=max_elements)
    try:
        score = d_optimality(M, max_elements=max_elements).item()
    except ValueError as exc:
        raise ValueError("invalid initial design under M2-A numerical SPD policy: " + str(exc)) from exc
    initial = score
    objectives, swaps, scans = [score], [], []
    evaluated = 0
    full_checked = False
    while True:
        if n == m and not allow_repeats:
            reason = "NO_LEGAL_SWAP"
            break
        if len(swaps) >= max_iter:
            reason = "MAX_ITER"
            break
        L = torch.linalg.cholesky(M)
        R = torch.linalg.solve_triangular(L, F[current].mT, upper=False)
        condition = torch.linalg.cond(M).item()
        if allow_repeats:
            incoming = torch.arange(m)
        else:
            selected = torch.zeros(m, dtype=torch.bool)
            selected[current] = True
            incoming = (~selected).nonzero().flatten()  # exact IDs, ascending
        diagnostics = dict(evaluated=0, verified_spd=0, qr_zero=0, uncertain=0, uncertain_nonimproving=0,
                           marginal=0, marginal_upper_gain=0.,
                           max_ratio_log_error=0., condition=condition,
                           max_gain_tolerance=0., first_uncertain=None)
        # Only the best score and the tie winner are retained, never n*m records.
        best_score = None
        best_move = None
        for start in range(0, incoming.numel(), width):
            tile = incoming[start:start + width]
            T = torch.linalg.solve_triangular(L, F[tile].mT, upper=False)
            ratios = _exchange_ratios(R, T)
            for i in range(n):
                for column, j_tensor in enumerate(tile):
                    j = j_tensor.item()
                    gamma = ratios[i, column].item()
                    trial = current.clone()
                    trial[i] = j
                    diagnostics['evaluated'] += 1
                    try:
                        trial_M = exact_information(F, trial, allow_repeats=allow_repeats, max_elements=max_elements)
                        value = d_optimality(trial_M, max_elements=max_elements).item()
                    except ValueError:
                        # A numerical zero QR diagonal diagnoses rank loss; a tiny
                        # nonzero pivot is uncertain, never proof of singularity.
                        qr = torch.linalg.qr(F[trial], mode='r').R
                        if bool((qr.diagonal() == 0).any()):
                            diagnostics['qr_zero'] += 1
                            continue
                        if gamma <= 1:
                            diagnostics['uncertain_nonimproving'] += 1
                            continue
                        diagnostics['uncertain'] += 1
                        if diagnostics['first_uncertain'] is None:
                            diagnostics['first_uncertain'] = dict(position=i, incoming_id=j,
                                                                  gamma=gamma, reason="M2_REJECT_QR_NONZERO")
                        continue
                    diagnostics['verified_spd'] += 1
                    trial_condition = torch.linalg.cond(trial_M).item()
                    tolerance = _tolerance(score, value, condition, trial_condition, p)
                    diagnostics['max_gain_tolerance'] = max(diagnostics['max_gain_tolerance'], tolerance)
                    delta = value - score
                    ratio_log = torch.tensor(gamma, dtype=torch.float64).log().item() if gamma > 0 else float('nan')
                    error = abs(ratio_log - delta)
                    if not (torch.isfinite(torch.tensor([gamma, ratio_log, tolerance], dtype=torch.float64)).all()
                            and error <= tolerance):
                        if gamma <= 1 and delta <= 0:
                            diagnostics['uncertain_nonimproving'] += 1
                            continue
                        diagnostics['uncertain'] += 1
                        if diagnostics['first_uncertain'] is None:
                            diagnostics['first_uncertain'] = dict(position=i, incoming_id=j,
                                                                  gamma=gamma, reason="RATIO_DIRECT_DISAGREEMENT")
                        continue
                    diagnostics['max_ratio_log_error'] = max(diagnostics['max_ratio_log_error'], error)
                    if 0 < delta <= tolerance:
                        diagnostics['marginal'] += 1
                        diagnostics['marginal_upper_gain'] = max(
                            diagnostics['marginal_upper_gain'], delta + tolerance)
                        continue
                    if delta <= tolerance:
                        continue
                    key = (i, j)
                    move = dict(position=i, outgoing_id=current[i].item(), incoming_id=j,
                                score=value, gain=delta, gamma=gamma, tolerance=tolerance,
                                condition=trial_condition)
                    if (best_score is None or value > best_score
                            or (value == best_score and key < (best_move['position'], best_move['incoming_id']))):
                        best_score, best_move = value, move
        evaluated += diagnostics['evaluated']
        scans.append(diagnostics)
        full_checked = True
        if diagnostics['uncertain']:
            reason = "NUMERICAL_INCONCLUSIVE"
            break  # Unknown neighbors could invalidate a claimed best move.
        if diagnostics['marginal'] and (best_move is None or
                best_move['gain'] - best_move['tolerance'] <= diagnostics['marginal_upper_gain']):
            reason = "NUMERICAL_INCONCLUSIVE"
            break
        if best_move is None:
            reason = "LOCAL_1_SWAP_NUMERICAL"
            break
        # Anchor ties to the global verified maximum, not a nontransitive chain.
        # Recheck a lexicographic prefix instead of storing the whole neighborhood.
        tie_tolerance = best_move['tolerance']
        chosen = None
        diagnostics['tie_rechecks'] = 0
        for i in range(n):
            for j in incoming.tolist():
                trial = current.clone()
                trial[i] = j
                diagnostics['tie_rechecks'] += 1
                try:
                    trial_M = exact_information(F, trial, allow_repeats=allow_repeats, max_elements=max_elements)
                    value = d_optimality(trial_M, max_elements=max_elements).item()
                except ValueError:
                    continue
                trial_condition = torch.linalg.cond(trial_M).item()
                tolerance = _tolerance(score, value, condition, trial_condition, p)
                if value >= best_score - tie_tolerance and value - score > tolerance:
                    T = torch.linalg.solve_triangular(L, F[j:j+1].mT, upper=False)
                    gamma = _exchange_ratios(R[:, i:i+1], T).item()
                    chosen = dict(position=i, outgoing_id=current[i].item(), incoming_id=j,
                                  score=value, gain=value-score, gamma=gamma,
                                  tolerance=tolerance, tie_tolerance=tie_tolerance,
                                  best_verified_score=best_score)
                    break
            if chosen is not None:
                break
        if chosen is None:
            reason = "NUMERICAL_INCONCLUSIVE"
            break
        best_move = chosen
        current[best_move['position']] = best_move['incoming_id']
        M = exact_information(F, current, allow_repeats=allow_repeats, max_elements=max_elements)
        score = best_move['score']
        swaps.append(best_move)
        objectives.append(score)
        full_checked = False  # The newly accepted state has not yet been scanned.
    return dict(ids=current, initial_objective=initial, final_objective=score,
                objective_history=objectives, swap_history=swaps, stop_reason=reason,
                accepted_swaps=len(swaps), evaluated_candidates=evaluated,
                direct_trial_evaluations=evaluated + sum(s.get('tie_rechecks', 0) for s in scans),
                full_neighborhood_checked=full_checked, scans=scans,
                certificate="NUMERICAL_ONLY" if reason == "LOCAL_1_SWAP_NUMERICAL" else "NONE",
                effective_tile_size=width, workspace_element_estimate=fixed + per_column*width)


@torch.no_grad()
def round_and_polish(F: torch.Tensor, w: torch.Tensor, n: int, *, max_iter: int = 100,
                     tile_size: int = 64, max_elements: int = 1_000_000) -> dict[str, object]:
    """Compose §155 support-preserving rounding, replicated D search and its bound."""
    if not isinstance(F, torch.Tensor) or F.dtype != torch.float64:
        raise TypeError("F must be a float64 torch.Tensor")
    if F.device.type != "cpu" or F.ndim != 2:
        raise ValueError("round_and_polish supports unbatched CPU features only")
    integer(n, "n")
    budget((n, F.shape[1]), max_elements)
    L = _cholesky(weighted_information(F, w, max_elements=max_elements), max_elements)
    whitened = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
    p = F.shape[1]
    beta = float(p / whitened.square().sum(1).max())
    rounded = efficient_rounding(w, n)
    search = fedorov_exchange(F, rounded['ids'], allow_repeats=True, max_iter=max_iter,
                              tile_size=tile_size, max_elements=max_elements)
    ids = search['ids']
    epsilon = float(rounded['epsilon'])
    delta = search['final_objective'] - search['initial_objective']
    # Log form evaluates the capped determinant-root factor without exp overflow.
    log_bound = L.new_tensor(epsilon).log() + L.new_tensor(beta).log() + delta / p
    return dict(ids=ids, counts=torch.bincount(ids, minlength=len(F)), epsilon=epsilon,
                input_efficiency_bound=beta, efficiency_bound=float(log_bound.clamp(max=0).exp()),
                search=search)


def _pair_tiles(n, incoming, width):
    out_count = n*(n-1)//2
    out_ends = torch.arange(n).flip(0)[:-1].cumsum(0)
    incoming = torch.tensor(incoming, dtype=torch.int64)
    q = len(incoming)
    ends = torch.arange(q).flip(0)[:-1].cumsum(0)
    count = q*(q-1)//2
    for start in range(0, out_count*count, width):
        flat = torch.arange(start, min(start+width, out_count*count))
        out = flat//count
        i = torch.searchsorted(out_ends, out, right=True)
        k = i+1+out-(out_ends[i]-(n-i-1))
        local = flat % count
        a = torch.searchsorted(ends, local, right=True)
        b = a+1+local-(ends[a]-(q-a-1))
        yield torch.stack((i,k,incoming[a],incoming[b]),dim=1)


def _rank_four_ratios(L, F, ids, pairs):
    outgoing = F[ids[pairs[:, :2]]]
    incoming = F[pairs[:, 2:]]
    W = torch.cat((outgoing, incoming), dim=1).transpose(-2, -1)
    Z = torch.linalg.solve_triangular(L, W, upper=False)
    H = Z.mT @ Z
    signs = F.new_tensor([-1., -1., 1., 1.])
    return torch.linalg.det(torch.eye(4, dtype=F.dtype) + signs[None, :, None] * H)


@torch.no_grad()
def score_two_swaps(F: torch.Tensor, ids: torch.Tensor, *, tile_size: int = 64, max_elements: int = 1_000_000) -> dict[str, object]:
    """Score every unordered k=2 exchange. Schema/policies: docs/MILESTONE_API_HISTORY.md."""
    if not isinstance(F, torch.Tensor) or F.dtype != torch.float64:
        raise TypeError("F must be a float64 torch.Tensor")
    if F.ndim != 2 or F.device.type != "cpu":
        raise ValueError("M3-B1 supports unbatched CPU features only")
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64:
        raise TypeError("ids must be an int64 torch.Tensor")
    if ids.ndim != 1 or ids.device.type != "cpu":
        raise ValueError("ids must be a CPU vector")
    integer(tile_size, "tile_size")
    integer(max_elements, "max_elements")
    m, p = F.shape
    n = ids.numel()
    if not m >= n >= p >= 1:
        raise ValueError("require m>=n>=p>=1")
    budget(F.shape, max_elements)
    q = m - n
    count = (n*(n-1)//2) * (q*(q-1)//2)
    # Count retained numeric/index outputs before materializing any neighborhood.
    output_elements = 10*count + n
    budget((output_elements,), max_elements)
    fixed = 2*m*p + 6*n*p + 10*p*p + 4*m + 2*n + 64
    per_pair = 16*p + 128 + n*p + 2*p*p
    available = max_elements - output_elements - fixed
    if available < 0 or (count and available < per_pair):
        raise ValueError("insufficient max_elements for outputs plus one score tile/workspace")
    width = min(tile_size, available // per_pair) if count else 0
    M = exact_information(F, ids, max_elements=max_elements)
    try:
        initial = d_optimality(M, max_elements=max_elements).item()
    except ValueError as exc:
        raise ValueError("invalid initial design under M2-A numerical SPD policy: " + str(exc)) from exc
    positions = torch.empty((count, 2), dtype=torch.int64)
    incoming_ids = torch.empty((count, 2), dtype=torch.int64)
    ratios = torch.full((count,), float('nan'), dtype=F.dtype)
    gains, scores, tolerances, errors = (torch.full_like(ratios, float('nan')) for _ in range(4))
    status = torch.full((count,), 2, dtype=torch.int8)
    reasons = ["UNRESOLVED"] * count
    result = dict(initial_ids=ids.clone(), initial_objective=initial,
                  outgoing_positions=positions, incoming_ids=incoming_ids,
                  ratios=ratios, gains=gains, direct_scores=scores,
                  tolerances=tolerances, log_ratio_errors=errors,
                  status=status, reasons=reasons,
                  status_names={0: "VALID", 1: "INVALID", 2: "NUMERICAL_INCONCLUSIVE"},
                  evaluated_pairs=count, effective_tile_size=width,
                  workspace_element_estimate=output_elements + fixed + per_pair*width,
                  certificate="NOT_APPLICABLE")
    counts = dict(VALID=0, INVALID=0, NUMERICAL_INCONCLUSIVE=0)
    result['counts'] = counts
    if not count:
        return result
    L = torch.linalg.cholesky(M)
    condition = torch.linalg.cond(M).item()
    selected = torch.zeros(m, dtype=torch.bool)
    selected[ids] = True
    eligible = (~selected).nonzero().flatten().tolist()
    offset = 0
    for pairs in _pair_tiles(n, eligible, width):
        size = pairs.shape[0]
        positions[offset:offset+size] = pairs[:, :2]
        incoming_ids[offset:offset+size] = pairs[:, 2:]
        gamma = _rank_four_ratios(L, F, ids, pairs)
        ratios[offset:offset+size] = gamma
        trial = ids.expand(size, -1).clone()
        trial.scatter_(1, pairs[:, :2], pairs[:, 2:])
        X = F[trial]
        trial_M = X.mT @ X
        try:
            value = d_optimality(trial_M, max_elements=max_elements)
        except ValueError:
            del X, trial_M, trial
        else:
            trial_condition = torch.linalg.cond(trial_M)
            tolerance = (256*torch.finfo(F.dtype).eps*p
                         * value.abs().clamp_min(max(1.,abs(initial)))
                         * trial_condition.clamp_min(max(1.,condition)))
            error = (gamma.log()-(value-initial)).abs()
            positive = torch.isfinite(gamma) & (gamma>0)
            valid = positive & torch.isfinite(tolerance) & (error<=tolerance)
            scores[offset:offset+size] = value
            tolerances[offset:offset+size] = tolerance
            errors[offset:offset+size] = torch.where(positive,error,torch.nan)
            status[offset:offset+size][valid] = 0
            gains[offset:offset+size][valid] = value[valid]-initial
            labels = ('DIRECT_SPD_AND_RATIO_AGREE', 'RATIO_DIRECT_DISAGREEMENT',
                      'NONPOSITIVE_OR_NONFINITE_RATIO_ON_SPD_TRIAL')
            reasons[offset:offset+size] = [labels[i] for i in
                torch.where(positive,(~valid).long(),2).tolist()]
            accepted = valid.sum().item()
            counts['VALID'] += accepted
            counts['NUMERICAL_INCONCLUSIVE'] += size-accepted
            del X, trial_M, trial
            offset += size
            continue
        for local, pair in enumerate(pairs):
            index = offset + local
            trial = ids.clone()
            trial[pair[:2]] = pair[2:]
            try:
                trial_M = exact_information(F, trial, max_elements=max_elements)
                value = d_optimality(trial_M, max_elements=max_elements).item()
            except ValueError:
                qr = torch.linalg.qr(F[trial], mode='r').R
                if bool((qr.diagonal() == 0).any()):
                    status[index] = 1
                    reasons[index] = "NUMERICAL_QR_ZERO"
                    counts['INVALID'] += 1
                else:
                    reasons[index] = "M2_REJECT_QR_NONZERO"
                    counts['NUMERICAL_INCONCLUSIVE'] += 1
                continue
            scores[index] = value
            trial_condition = torch.linalg.cond(trial_M).item()
            tolerance = (256 * torch.finfo(F.dtype).eps * p
                         * max(1., abs(initial), abs(value))
                         * max(1., condition, trial_condition))
            tolerances[index] = tolerance
            ratio = gamma[local].item()
            if not bool(torch.isfinite(gamma[local])) or ratio <= 0:
                reasons[index] = "NONPOSITIVE_OR_NONFINITE_RATIO_ON_SPD_TRIAL"
                counts['NUMERICAL_INCONCLUSIVE'] += 1
                continue
            error = abs(gamma[local].log().item() - (value - initial))
            errors[index] = error
            if not bool(torch.isfinite(tolerances[index])) or error > tolerance:
                reasons[index] = "RATIO_DIRECT_DISAGREEMENT"
                counts['NUMERICAL_INCONCLUSIVE'] += 1
                continue
            status[index] = 0
            reasons[index] = "DIRECT_SPD_AND_RATIO_AGREE"
            gains[index] = value - initial
            counts['VALID'] += 1
        offset += size
    return result


def _verified_information(F, ids):
    X = F[ids]
    M = X.mT@X
    L, info = torch.linalg.cholesky_ex(M*0.5+M.mT*0.5)
    tolerance = 64*M.shape[-1]*torch.finfo(M.dtype).eps*M.abs().amax()
    value = _cholesky_logdet(L)
    accepted = (info==0)&(L.diagonal().square()>tolerance).all()&torch.isfinite(value)
    accepted, score = torch.stack((accepted,value)).tolist()
    return (M,score) if accepted else None


def _keep_top(top, ratios, rows_of, ratio_tolerance, anchor):
    eligible = ((ratios - 1) > ratio_tolerance * ratios.abs().clamp_min(1)).nonzero().flatten()
    if anchor is None:
        chosen = eligible[ratios[eligible].argsort(descending=True, stable=True)[:8]]
        key = lambda item: (-item[0], item[1])
    else:
        cutoff = anchor - ratio_tolerance * max(1., abs(anchor))
        band = ratios[eligible] >= cutoff
        lower = eligible[~band]
        chosen = torch.cat((eligible[band][:8],
                            lower[ratios[lower].argsort(descending=True, stable=True)[:8]]))
        key = lambda item: (0 if item[0] >= cutoff else 1,
                            0 if item[0] >= cutoff else -item[0], item[1])
    top.extend(zip(ratios[chosen].tolist(), map(tuple, rows_of(chosen).tolist())))
    top.sort(key=key)
    del top[8:]


def _ordered_top(scorer, *args):
    top = scorer(*args)
    if len(top) > 1 and top[0][0] - top[1][0] <= args[-1] * max(1., abs(top[0][0])):
        # A second bounded scan anchors near-ties to the global maximum.
        return scorer(*args, anchor=top[0][0]), 2
    return top, 1


def _one_candidates(Gss, Gsn, diagonal, incoming, width, tolerance, anchor=None, *, free_positions=None):
    top = []
    n = Gss.shape[0]
    for start in range(0, incoming.numel(), width):
        end = min(start + width, incoming.numel())
        ratios = ((1 - Gss.diagonal()[:, None]) * (1 + diagonal[incoming[start:end]])
                  + Gsn[:, start:end].square())
        if free_positions is not None:
            ratios = ratios.masked_fill(~free_positions[:,None],-torch.inf)
        rows_of = lambda chosen: torch.stack((chosen//(end-start),incoming[start+chosen%(end-start)]),dim=1)
        _keep_top(top, ratios.flatten(), rows_of, tolerance, anchor)
    return top


def _pruned_candidates(top, Z, current, incoming, Gss, Gsn, outgoing, rho,
                       capacity, tolerance, anchor):
    q = incoming.numel()
    diagonal = Z[:, incoming].square().sum(dim=0)
    indices = torch.arange(q, device=Z.device)
    # Reserve half the tile budget for prefixes.
    batch = max(1, capacity*128 // (32*q))
    # Closed-form survivors: three p-sized gathers/products plus scalar/index slack.
    capacity = max(1, capacity*64 // (4*Z.shape[0]+64))
    for start in range(0, len(outgoing), batch):
        O, r = outgoing[start:start+batch], rho[start:start+batch, None]
        a, b = O.mT
        x, y = Gsn[a], Gsn[b]
        if len(current) == Z.shape[0]:
            w = x.square()+y.square()
        else:
            w = (r*(1+diagonal) + (1-Gss[b,b,None])*x.square()
                 + (1-Gss[a,a,None])*y.square() + 2*Gss[a,b,None]*x*y)
        values, order = w.sort(dim=1, descending=True, stable=True)
        ends = torch.searchsorted(-values, -(1+tolerance/2)*r/values)
        counts = (ends-indices-1).clamp_min(0)
        cumulative = counts.flatten().cumsum(0)
        total = cumulative[-1].item()
        for offset in range(0, total, capacity):
            flat = torch.arange(offset, min(offset+capacity, total), device=Z.device)
            slot = torch.searchsorted(cumulative, flat, right=True)
            first, index = slot % q, slot // q
            second = first+1+flat-(cumulative-counts.flatten())[slot]
            N = order[index[:,None],torch.stack((first, second), dim=1)].sort(dim=1).values
            rows = torch.cat((O[index], incoming[N]), dim=1)
            key = ((rows[:,0]*len(current)+rows[:,1])*Z.shape[1]+rows[:,2])*Z.shape[1]+rows[:,3]
            permutation = key.argsort()
            rows, index, N = rows[permutation], index[permutation], N[permutation]
            xc, xd = x[index,N[:,0]], x[index,N[:,1]]
            yc, yd = y[index,N[:,0]], y[index,N[:,1]]
            if len(current) == Z.shape[0]:
                v = xc*xd+yc*yd
            else:
                a, b = rows[:, :2].mT
                gcd = (Z[:,rows[:,2]]*Z[:,rows[:,3]]).sum(dim=0)
                v = (r[index,0]*gcd + (1-Gss[b,b])*xc*xd + (1-Gss[a,a])*yc*yd
                     + Gss[a,b]*(xc*yd+yc*xd))
            ratios = (w[index,N[:,0]]*w[index,N[:,1]]-v.square())/r[index,0]
            _keep_top(top, ratios, rows.__getitem__, tolerance, anchor)


def _two_candidates(Z, current, incoming, Gss, Gsn, width, capacity, tolerance, anchor=None, *, free_positions=None):
    top = []
    n, q = current.numel(), incoming.numel()
    outgoing = torch.triu_indices(n, n, 1, device=Z.device).mT
    if free_positions is not None:
        outgoing = outgoing[free_positions[outgoing].all(dim=1)]
    a, b = outgoing.mT
    rho = (1-Gss[a,a])*(1-Gss[b,b])-Gss[a,b].square()
    if n == Z.shape[0]:
        rho = torch.ones_like(rho)
    guarded = rho >= 1e-2
    if guarded.any():
        _pruned_candidates(top, Z, current, incoming, Gss, Gsn, outgoing[guarded],
                           rho[guarded], capacity, tolerance, anchor)
        outgoing = outgoing[~guarded]
        if not len(outgoing):
            return top
    signs = Z.new_tensor([-1., -1., 1., 1.])
    identity = torch.eye(4, dtype=Z.dtype, device=Z.device)
    for a in range(0, q, width):
        A = incoming[a:a+width]
        for b in range(a, q, width):
            B = incoming[b:b+width]
            pairs = (torch.triu_indices(len(A), len(B), 1, device=Z.device).mT if a == b
                     else torch.cartesian_prod(torch.arange(len(A), device=Z.device),
                                               torch.arange(len(B), device=Z.device)))
            if not pairs.numel():
                continue
            # Only incoming-ID blocks of G_NN are ever resident.
            columns = torch.cat((A, B))
            cross = torch.cat((Gsn[:, a:a+len(A)], Gsn[:, b:b+len(B)]), dim=1)
            Gnn = Z[:, columns].mT @ Z[:, columns]
            G = torch.cat((torch.cat((Gss, cross), dim=1),
                           torch.cat((cross.mT, Gnn), dim=1)), dim=0)
            count = outgoing.shape[0] * pairs.shape[0]
            for start in range(0, count, capacity):
                flat = torch.arange(start, min(start+capacity, count), device=Z.device)
                O = outgoing[flat // pairs.shape[0]]
                N = pairs[flat % pairs.shape[0]]
                indices = torch.cat((O, n + N + N.new_tensor([0, len(A)])), dim=1)
                block = G[indices[:, :, None], indices[:, None, :]]
                block *= signs[None, :, None]
                block += identity
                ratios = torch.linalg.det(block)
                rows = torch.cat((O, A[N[:, :1]], B[N[:, 1:]]), dim=1)
                _keep_top(top, ratios, rows.__getitem__, tolerance, anchor)
    return top


@torch.no_grad()
def k2_exchange(F: torch.Tensor, ids: torch.Tensor, *, max_iter: int = 100, tile_size: int = 64, max_elements: int = 1_000_000,
                _free_positions: torch.Tensor | None = None) -> dict[str, object]:
    """Stream G-based ratios, verify at most eight per phase; see MILESTONE_API_HISTORY.md."""
    integer(max_iter, 'max_iter', 0)
    integer(tile_size, 'tile_size')
    M = exact_information(F, ids, max_elements=max_elements)
    m, p = F.shape
    n, q = ids.numel(), m - ids.numel()
    if not m >= n >= p >= 1:
        raise ValueError('require m>=n>=p>=1')
    current = ids.clone()
    free_count = n if _free_positions is None else int(_free_positions.sum())
    one = lambda *args, **kw: _one_candidates(*args, free_positions=_free_positions, **kw)
    two = lambda *args, **kw: _two_candidates(*args, free_positions=_free_positions, **kw)
    score = d_optimality(M, max_elements=max_elements).item()
    # Fixed state + conservative block/4x4 determinant workspace; no N2 output.
    fixed = 2*m*p + 2*n*m + 8*p*p + 8*m + 8*n + 128
    width = min(tile_size, max(1, q))
    while True:
        capacity = (max_elements - fixed - 2*(n+2*width)**2 - 4*p*width) // 128
        if capacity >= max(1, n*width):
            break
        if width == 1:
            raise ValueError('insufficient max_elements for one score tile/workspace')
        width = max(1, width // 2)
    history, objectives = [], [score]
    scanned = dict(k1=0, k2=0)
    verification_attempts = 0
    while True:
        L = torch.linalg.cholesky(M)
        Z = torch.linalg.solve_triangular(L, F.mT, upper=False)
        diagonal = Z.square().sum(dim=0)
        gap_bound = (p * (n * diagonal.max() / p).log()).item()
        if n == m:
            reason = 'NO_LEGAL_SWAP'
            break
        empty_two = free_count < 2 or q < 2
        if len(history) >= max_iter:
            reason = 'NO_K2_NEIGHBORHOOD' if empty_two else 'MAX_ITER'
            break
        condition = torch.linalg.cond(M).item()
        selected = torch.zeros(m, dtype=torch.bool, device=F.device)
        selected[current] = True
        incoming = (~selected).nonzero().flatten()
        Gss = Z[:, current].mT @ Z[:, current]
        Gsn = Z[:, current].mT @ Z[:, incoming]
        ratio_tolerance = _tolerance(1., 1., condition, condition, p)
        top, passes = _ordered_top(one, Gss, Gsn, diagonal, incoming, width, ratio_tolerance)
        scanned['k1'] += passes*free_count*q
        k = 1
        if not top:
            if empty_two:
                reason = 'NO_K2_NEIGHBORHOOD'
                break
            k = 2
            top, passes = _ordered_top(two, Z, current, incoming, Gss, Gsn, width,
                                       capacity, ratio_tolerance)
            scanned['k2'] += passes * (free_count*(free_count-1)//2) * (q*(q-1)//2)
            if not top:
                reason = 'LOCAL_2_NUMERICAL'
                break
        for gamma, row in top:
            positions, incoming_ids = list(row[:k]), list(row[k:])
            trial = current.clone()
            trial[positions] = trial.new_tensor(incoming_ids)
            verification_attempts += 1
            verified = _verified_information(F,trial)
            if verified is None:
                continue
            trial_M, value = verified
            tolerance = _tolerance(score, value, condition,
                                   torch.linalg.cond(trial_M).item(), p)
            if value - score > tolerance:
                history.append(dict(k=k, outgoing_positions=positions,
                    outgoing_ids=current[positions].tolist(), incoming_ids=incoming_ids,
                    gamma=gamma, gain=value-score, tolerance=tolerance))
                current, M, score = trial, trial_M, value
                objectives.append(score)
                break
        else:
            reason = 'NUMERICAL_INCONCLUSIVE'
            break
    return dict(ids=current, initial_objective=objectives[0], final_objective=score,
        objective_history=objectives, swap_history=history, accepted_swaps=len(history),
        scanned_pairs=scanned, verification_attempts=verification_attempts, stop_reason=reason,
        full_neighborhood_checked=reason == 'LOCAL_2_NUMERICAL',
        certificate='LOCAL_2_NUMERICAL' if reason == 'LOCAL_2_NUMERICAL' else 'NOT_CERTIFIED',
        efficiency_gap_bound=gap_bound)
