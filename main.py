import json
import os
from bisect import insort


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def roll_med(y, w):
    """Rolling median, index window w (odd)."""
    n = len(y)
    half = w // 2
    out = [0.0] * n
    win = []
    lo = 0
    for i in range(n):
        insort(win, y[i])
        while lo < i - half:
            win.remove(y[lo])
            lo += 1
        m = len(win)
        out[i] = win[m // 2] if m % 2 else (win[m // 2 - 1] + win[m // 2]) / 2
    return out


def pct(xs, p):
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def mad_sigma(res):
    if not res:
        return 0.0
    m = med(res)
    return 1.4826 * med([abs(r - m) for r in res])


def active_mask(y):
    """Inactive = low floor readings in runs that follow higher readings
    (inactive periods / dropouts). Leading runs stay active."""
    n = len(y)
    act = [True] * n
    thr = 0.12 * pct(y, 0.75)
    if thr <= 0:
        return act
    i = 0
    while i < n:
        if y[i] < thr:
            j = i
            while j < n and y[j] < thr:
                j += 1
            if i > 0:
                for k in range(i, j):
                    act[k] = False
            i = j
        else:
            i += 1
    return act


def smooth_active(t, y, act):
    idx = [i for i in range(len(y)) if act[i]]
    ta = [t[i] for i in idx]
    ya = [y[i] for i in idx]
    na = len(ya)
    w = min(15, max(5, (na // 8) * 2 + 1))
    if na < 5:
        w = max(1, na)
    sm = roll_med(ya, w)
    return idx, ta, ya, sm


def win_med(ta, sm, t0, t1):
    xs = [sm[i] for i in range(len(ta)) if t0 <= ta[i] <= t1]
    return med(xs) if xs else None


def win_frac_above(ta, ya, thr, t0, t1):
    inb = [ya[i] for i in range(len(ta)) if t0 <= ta[i] <= t1]
    if not inb:
        return 0.0
    return sum(1 for x in inb if x > thr) / len(inb)


def cross_time(ta, sm, thr):
    """First time sm crosses above thr (interpolated)."""
    n = len(ta)
    for i in range(1, n):
        if sm[i] > thr and sm[i - 1] <= thr:
            denom = sm[i] - sm[i - 1]
            frac = (thr - sm[i - 1]) / denom if denom > 0 else 0.5
            return ta[i - 1] + frac * (ta[i] - ta[i - 1])
    if n and sm[0] > thr:
        return ta[0]
    return None


def find_spike(ta, ya, sig, dur=5.0, frac=0.6):
    """Genuine multi-reading multi-day elevation that peaks then recovers.
    Regions are found on a trailing-median-of-raw-values curve at frac*thr so
    a single glitch cannot start one, and confirmed by needing >=3 raw active
    readings above the full elevation threshold. Returns (start_idx, end_idx)
    or None."""
    na = len(ta)
    if na < 12:
        return None
    sm_t = [med([ya[j] for j in range(na) if 0 <= ta[i] - ta[j] <= dur])
            for i in range(na)]
    base = med(sm_t)
    thr = base + max(3.0 * sig, 0.25 * base)
    wthr = frac * thr
    regions = []
    i = 0
    while i < na:
        if sm_t[i] > wthr:
            j = i
            while j < na and sm_t[j] > wthr:
                j += 1
            regions.append((i, j - 1))
            i = j
        else:
            i += 1
    best = None
    best_peak = 0.0
    for (a, b) in regions:
        if b - a + 1 < 3 or ta[b] - ta[a] < 2.0 or b >= na - 2:
            continue
        # genuine elevation: at least 3 raw active readings above the threshold
        hi = sum(1 for k in range(a, b + 1) if ya[k] > thr)
        if hi < 3:
            continue
        peak = max(ya[a:b + 1])
        post = win_med(ta, sm_t, ta[b], ta[b] + 10.0)
        if post is None:
            post = sm_t[-1]
        if (post - base) < 0.5 * (peak - base) and peak > best_peak:
            best_peak = peak
            best = (a, b)
    return best


def confirm(ta, onset_time):
    """>=6 active strictly before onset spanning >=10d, >=7 at/after spanning >=14d."""
    na = len(ta)
    pre = [i for i in range(na) if ta[i] < onset_time]
    post = [i for i in range(na) if ta[i] >= onset_time]
    if len(pre) < 6 or len(post) < 7:
        return False
    if ta[pre[-1]] - ta[pre[0]] < 10.0:
        return False
    if ta[post[-1]] - ta[post[0]] < 14.0:
        return False
    return True


def rule_c(ta, ya, sm, sig):
    """Rule C: clear upward departure only at the very end, 2..5 elevated
    active readings after glitches, and last_active - midpoint(last pre-departure,
    first elevated) < 7 days -> insufficient_data."""
    na = len(ta)
    ref = med(sm[:max(1, na - 6)])
    elev_thr = ref + max(3.0 * sig, 0.25 * ref)
    q = na
    while q > 0 and ya[q - 1] > elev_thr:
        q -= 1
    cnt = na - q
    if 2 <= cnt <= 6 and q > 0:
        tmid = (ta[q - 1] + ta[q]) / 2.0
        if ta[-1] - tmid < 7.0:
            return True
    return False


def classify(t, v):
    n = len(v)
    act = active_mask(v)
    idx, ta, ya, sm = smooth_active(t, v, act)
    na = len(ta)
    if na < 15:
        return "insufficient_data", None
    span = ta[-1] - ta[0]
    if span < 14.0:
        return "insufficient_data", None

    res = [ya[i] - sm[i] for i in range(na)]
    sig = mad_sigma(res)
    if sig <= 0:
        sig = 1e-9 * max(1.0, max(ya))

    # --- spike: transient elevation with recovery ---
    sp = find_spike(ta, ya, sig)
    if sp is not None:
        onset = ta[sp[0]]
        if confirm(ta, onset):
            return "spike_recovery", onset
        # not confirmable: fall through (transient alone is not a change)

    # reference level: low percentile of raw active values in each window
    q = 0.18 * span
    A_raw = [ya[i] for i in range(na) if ta[i] <= ta[0] + q] or [ya[0]]
    B_raw = [ya[i] for i in range(na) if ta[i] >= ta[-1] - q] or [ya[-1]]
    A = pct(A_raw, 0.20)
    B = pct(B_raw, 0.60)
    chg_thr = max(5.0 * sig, 0.10 * max(abs(A), abs(B)))
    thr2 = A + 0.5 * (B - A)
    f0 = win_frac_above(ta, ya, thr2, ta[0], ta[0] + 0.40 * span)
    f1 = win_frac_above(ta, ya, thr2, ta[-1] - 0.40 * span, ta[-1])

    changed = (B - A) > chg_thr and (f1 - f0) > 0.20 and f0 < 0.55
    if not changed:
        if rule_c(ta, ya, sm, sig):
            return "insufficient_data", None
        return "no_change", None

    # upward change: rise or step?
    overall_slope = (B - A) / span
    w_end = 0.10 * span
    last_med = win_med(ta, sm, ta[-1] - w_end, ta[-1])
    prev_med = win_med(ta, sm, ta[-1] - 2 * w_end, ta[-1] - w_end)
    if last_med is None:
        last_med = sm[-1]
    if prev_med is None:
        prev_med = sm[-1]
    end_slope = (last_med - prev_med) / w_end if w_end > 0 else 0.0
    noise_slope = 2.0 * sig / max(w_end, 1e-9)
    is_rise = (end_slope > max(0.15 * overall_slope, noise_slope)
               and (last_med - prev_med) > 3.0 * sig)

    if is_rise:
        # onset: first k-window whose slope exceeds 0.6*overall and whose slope
        # stays elevated through the end (the final accelerating stage)
        k = max(3, na // 12)
        theta = 0.60 * overall_slope
        onset_time = ta[-1]
        i = 0
        while i < na - k:
            dt = ta[i + k] - ta[i]
            s = (sm[i + k] - sm[i]) / dt if dt > 0 else 0.0
            if s > theta:
                # verify the slope stays elevated through the end; allow short
                # dips: windows below theta/2 count only if the smoothed level
                # later recovers to above its value before the dip (a drop that
                # recovers is a transient, a permanent stall is not a rise)
                bad = []
                for j in range(i, na - k):
                    dtj = ta[j + k] - ta[j]
                    sj = (sm[j + k] - sm[j]) / dtj if dtj > 0 else 0.0
                    if sj < theta / 2:
                        bad.append(j)
                if bad:
                    # recover test: the minimum level in each bad stretch must
                    # be regained later by more than the noise; a long stall
                    # before the level has risen halfway disqualifies instead
                    ok = True
                    thr_half = A + 0.5 * (B - A)
                    b = 0
                    nb = len(bad)
                    while b < nb:
                        e = b
                        while e + 1 < nb and bad[e + 1] == bad[e] + 1:
                            e += 1
                        lvl_before = sm[bad[b]]
                        lvl_min = min(sm[bad[b]:bad[e] + 1])
                        tail = sm[bad[e]:]
                        dur = ta[bad[e]] - ta[bad[b]]
                        if dur > 6.0 and lvl_before < thr_half:
                            ok = False
                            break
                        # a shallow early rise (below 40% of the total change)
                        # with a long stall is a plateau, not the rise onset
                        if dur > 6.0 and lvl_before < A + 0.35 * (B - A):
                            ok = False
                            break
                        if lvl_min < lvl_before - 3.0 * sig and (
                                not tail or max(tail) < lvl_before - 3.0 * sig):
                            ok = False
                            break
                        b = e + 1
                    if not ok:
                        i += 1
                        continue
                onset_time = ta[i]
                break
            i += 1
        if confirm(ta, onset_time):
            return "sustained_rise", onset_time
        # unconfirmable rise onset: fall back to step classification
        onset_time = None
        i = 1
        while i < na:
            if sm[i] > thr2:
                j = i
                while j < na and ta[j] <= ta[i] + 6.0 and sm[j] > thr2:
                    j += 1
                if j < na and ta[j] <= ta[i] + 6.0 and sm[j] <= thr2:
                    i = j + 1
                    continue
                j2 = j
                while j2 < na and ta[j2] <= ta[i] + 30.0 and sm[j2] > thr2:
                    j2 += 1
                if j2 < na and ta[j2] <= ta[i] + 30.0 and sm[j2] <= thr2:
                    i = j2 + 1
                    continue
                onset_time = ta[i - 1]
                if not confirm(ta, onset_time):
                    found = False
                    m = j2
                    while m < na:
                        if sm[m] > thr2 and confirm(ta, ta[m - 1]):
                            onset_time = ta[m - 1]
                            found = True
                            break
                        m += 1
                    if not found:
                        onset_time = None
                break
            i += 1
        if onset_time is not None and confirm(ta, onset_time):
            return "step_stable", onset_time
        return "insufficient_data", None
    else:
        # step onset: last time the smoothed level settles below the threshold
        # before crossing up for good (ignores a brief early ramp/overshoot);
        # a dip that quickly recovers is a duty-cycled plateau, not a return
        onset_time = None
        i = 1
        while i < na:
            if sm[i] > thr2:
                # candidate start at the previous reading; skip it if the level
                # dips back below the threshold within 6 days (duty-cycled
                # plateau or brief overshoot, not the onset)
                j = i
                while j < na and ta[j] <= ta[i] + 6.0 and sm[j] > thr2:
                    j += 1
                if j < na and ta[j] <= ta[i] + 6.0 and sm[j] <= thr2:
                    i = j + 1
                    continue
                # also skip when it dips within 30 days (a restart bump that
                # returns to the earlier regime is not the onset)
                j2 = j
                while j2 < na and ta[j2] <= ta[i] + 30.0 and sm[j2] > thr2:
                    j2 += 1
                if j2 < na and ta[j2] <= ta[i] + 30.0 and sm[j2] <= thr2:
                    i = j2 + 1
                    continue
                onset_time = ta[i - 1]
                if not confirm(ta, onset_time):
                    # sparse early tail cannot be confirmed: take the first
                    # later crossing whose onset is confirmable, else this one
                    found = False
                    m = j
                    while m < na:
                        if sm[m] > thr2 and confirm(ta, ta[m - 1]):
                            onset_time = ta[m - 1]
                            found = True
                            break
                        m += 1
                    if not found:
                        break
                break
            i += 1
        if onset_time is None:
            onset_time = ta[0]
        if confirm(ta, onset_time):
            return "step_stable", onset_time
        return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
            if onset is not None:
                onset = min(max(onset, t[0]), t[-1])
            out = {"label": label, "onset_time": onset}
        except Exception:
            out = {"label": "insufficient_data", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
