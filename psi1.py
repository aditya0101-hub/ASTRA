"""
psi1.py
=======
Control-command smoothness engine — a direct implementation of the ψ1
methodology from the reference paper.

WHY THIS FILE IS AT THE PROJECT ROOT, not inside controller/
-------------------------------------------------------------
Same reasoning as signal_utils.py next to it, and the same trap. It is
imported by controller/features.py (which computes the score) AND by
core/scoring.py (whose coaching explainers re-use bounded_score() and
roughness_for_score() so a stated target can never drift from the formula
that produced the score it explains). Putting it under controller/ would
make core.scoring import the controller package, whose __init__ eagerly
pulls in features.py → core.data_models → core/__init__ →
core/video_features.py → OpenCV. A root-level, numpy-only module keeps
one implementation reachable from both sides without that chain.

REFERENCE
---------
Doroftei, D., De Cubber, G., Lo Bue, S., De Smet, H.,
"Quantitative Assessment of Drone Pilot Performance", Preprints.org,
24 July 2024, doi:10.20944/preprints202407.1957.v1  (ALPHONSE project).
A copy lives at the project root: drone_performance.pdf

Two equations from that paper drive everything in this module.


EQ. (6) — the control-smoothness component ψ1
----------------------------------------------
                          ω1
            ψ1 = ───────────────────
                   Π_{i=1..n} ∇v_i

This is the paper's central claim about pilot control quality, stated
explicitly in the text following the equation:

    "equation 6 considers the gradient of the vi signals, as it is not
     really their magnitude which is of importance, but more their
     smoothness."

Three properties of eq. (6) are deliberately preserved here:

  1. GRADIENT-BASED.  Every measurement is taken on ∇v — the time
     derivative of a control signal — never on the signal's magnitude.
     A pilot holding full roll steadily through a long corner is flying
     smoothly; a pilot twitching around neutral is not. Magnitude-based
     scoring gets that backwards, which is precisely why the paper
     measures the gradient.

  2. MULTIPLICATIVE across signals.  ψ1 divides by a PRODUCT, not a sum.
     One bad axis therefore drags the entire score down instead of being
     averaged away by three good ones. That is a real property worth
     keeping, not an artefact — see combine_axes() for how it survives
     the switch to a numerically safe form.

  3. INVERSE in the gradient.  Smaller gradient ⇒ higher score.

WHAT WE CHANGE, AND WHY
    The paper reads n = 20 MavLink signals (GPS lat/alt/heading, velocity
    XYZ, roll/pitch/yaw angles and rates, throttle, climb rate, vibrations
    XYZ, stick positions). ASTRA's controller log carries FOUR of them —
    the stick channels (throttle, roll, pitch, yaw) at 60 Hz. Everything
    else in that list is aircraft state that Velocidrone does not export.
    So n = 4 here, drawn entirely from the paper's own "control stick
    position" and "throttle level" entries.

    A literal Π of four gradients is also numerically unusable: any
    near-zero gradient (extremely common — a stick momentarily at rest)
    sends the product to zero and ψ1 to infinity, and the result is
    unbounded in the other direction too. combine_axes() therefore works
    in log space, which is the same product, normalised.


EQ. (3) — trajectory smoothness ϕt
-----------------------------------
                              1
        ϕt = ───────────────────────────────────
              Σ_{j=i-n}^{i-1} (1/(i-n)) |ẋ_j − ẋ_i|

The paper's better-specified smoothness estimator. At each sample i it
compares the CURRENT rate ẋ_i against the n most recent rates and takes
the mean absolute deviation, described in the text as "weighted by
recency". It is a windowed measure with memory, which is what makes it
sharper than a plain second derivative: it does not just ask "did the
rate change between these two samples", it asks "how far has the rate
drifted from what this pilot was doing over the last third of a second".

Note the printed formula's weight, 1/(i−n), is constant in j — i.e. a
uniform mean — while the prose says the differences are "weighted by
recency". PSI1_RECENCY_EXPONENT resolves the discrepancy without
choosing for you: 0.0 reproduces the printed uniform formula exactly,
and larger values apply the recency weighting the prose describes.

WE KEEP THE DENOMINATOR UN-INVERTED.  The quantity this module carries
around is D — the denominator of eq. (3), which we call the axis
"roughness". ϕt = 1/D is only formed at the very end. The reason is that
ϕt diverges: a stick held perfectly still gives D → 0 and ϕt → ∞, so
averaging ϕt over a session is dominated entirely by the samples where
the pilot was doing nothing. Aggregating D and inverting ONCE, at the
end, is the same measure without the divergence.


HOW A SCORE COMES OUT OF THIS
------------------------------
Per axis:   ẋ = ∇v (eq. 6's gradient), from a Savitzky-Golay fit
            D  = recency-weighted rate deviation (eq. 3's denominator)
            S  = 1 / (1 + D/D_ref)            ← bounded to (0, 1]

The gradient comes from scipy.signal.savgol_filter(deriv=1) — a local
least-squares polynomial differentiated analytically — rather than from
smoothing and then calling np.gradient. See control_derivatives() for why
one fitted model beats two stacked approximations, and for how the window
is sized so it removes sensor noise without flattening the abrupt inputs
the score exists to detect. The same fit yields deriv=2 and deriv=3
(acceleration and jerk) as mutually consistent diagnostics.

That final bounding step is the paper's own idiom, borrowed from eq. (7):

            ψ2 = ω2 / (1 + κ)

which is how the paper turns an unbounded count (collisions) into a
bounded score. Applied to roughness it needs exactly ONE constant per
axis — D_ref, the roughness at which that axis scores 0.5 — instead of
the floor/ceiling pair per sub-metric the previous implementation
needed. It is monotone, smooth, never saturates to exactly 0 or 1, and
has no discontinuities to tune around.

Across axes:  S_total = Π S_a^{w_a},  Σ w_a = 1   (see combine_axes)

This module depends only on numpy and scipy and imports nothing from
ASTRA, so it can be exercised in isolation — see scripts/calibrate_psi1.py,
which is how the D_ref constants in config/settings.py are meant to be
derived.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import savgol_filter


# ══════════════════════════════════════════════════════════════════════════════
#  EQ. (6) — THE GRADIENT ∇v, VIA SAVITZKY-GOLAY
# ══════════════════════════════════════════════════════════════════════════════

def sample_spacing(t_seconds: Optional[np.ndarray],
                   n: int,
                   nominal_dt: float) -> Tuple[float, bool]:
    """
    Sample spacing to hand Savitzky-Golay, plus whether the log is actually
    uniformly spaced.

    Savitzky-Golay fits a polynomial over a fixed number of SAMPLES and so
    assumes they are evenly spaced in time — unlike np.gradient(y, t),
    which accepted a coordinate array. That assumption has to be checked
    rather than hoped for, because a controller log is not guaranteed
    uniform: controller/logger.py paces itself with time.sleep() for the
    remainder of each interval, so scheduling overhead stretches the real
    spacing (the sample log in data/training_sessions runs at ~57.5 Hz
    against a nominal 60).

    A systematic offset like that is handled exactly by using the MEDIAN
    observed spacing as `delta` — better than the nominal rate, since
    derivatives scale directly with it and a 4% error in dt is a 4% error
    in velocity and 12% in jerk. The median (not the mean) so that a
    single long pause between arming and take-off cannot drag it.

    Returns (delta_seconds, uniform). `uniform` is False when spacing
    varies enough that a fixed-sample-count window spans materially
    different amounts of time in different places — dropped samples, a
    clock reset, a paused log. The reading is still produced (a modest
    amount of jitter barely perturbs a least-squares fit), but the caller
    reports the flag rather than presenting a distorted number as clean.
    """
    if t_seconds is None or len(t_seconds) != n or n < 2:
        return nominal_dt, False

    t  = np.asarray(t_seconds, dtype=float)
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(dt) == 0:
        # Duplicated or non-increasing timestamps throughout — no usable
        # time base at all, so fall back to the configured nominal rate.
        return nominal_dt, False

    delta = float(np.median(dt))
    if delta <= 0:
        return nominal_dt, False

    # Two separate failure modes, and a percentile band catches only one of
    # them. Pervasive jitter shows up in the bulk of the distribution, but a
    # dropped-sample gap is a single interval out of thousands and hides
    # inside any percentile wide enough to tolerate normal jitter. So check
    # both: the bulk for jitter, and the maximum for gaps.
    off_band  = float(np.mean((dt < 0.8 * delta) | (dt > 1.2 * delta)))
    worst_gap = float(dt.max() / delta)
    uniform   = bool(off_band <= 0.01 and worst_gap < 3.0)
    return delta, uniform


def control_derivatives(values: np.ndarray,
                        t_seconds: Optional[np.ndarray] = None,
                        nominal_dt: float = 1.0 / 60.0,
                        window_length: int = 9,
                        polyorder: int = 3) -> dict:
    """
    Velocity, acceleration and jerk for one control signal, taken directly
    off a Savitzky-Golay local polynomial fit (deriv = 1, 2, 3).

    WHY SAVITZKY-GOLAY, NOT SMOOTH-THEN-DIFFERENTIATE
    --------------------------------------------------
    This function replaces a moving average followed by np.gradient. That
    was two separate approximations stacked on top of each other, and the
    combination is worse than either step suggests:

      - A moving average is a crude low-pass. It has ripple in the
        stopband and, worse for this purpose, it attenuates and flattens
        genuine peaks — precisely the sharp deliberate stick movements
        that must survive if the score is to tell a decisive input from a
        twitchy one.
      - Differentiating the smoothed signal afterwards re-amplifies
        whatever high-frequency content the average failed to remove,
        with a gain that rises linearly in frequency. For the second and
        third derivatives that amplification goes as f² and f³, which is
        why a diff-of-diff jerk estimate is mostly noise.

    Savitzky-Golay does both at once and does it properly: it fits a
    least-squares polynomial of `polyorder` over a sliding window of
    `window_length` samples, then evaluates that polynomial's analytic
    derivative at the centre point. Smoothing and differentiation are one
    operation on one fitted model, so there is no second stage to
    re-amplify what the first stage left behind, and the fit preserves
    peak height and width far better than an average does. Getting all
    three derivatives off the SAME fit also makes them mutually
    consistent — the accel really is the derivative of the velocity being
    reported, rather than a separately-filtered quantity.

    CHOOSING THE WINDOW
    -------------------
    The window has to remove sensor noise and nothing else. A pilot's
    genuine jerky input IS the signal being scored; smoothing it away
    would flatter exactly the pilots ψ1 exists to catch.

    Schafer's approximation for a Savitzky-Golay filter's cutoff
    (2011, "What is a Savitzky-Golay Filter?", IEEE Sig. Proc. Mag.):

        f_c ≈ (polyorder + 1) / (3.2 · window_length − 4.6)   cycles/sample

    At the default polyorder 3, window 9, 60 Hz:

        f_c ≈ 4 / (3.2·9 − 4.6) = 0.165 cycles/sample ≈ 9.9 Hz

    Measured velocity gain against an ideal differentiator, interior
    samples (a swept sinusoid through this exact call):

        1 Hz  100%   |   8 Hz   78%   |  20 Hz  11%
        3 Hz   99%   |  10 Hz   56%   |  25 Hz   7%
        5 Hz   96%   |  12 Hz   31%   |  29 Hz   3%
        6 Hz   92%   |  15 Hz    2%   |

    A human thumb cannot drive a stick much past 5–8 Hz, so deliberate
    input — including the 4–6 Hz correction chatter that marks a novice —
    passes at 92% or better, while quantisation and ADC noise above 15 Hz
    is effectively gone. That is the whole design goal: the noise is
    removed and the jerky input is not.

    Widening the window past ~13 samples pulls the cutoff under 7 Hz and
    starts erasing real pilot input, which would flatter exactly the
    pilots this is meant to catch. See PSI1_SAVGOL_WINDOW.

    ON polyorder
    ------------
    Measured, not assumed. For deriv=1 and deriv=3, polyorder 3 and 4
    produce an IDENTICAL interior result (a standard Savitzky-Golay
    pairing property) — raising 3→4 changes only the acceleration and is
    otherwise free. Polyorder 5 is the real trade: it widens the velocity
    passband (100% at 6 Hz, 94% at 10 Hz) but nearly doubles noise on the
    velocity that the score depends on (RMS 0.155 vs 0.081 on identical
    white noise) and multiplies jerk noise by 5.6×. Cubic is the right
    default for a filter whose primary output is a scored velocity.

    Note the jerk is NOT piecewise constant: the window slides one sample
    at a time, so a fresh polynomial is fitted at every position and the
    third derivative varies smoothly from sample to sample. Measured error
    against an analytic 2 Hz sinusoid is 0.12% on velocity and 4.4% on
    jerk at polyorder 3.

    Returns a dict: velocity / accel / jerk (arrays, in deflection-units
    per second, per second², per second³), plus the `delta` used, the
    effective `window` after any shrink, and `uniform` / `usable` flags.
    """
    sig = np.asarray(values, dtype=float)
    n   = len(sig)

    delta, uniform = sample_spacing(t_seconds, n, nominal_dt)
    poly           = int(polyorder)
    win            = int(window_length)

    # scipy requires an odd window, strictly greater than polyorder, and —
    # for mode="interp" — no longer than the signal. Shrink to the largest
    # valid odd window rather than raising: a short log should produce a
    # flagged reading, not an exception in the middle of a session.
    if win % 2 == 0:
        win += 1
    if win > n:
        win = n if n % 2 == 1 else n - 1

    if n < 3 or win <= poly:
        zeros = np.zeros(n)
        return {"velocity": zeros, "accel": zeros, "jerk": zeros,
                "delta": delta, "window": win,
                "uniform": uniform, "usable": False}

    def d(order: int) -> np.ndarray:
        # mode="interp" fits a polynomial to the edge samples instead of
        # padding the signal. Padding modes ("mirror", "nearest") invent
        # data at the boundary, and an invented boundary shows up in a
        # third derivative as a large spurious spike.
        return savgol_filter(sig, window_length=win, polyorder=poly,
                             deriv=order, delta=delta, mode="interp")

    return {"velocity": d(1), "accel": d(2), "jerk": d(3),
            "delta": delta, "window": win,
            "uniform": uniform, "usable": True}


# ══════════════════════════════════════════════════════════════════════════════
#  EQ. (3) — ROUGHNESS D  (the denominator of ϕt)
# ══════════════════════════════════════════════════════════════════════════════

def recency_weights(window: int, exponent: float) -> np.ndarray:
    """
    Weights for the n lags of eq. (3), normalised to sum to 1.

        w_k ∝ 1 / k^exponent     for lag k = 1..n  (k = 1 is most recent)

    exponent = 0.0 → all weights equal, reproducing the printed formula's
                     constant 1/(i−n) factor exactly.
    exponent > 0.0 → nearer samples count for more, which is the "weighted
                     by recency" behaviour the paper's prose describes.
    """
    k = np.arange(1, int(window) + 1, dtype=float)
    w = k ** (-float(exponent))
    return w / w.sum()


def roughness_series(rate: np.ndarray,
                     window: int,
                     recency_exponent: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-sample roughness D[i] — eq. (3)'s denominator:

        D[i] = Σ_{k=1..n} w_k · |ẋ_{i-k} − ẋ_i|

    Computed as n whole-array shifts rather than a per-sample inner loop;
    for the window sizes involved (tens of samples) that is a handful of
    vector ops over the session and costs nothing.

    Returns (D, valid) where `valid` is False for the first `window`
    samples, which have no complete history behind them. Those samples
    must be excluded from aggregation — treating them as zero-roughness
    would hand every session a free smooth patch at the start.
    """
    rate = np.asarray(rate, dtype=float)
    n    = len(rate)
    win  = int(window)

    D     = np.zeros(n)
    valid = np.zeros(n, dtype=bool)
    if n <= win or win < 1:
        return D, valid

    w = recency_weights(win, recency_exponent)
    for k in range(1, win + 1):
        # |ẋ_{i-k} − ẋ_i| for every i at once; positions i < k have no
        # sample at i-k and are masked out by `valid` below.
        D[k:] += w[k - 1] * np.abs(rate[:-k] - rate[k:])

    valid[win:] = True
    return D, valid


# ══════════════════════════════════════════════════════════════════════════════
#  DATA-QUALITY GATE
# ══════════════════════════════════════════════════════════════════════════════

def axis_quality(values: np.ndarray,
                 bipolar: bool,
                 dead_std: float,
                 deadband: float,
                 min_used: float,
                 min_minority: float) -> dict:
    """
    Decide whether an axis carries a usable signal at all, before any
    attempt is made to score it.

    WHY THIS EXISTS
    ---------------
    ψ1 rewards a stick whose rate of change stays consistent. A stick that
    is not moving has, trivially, a perfectly consistent rate of change —
    so a broken or disconnected channel does not merely fail to score, it
    scores NEAR-PERFECT, and being multiplicative the combination then
    hands that near-perfect axis straight into the total.

    This is not hypothetical. It was found in a real log
    (data/training_sessions): one pilot's roll channel had a dead positive
    half — 0 positive samples in 9913, 56% of them pinned at exactly
    0.000, one frozen stretch lasting 29 seconds — while still reaching
    −0.44 in the negative direction. You cannot fly a course rolling only
    one way. The score read that dead channel as 0.986 smoothness.

    WHAT IS AND IS NOT FLAGGED
    --------------------------
    Only unambiguous HARDWARE faults, never sparing use of an axis. The
    distinction matters: an expert who barely touches yaw is flying well,
    and their yaw score is real information that must be kept. What marks
    a fault is an axis that is deflected SUBSTANTIALLY and yet only ever
    in one direction — genuinely light use is small in both directions and
    is deliberately left alone here.

      dead      : the signal barely varies at all during active flight,
                  below `dead_std`. A disconnected or unmapped channel.

      one_sided : bipolar axes only. The axis is used on at least
                  `min_used` of active samples, but under `min_minority`
                  of that use is in the minority direction. Measured
                  against both real logs: the faulty axis scored 0.0%,
                  while the lowest healthy axis scored 16.9% — so the
                  2% default sits in a wide empty gap, not on a boundary.

    Throttle must be passed bipolar=False: load_controller_csv() maps it
    to 0…1, so it is one-sided BY CONSTRUCTION and would otherwise be
    flagged on every log ever recorded.

    A long frozen stretch is REPORTED (`longest_frozen`) but deliberately
    does NOT gate. A pilot resting their thumb on a transmitter with a
    centre deadzone produces exactly that signature legitimately, and
    dropping such an axis would redistribute its weight onto worse axes —
    lowering the score of a pilot who did nothing wrong.

    Returns a dict; `ok` False means the axis must not be scored.
    """
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return {"ok": False, "reason": "no active flight", "active_std": 0.0,
                "minority_share": float("nan"), "used_share": 0.0,
                "longest_frozen": 0}

    std = float(v.std())

    # Longest run of an exactly-unchanged value — diagnostic only.
    changes = np.flatnonzero(np.diff(v) != 0)
    longest  = (int(np.diff(np.r_[-1, changes, len(v) - 1]).max())
                if len(changes) else len(v))

    used_share     = 0.0
    minority_share = float("nan")

    if std < dead_std:
        return {"ok": False, "reason": f"axis is dead (std {std:.4f})",
                "active_std": std, "minority_share": minority_share,
                "used_share": used_share, "longest_frozen": longest}

    if bipolar:
        pos = float(np.mean(v >  deadband))
        neg = float(np.mean(v < -deadband))
        used_share = pos + neg
        if used_share > 0:
            minority_share = min(pos, neg) / used_share
            if used_share >= min_used and minority_share < min_minority:
                return {
                    "ok": False,
                    "reason": (f"one-sided: deflected on {used_share*100:.0f}% "
                               f"of active flight but only "
                               f"{minority_share*100:.1f}% of that in the "
                               f"minority direction — channel likely faulty"),
                    "active_std": std, "minority_share": minority_share,
                    "used_share": used_share, "longest_frozen": longest,
                }

    return {"ok": True, "reason": "", "active_std": std,
            "minority_share": minority_share, "used_share": used_share,
            "longest_frozen": longest}


# ══════════════════════════════════════════════════════════════════════════════
#  EQ. (7) IDIOM — BOUNDING AN UNBOUNDED MEASURE INTO (0, 1]
# ══════════════════════════════════════════════════════════════════════════════

def bounded_score(roughness: float, reference: float,
                  sharpness: float = 1.0) -> float:
    """
    Map a roughness in [0, ∞) onto a smoothness score in (0, 1], using the
    same 1/(1+x) form the paper uses in eq. (7) to bound its collision
    count:

        S = 1 / (1 + (D / D_ref)^p)

    D = 0      → S = 1.0   (perfectly smooth)
    D = D_ref  → S = 0.5   (this is what D_ref MEANS — the half-score point,
                            and it holds at every value of p)
    D → ∞      → S → 0

    Never returns exactly 0 or 1, which is the desirable behaviour: no
    session is unimprovable, and no session is beyond diagnosis.

    `sharpness` (p) is an ASTRA addition, not the paper's. p = 1.0 is
    eq. (7) exactly. The paper had no need for it — κ is a collision
    count, where doubling the count should halve the score and nothing
    more. Roughness is not like that: expert and novice stick work differ
    by a factor of a few, and at p = 1 that whole meaningful range gets
    squeezed into a narrow band of score. p > 1 steepens the curve around
    D_ref, so the two ends separate, WITHOUT moving the half-score point
    or breaking monotonicity. It is the one knob that controls score
    spread; D_ref alone can only slide the midpoint, never widen the gap.
    """
    if reference <= 0:
        return 0.0
    ratio = max(0.0, roughness) / reference
    return float(1.0 / (1.0 + ratio ** float(sharpness)))


def roughness_for_score(target_score: float, reference: float,
                        sharpness: float = 1.0) -> float:
    """
    Inverse of bounded_score(): the roughness D at which an axis would score
    `target_score`.

        S = 1/(1 + (D/D_ref)^p)   ⟹   D = D_ref · (1/S − 1)^(1/p)

    Exists so coaching feedback can quote a real target — "roll roughness
    1.42, aim for under 0.55" — instead of an invented round number. The
    target is then derived from the same constants that produced the score,
    and moves automatically when those are recalibrated.
    """
    if reference <= 0 or not (0.0 < target_score < 1.0) or sharpness <= 0:
        return 0.0
    return float(reference * (1.0 / target_score - 1.0) ** (1.0 / sharpness))


# ══════════════════════════════════════════════════════════════════════════════
#  EQ. (6) — MULTIPLICATIVE COMBINATION ACROSS AXES
# ══════════════════════════════════════════════════════════════════════════════

def combine_axes(scores: Dict[str, float],
                 weights: Dict[str, float]) -> float:
    """
    Combine per-axis smoothness scores the way eq. (6) combines signals —
    multiplicatively — as a weighted geometric mean:

        S_total = Π_a S_a^{w_a},   Σ w_a = 1

    equivalently, in log space:

        log S_total = Σ_a w_a · log S_a

    WHY THIS AND NOT THE LITERAL PRODUCT
    A raw Π of four scores in (0,1] collapses: four respectable 0.8s give
    0.41, so a competent pilot scores worse than half marks for no reason
    other than having four axes. The paper compensates with the free
    weight ω1; normalising the exponents to sum to 1 does the same job
    without an unconstrained constant to fit.

    WHY NOT A WEIGHTED SUM
    Because the multiplicative property is the whole point of eq. (6). In
    a sum, one catastrophic axis at 0.05 is diluted to a mild deduction by
    three good ones. In this form it drags the total down hard — a pilot
    who cannot hold throttle is not a good pilot who happens to have one
    weak axis. As any S_a → 0, S_total → 0, exactly as the paper's Π does.

    Computed in log space so the result is stable no matter how small an
    individual score gets.
    """
    total_w = sum(weights.get(a, 0.0) for a in scores)
    if total_w <= 0:
        return 0.0

    log_sum = 0.0
    for axis, score in scores.items():
        w = weights.get(axis, 0.0)
        if w <= 0:
            continue
        # Floor guards log(0) for a pathological axis; 1e-6 is far below
        # any score the bounded_score() mapping can realistically produce.
        log_sum += (w / total_w) * np.log(max(score, 1e-6))

    return float(np.exp(log_sum))


# ══════════════════════════════════════════════════════════════════════════════
#  PER-AXIS ANALYSIS  (the public entry point)
# ══════════════════════════════════════════════════════════════════════════════

def analyse_axis(values: Sequence[float],
                 t_seconds: Optional[Sequence[float]] = None,
                 active_mask: Optional[np.ndarray] = None,
                 *,
                 reference_roughness: float,
                 history_window: int,
                 recency_exponent: float,
                 sharpness: float = 1.0,
                 savgol_window: int = 9,
                 savgol_polyorder: int = 3,
                 min_samples: int = 1,
                 nominal_dt: float = 1.0 / 60.0,
                 bipolar: bool = True,
                 quality_dead_std: float = 0.0,
                 quality_deadband: float = 0.02,
                 quality_min_used: float = 0.10,
                 quality_min_minority: float = 0.02) -> dict:
    """
    Full ψ1 analysis of a single control axis.

    ORDER OF OPERATIONS MATTERS.  The gradient is taken on the COMPLETE
    signal and the active-flight mask is applied afterwards, when
    aggregating. Masking first — slicing the array down to active samples
    and differentiating that — would manufacture an enormous false
    gradient at every boundary between an idle stretch and a flying one,
    because two samples that are seconds apart in reality would sit
    adjacent in the sliced array.

    THE NOISE FLOOR IS NOT ZERO, and this matters most on the axis a good
    pilot touches least. Differentiating amplifies high-frequency content,
    so on a near-static signal — an expert's yaw, typically — almost all of
    the measured roughness is transmitter/ADC noise rather than anything
    the pilot did. The Savitzky-Golay fit suppresses it but cannot remove
    it — no filter can, since the noise sits inside the passband the
    pilot's own inputs occupy.

    That is not a bug to patch out with a per-axis noise floor (which would
    reintroduce exactly the fitted-constant sprawl this design removes). It
    is absorbed correctly by calibration: the noise contribution is a
    property of the hardware, it lands on every log from that hardware
    equally, and so it is already baked into a D_ref measured from real
    logs — which is one of the reasons D_ref is per-axis rather than
    global. The practical consequence is that D_ref values calibrated on
    one class of transmitter should not be assumed valid for another, and
    that a high skilled-group roughness on a quiet axis usually indicates
    noise rather than bad flying. scripts/calibrate_psi1.py reports the
    per-axis skilled-group figures so this is visible when calibrating.

    Returns
    -------
    dict with:
      roughness        : mean D over active, valid samples — drives the score
      smoothness       : S = 1/(1 + D/D_ref), the axis score in (0, 1]
      penalty          : 1 − S, for the existing tile/feedback code
      rate_rms         : RMS of ∇v — how much stick movement there was in
                         total. NOT part of the score (magnitude is exactly
                         what eq. 6 says to ignore); reported because it
                         separates "smooth and busy" from "smooth and idle"
                         when reading a session back.
      accel_rms        : RMS of the Savitzky-Golay 2nd derivative
      jerk_rms         : RMS of the Savitzky-Golay 3rd derivative
                         Both diagnostics only. They come off the same
                         polynomial fit as the velocity that IS scored, so
                         they describe the same signal rather than being a
                         separately-filtered second opinion — but the score
                         stays on eq. (3), which is defined on rates.
      worst_index      : index of the roughest single sample
      worst_roughness  : D at that sample
      samples_used     : how many samples the mean was taken over
      spacing_uniform  : False if the log's sample spacing varies enough to
                         perturb a fixed-sample-count polynomial window
      quality          : the axis_quality() verdict — see that function
      unreliable_reason: plain-language explanation when reliable is False
      reliable         : False when the axis cannot be judged — too little
                         active flight, too few samples to fit, or a failed
                         data-quality gate. The caller decides what to do
                         about it rather than this returning a silently
                         made-up number. Note a FAULTY axis must reach the
                         caller as unreliable rather than as a low score:
                         a dead channel looks perfectly smooth to ψ1, so
                         scoring it at all would inflate the total.
    """
    vals = np.asarray(values, dtype=float)
    n    = len(vals)

    t = np.asarray(t_seconds, dtype=float) if t_seconds is not None else None

    deriv     = control_derivatives(vals, t, nominal_dt,
                                    savgol_window, savgol_polyorder)
    rate      = deriv["velocity"]
    D, valid  = roughness_series(rate, history_window, recency_exponent)

    if active_mask is None:
        active = np.ones(n, dtype=bool)
    else:
        active = np.asarray(active_mask, dtype=bool)

    usable = valid & active
    count  = int(usable.sum())

    # Data-quality gate, run on the ACTIVE signal — a channel that looks
    # dead only because the drone was parked is not a faulty channel.
    quality = axis_quality(vals[active] if active.any() else vals[:0],
                           bipolar, quality_dead_std, quality_deadband,
                           quality_min_used, quality_min_minority)

    if count < max(1, int(min_samples)) or not deriv["usable"] or not quality["ok"]:
        # Not enough observed flight on this axis to say anything, or too
        # few samples to fit the polynomial at all. Report that plainly
        # instead of inventing a score — a fabricated 0 would tank the
        # session and a fabricated 1 would flatter it, and the caller is the
        # only place that can decide which is safe.
        if not quality["ok"]:
            reason = quality["reason"]
        elif not deriv["usable"]:
            reason = "too few samples to fit the polynomial"
        else:
            reason = f"only {count} active samples (need {int(min_samples)})"
        return {
            "roughness":       0.0,
            "smoothness":      0.0,
            "penalty":         0.0,
            "rate_rms":        0.0,
            "accel_rms":       0.0,
            "jerk_rms":        0.0,
            "worst_index":     -1,
            "worst_roughness": 0.0,
            "samples_used":    count,
            "spacing_uniform": deriv["uniform"],
            "quality":         quality,
            "unreliable_reason": reason,
            "reliable":        False,
        }

    mean_D = float(D[usable].mean())
    S      = bounded_score(mean_D, reference_roughness, sharpness)

    usable_idx  = np.flatnonzero(usable)
    worst_local = int(np.argmax(D[usable]))
    worst_index = int(usable_idx[worst_local])

    return {
        "roughness":       mean_D,
        "smoothness":      S,
        "penalty":         float(1.0 - S),
        "rate_rms":        float(np.sqrt(np.mean(rate[usable] ** 2))),
        "accel_rms":       float(np.sqrt(np.mean(deriv["accel"][usable] ** 2))),
        "jerk_rms":        float(np.sqrt(np.mean(deriv["jerk"][usable] ** 2))),
        "worst_index":     worst_index,
        "worst_roughness": float(D[worst_index]),
        "samples_used":    count,
        "spacing_uniform": deriv["uniform"],
        "quality":         quality,
        "unreliable_reason": "",
        "reliable":        True,
    }
