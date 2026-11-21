"""
ML SYSTEM DESIGN FROM SCRATCH — the failure modes, simulated and measured
=========================================================================
Companion code for ML_System_Design_Notes.md. Pure Python standard library:
no NumPy, no scikit-learn. Every demo is seeded, so the output is identical
on every run. Run:  python mlsys_from_scratch.py        (all demos)
                    python mlsys_from_scratch.py 4      (only demo 4)

Demos
  1  Data validation: schema, nulls, ranges, unseen categories
  2  Label leakage, point-in-time feature store, training-serving skew
  3  Model registry with a promotion gate and rollback
  4  Serving: M/M/1 queueing, dynamic batching, LRU caching, hashing trick
  5  Retrieval & ranking: LSH approximate nearest neighbours, two-stage
     recommender, MMR diversity re-ranking
  6  Experimentation: A/B z-test, sample sizes, peeking, canary, shadow
  7  Monitoring: PSI, KS, covariate vs concept drift, retraining policies
  8  Decisions: cost-based thresholds, calibration (ECE, Platt, isotonic),
     feedback loops and exploration
  9  Back-of-envelope capacity and cost planning
"""
import bisect
import hashlib
import heapq
import math
import random
import sys
from collections import OrderedDict

EPS = 1e-12


# =============================================================================
# 0. SHARED HELPERS
# =============================================================================
def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def mean(xs):
    return sum(xs) / len(xs)


def percentile(xs, q):
    """Linear-interpolation percentile, q in [0, 100] (same rule as NumPy)."""
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if normal_cdf(mid) < p: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def roc_auc(y, scores):
    """Mann-Whitney AUC with average ranks for ties."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n_pos = sum(y); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (sum(r for r, t in zip(ranks, y) if t == 1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


class LogisticModel:
    """Logistic regression by full-batch gradient descent, with standardization
    learned on the training data (the 'model' a production pipeline would ship)."""

    def __init__(self, lr=0.5, epochs=300, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        d = len(X[0]); n = len(X)
        self.mu = [mean([r[j] for r in X]) for j in range(d)]
        self.sd = [max(math.sqrt(mean([(r[j] - self.mu[j]) ** 2 for r in X])), 1e-9) for j in range(d)]
        Z = [self._std(r) for r in X]
        self.w, self.b = [0.0] * d, 0.0
        for _ in range(self.epochs):
            gw, gb = [0.0] * d, 0.0
            for z, t in zip(Z, y):
                e = sigmoid(sum(wj * zj for wj, zj in zip(self.w, z)) + self.b) - t
                for j in range(d):
                    gw[j] += e * z[j]
                gb += e
            self.w = [w - self.lr * (g / n + self.l2 * w) for w, g in zip(self.w, gw)]
            self.b -= self.lr * gb / n
        return self

    def _std(self, r):
        return [(v - m) / s for v, m, s in zip(r, self.mu, self.sd)]

    def predict_proba(self, X):
        return [sigmoid(sum(w * z for w, z in zip(self.w, self._std(r))) + self.b) for r in X]


def header(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


# =============================================================================
# 1. DATA VALIDATION
# =============================================================================
class DataValidator:
    """Learn expectations from a trusted reference batch, then check new batches.

    schema  : column present, value type
    nulls   : null rate must not exceed reference rate + tolerance
    range   : numeric values inside the reference [p0.1, p99.9] range widened by
              its own width (so normal variation passes, unit changes fail)
    domain  : categorical values must have been seen before
    """

    def __init__(self, null_tolerance=0.05, max_out_of_range=0.01):
        self.null_tol, self.max_oor = null_tolerance, max_out_of_range

    def fit(self, rows):
        self.columns = {}
        for col in rows[0]:
            vals = [r[col] for r in rows]
            present = [v for v in vals if v is not None]
            info = {"null_rate": 1 - len(present) / len(vals)}
            if all(isinstance(v, (int, float)) for v in present):
                info["type"] = "numeric"
                lo, hi = percentile(present, 0.1), percentile(present, 99.9)
                width = hi - lo
                info["range"] = (lo - width, hi + width)
            else:
                info["type"] = "categorical"
                info["domain"] = set(present)
            self.columns[col] = info
        return self

    def validate(self, rows):
        problems = []
        for col, info in self.columns.items():
            if col not in rows[0]:
                problems.append(f"schema: column '{col}' is missing"); continue
            vals = [r[col] for r in rows]
            present = [v for v in vals if v is not None]
            null_rate = 1 - len(present) / len(vals)
            if null_rate > info["null_rate"] + self.null_tol:
                problems.append(f"nulls: '{col}' null rate {info['null_rate']:.1%} -> {null_rate:.1%}")
            if info["type"] == "numeric":
                bad_type = [v for v in present if not isinstance(v, (int, float))]
                if bad_type:
                    problems.append(f"schema: '{col}' has {len(bad_type)} non-numeric values"); continue
                lo, hi = info["range"]
                oor = sum(1 for v in present if v < lo or v > hi) / max(len(present), 1)
                if oor > self.max_oor:
                    problems.append(f"range: {oor:.1%} of '{col}' outside [{lo:.1f}, {hi:.1f}]")
            else:
                unseen = sorted(set(present) - info["domain"])
                if unseen:
                    problems.append(f"domain: '{col}' has unseen values {unseen}")
        return problems


def make_transactions(n, rng, countries=("US", "GB", "DE", "FR", "IN")):
    return [{"amount": round(rng.lognormvariate(3.5, 0.8), 2),
             "country": rng.choice(countries),
             "account_age_days": rng.randint(1, 2000),
             "device": rng.choice(["ios", "android", "web"]) if rng.random() > 0.02 else None}
            for _ in range(n)]


def demo_data_validation():
    header("DEMO 1 — Data validation")
    rng = random.Random(1)
    ref = make_transactions(5000, rng)
    v = DataValidator().fit(ref)
    print("clean batch          ->", v.validate(make_transactions(2000, rng)) or "OK")
    bad = make_transactions(2000, rng)
    for r in bad[:150]:
        r["country"] = "BR"                              # a new market launched
    for r in bad:
        r["amount"] = round(r["amount"] * 100, 2)        # upstream switched dollars -> cents
    for r in bad:
        if rng.random() < 0.30:
            r["device"] = None                           # a logging client broke
    print("bad batch:")
    for p in v.validate(bad):
        print("   *", p)
    null_rate = sum(r["device"] is None for r in bad) / len(bad)
    print(f"(none of these crashes a model; each silently degrades it. device nulls now {null_rate:.1%})")


# =============================================================================
# 2. LABEL LEAKAGE, POINT-IN-TIME FEATURES, TRAINING-SERVING SKEW
# =============================================================================
def make_churn_events(n_users=1500, horizon=180, seed=2):
    """Each user generates spend events at a personal rate. Some users 'go quiet'
    at a random time — they churn. Label at prediction time t: does the user
    make NO purchase in (t, t+30]?"""
    rng = random.Random(seed)
    users = []
    for u in range(n_users):
        rate = rng.lognormvariate(-1.6, 0.7)             # purchases per day
        avg_spend = rng.lognormvariate(3.0, 0.5)
        quit_day = rng.uniform(20, 260) if rng.random() < 0.55 else 10 ** 9
        # engagement decays before quitting: a real, honest signal
        events, day = [], 0.0
        while True:
            fading = 1.0 if day < quit_day - 40 else max(0.15, (quit_day - day) / 40)
            day += rng.expovariate(rate * fading)
            if day > min(quit_day, horizon + 90):
                break
            events.append((day, avg_spend * rng.lognormvariate(0, 0.3)))
        users.append({"id": u, "events": events})
    return users


class FeatureStore:
    """One feature definition, two materializations.

    get_historical(user, t) : features using ONLY events strictly before t
                              (a point-in-time-correct join for training)
    get_online(user, now)   : the same definition evaluated at serving time
    """

    FEATURES = ["purchases_60d", "spend_60d", "days_since_last", "trend_30d"]

    @staticmethod
    def features(events, t, window=60):
        recent = [(d, a) for d, a in events if t - window <= d < t]
        before = [d for d, _ in events if d < t]
        last30 = sum(1 for d, _ in events if t - 30 <= d < t)
        prev30 = sum(1 for d, _ in events if t - 60 <= d < t - 30)
        days_since_last = t - before[-1] if before else window * 2
        return [len(recent), sum(a for _, a in recent), min(days_since_last, window * 2), last30 - prev30]

    def get_historical(self, user, t):
        return self.features(user["events"], t)

    def get_online(self, user, now):
        return self.features(user["events"], now)


def churn_label(user, t, window=30):
    return int(not any(t < d <= t + window for d, _ in user["events"]))


def naive_latest_features(user, end_of_data):
    """The classic leak: 'latest value per user' computed when the training set
    is built (end_of_data), joined onto rows whose label time is earlier."""
    return FeatureStore.features(user["events"], end_of_data)


def skewed_online_features(row):
    """The serving team computes days_since_last in HOURS instead of days —
    same feature name, same code review, no error raised."""
    n, spend, days, trend = row
    return [n, spend, days * 24, trend]


def demo_leakage_and_skew():
    header("DEMO 2 — Label leakage, point-in-time joins, training-serving skew")
    users = make_churn_events()
    fs = FeatureStore()
    train_t, end_of_data, serve_t = 90.0, 150.0, 150.0
    train_users, test_users = users[:1000], users[1000:]
    y_tr = [churn_label(u, train_t) for u in train_users]
    X_pit = [fs.get_historical(u, train_t) for u in train_users]               # honest
    X_naive = [naive_latest_features(u, end_of_data) for u in train_users]     # leaky
    honest = LogisticModel().fit(X_pit, y_tr)
    leaky = LogisticModel().fit(X_naive, y_tr)
    # offline evaluation: the leaky model is evaluated with the same leaky join
    y_off = [churn_label(u, train_t) for u in test_users]
    off_leaky = roc_auc(y_off, leaky.predict_proba([naive_latest_features(u, end_of_data) for u in test_users]))
    off_honest = roc_auc(y_off, honest.predict_proba([fs.get_historical(u, train_t) for u in test_users]))
    # production: at serving time we only have the past
    y_srv = [churn_label(u, serve_t) for u in test_users]
    X_srv = [fs.get_online(u, serve_t) for u in test_users]
    prod_leaky = roc_auc(y_srv, leaky.predict_proba(X_srv))
    p_honest = honest.predict_proba(X_srv)
    prod_honest = roc_auc(y_srv, p_honest)
    print(f"leaky (naive 'latest value' join)   offline AUC {off_leaky:.3f} -> production AUC {prod_leaky:.3f}")
    print(f"honest (point-in-time join)         offline AUC {off_honest:.3f} -> production AUC {prod_honest:.3f}")
    print("-> the leaky model wins offline and loses in production: leakage picks the WRONG model.")
    for name, mdl in [("leaky ", leaky), ("honest", honest)]:
        print(f"   {name} weights: " + ", ".join(f"{f} {w:+.2f}" for f, w in zip(FeatureStore.FEATURES, mdl.w)))
    print("   (the leaky model even learned the OPPOSITE sign for the activity trend)")

    p_skew = honest.predict_proba([skewed_online_features(r) for r in X_srv])
    thr = 0.5
    print(f"\nskew (days_since_last computed in hours at serving):")
    print(f"   AUC               {prod_honest:.3f} -> {roc_auc(y_srv, p_skew):.3f}   (looks fine)")
    print(f"   mean probability  {mean(p_honest):.3f} -> {mean(p_skew):.3f}")
    print(f"   % users flagged   {mean([p > thr for p in p_honest]):.1%} -> {mean([p > thr for p in p_skew]):.1%}")
    return users


# =============================================================================
# 3. MODEL REGISTRY
# =============================================================================
class ModelRegistry:
    """Versions + metadata + a promotion gate + one-step rollback."""

    def __init__(self, min_gain=0.005):
        self.versions, self.production, self.history, self.min_gain = {}, None, [], min_gain

    def register(self, model, metrics, data_version, params):
        v = len(self.versions) + 1
        self.versions[v] = {"model": model, "metrics": metrics, "data": data_version,
                            "params": params, "stage": "staging"}
        return v

    def promote(self, v, metric="auc"):
        cand = self.versions[v]["metrics"][metric]
        if self.production is not None:
            cur = self.versions[self.production]["metrics"][metric]
            if cand < cur + self.min_gain:
                self.versions[v]["stage"] = "rejected"
                return f"v{v} REJECTED by gate ({metric} {cand:.3f} < {cur:.3f} + {self.min_gain})"
            self.versions[self.production]["stage"] = "archived"
        self.history.append(self.production)
        self.production = v; self.versions[v]["stage"] = "production"
        return f"v{v} promoted to production ({metric} {cand:.3f})"

    def rollback(self):
        prev = self.history.pop()
        self.versions[self.production]["stage"] = "rolled_back"
        self.production = prev
        self.versions[prev]["stage"] = "production"
        return f"rolled back to v{prev}"


def demo_registry():
    header("DEMO 3 — Model registry: gate, promote, roll back")
    reg = ModelRegistry()
    v1 = reg.register("model-a", {"auc": 0.712}, "events@2024-06-01", {"l2": 1e-3})
    v2 = reg.register("model-b", {"auc": 0.714}, "events@2024-07-01", {"l2": 1e-2})
    v3 = reg.register("model-c", {"auc": 0.731}, "events@2024-08-01", {"l2": 1e-3, "feat": "+recency"})
    print(reg.promote(v1)); print(reg.promote(v2)); print(reg.promote(v3))
    print("incident: v3's error rate spikes in production ->", reg.rollback())
    for v, m in reg.versions.items():
        print(f"   v{v}: stage={m['stage']:<11} data={m['data']} metrics={m['metrics']}")


# =============================================================================
# 4. SERVING: QUEUEING, BATCHING, CACHING, HASHING
# =============================================================================
def mm1_stats(lam, mu):
    """M/M/1 queue: Poisson arrivals (lam/s), exponential service (mu/s).
    Utilization rho = lam/mu; mean time in system W = 1/(mu - lam);
    Little's law: mean number in system L = lam * W."""
    rho = lam / mu
    if rho >= 1:
        return {"rho": rho, "W": float("inf"), "L": float("inf")}
    W = 1.0 / (mu - lam)
    return {"rho": rho, "W": W, "L": lam * W}


def simulate_batching(qps, seconds=20.0, max_batch=1, timeout=0.0, fixed=0.008, per_item=0.001, seed=4):
    """Single replica, discrete-event simulation. A batch launches when it is
    full or when the OLDEST waiting request has waited `timeout` seconds
    (max_batch=1 means no batching). Service time = fixed + per_item * size.
    Returns per-request latencies (seconds)."""
    rng = random.Random(seed)
    arrivals, t = [], 0.0
    while t < seconds:
        t += rng.expovariate(qps); arrivals.append(t)
    lat, queue, i, server_free = [], [], 0, 0.0
    n = len(arrivals)
    while i < n or queue:
        if not queue:
            queue.append(arrivals[i]); i += 1
        # the batch can start once the server is free AND (full or timed out)
        start = max(server_free, queue[0])
        deadline = max(start, queue[0] + timeout)
        while len(queue) < max_batch and i < n and arrivals[i] <= deadline:
            queue.append(arrivals[i]); i += 1
        launch = start if len(queue) >= max_batch else deadline
        launch = max(launch, server_free)
        batch, queue = queue[:max_batch], queue[max_batch:]
        done = launch + fixed + per_item * len(batch)
        lat.extend(done - a for a in batch)
        server_free = done
    return lat


class LRUCache:
    def __init__(self, capacity):
        self.cap, self.d, self.hits, self.misses = capacity, OrderedDict(), 0, 0

    def get(self, key):
        if key in self.d:
            self.d.move_to_end(key); self.hits += 1; return self.d[key]
        self.misses += 1; return None

    def put(self, key, value):
        self.d[key] = value; self.d.move_to_end(key)
        if len(self.d) > self.cap:
            self.d.popitem(last=False)


def zipf_keys(n_keys, n_requests, s=1.0, seed=5):
    rng = random.Random(seed)
    weights = [1.0 / (k + 1) ** s for k in range(n_keys)]
    cum, total = [], 0.0
    for w in weights:
        total += w; cum.append(total)
    return [bisect.bisect_left(cum, rng.random() * total) for _ in range(n_requests)]


def hash_feature(value, n_buckets, salt="f"):
    """Hashing trick: map an unbounded ID space into a fixed table. Use a
    well-mixed hash (production systems use MurmurHash/xxHash): naive hashes
    such as FNV-1a can have poorly mixed low bits on sequential IDs."""
    digest = hashlib.blake2b((salt + ":" + str(value)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n_buckets


def demo_serving():
    header("DEMO 4 — Serving: queueing, dynamic batching, caching, hashing")
    print("M/M/1, service rate 100/s:")
    for rho in [0.5, 0.9, 0.99]:
        s = mm1_stats(rho * 100, 100)
        print(f"   utilization {rho:.0%}: mean latency {s['W'] * 1000:7.0f} ms, requests in system L = {s['L']:.1f}")

    print("\nDynamic batching (8 ms fixed + 1 ms/item per call; one replica):")
    print(f"   {'load':>8} | {'no batching p50':>16} {'p99':>9} | {'batch<=16, 2 ms p50':>20} {'p99':>8}")
    for qps in [100, 200, 400]:
        a = simulate_batching(qps)
        b = simulate_batching(qps, max_batch=16, timeout=0.002)
        print(f"   {qps:>5} QPS | {percentile(a, 50) * 1000:13.1f} ms {percentile(a, 99) * 1000:7.1f} ms | "
              f"{percentile(b, 50) * 1000:17.1f} ms {percentile(b, 99) * 1000:6.1f} ms")
    print(f"   capacity without batching = 1 / 9 ms = {1 / 0.009:.0f} QPS -> beyond it the queue grows without bound")
    print("   timeout trade-off at 50 QPS:")
    for to in [0.0, 0.002, 0.010]:
        l = simulate_batching(50, max_batch=16, timeout=to)
        print(f"      timeout {to * 1000:4.0f} ms: p50 {percentile(l, 50) * 1000:5.1f} ms, p99 {percentile(l, 99) * 1000:5.1f} ms")

    print("\nLRU prediction cache, Zipf(1.0) traffic over 100,000 keys:")
    keys = zipf_keys(100_000, 300_000)
    for frac in [0.01, 0.05, 0.20]:
        c = LRUCache(int(100_000 * frac))
        for k in keys:
            if c.get(k) is None:
                c.put(k, True)
        print(f"   cache holds {frac:4.0%} of keys -> hit rate {c.hits / len(keys):.1%}")

    print("\nHashing trick, 5,000 distinct IDs:")
    for buckets in [16_384, 262_144]:
        counts = {}
        for i in range(5000):
            b = hash_feature(f"user_{i}", buckets); counts[b] = counts.get(b, 0) + 1
        collided = sum(c for c in counts.values() if c > 1) / 5000
        theory = 1 - (1 - 1 / buckets) ** 4999
        print(f"   {buckets:>7,} buckets -> {collided:.1%} of IDs share a bucket (theory {theory:.1%})")


# =============================================================================
# 5. RETRIEVAL AND RANKING
# =============================================================================
def make_catalogue(n_items=2000, d=32, n_genres=8, seed=6):
    rng = random.Random(seed)
    centres = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n_genres)]
    items = []
    for i in range(n_items):
        g = rng.randrange(n_genres)
        v = [c + rng.gauss(0, 0.9) for c in centres[g]]
        nv = math.sqrt(sum(x * x for x in v))
        items.append({"id": i, "genre": g, "vec": [x / nv for x in v],
                      "popularity": rng.paretovariate(1.2)})
    return items, centres


class LSHIndex:
    """Random-hyperplane LSH for cosine similarity. Each table hashes a vector to
    `bits` signs of random projections; a query scores only items that share a
    bucket with it in at least one table."""

    def __init__(self, d, bits, tables, seed=7):
        rng = random.Random(seed)
        self.planes = [[[rng.gauss(0, 1) for _ in range(d)] for _ in range(bits)] for _ in range(tables)]
        self.buckets = [dict() for _ in range(tables)]

    def _key(self, t, v):
        return tuple(sum(p * x for p, x in zip(plane, v)) > 0 for plane in self.planes[t])

    def add(self, idx, v):
        for t in range(len(self.planes)):
            self.buckets[t].setdefault(self._key(t, v), []).append(idx)

    def candidates(self, v):
        out = set()
        for t in range(len(self.planes)):
            out.update(self.buckets[t].get(self._key(t, v), []))
        return out


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def mmr_rerank(cands, rel, sim, k=10, lam=0.7):
    """Maximal marginal relevance: trade relevance against similarity to what is
    already on the page."""
    chosen, pool = [], list(cands)
    while pool and len(chosen) < k:
        best = max(pool, key=lambda i: lam * rel[i] - (1 - lam) * max((sim(i, j) for j in chosen), default=0.0))
        chosen.append(best); pool.remove(best)
    return chosen


class TwoStageRecommender:
    """Stage 1: cheap candidate retrieval (LSH). Stage 2: score candidates with
    the 'heavy' model (here: dot product + a popularity prior). Stage 3:
    optional MMR re-ranking for diversity."""

    def __init__(self, items, index):
        self.items, self.index = items, index

    def recommend(self, user_vec, k=10, diversify=False):
        cands = self.index.candidates(user_vec) or set(range(len(self.items)))
        rel = {i: dot(user_vec, self.items[i]["vec"]) + 0.02 * math.log(self.items[i]["popularity"]) for i in cands}
        if diversify:
            sim = lambda a, b: 1.0 if self.items[a]["genre"] == self.items[b]["genre"] else dot(self.items[a]["vec"], self.items[b]["vec"])
            return mmr_rerank(sorted(cands, key=lambda i: -rel[i])[:100], rel, sim, k)
        return sorted(cands, key=lambda i: -rel[i])[:k]


def demo_retrieval():
    header("DEMO 5 — Retrieval & ranking: LSH, two-stage funnel, MMR diversity")
    items, centres = make_catalogue()
    rng = random.Random(8)
    queries = []
    for _ in range(60):
        g = rng.randrange(len(centres)); v = [c + rng.gauss(0, 1.0) for c in centres[g]]
        nv = math.sqrt(sum(x * x for x in v)); queries.append([x / nv for x in v])
    exact = [set(sorted(range(len(items)), key=lambda i: -dot(q, items[i]["vec"]))[:10]) for q in queries]
    print("LSH approximate nearest neighbours (2,000 items, cosine):")
    print(f"   {'bits':>4} {'tables':>6} {'recall@10':>10} {'items scored':>13}")
    for bits in [10, 8, 6]:
        idx = LSHIndex(32, bits, 8)
        for it in items:
            idx.add(it["id"], it["vec"])
        recalls, scored = [], []
        for q, ex in zip(queries, exact):
            c = idx.candidates(q); scored.append(len(c))
            top = set(sorted(c, key=lambda i: -dot(q, items[i]["vec"]))[:10])
            recalls.append(len(top & ex) / 10)
        print(f"   {bits:>4} {8:>6} {mean(recalls):>10.3f} {mean(scored):>13.0f}")

    idx = LSHIndex(32, 6, 8)
    for it in items:
        idx.add(it["id"], it["vec"])
    rec = TwoStageRecommender(items, idx)
    # users like a MIX of two genres; engagement = how well an item matches taste
    users = []
    for _ in range(60):
        g1, g2 = rng.sample(range(len(centres)), 2)
        v = [0.65 * a + 0.35 * b + rng.gauss(0, 0.6) for a, b in zip(centres[g1], centres[g2])]
        nv = math.sqrt(sum(x * x for x in v)); users.append([x / nv for x in v])
    engagement = lambda u, i: sigmoid(4 * dot(u, items[i]["vec"]) - 1.5)
    popular = sorted(range(len(items)), key=lambda i: -items[i]["popularity"])[:10]
    res = {"popularity": ([], []), "personalized": ([], []), "personalized + MMR": ([], [])}
    for u in users:
        for name, page in [("popularity", popular), ("personalized", rec.recommend(u)), ("personalized + MMR", rec.recommend(u, diversify=True))]:
            res[name][0].append(mean([engagement(u, i) for i in page]))
            res[name][1].append(len({items[i]["genre"] for i in page}))
    print("\nTwo-stage recommender, 60 users, 10-item pages:")
    for name, (eng, div) in res.items():
        print(f"   {name:<20} expected engagement {mean(eng):.3f}   distinct genres/page {mean(div):.2f}")
    e1, e2 = mean(res["personalized"][0]), mean(res["personalized + MMR"][0])
    d1, d2 = mean(res["personalized"][1]), mean(res["personalized + MMR"][1])
    print(f"   MMR: diversity {d1:.2f} -> {d2:.2f} ({d2 / d1 - 1:+.0%}) for {e2 / e1 - 1:+.1%} engagement")


# =============================================================================
# 6. EXPERIMENTATION
# =============================================================================
def two_proportion_ztest(conv_a, n_a, conv_b, n_b, alpha=0.05):
    pa, pb = conv_a / n_a, conv_b / n_b
    pool = (conv_a + conv_b) / (n_a + n_b)
    z = (pb - pa) / math.sqrt(pool * (1 - pool) * (1 / n_a + 1 / n_b))
    p = 2 * (1 - normal_cdf(abs(z)))
    se = math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    zc = normal_ppf(1 - alpha / 2)
    return {"z": z, "p": p, "ci": (pb - pa - zc * se, pb - pa + zc * se)}


def sample_size_per_arm(p1, rel_lift, alpha=0.05, power=0.8):
    p2 = p1 * (1 + rel_lift)
    za, zb = normal_ppf(1 - alpha / 2), normal_ppf(power)
    return math.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)


def simulate_peeking(n_tests=1000, looks=20, per_look=500, p=0.1, seed=9):
    """A/A tests (no real difference). Compare: test once at the end vs stop at
    the first look where p < 0.05."""
    rng = random.Random(seed)
    fp_end = fp_peek = 0
    for _ in range(n_tests):
        ca = cb = 0; stopped = False
        for look in range(1, looks + 1):
            ca += sum(rng.random() < p for _ in range(per_look))
            cb += sum(rng.random() < p for _ in range(per_look))
            n = look * per_look
            sig = two_proportion_ztest(ca, n, cb, n)["p"] < 0.05
            if sig and not stopped:
                fp_peek += 1; stopped = True
            if look == looks and sig:
                fp_end += 1
    return fp_end / n_tests, fp_peek / n_tests


def canary_deploy(rng, new_err, base_err=0.02, stages=(0.01, 0.05, 0.25, 1.0), traffic=2000,
                  min_requests=0, alpha=0.05):
    """Roll a model through traffic stages; at each stage compare its error rate
    with the baseline (one-sided z-test). Returns (rolled_back, traffic_share_exposed)."""
    exposed = 0.0
    for share in stages:
        n_new = int(traffic * share); n_old = traffic - n_new or traffic
        exposed += share
        if n_new < max(min_requests, 1):
            continue                                    # not enough data to judge yet
        e_new = sum(rng.random() < new_err for _ in range(n_new))
        e_old = sum(rng.random() < base_err for _ in range(n_old))
        pa, pb = e_old / n_old, e_new / n_new
        pool = (e_old + e_new) / (n_old + n_new)
        se = math.sqrt(max(pool * (1 - pool) * (1 / n_old + 1 / n_new), EPS))
        if (pb - pa) / se > normal_ppf(1 - alpha):
            return True, exposed / len(stages)
    return False, exposed / len(stages)


def shadow_compare(old_scores, new_scores, threshold=0.5):
    flips = sum((a > threshold) != (b > threshold) for a, b in zip(old_scores, new_scores))
    return {"decision_disagreement": flips / len(old_scores),
            "mean_abs_diff": mean([abs(a - b) for a, b in zip(old_scores, new_scores)])}


def demo_experimentation():
    header("DEMO 6 — Experimentation: A/B tests, sample size, peeking, canary, shadow")
    r = two_proportion_ztest(1000, 10_000, 1080, 10_000)
    print(f"A/B: 10.0% vs 10.8% on 10,000 users each -> z = {r['z']:.2f}, p = {r['p']:.3f}, "
          f"95% CI for the lift [{r['ci'][0]:+.2%}, {r['ci'][1]:+.2%}]")
    print("sample size per arm (2% baseline, alpha 0.05, power 0.8):")
    for lift in [0.20, 0.10, 0.05, 0.01]:
        print(f"   detect a {lift:4.0%} relative lift -> {sample_size_per_arm(0.02, lift):>12,} users per arm")
    end, peek = simulate_peeking()
    print(f"peeking on A/A tests (20 looks): false-positive rate {end:.1%} at the end vs {peek:.1%} with peeking")

    rng = random.Random(10)
    print("\ncanary over 300 simulated deploys each (baseline error 2.0%; bad model 3.5%):")
    print(f"   {'policy':<34} {'false rollback':>15} {'catch rate':>11} {'traffic exposed to bad':>23}")
    for name, kw in [("naive (judge every stage, a=.05)", dict(min_requests=0, alpha=0.05)),
                     ("guarded (>=500 requests, a=.01)", dict(min_requests=500, alpha=0.01))]:
        fr = mean([canary_deploy(rng, 0.02, **kw)[0] for _ in range(300)])
        bad = [canary_deploy(rng, 0.035, **kw) for _ in range(300)]
        print(f"   {name:<34} {fr:>15.1%} {mean([b[0] for b in bad]):>11.1%} {mean([b[1] for b in bad]):>23.1%}")
    rng = random.Random(11)
    old = [sigmoid(rng.gauss(-1, 1.5)) for _ in range(5000)]
    new = [sigmoid(math.log(p / (1 - p)) + rng.gauss(0.1, 0.4)) for p in old]
    s = shadow_compare(old, new)
    print(f"shadow mode: new model disagrees on {s['decision_disagreement']:.1%} of decisions, "
          f"mean |dp| {s['mean_abs_diff']:.3f} — zero user impact while you look")


# =============================================================================
# 7. MONITORING: DRIFT AND RETRAINING
# =============================================================================
def psi(reference, current, n_bins=10):
    """Population Stability Index over reference-decile bins."""
    ref = sorted(reference)
    edges = [ref[int(len(ref) * k / n_bins)] for k in range(1, n_bins)]
    def shares(vals):
        c = [0] * n_bins
        for v in vals:
            c[bisect.bisect_left(edges, v)] += 1
        return [max(x / len(vals), 1e-4) for x in c]
    a, b = shares(reference), shares(current)
    return sum((q - p) * math.log(q / p) for p, q in zip(a, b))


def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""
    a, b = sorted(a), sorted(b); i = j = 0; d = 0.0
    while i < len(a) and j < len(b):
        v = min(a[i], b[j])
        while i < len(a) and a[i] <= v: i += 1
        while j < len(b) and b[j] <= v: j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    ne = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, min(max(p, 0.0), 1.0)


def drifting_stream(kind, n_batches=12, batch=600, drift_at=6, seed=12):
    """Batches of (X, y). 'covariate': the input distribution shifts but the true
    rule y ~ sigmoid(2*x0 - x1) is unchanged. 'concept': inputs unchanged, but
    the rule flips to depend on -x0."""
    rng = random.Random(seed)
    out = []
    for b in range(n_batches):
        drifted = b >= drift_at
        X, y = [], []
        for _ in range(batch):
            x0 = rng.gauss(2.0 if (drifted and kind == "covariate") else 0.0, 1.0)
            x1 = rng.gauss(0.0, 1.0)
            w0 = -2.0 if (drifted and kind == "concept") else 2.0
            X.append([x0, x1]); y.append(int(rng.random() < sigmoid(w0 * x0 - x1)))
        out.append((X, y))
    return out


def retraining_policies(stream, window=2, period=1, trigger_auc=0.7):
    """static: train once. periodic: retrain every `period` batches on the last
    `window` batches. triggered: retrain only when the last batch's AUC falls
    below `trigger_auc` — on the most recent batch only."""
    results = {}
    for policy in ["static", "periodic", "triggered"]:
        model = LogisticModel(epochs=150).fit(*stream[0]); aucs, retrains = [], 0
        for b in range(1, len(stream)):
            X, y = stream[b]
            auc = roc_auc(y, model.predict_proba(X)); aucs.append(auc)
            if policy == "periodic" and b % period == 0:
                Xw = [r for xb, _ in stream[max(0, b - window + 1):b + 1] for r in xb]
                yw = [t for _, yb in stream[max(0, b - window + 1):b + 1] for t in yb]
                model = LogisticModel(epochs=150).fit(Xw, yw); retrains += 1
            elif policy == "triggered" and auc < trigger_auc:
                model = LogisticModel(epochs=150).fit(X, y); retrains += 1
        results[policy] = (mean(aucs), retrains, aucs)
    return results


def demo_monitoring():
    header("DEMO 7 — Monitoring: PSI, KS, covariate vs concept drift, retraining")
    for kind in ["covariate", "concept"]:
        stream = drifting_stream(kind)
        model = LogisticModel(epochs=150).fit(*stream[0])
        ref_x0 = [r[0] for r in stream[0][0]]
        print(f"{kind} drift (starts at batch 6):")
        for b in [1, 5, 6, 9, 11]:
            X, y = stream[b]
            print(f"   batch {b:>2}: PSI(x0) {psi(ref_x0, [r[0] for r in X]):6.3f}   static model AUC {roc_auc(y, model.predict_proba(X)):.3f}")
    rng = random.Random(13)
    a = [rng.gauss(0, 1) for _ in range(40_000)]; b = [rng.gauss(0.03, 1) for _ in range(40_000)]
    d, p = ks_statistic(a, b)
    print(f"tiny 0.03-sd shift on 40,000 rows: KS D = {d:.4f}, p = {p:.1e} ('significant') but PSI = {psi(a, b):.4f}")
    print("-> at production scale everything is 'significantly' drifted: alert on effect size, not p-values")

    print("\nretraining policies under concept drift:")
    for name, (m, n, _) in retraining_policies(drifting_stream("concept")).items():
        print(f"   {name:<10} mean AUC {m:.3f} with {n:2d} retrains")


# =============================================================================
# 8. DECISIONS: THRESHOLDS, CALIBRATION, FEEDBACK LOOPS
# =============================================================================
def best_threshold_by_cost(y, p, c_fp, c_fn):
    best = None
    for t in sorted(set(round(x, 3) for x in p)) + [0.5]:
        cost = sum(c_fp for yi, pi in zip(y, p) if pi > t and yi == 0) + sum(c_fn for yi, pi in zip(y, p) if pi <= t and yi == 1)
        if best is None or cost < best[1]:
            best = (t, cost)
    return best


def total_cost(y, p, t, c_fp, c_fn):
    return sum(c_fp for yi, pi in zip(y, p) if pi > t and yi == 0) + sum(c_fn for yi, pi in zip(y, p) if pi <= t and yi == 1)


def expected_calibration_error(y, p, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for yi, pi in zip(y, p):
        bins[min(int(pi * n_bins), n_bins - 1)].append((yi, pi))
    return sum(len(b) / len(y) * abs(mean([t for t, _ in b]) - mean([q for _, q in b])) for b in bins if b)


class PlattScaler:
    """Fit p' = sigmoid(a * logit(p) + c) on held-out data."""

    def fit(self, p, y, epochs=2000, lr=0.1):
        z = [math.log(max(q, 1e-9) / max(1 - q, 1e-9)) for q in p]
        self.a, self.c = 1.0, 0.0
        for _ in range(epochs):
            ga = gc = 0.0
            for zi, yi in zip(z, y):
                e = sigmoid(self.a * zi + self.c) - yi; ga += e * zi; gc += e
            self.a -= lr * ga / len(z); self.c -= lr * gc / len(z)
        return self

    def transform(self, p):
        return [sigmoid(self.a * math.log(max(q, 1e-9) / max(1 - q, 1e-9)) + self.c) for q in p]


class IsotonicCalibrator:
    """Pool-adjacent-violators: the best non-decreasing step function."""

    def fit(self, p, y):
        pts = sorted(zip(p, y))
        blocks = []                                      # [sum_y, count, max_x]
        for x, t in pts:
            blocks.append([t, 1, x])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
                s, c, mx = blocks.pop(); blocks[-1][0] += s; blocks[-1][1] += c; blocks[-1][2] = mx
        self.xs = [b[2] for b in blocks]; self.vals = [b[0] / b[1] for b in blocks]
        return self

    def transform(self, p):
        return [self.vals[min(bisect.bisect_left(self.xs, q), len(self.vals) - 1)] for q in p]


def simulate_feedback_loop(explore, n_items=50, rounds=40_000, seed=14):
    """A recommender shows one item per request, estimates CTR only from its own
    impressions, and shows the current best estimate (with epsilon exploration)."""
    rng = random.Random(seed)
    true_ctr = [rng.betavariate(2, 18) for _ in range(n_items)]
    shows, clicks = [1] * n_items, [0] * n_items
    for i in range(n_items):                             # one initial impression each
        clicks[i] += rng.random() < true_ctr[i]
    total = 0
    for _ in range(rounds):
        if rng.random() < explore:
            i = rng.randrange(n_items)
        else:
            i = max(range(n_items), key=lambda k: clicks[k] / shows[k])
        c = rng.random() < true_ctr[i]; shows[i] += 1; clicks[i] += c; total += c
    best5 = set(sorted(range(n_items), key=lambda k: -true_ctr[k])[:5])
    est_top5 = set(sorted(range(n_items), key=lambda k: -clicks[k] / shows[k])[:5])
    return total / rounds, len(best5 & est_top5) / 5, max(true_ctr)


def demo_decisions():
    header("DEMO 8 — Decisions: cost thresholds, calibration, feedback loops")
    rng = random.Random(15)
    y, p = [], []
    for _ in range(20_000):                              # fraud-like: 2% positives, calibrated scores
        s = rng.gauss(0, 1)
        prob = sigmoid(1.6 * s - 4.6)
        y.append(int(rng.random() < prob)); p.append(prob)
    t_best, c_best = best_threshold_by_cost(y, p, c_fp=1, c_fn=50)
    c_half = total_cost(y, p, 0.5, 1, 50)
    print(f"a miss costs 50x a false alarm: threshold 0.5 -> cost {c_half:,}; best threshold {t_best:.3f} -> cost {c_best:,} "
          f"({c_half / c_best:.1f}x cheaper). Theory: 1/(1+50) = {1 / 51:.3f}")

    # miscalibrated scores, e.g. from a model trained on 50/50 down-sampled data:
    # same ranking, but probabilities far too high
    raw = [sigmoid(0.8 * math.log(q / (1 - q)) + 3.0) for q in p]
    half = len(raw) // 2
    platt = PlattScaler().fit(raw[:half], y[:half]); iso = IsotonicCalibrator().fit(raw[:half], y[:half])
    yt, rt = y[half:], raw[half:]
    print(f"calibration on held-out data: ECE raw {expected_calibration_error(yt, rt):.3f} -> "
          f"Platt {expected_calibration_error(yt, platt.transform(rt)):.3f}, isotonic {expected_calibration_error(yt, iso.transform(rt)):.3f}; "
          f"AUC {roc_auc(yt, rt):.3f} -> {roc_auc(yt, platt.transform(rt)):.3f} (ranking unchanged)")

    print("\nfeedback loop: a recommender learning CTR from its own impressions")
    print(f"   {'exploration':>11} {'realized CTR':>13} {'best-5 found':>13}")
    for eps in [0.0, 0.05, 0.15]:
        ctr, found, best = simulate_feedback_loop(eps)
        print(f"   {eps:>11.0%} {ctr:>13.3f} {found:>13.0%}")
    print(f"   (best possible CTR: {best:.3f})")


# =============================================================================
# 9. BACK-OF-ENVELOPE CAPACITY PLANNING
# =============================================================================
def capacity_plan(dau=10e6, req_per_user=20, peak_factor=3, batch=8, batch_ms=20, util=0.6,
                  params_b=7, bytes_per_param=2, gpu_hour=4.0):
    avg_qps = dau * req_per_user / 86_400
    peak_qps = avg_qps * peak_factor
    replica_qps = batch / (batch_ms / 1000) * util
    replicas = math.ceil(peak_qps / replica_qps)
    return {"requests/day": dau * req_per_user, "avg QPS": avg_qps, "peak QPS": peak_qps,
            "QPS per replica": replica_qps, "replicas": replicas,
            "weights GB": params_b * bytes_per_param, "cost $/month": replicas * gpu_hour * 720}


def demo_capacity():
    header("DEMO 9 — Back-of-envelope capacity and cost")
    a = capacity_plan()
    for k, v in a.items():
        print(f"   {k:<16} {v:>14,.0f}")
    b = capacity_plan(bytes_per_param=0.5, batch_ms=20 / 1.3)       # 4-bit weights, ~30% faster
    print(f"after 4-bit quantization: {b['replicas']} replicas, {b['weights GB']:.1f} GB weights, "
          f"${b['cost $/month']:,.0f}/month -> saves ${a['cost $/month'] - b['cost $/month']:,.0f}/month")
    print(f"storage: 1B users x 256 floats x 4 bytes = {1e9 * 256 * 4 / 1e12:.2f} TB;  "
          f"logs: 200M predictions/day x 1 KB = {200e6 * 1e3 / 1e9:.0f} GB/day")


DEMOS = {1: demo_data_validation, 2: demo_leakage_and_skew, 3: demo_registry, 4: demo_serving,
         5: demo_retrieval, 6: demo_experimentation, 7: demo_monitoring, 8: demo_decisions, 9: demo_capacity}

if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or sorted(DEMOS)
    for k in chosen:
        DEMOS[k]()
