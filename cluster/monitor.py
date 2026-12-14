#!/usr/bin/env python3
"""Live cascade-risk monitor for Online Boutique on kind (Istio + Prometheus).

  python3 cluster/monitor.py --window 30     # port-forwards, traffic, collector, terminal view and web page
  python3 cluster/monitor.py fault-on        # abort payment calls (default 50%, use --percent 100 for the spec's fault)
  python3 cluster/monitor.py fault-on --target checkoutservice --kind delay --delay-ms 2000 --percent 100
  python3 cluster/monitor.py fault-off
  python3 cluster/monitor.py --demo --window 5   # generated data, no cluster needed (to preview the page)

Web page: http://localhost:8050. It has a control panel: change the traffic (parallel shop sessions, pause,
share that check out) and inject or clear a fault on any service while the monitor runs. The terminal shows
the same settings. Every window is also appended to cluster/runs/*.csv, which
`python -m cascade.live` reads with the project's own estimators. Standard library only.
"""
import argparse, atexit, csv, datetime, http.cookiejar, http.server, json, math, os, random, socket, statistics
import subprocess, sys, threading, time, urllib.parse, urllib.request
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPH = json.loads((HERE / "boutique.json").read_text())
NS = GRAPH["namespace"]
C = {name: s["c"] for name, s in GRAPH["services"].items()}  # importance c_v
PROM, SHOP = 9091, 8081

# Same rules as the simulator and the spec (section 1, D9, section 3).
ERR_LIMIT = 5.0       # percent; WindowResult.failed uses error rate > 0.05
MIN_REQUESTS = 5      # fewer requests in a window and the service is not judged
SLO_FACTOR = 2.0      # D9: limit = 2 x baseline p95
HISTORY = 10          # windows behind P(fail)
WARMUP = 5            # windows before a verdict is given
R_PAUSE, R_STOP = 0.20, 0.50   # contract.Thresholds r_continue, r_stop

GATEWAY = f"""
apiVersion: networking.istio.io/v1
kind: Gateway
metadata: {{name: monitor-gw, namespace: {NS}}}
spec:
  selector: {{istio: ingressgateway}}
  servers: [{{port: {{number: 80, name: http, protocol: HTTP}}, hosts: ["*"]}}]
---
apiVersion: networking.istio.io/v1
kind: VirtualService
metadata: {{name: monitor-frontend, namespace: {NS}}}
spec:
  hosts: ["*"]
  gateways: [monitor-gw]
  http: [{{route: [{{destination: {{host: frontend, port: {{number: 80}}}}}}]}}]
"""
FAULT = """
apiVersion: networking.istio.io/v1
kind: VirtualService
metadata: {name: monitor-fault, namespace: @NS@}
spec:
  hosts: [@TARGET@]
  http:
  - fault:
      @SPEC@
    route: [{destination: {host: @TARGET@}}]
"""
# Limits for the controls. frontend cannot be faulted: shop traffic reaches it through the ingress gateway, and a
# mesh-internal VirtualService does not apply there.
LIMITS = {"workers": (0, 20), "pause": (0.0, 5.0), "checkout_pct": (0, 100), "percent": (1, 100),
          "delay_ms": (50, 10000)}
NO_FAULT = {"frontend"}
CHECKOUT_PATH = {"checkoutservice", "paymentservice", "emailservice"}  # only reached by sessions that check out
CARD = {"email": "a@example.com", "street_address": "1600 Amphitheatre Parkway", "zip_code": "94043",
        "city": "Mountain View", "state": "CA", "country": "United States", "credit_card_number": "4432801561520454",
        "credit_card_expiration_month": "1", "credit_card_expiration_year": "2030", "credit_card_cvv": "672"}
CONTROLS = {"workers": 1, "pause": 0.5, "checkout_pct": 100, "fault": None}
CONTROL_LOCK = threading.Lock()
RUN = {"demo": False, "traffic": True, "port": 8050}
STATE = {"verdict": "STARTING", "note": "", "R": None, "rows": [], "history": [], "phase": "starting",
         "progress": [0, 3], "window": 60, "updated": None, "next_at": None, "source": "live", "fault": None,
         "ns": NS, "thresholds": {"pause": R_PAUSE, "stop": R_STOP}, "warmup": WARMUP, "history_len": HISTORY,
         "graph": {"services": GRAPH["services"], "edges": GRAPH["edges"]},
         "controls": CONTROLS, "limits": LIMITS, "no_fault": sorted(NO_FAULT), "start": dict(CONTROLS),
         "traffic_managed": True, "fault_since": None, "fault_check": None}


# ---- the rules (pure functions, tested against the project's own code in tests/test_live.py) ----------------------

def window_failed(req, err_pct, p95, slo):
    """A window fails for a service if error rate > 5% or p95 > SLO. Too few requests: not failed."""
    slow = slo is not None and p95 is not None and p95 > slo
    return req >= MIN_REQUESTS and (err_pct > ERR_LIMIT or slow)


def p_fail(k, n):
    """Posterior mean of a Beta(1,1) prior after k failed windows out of n (spec eq. 1)."""
    return (1 + k) / (2 + n)


def risk(P, c=C):
    """Importance-weighted risk (spec eq. 6)."""
    return sum(c[v] * P[v] for v in c) / sum(c.values())


def verdict_for(R, n):
    """Observed risk only. The stability margin m is not measured, so there is no Continue."""
    return "WARMING" if n < WARMUP else "STOP" if R >= R_STOP else "PAUSE" if R >= R_PAUSE else "LOW"


# ---- cluster plumbing ---------------------------------------------------------------------------------------------

def kubectl(*args, text=None):
    subprocess.run(["kubectl", *args], input=text, text=True, check=True)


def fault_active():
    r = subprocess.run(["kubectl", "-n", NS, "get", "virtualservice", "monitor-fault", "-o", "name"],
                       capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def fault_yaml(target, kind="abort", percent=100, delay_ms=2000):
    """The Istio VirtualService that injects the fault. One fault at a time, always named monitor-fault."""
    if kind == "delay":
        spec = f"delay: {{percentage: {{value: {percent}}}, fixedDelay: {delay_ms / 1000:g}s}}"
    else:
        spec = f"abort: {{percentage: {{value: {percent}}}, httpStatus: 503}}"
    return FAULT.replace("@NS@", NS).replace("@TARGET@", target).replace("@SPEC@", spec)


def read_fault():
    """The fault that is really in the cluster (this also catches `fault-on` typed in another terminal).
    None when there is none. Raises when kubectl itself fails."""
    r = subprocess.run(["kubectl", "-n", NS, "get", "virtualservice", "monitor-fault", "-o", "json"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        if "NotFound" in r.stderr or "not found" in r.stderr:
            return None
        raise RuntimeError(r.stderr.strip() or "kubectl failed")
    try:
        vs = json.loads(r.stdout)
        target, f = vs["spec"]["hosts"][0], vs["spec"]["http"][0]["fault"]
        if "abort" in f:
            return {"target": target, "kind": "abort", "percent": f["abort"]["percentage"]["value"], "delay_ms": None}
        d = f["delay"]
        secs = float(str(d["fixedDelay"]).rstrip("s"))
        return {"target": target, "kind": "delay", "percent": d["percentage"]["value"], "delay_ms": round(secs * 1000)}
    except (ValueError, KeyError, IndexError, TypeError):
        return {"target": "?", "kind": "unknown", "percent": None, "delay_ms": None}


def describe_fault(f):
    if not f:
        return "none"
    what = f"abort {f['percent']:g}% of calls" if f["kind"] == "abort" else (
        f"delay {f['percent']:g}% of calls by {f['delay_ms']} ms" if f["kind"] == "delay" else "unknown fault")
    return f"{f['target']} {what}"


def parse_controls(body):
    """Validate a control request. Returns (changes, None) or (None, message). Nothing is applied here."""
    if not isinstance(body, dict):
        return None, "expected a JSON object"
    out = {}
    try:
        for key, cast in (("workers", int), ("pause", float), ("checkout_pct", int)):
            if key in body:
                v = cast(body[key])
                lo, hi = LIMITS[key]
                if not lo <= v <= hi:
                    return None, f"{key} must be between {lo} and {hi}"
                out[key] = v
        if "fault" in body:
            f = body["fault"]
            if f is None:
                out["fault"] = None
            else:
                target, kind = f.get("target"), f.get("kind", "abort")
                if target not in C:
                    return None, f"unknown service: {target}"
                if target in NO_FAULT:
                    return None, f"{target} cannot be faulted: shop traffic reaches it through the ingress gateway"
                if kind not in ("abort", "delay"):
                    return None, "fault kind must be abort or delay"
                percent, delay = int(f.get("percent", 100)), int(f.get("delay_ms", 2000))
                for key, v in (("percent", percent), ("delay_ms", delay)):
                    if not LIMITS[key][0] <= v <= LIMITS[key][1]:
                        return None, f"{key} must be between {LIMITS[key][0]} and {LIMITS[key][1]}"
                out["fault"] = {"target": target, "kind": kind, "percent": percent,
                                "delay_ms": delay if kind == "delay" else None}
    except (TypeError, ValueError, AttributeError, OverflowError) as e:
        return None, f"bad value: {e}"
    if not out:
        return None, "nothing to change"
    return out, None


def apply_controls(changes):
    """Apply validated changes. Returns (ok, message). Traffic changes take effect within a second; a fault is
    applied to the cluster with kubectl (or just recorded, in demo mode)."""
    said = []
    with CONTROL_LOCK:
        traffic_keys = [k for k in ("workers", "pause", "checkout_pct") if k in changes]
        if traffic_keys:
            if not STATE["traffic_managed"]:
                return False, "Traffic comes from your own load tool (--no-traffic), so it cannot be changed here."
            for k in traffic_keys:
                CONTROLS[k] = changes[k]
            if not RUN["demo"]:
                ensure_workers(CONTROLS["workers"])
            said.append(f"traffic: {CONTROLS['workers']} session(s), {CONTROLS['pause']:g} s pause, "
                        f"{CONTROLS['checkout_pct']}% check out")
        if "fault" in changes:
            f = changes["fault"]
            if STATE["phase"] == "baseline":
                return False, "The baseline is still being measured. Faults would distort the limits, so wait for it."
            if not RUN["demo"]:
                try:
                    if f is None:
                        kubectl("-n", NS, "delete", "virtualservice", "monitor-fault", "--ignore-not-found")
                    else:
                        kubectl("apply", "-f", "-", text=fault_yaml(f["target"], f["kind"], f["percent"],
                                                                      f["delay_ms"] or 2000))
                except (subprocess.CalledProcessError, OSError) as e:
                    return False, f"kubectl failed, so the fault was not changed: {e}"
            if f != CONTROLS["fault"]:
                STATE["fault_since"] = time.time() if f else None
            CONTROLS["fault"] = f
            STATE["fault_check"] = None
            said.append("fault: " + describe_fault(f))
    STATE["start"] = STATE.get("start") or dict(CONTROLS)
    if RUN.get("show"):
        RUN["show"]()
    return True, "Applied. " + "; ".join(said) + "."


def sync_fault():
    """Fault state for this window, taken from the cluster so that `fault-on` in another terminal shows up too."""
    try:
        cur = read_fault()
    except Exception:
        return CONTROLS["fault"]
    with CONTROL_LOCK:
        if cur != CONTROLS["fault"]:
            CONTROLS["fault"] = cur
            STATE["fault_since"] = time.time() if cur else None
    return cur


def fault_effect(f, row, window, since, now=None):
    """Is the configured fault visible in the target's own numbers? Returns {"state", "text"} or None.
    The check exists because a VirtualService can exist without changing any traffic."""
    if not f:
        return None
    now = time.time() if now is None else now
    t = f["target"]
    if since is not None and now - since < window + 20:
        return {"state": "waiting", "text": f"Fault set on {t}. Waiting for a full window, since Prometheus lags by "
                                              "up to one scrape."}
    if row is None:
        return None
    if row["req"] < MIN_REQUESTS:
        return {"state": "quiet", "text": f"{t} got under {MIN_REQUESTS} requests this window, so the fault cannot be "
                                           "seen. Check that traffic reaches it (sessions, share that check out)."}
    if f["percent"] is None or f["percent"] < 10:
        return {"state": "unclear", "text": f"A {f['percent']}% fault is too small to judge from one window."}
    if f["kind"] == "abort":
        seen = row["err"]
        ok = seen >= 0.3 * f["percent"]
        want = f"about {f['percent']:g}% errors"
        got = f"{seen:.1f}% errors"
    elif f["kind"] == "delay":
        seen = row["p95"] or 0.0
        ok = seen >= 0.5 * (f["delay_ms"] or 0)
        want = f"p95 near {f['delay_ms']} ms"
        got = f"p95 {seen:.0f} ms"
    else:
        return None
    if ok:
        return {"state": "visible", "text": f"The fault is visible: {t} shows {got}."}
    return {"state": "not_visible",
            "text": f"The fault is set but {t} shows {got}, not {want}. Traffic is not being affected. Check "
                    f"`kubectl -n {NS} get virtualservice monitor-fault -o yaml` and that the pods have sidecars (2/2)."}


def forward(svc, local, remote):
    p = subprocess.Popen(["kubectl", "-n", "istio-system", "port-forward", f"svc/{svc}", f"{local}:{remote}"],
                         stdout=subprocess.DEVNULL)
    atexit.register(p.terminate)
    for _ in range(40):
        time.sleep(0.5)
        if p.poll() is not None:
            break
        try:
            socket.create_connection(("127.0.0.1", local), 1).close()
            return
        except OSError:
            pass
    sys.exit(f"Could not port-forward {svc} to port {local}. Is it installed, and is the port free?")


WORKERS = []


def session(checkout):
    """One shop visit with its own cookie jar: home, product, add to cart and, if asked, check out."""
    web = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    steps = [("/", None), ("/product/OLJCESPC7Z", None), ("/cart", {"product_id": "OLJCESPC7Z", "quantity": 1})]
    if checkout:
        steps.append(("/cart/checkout", CARD))
    for path, data in steps:
        try:
            body = urllib.parse.urlencode(data).encode() if data else None
            web.open(f"http://127.0.0.1:{SHOP}{path}", body, timeout=10).read()
        except Exception:
            pass  # failures are what the collector measures


def traffic_worker(idx):
    """Session loop number idx. It sits idle while idx >= the 'sessions' control, so the control can go up and down."""
    while True:
        if idx >= CONTROLS["workers"]:
            time.sleep(0.5)
            continue
        session(random.random() * 100 < CONTROLS["checkout_pct"])
        time.sleep(CONTROLS["pause"])


def ensure_workers(n):
    while len(WORKERS) < n:
        t = threading.Thread(target=traffic_worker, args=(len(WORKERS),), daemon=True)
        WORKERS.append(t)
        t.start()


def query(q):
    url = f"http://127.0.0.1:{PROM}/api/v1/query?" + urllib.parse.urlencode({"query": q})
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)["data"]["result"]


def measure(w):
    """One window: {service: (requests, error %, p95 ms)}. Source-side metrics, because injected faults never
    reach the destination sidecar."""
    sel = f'reporter="source",destination_service_namespace="{NS}"'
    req, bad, p95 = dict.fromkeys(C, 0.0), dict.fromkeys(C, 0.0), dict.fromkeys(C)
    for r in query("sum by (destination_service_name,response_code,grpc_response_status) "
                   f"(increase(istio_requests_total{{{sel}}}[{w}s]))"):
        m, n = r["metric"], float(r["value"][1])
        s = m.get("destination_service_name")
        if s not in C:
            continue
        req[s] += n
        if m.get("response_code", "").startswith(("5", "0")) or m.get("grpc_response_status", "") not in ("", "0"):
            bad[s] += n
    for r in query("histogram_quantile(0.95, sum by (destination_service_name,le) "
                   f"(rate(istio_request_duration_milliseconds_bucket{{{sel}}}[{w}s])))"):
        s, x = r["metric"].get("destination_service_name"), float(r["value"][1])
        if s in C and math.isfinite(x):
            p95[s] = x
    return {s: (req[s], 100 * bad[s] / req[s] if req[s] else 0.0, p95[s]) for s in C}


class Demo:
    """Generated windows for previewing the page without a cluster. They follow the same controls as a live run,
    so the page can be tried out, but never mix them with real results."""
    BASE = {"frontend": (120, 38), "checkoutservice": (22, 60), "paymentservice": (22, 9), "shippingservice": (45, 6),
            "currencyservice": (210, 4), "cartservice": (95, 8), "productcatalogservice": (280, 7),
            "emailservice": (22, 12), "recommendationservice": (60, 20), "adservice": (60, 11)}

    def __init__(self, window):
        self.rng, self.j, self.window = random.Random(7), -4, window

    def faulted(self):
        return CONTROLS["fault"] is not None

    @staticmethod
    def callers(target):
        """{caller: 1 for a direct caller, 2 for anything further up} from the real call graph."""
        direct = {c for c, u in GRAPH["edges"] if u == target}
        seen, frontier = set(direct), set(direct)
        while frontier:
            frontier = {c for c, u in GRAPH["edges"] if u in frontier} - seen
            seen |= frontier
        return {c: (1 if c in direct else 2) for c in seen}

    def measure(self, w):
        self.j += 1
        c, f, jit = CONTROLS, CONTROLS["fault"], lambda: self.rng.uniform(0.9, 1.1)
        up = self.callers(f["target"]) if f else {}
        out = {}
        for s, (req, p95) in self.BASE.items():
            share = c["workers"] * (c["checkout_pct"] / 100 if s in CHECKOUT_PATH else 1.0)
            err, r, p = self.rng.uniform(0, 1.2), req * share * jit(), p95 * jit()
            if f and (s == f["target"] or s in up):
                reach = 1.0 if s == f["target"] else (0.9 if up[s] == 1 else 0.25)
                if f["kind"] == "abort":
                    err = min(100.0, f["percent"] * reach * self.rng.uniform(0.92, 1.08))
                    if s != f["target"]:
                        p *= 1.0 + 0.8 * reach
                elif f["percent"] >= 5:
                    p += (f["delay_ms"] or 0) * reach * self.rng.uniform(0.95, 1.05)
            out[s] = (r, err, p)
        return out


# ---- web page and terminal ----------------------------------------------------------------------------------------

class Web(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/data":
            body, kind = json.dumps(STATE).encode(), "application/json"
        elif path in ("/", "/index.html"):
            body, kind = (HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.split("?")[0] != "/control":
            return self.send_error(404)
        # The page is the only caller. Checking Host and Content-Type keeps other web pages from steering
        # the cluster through your browser (DNS rebinding, cross-site form posts).
        if (self.headers.get("Host") or "").rsplit(":", 1)[0] not in ("localhost", "127.0.0.1", "[::1]"):
            return self.reply(403, {"ok": False, "message": "Open the page at http://localhost:<port>."})
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            return self.reply(415, {"ok": False, "message": "Send JSON."})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(n, 4096)) or b"null")
        except ValueError:
            return self.reply(400, {"ok": False, "message": "That was not valid JSON."})
        changes, err = parse_controls(body)
        if err:
            return self.reply(400, {"ok": False, "message": err})
        ok, msg = apply_controls(changes)
        self.reply(200 if ok else 409, {"ok": ok, "message": msg, "controls": CONTROLS})

    def log_message(self, *a):
        pass


USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
TONE = {"LOW": "32", "PAUSE": "33", "STOP": "31"}
TITLE = {"STARTING": "STARTING", "BASELINE": "BASELINE", "WARMING": "WARMING UP", "LOW": "LOW RISK",
         "PAUSE": "AT LEAST PAUSE", "STOP": "STOP"}


def paint(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bar(x, width=8):
    k = round(max(0.0, min(1.0, x)) * width)
    return "█" * k + "░" * (width - k)


def show(port):
    s, R = STATE, STATE["R"]
    head = paint(TITLE[s["verdict"]], "1;" + TONE.get(s["verdict"], "36"))
    out = ["\033[H\033[J" if USE_COLOR else "", f" Cascade risk monitor   {NS}   {s['source']}   window {s['window']} s",
           f" {head}" + ("" if R is None else f"   R = {R:.2f}   {bar(R, 20)}   pause at {R_PAUSE:.2f}, stop at {R_STOP:.2f}"),
           paint(f" {s['note']}", "2"), paint(f" web page: http://localhost:{port}  (traffic and fault controls are there)", "2"),
           f" traffic: {CONTROLS['workers']} session(s), {CONTROLS['pause']:g} s pause, {CONTROLS['checkout_pct']}% check out"
           + ("" if s["traffic_managed"] else " (set by your own load tool, not by this monitor)"),
           paint(f" fault:   {describe_fault(CONTROLS['fault'])}", "1;31" if CONTROLS["fault"] else "2")
           + (paint("  " + s["fault_check"]["text"], "33" if s["fault_check"]["state"] in ("not_visible", "quiet") else "2")
              if s["fault_check"] else ""), "",
           paint(f" {'service':24}{'req':>6}{'err %':>7}{'p95 ms':>8}{'limit':>7}  {'last 10':<12}{'P(fail)':>8}", "1")]
    for r in s["rows"]:
        strip = "".join("●" if x else "·" for x in r["h"]).rjust(HISTORY)
        p95, slo = ("-" if x is None else f"{x:.0f}" for x in (r["p95"], r["slo"]))
        line = (f" {r['name']:24}{r['req']:6.0f}{r['err']:7.1f}{p95:>8}{slo:>7}  {strip:<12}{r['P']:8.2f} {bar(r['P'])}")
        out.append(paint(line, "31") if r["failed"] else line)
    print("\n".join(out), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "fault-on", "fault-off"])
    ap.add_argument("--window", type=int, default=60, help="seconds per window (the spec uses 60; 30 is the minimum "
                    "that works with Prometheus' 15 s scrape)")
    ap.add_argument("--percent", type=int, default=50, help="fault-on: share of calls to abort or delay")
    ap.add_argument("--target", default="paymentservice", help="fault-on: service to fault")
    ap.add_argument("--kind", choices=["abort", "delay"], default="abort", help="fault-on: abort calls (503) or delay them")
    ap.add_argument("--delay-ms", type=int, default=2000, help="fault-on --kind delay: how long each delayed call waits")
    ap.add_argument("--workers", type=int, default=1, help="parallel shop sessions to start with (also a page control)")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between a session's visits (also a page control)")
    ap.add_argument("--checkout-pct", type=int, default=100, help="share of sessions that check out (also a page control)")
    ap.add_argument("--port", type=int, default=8050, help="port for the web page")
    ap.add_argument("--no-traffic", action="store_true", help="use your own load tool instead")
    ap.add_argument("--slo-floor", type=float, default=0.0, metavar="MS",
                    help="never let a limit fall below this many ms (the spec has no floor; try 25 if a healthy "
                         "cluster shows false failing windows)")
    ap.add_argument("--log", default=None, help="CSV of every window (default cluster/runs/windows-<time>.csv)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--demo", action="store_true", help="generated data, no cluster")
    ap.add_argument("--virtual", action="store_true",
                    help="virtual cluster: a live SimPy simulation of the shop (needs the project environment: "
                         "uv run python cluster/monitor.py --virtual). Handles far more load than a laptop cluster")
    ap.add_argument("--design-rps", type=float, default=300.0,
                    help="--virtual: frontend requests/s the virtual services are sized for (about 50%% utilisation)")
    ap.add_argument("--rps-per-session", type=float, default=25.0,
                    help="--virtual: requests/s per parallel session at zero pause")
    ap.add_argument("--retries", type=int, default=0, help="--virtual: retries per call (Boutique has none by default)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="--virtual: run this many times faster than real time (a 60 s window takes 60/speed s)")
    a = ap.parse_args()
    if a.command == "fault-on":
        ch, err = parse_controls({"fault": {"target": a.target, "kind": a.kind, "percent": a.percent,
                                            "delay_ms": a.delay_ms}})
        if err:
            sys.exit(err)
        f = ch["fault"]
        return kubectl("apply", "-f", "-", text=fault_yaml(f["target"], f["kind"], f["percent"], a.delay_ms))
    if a.command == "fault-off":
        return kubectl("-n", NS, "delete", "virtualservice", "monitor-fault", "--ignore-not-found")

    start, err = parse_controls({"workers": a.workers, "pause": a.pause, "checkout_pct": a.checkout_pct})
    if err:
        sys.exit(err)
    CONTROLS.update(start)
    STATE["start"] = dict(CONTROLS)
    if (a.speed != 1.0 or a.retries) and not a.virtual:
        sys.exit("--speed and --retries need --virtual")
    if a.virtual:
        from virtual import Virtual  # needs simpy and numpy: run with `uv run`
        demo = Virtual(CONTROLS, a.design_rps, a.rps_per_session, a.retries)
    else:
        demo = Demo(a.window) if a.demo else None
    RUN.update(demo=bool(demo), port=a.port, show=lambda: show(a.port))
    STATE["traffic_managed"] = not a.no_traffic
    if not demo:
        if a.window < 30:
            print("warning: windows under 30 s hold fewer than two Prometheus scrapes, so figures will be noisy")
        kubectl("-n", NS, "delete", "virtualservice", "monitor-fault", "--ignore-not-found")  # clean baseline
        kubectl("apply", "-f", "-", text=GATEWAY)
        forward("prometheus", PROM, 9090)
        forward("istio-ingressgateway", SHOP, 80)
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Web)
    except OSError:
        sys.exit(f"Port {a.port} is busy. Use --port to pick another.")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if not (a.no_traffic or demo):
        ensure_workers(CONTROLS["workers"])
    measure_fn = demo.measure if demo else measure
    STATE.update(window=a.window, source="virtual" if a.virtual else ("demo" if demo else "live"))

    logf = writer = None
    if not a.no_log:
        name = f"{'virtual-' if a.virtual else 'demo-' if demo else ''}windows-{time.strftime('%Y%m%d-%H%M%S')}.csv"  # demo and virtual files are never real data
        path = Path(a.log) if a.log else HERE / "runs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(path, "w", newline="")
        writer = csv.writer(logf)
        writer.writerow(["window_end", "window_s", "service", "requests", "error_pct", "p95_ms", "slo_ms", "failed",
                         "fault_active", "fault_target", "fault_kind", "fault_percent", "fault_delay_ms",
                         "sessions", "checkout_pct"])
        print(f"logging windows to {path}")

    def wait(phase, verdict, note, done=None):
        STATE.update(phase=phase, verdict=verdict, note=note, next_at=time.time() + a.window / a.speed,
                     **({"progress": [done, 3]} if done is not None else {}))
        show(a.port)
        time.sleep(a.window / a.speed)

    seen, warn = [], ""
    while len(seen) < 3:
        wait("baseline", "BASELINE", f"measuring normal latency, window {len(seen) + 1} of 3. Do not add faults yet."
             + warn, len(seen))
        try:
            seen.append(measure_fn(a.window))
            warn = (f" Last window had no Istio request metrics for namespace {NS}: check that the pods have "
                    "sidecars and that traffic is flowing.") if sum(v[0] for v in seen[-1].values()) == 0 else ""
        except Exception as e:
            warn = f" Could not read Prometheus ({e}). Retrying."
    slo = {}
    for s in C:
        xs = [w[s][2] for w in seen if w[s][0] >= MIN_REQUESTS and w[s][2] is not None]
        slo[s] = max(SLO_FACTOR * statistics.median(xs), a.slo_floor) if xs else None
    hist = {s: deque(maxlen=HISTORY) for s in C}
    STATE["progress"] = [3, 3]

    while True:
        wait("live", "WARMING" if not STATE["rows"] else STATE["verdict"],
             "baseline done. Use the controls on the web page (or `python3 cluster/monitor.py fault-on`) to watch a cascade." if not STATE["rows"]
             else STATE["note"])
        try:
            now = measure_fn(a.window)
        except Exception as e:
            STATE["note"] = f"query failed, skipping this window: {e}"
            continue
        cfg = CONTROLS["fault"] if demo else sync_fault()  # what is in force now; a change mid-window is logged as of window end
        faulted = cfg is not None
        extra = [cfg["target"] if cfg else "", cfg["kind"] if cfg else "", "" if not cfg else cfg["percent"],
                 "" if not cfg or cfg["delay_ms"] is None else cfg["delay_ms"], CONTROLS["workers"],
                 CONTROLS["checkout_pct"]]
        rows, stamp = [], datetime.datetime.now().isoformat(timespec="seconds")
        for s, (req, err, p95) in now.items():
            failed = window_failed(req, err, p95, slo[s])
            hist[s].append(failed)
            k, n = sum(hist[s]), len(hist[s])
            rows.append({"name": s, "c": C[s], "req": req, "err": err, "p95": p95, "slo": slo[s], "failed": failed,
                         "k": k, "n": n, "P": p_fail(k, n), "h": [int(x) for x in hist[s]]})
            if writer:
                writer.writerow([stamp, a.window, s, f"{req:.1f}", f"{err:.2f}", "" if p95 is None else f"{p95:.1f}",
                                 "" if slo[s] is None else f"{slo[s]:.1f}", int(failed),
                                 "" if faulted is None else int(faulted)] + extra)
        if logf:
            logf.flush()
        R = risk({r["name"]: r["P"] for r in rows})
        n = rows[0]["n"]
        quiet = [r["name"] for r in rows if r["req"] < MIN_REQUESTS]
        note = f"last {n} windows. The stability margin is not measured, so this never says Continue."
        if sum(r["req"] for r in rows) == 0:
            note = "no requests were measured in this window. Is traffic reaching the shop?"
        elif quiet:
            note += " Little or no traffic: " + ", ".join(quiet) + "."
        STATE["history"] = (STATE["history"] + [{"t": time.time(), "R": R, "fault": faulted}])[-120:]
        check = fault_effect(cfg, next((r for r in rows if cfg and r["name"] == cfg["target"]), None), a.window,
                             STATE["fault_since"])
        STATE.update(verdict=verdict_for(R, n), note=note, R=R, rows=rows, updated=time.time(), fault=faulted,
                     fault_check=check)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
