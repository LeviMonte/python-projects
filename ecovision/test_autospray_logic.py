"""Stub out camera/model/pump and prove the anti-repeat interlocks work."""
import sys, types, time
from pathlib import Path

FRAMES = []          # each entry: list of (cx,cy,conf,cls) for that frame
FIRED = []           # monotonic times of each fire


# ---- fake picamera2 -------------------------------------------------------
pc = types.ModuleType("picamera2")
class FakeCam:
    def configure(self, *a, **k): pass
    def create_video_configuration(self, *a, **k): return {}
    def start(self): pass
    def stop(self): pass
    def close(self): pass
    def capture_array(self, _): return object()
pc.Picamera2 = lambda *a, **k: FakeCam()
sys.modules["picamera2"] = pc

# ---- fake ultralytics -----------------------------------------------------
ul = types.ModuleType("ultralytics")
class FakeRes:
    def __init__(self, dets): self._d = dets; self.obb = None; self.boxes = None
    def plot(self): return None
class FakeModel:
    def __init__(self, *a, **k): self.i = 0
    def predict(self, *a, **k):
        d = FRAMES[self.i] if self.i < len(FRAMES) else []
        self.i += 1
        if self.i >= len(FRAMES):
            raise KeyboardInterrupt   # end of scripted run
        return [FakeRes(d)]
ul.YOLO = FakeModel
sys.modules["ultralytics"] = ul

sys.path.insert(0, str(Path(__file__).parent))
import autospray

# detections come straight from our script instead of parsing YOLO output
autospray.extract_detections = lambda res, conf, cls: [
    d for d in res._d if d[2] >= conf and (cls is None or d[3] == cls)]

_orig_fire = autospray.Pump.fire
def spy_fire(self):
    FIRED.append(time.monotonic())
autospray.Pump.fire = spy_fire

# real sleeps would make this take minutes; compress time instead
CLOCK = {"t": 0.0}
autospray.time.monotonic = lambda: CLOCK["t"]
_real_sleep = time.sleep
autospray.time.sleep = lambda s: None


def run_case(name, frames, expect_fires, **overrides):
    global FRAMES
    FRAMES = frames + [[]]      # trailing frame triggers KeyboardInterrupt
    FIRED.clear()
    CLOCK["t"] = 0.0

    # advance the fake clock 0.5 s per frame by wrapping predict
    base_predict = FakeModel.predict
    def timed_predict(self, *a, **k):
        CLOCK["t"] += 0.5
        return base_predict(self, *a, **k)
    FakeModel.predict = timed_predict

    argv = ["--startup-grace", "0", "--confirm", "2"]
    for k, v in overrides.items():
        argv += [f"--{k.replace('_','-')}"] + ([] if v is True else [str(v)])
    args = autospray.parse_args(argv)
    args.model = __file__          # any existing path passes the exists() check

    try:
        autospray.run(args)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        FakeModel.predict = base_predict

    got = len(FIRED)
    ok = "PASS" if got == expect_fires else "FAIL"
    print(f"[{ok}] {name}: fired {got}, expected {expect_fires}")
    return got == expect_fires


BUG = [(640.0, 360.0, 0.95, 0)]
NONE = []

results = []

# 1. A bug sits in frame forever. Must fire exactly once (require-clear ON).
results.append(run_case(
    "stationary target, require-clear ON -> fires ONCE",
    [BUG] * 60, 1))

# 2. Same, but require-clear OFF: cooldown alone gates it.
#    60 frames x 0.5s = 30s of footage, 8s cooldown -> ~3-4 fires.
n = len(FIRED)
results.append(run_case(
    "stationary target, require-clear OFF -> paced by cooldown",
    [BUG] * 60, 4, no_require_clear=True))

# 3. Two distinct encounters separated by clear frames -> two fires.
results.append(run_case(
    "target, gap, target -> fires TWICE",
    [BUG] * 6 + [NONE] * 30 + [BUG] * 6, 2))

# 4. Single-frame flicker never reaches confirm=2 -> no fire.
results.append(run_case(
    "single-frame flicker -> NO fire",
    [BUG, NONE, BUG, NONE, BUG, NONE] * 5, 0))

# 5. Below-threshold detections are ignored.
# 0.15 is below the 0.40 default (was 0.42 back when the default was 0.80)
results.append(run_case(
    "low-confidence detections -> NO fire",
    [[(640.0, 360.0, 0.15, 0)]] * 40, 0))

# and the threshold itself is honoured when set explicitly
results.append(run_case(
    "conf just under an explicit --conf -> NO fire",
    [[(640.0, 360.0, 0.62, 0)]] * 40, 0, conf=0.70))

# 6. Session ceiling holds.
results.append(run_case(
    "max-sprays ceiling respected",
    ([BUG] * 4 + [NONE] * 8) * 12, 3, max_sprays=3, no_require_clear=True))


# 7. Backend selection. Regression for the 2026-09-04 bug where --model
#    defaulted to the .pt path, resolve_model returned it because it existed,
#    and the NCNN export was never picked up -- silently costing ~2-3x speed.
import tempfile
def test_resolve_model():
    ok = True
    with tempfile.TemporaryDirectory() as d:
        models = Path(d)
        pt = models / "ecovision_4class_v1.pt"
        pt.write_bytes(b"")
        ncnn = models / "ecovision_4class_v1_ncnn_model"
        orig = autospray.MODEL_PATH
        autospray.MODEL_PATH = pt
        try:
            # no NCNN dir yet -> the .pt is correct
            got = autospray.resolve_model(None)
            ok &= _chk("no NCNN export -> falls back to .pt", got == pt, got)

            # NCNN dir present -> it must win over the .pt
            ncnn.mkdir()
            got = autospray.resolve_model(None)
            ok &= _chk("NCNN export present -> preferred over .pt", got == ncnn, got)

            # explicit --model is honoured verbatim, even to force PyTorch
            got = autospray.resolve_model(str(pt))
            ok &= _chk("explicit --model .pt -> forces PyTorch", got == pt, got)
        finally:
            autospray.MODEL_PATH = orig
    return ok

def _chk(label, cond, got):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}" + ("" if cond else f" (got {got})"))
    return cond

print()
results.append(test_resolve_model())

print()
print("ALL PASS" if all(results) else "SOME FAILURES")
sys.exit(0 if all(results) else 1)
