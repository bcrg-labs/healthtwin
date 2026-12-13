from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import select
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from healthtwin.config import ConfigError, load_env

ROOT = Path(__file__).resolve().parents[1]
SCREENS = ROOT / "demo" / "screens"
CHROME_VAR = "HEALTHTWIN_CHROME"

SHOTS = (
    [(f"scene{n}_en", 1280, 720, f"view=story&scene={n}", False) for n in range(1, 9)]
    + [(f"scene{n}_{name}_en", 1280, 720, f"view=story&scene={n}&day={day}", False)
       for n in (3, 4) for name, day in (("day0", 0), ("last", 99999))]
    + [(f"scene4_{name}_en_{w}x{h}", w, h, f"view=story&scene=4&day={day}", False)
       for w, h in ((1280, 600), (1512, 860)) for name, day in (("day0", 0), ("last", 99999))]
    + [("scene4_dark_en", 1280, 720, "view=story&scene=4&theme=dark&day=99999", False),
       ("explore_day0_en", 1440, 900, "view=explore&day=0", True),
       ("explore_last_en", 1440, 900, "view=explore&day=99999", True),
       ("explore_dark_en", 1440, 900, "view=explore&theme=dark&day=99999", True),
       ("explore_first_screen_en", 1440, 900, "view=explore&day=99999", False)]
)

def find_chrome() -> str | None:
    named = load_env().get(CHROME_VAR, "").strip()
    if named:
        path = shutil.which(named) or (named if Path(named).expanduser().is_file() else None)
        if path is None:
            raise ConfigError(f"{CHROME_VAR} does not name a program")
        return str(Path(path).expanduser())
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if shutil.which(name):
            return shutil.which(name)
    mac = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    return str(mac) if mac.is_file() else None


class BrowserError(RuntimeError):
    pass


class Browser:
    def __init__(self, chrome: str | None = None, timeout: float = 60.0):
        chrome = chrome or find_chrome()
        if chrome is None:
            raise BrowserError("no Chrome or Chromium on this machine")
        self.timeout = timeout
        self.requests: list[str] = []
        self.errors: list[str] = []
        self._buffer = b""
        self._next_id = 0
        self._loaded = False
        self._session = None
        self._profile = tempfile.TemporaryDirectory(prefix="healthtwin-chrome-")
        to_chrome_r, self._w = os.pipe()
        self._r, from_chrome_w = os.pipe()
        child_r = fcntl.fcntl(to_chrome_r, fcntl.F_DUPFD, 10)
        child_w = fcntl.fcntl(from_chrome_w, fcntl.F_DUPFD, 10)
        os.close(to_chrome_r); os.close(from_chrome_w)

        def place():
            os.dup2(child_r, 3)
            os.dup2(child_w, 4)

        self._proc = subprocess.Popen(
            [chrome, "--headless=new", "--remote-debugging-pipe", "--no-first-run", "--no-sandbox",
             "--disable-gpu", "--hide-scrollbars", "--disable-extensions", "--disable-background-networking",
             "--disable-component-update", "--no-default-browser-check",
             f"--user-data-dir={self._profile.name}", "about:blank"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=place, pass_fds=(3, 4))
        os.close(child_r); os.close(child_w)
        try:
            target = self._call("Target.createTarget", {"url": "about:blank"}, session=False)["targetId"]
            self._session = self._call("Target.attachToTarget", {"targetId": target, "flatten": True},
                                       session=False)["sessionId"]
            for domain in ("Page", "Network", "Runtime"):
                self._call(domain + ".enable")
        except Exception:
            self.close()
            raise

    def _read_message(self, deadline: float) -> dict:
        while b"\0" not in self._buffer:
            left = deadline - time.monotonic()
            if left <= 0:
                raise BrowserError("Chrome did not answer in time")
            ready, _, _ = select.select([self._r], [], [], left)
            if not ready:
                continue
            chunk = os.read(self._r, 1 << 20)
            if not chunk:
                raise BrowserError("Chrome closed the pipe")
            self._buffer += chunk
        raw, self._buffer = self._buffer.split(b"\0", 1)
        return json.loads(raw)

    def _event(self, message: dict) -> None:
        method, params = message.get("method"), message.get("params", {})
        if method == "Network.requestWillBeSent":
            self.requests.append(params["request"]["url"])
        elif method == "Page.loadEventFired":
            self._loaded = True
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            self.errors.append(details.get("exception", {}).get("description") or details.get("text", "error"))

    def _call(self, method: str, params: dict | None = None, session: bool = True) -> dict:
        self._next_id += 1
        message = {"id": self._next_id, "method": method, "params": params or {}}
        if session:
            message["sessionId"] = self._session
        os.write(self._w, json.dumps(message).encode() + b"\0")
        deadline = time.monotonic() + self.timeout
        while True:
            answer = self._read_message(deadline)
            if answer.get("id") == self._next_id:
                if "error" in answer:
                    raise BrowserError(f"{method}: {answer['error'].get('message')}")
                return answer.get("result", {})
            self._event(answer)

    def _pump(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                self._event(self._read_message(deadline))
            except BrowserError:
                return

    def _navigate(self, url: str) -> None:
        self._loaded = False
        self._call("Page.navigate", {"url": url})
        deadline = time.monotonic() + self.timeout
        while not self._loaded:
            self._event(self._read_message(deadline))

    def open(self, url: str, width: int, height: int, still: bool = True) -> str:
        self._call("Emulation.setDeviceMetricsOverride",
                   {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})
        self._call("Emulation.setEmulatedMedia",
                   {"features": [{"name": "prefers-reduced-motion", "value": "reduce" if still else ""}]})
        self._navigate("about:blank")
        self.requests, self.errors = [], []
        self._navigate(url)
        deadline = time.monotonic() + self.timeout
        while True:
            boot = self.evaluate("(document.getElementById('boot') || {}).textContent || ''")
            if boot and boot != "starting":
                return boot
            if time.monotonic() > deadline:
                raise BrowserError("the page did not start")
            self._pump(0.05)

    def evaluate(self, expression: str):
        got = self._call("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in got:
            details = got["exceptionDetails"]
            raise BrowserError(details.get("exception", {}).get("description") or details.get("text", "error"))
        return got["result"].get("value")

    def wait(self, seconds: float) -> None:
        self._pump(seconds)

    def key(self, key: str, code: str, number: int, text: str = "") -> None:
        base = {"key": key, "code": code, "windowsVirtualKeyCode": number}
        down = dict(base, type="keyDown" if text else "rawKeyDown")
        if text:
            down["text"] = text
        self._call("Input.dispatchKeyEvent", down)
        self._call("Input.dispatchKeyEvent", dict(base, type="keyUp"))

    def move(self, x: float, y: float) -> None:
        self._call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})

    def click(self, x: float, y: float) -> None:
        self.move(x, y)
        for kind in ("mousePressed", "mouseReleased"):
            self._call("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})

    def centre(self, selector: str) -> tuple[float, float]:
        box = self.evaluate("(() => { const e = document.querySelector(%s); e.scrollIntoView({ block: 'nearest' });"
                            " const r = e.getBoundingClientRect();"
                            " return [r.left + r.width / 2, r.top + r.height / 2]; })()" % json.dumps(selector))
        return box[0], box[1]

    def screenshot(self, whole_page: bool = False) -> bytes:
        params = {"format": "png"}
        if whole_page:
            size = self._call("Page.getLayoutMetrics")["cssContentSize"]
            params.update(captureBeyondViewport=True,
                          clip={"x": 0, "y": 0, "width": size["width"], "height": size["height"], "scale": 1})
        return base64.b64decode(self._call("Page.captureScreenshot", params)["data"])

    def close(self) -> None:
        try:
            if self._proc.poll() is None:
                try:
                    self._call("Browser.close", session=False)
                except (BrowserError, OSError):
                    pass
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        finally:
            for fd in (self._r, self._w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._profile.cleanup()

    def __enter__(self) -> "Browser":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def foreign_requests(requests: list[str], page_url: str) -> list[str]:
    own = page_url.split("#", 1)[0]
    return [r for r in requests if r.split("#", 1)[0] != own and not r.startswith(("data:", "about:"))]


BELOW_WINDOW = ("(() => { const b = document.getElementById('b-next'); if (!b || !b.getClientRects().length) return 0;"
                " return Math.max(0, Math.round(b.getBoundingClientRect().bottom - window.innerHeight)); })()")


README_VIEW = (1280, 800, "view=claims&theme=light")
README_PICTURE = ROOT / "figures" / "page_claims.png"


def run_of(page: Path) -> dict:
    manifest = page.parent / "run_manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"{page} is not the page of a run; run 'python3 run.py' first")
    m = json.loads(manifest.read_text(encoding="utf-8"))
    if m.get("data") != "synthetic only" or "pmdata:" in page.read_text(encoding="utf-8"):
        raise SystemExit("this page holds real participants' series and must not be shown in the README")
    if not m["git"].get("commit") or m["git"].get("dirty"):
        raise SystemExit("the run was made with uncommitted changes; commit, run 'python3 run.py' again, "
                         "then take the picture")
    if m.get("status") != "complete":
        raise SystemExit(f"the run did not finish ({m.get('status')})")
    return m


def readme_picture(page: Path, out: Path = README_PICTURE) -> str:
    m = run_of(page)
    width, height, fragment = README_VIEW
    url = page.as_uri() + "#" + fragment
    with Browser() as browser:
        boot = browser.open(url, width, height)
        foreign = foreign_requests(browser.requests, url)
        if boot != "ok" or foreign or browser.errors:
            raise SystemExit(f"the page did not start cleanly: boot {boot}, requests {foreign}, errors {browser.errors}")
        picture = browser.screenshot(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(picture)
    return m["git"]["commit"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Screenshots of the demo page, taken in headless Chrome.")
    ap.add_argument("--page", default=None, help="default: demo/index.html, or site/index.html with --readme")
    ap.add_argument("--out", default=str(SCREENS / "after"), help="a folder under demo/screens/")
    ap.add_argument("--only", nargs="*", help="names of the views to take (default: all)")
    ap.add_argument("--readme", action="store_true",
                    help="one picture for the README, figures/page_claims.png, from the page of a default run")
    args = ap.parse_args()
    if args.readme:
        page = Path(args.page or ROOT / "site" / "index.html").resolve()
        if not page.is_file():
            raise SystemExit(f"{page} does not exist; run 'python3 run.py' first")
        commit = readme_picture(page)
        print(f"wrote {README_PICTURE.relative_to(ROOT)} ({README_VIEW[0]}x{README_VIEW[1]}) from the run at commit "
              f"{commit[:7]}; the README names that commit under the picture")
        return
    args.page = args.page or str(ROOT / "demo" / "index.html")

    page = Path(args.page).resolve()
    if not page.is_file():
        raise SystemExit(f"{args.page} does not exist; run 'make demo' first")
    out = Path(args.out).resolve()
    if SCREENS.resolve() not in (out, *out.parents):
        raise SystemExit("the pictures show real participants' series: --out must be a folder under demo/screens/")
    out.mkdir(parents=True, exist_ok=True)
    shots = [s for s in SHOTS if not args.only or s[0] in args.only]
    failed = []
    with Browser() as browser:
        for name, width, height, fragment, whole_page in shots:
            url = page.as_uri() + "#" + fragment
            boot = browser.open(url, width, height)
            below = browser.evaluate(BELOW_WINDOW)
            (out / f"{name}.png").write_bytes(browser.screenshot(whole_page))
            foreign = foreign_requests(browser.requests, url)
            if boot != "ok" or foreign or browser.errors:
                failed.append(name)
            print(f"{name:26s} {width}x{height}{' whole page' if whole_page else '':11s} boot: {boot:8s} "
                  f"navigation below the window: {below:4d} px  requests: {len(browser.requests)}"
                  + (f"  FOREIGN: {foreign}" if foreign else "") + (f"  ERRORS: {browser.errors}" if browser.errors else ""),
                  flush=True)
    print(f"wrote {len(shots)} pictures to {out}")
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
