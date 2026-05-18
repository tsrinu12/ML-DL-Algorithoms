"""Boot-smoke each service's FastAPI app.

Verifies:
  - The app module imports cleanly
  - The FastAPI `app` object exists
  - Routes are registered
  - /health returns 200

Does NOT trigger any heavy model loading — every service is supposed to
keep model loading behind lazy getters. If a service breaks this rule
the boot will be slow or fail with a missing-dep error.
"""

import importlib
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SERVICES = [
    ("recommendation", "services/recommendation"),
    ("video-understanding", "services/video-understanding"),
    ("semantic-search", "services/semantic-search"),
    ("engagement", "services/engagement"),
    ("transparency", "services/transparency"),
]


def _reset_app_modules():
    """Clear out any `app.*` modules so the next service imports fresh."""
    for mod in list(sys.modules):
        if mod == "app" or mod.startswith("app."):
            del sys.modules[mod]


def boot_one(name: str, rel_path: str) -> tuple[bool, str]:
    abs_path = os.path.join(ROOT, rel_path)
    sys.path.insert(0, abs_path)
    try:
        _reset_app_modules()
        try:
            mod = importlib.import_module("app.main")
        except Exception as e:
            return False, f"import error: {e!r}"

        if not hasattr(mod, "app"):
            return False, "no `app` attribute on app.main"

        app_obj = mod.app
        routes = [r.path for r in app_obj.routes if hasattr(r, "path")]
        if "/health" not in routes:
            return False, f"no /health route; routes={routes}"

        # TestClient hits the app in-process
        try:
            from fastapi.testclient import TestClient
        except Exception as e:
            return False, f"TestClient import failed: {e!r}"

        client = TestClient(app_obj)
        r = client.get("/health")
        if r.status_code != 200:
            return False, f"/health returned {r.status_code}: {r.text}"
        body = r.json()
        if body.get("status") != "ok":
            return False, f"/health body: {body}"

        return True, f"routes={len(routes)} health={body}"
    finally:
        if abs_path in sys.path:
            sys.path.remove(abs_path)


def main():
    failures = []
    for name, path in SERVICES:
        ok, info = boot_one(name, path)
        prefix = "OK  " if ok else "FAIL"
        print(f"{prefix} {name:25s} {info}")
        if not ok:
            failures.append((name, info))
    print()
    if failures:
        print(f"{len(failures)} of {len(SERVICES)} service(s) failed to boot")
        sys.exit(1)
    print(f"All {len(SERVICES)} services booted cleanly and /health works.")


if __name__ == "__main__":
    main()
