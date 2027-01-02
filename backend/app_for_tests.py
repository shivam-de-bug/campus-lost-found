"""Loads the backend from a temporary copy, so tests never touch local data. The AI matcher
is replaced by a stub, so torch is not needed."""
import glob
import os
import shutil
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))


class WholeApp(types.ModuleType):
    """main, core and the routers as one, so that a test reads or replaces a name without knowing its file."""
    def _parts(self):
        names = ["core"] + sorted(n for n in sys.modules if n.startswith("routers."))
        return [vars(sys.modules[n]) for n in names if n in sys.modules]

    def __getattr__(self, name):
        for part in self._parts():
            if name in part:
                return part[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for part in self._parts():
            if name in part:
                part[name] = value


class StubMatcher:
    def __init__(self):
        self.lock = threading.RLock()
        self.metadata = []
        self.index = types.SimpleNamespace(ntotal=0)

    def rebuild_index(self, _base):
        self.index.ntotal = len(self.metadata)

    def matches_items(self):
        return self.index.ntotal == len(self.metadata)

    def remove_vectors(self, _filenames):
        pass

    def remove_items(self, filenames):
        self.metadata = [i for i in self.metadata if i["filename"] not in filenames]
        self.index.ntotal = len(self.metadata)

    def load(self, **_):
        pass

    save = load

    def add_found_item(self, path, location, contact, description, category, **_):
        name = os.path.basename(path) if path else f"text_{len(self.metadata)}"
        self.metadata.append({"filename": name, "location": location, "contact": contact, "description": description, "category": category})
        self.index.ntotal += 1

    def score_pair(self, *_a, **_k):
        return 0.0

    def hybrid_search(self, **_):
        return [{k: v for k, v in i.items() if k != "hidden_detail"} for i in self.metadata if i["status"] == "held"]


def load_app(root):
    backend = root / "backend"
    backend.mkdir()
    for f in glob.glob(os.path.join(HERE, "*.py")):
        shutil.copy(f, backend)
        sys.modules.pop(os.path.basename(f)[:-3], None)
    shutil.copytree(os.path.join(HERE, "routers"), backend / "routers", ignore=shutil.ignore_patterns("__pycache__"))
    for name in [n for n in sys.modules if n.split(".")[0] == "routers"]:
        del sys.modules[name]
    for var in ("HF_TOKEN", "DATASET_ID", "SPACE_ID", "JWT_SECRET_KEY", "TELEGRAM_BOT_TOKEN", "GEMINI_API_KEY", "SMTP_USER", "SMTP_PASS", "RESEND_API_KEY", "EMAIL_RELAY_URL"):
        os.environ.pop(var, None)
    os.environ["SEED_DEMO_USERS"] = "true"
    sys.modules["matcher_siglip"] = types.SimpleNamespace(LostAndFoundMatcher=StubMatcher)
    sys.modules.setdefault("qrcode", types.ModuleType("qrcode"))
    sys.path.insert(0, str(backend))
    import main as app_main

    app_main.__class__ = WholeApp
    assert app_main.BASE_DIR == str(backend)
    app_main.notifier.run_later = app_main.notifier.email_later = lambda job, *args: job(*args)
    return app_main


def auth(main, email, role="student"):
    """Header for a signed-in user; the account is created, or given this role, if needed."""
    with main.db.get_connection() as conn:
        conn.execute(
            "INSERT INTO users (name, email, password_hash, salt, role, roll_number, created_at) VALUES (?, ?, '', '', ?, 'N/A', 1) "
            "ON CONFLICT(email) DO UPDATE SET role = excluded.role",
            (email, email, role),
        )
    return {"Authorization": "Bearer " + main.generate_token({"email": email, "role": role, "name": email})}
