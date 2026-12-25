"""A fresh clone has no database.db. The app has to create it, and sign-up has to work."""
import pickle
import shutil
import sqlite3
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
HEAVY = ("torch", "torchvision", "numpy", "pandas", "requests", "PIL", "config", "utils", "utils.model", "utils.fertilizer", "utils.disease")


def start_copy(folder, monkeypatch):
    """Start a copy of the app in an empty folder; the models are replaced, they are not needed here."""
    shutil.copy(ROOT / "app.py", folder)
    shutil.copytree(ROOT / "templates", folder / "templates")
    shutil.copytree(ROOT / "static", folder / "static")
    (folder / "models").mkdir()
    (folder / "models" / "RandomForest.pkl").write_bytes(pickle.dumps(None))
    monkeypatch.chdir(folder)
    monkeypatch.syspath_prepend(str(folder))
    for name in HEAVY:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock())
    monkeypatch.delitem(sys.modules, "app", raising=False)
    import app

    return app


def test_sign_up_works_without_a_shipped_database(tmp_path, monkeypatch):
    module = start_copy(tmp_path, monkeypatch)
    module.app.config["WTF_CSRF_ENABLED"] = False
    answer = module.app.test_client().post("/signup", data={"username": "farmer", "password": "secret-1"})
    assert answer.status_code == 302
    files = list(tmp_path.rglob("database.db"))
    assert len(files) == 1
    with sqlite3.connect(files[0]) as base:
        assert base.execute('select username from "user"').fetchall() == [("farmer",)]
        assert base.execute("select count(*) from contact_us").fetchone() == (0,)
