"""notebooks/kaggle_finetune.ipynb: geçerli yapı, derlenebilir kod, gizli / kişisel bilgi yok."""
import ast
import json
import re

import pytest

from zeytingoz import config

NB_PATH = config.ROOT / "notebooks" / "kaggle_finetune.ipynb"


@pytest.fixture(scope="module")
def nb():
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def _source(cell) -> str:
    return "".join(cell["source"])


def test_structure_and_no_outputs(nb):
    assert nb["nbformat"] == 4 and nb["metadata"]["kernelspec"]["language"] == "python"
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"} and isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None  # çalıştırılmamış, çıktı sızıntısı yok


def test_code_cells_compile_with_shell_lines(nb):
    for cell in (c for c in nb["cells"] if c["cell_type"] == "code"):
        # IPython gibi: "!komut" satırlarını (girintisi korunarak) Python ifadesine çevir
        lines = [re.sub(r"^(\s*)!.*$", r"\1pass", line) for line in _source(cell).splitlines()]
        ast.parse("\n".join(lines))


def test_no_secrets_or_personal_data(nb):
    text = json.dumps(nb, ensure_ascii=False)
    forbidden = [
        r"gh[opsu]_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}",  # GitHub token kalıpları
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}",                    # e-posta
        r"[A-Za-z]:\\\\Users", r"/home/[a-z]",                              # yerel yollar
    ]
    for pattern in forbidden:
        assert not re.search(pattern, text), pattern
    code = "\n".join(_source(c) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'UserSecretsClient().get_secret("GITHUB_TOKEN")' in code  # token yalnızca çalışma anında okunur
    for line in code.splitlines():  # token / kimlik başlığı hiçbir print'e girmez
        if "print(" in line:
            assert "_token" not in line and "_auth" not in line, line


def test_setup_instructions_present(nb):
    intro = _source(nb["cells"][0])
    for phrase in ("telefon doğrulaması", "Session options", "Internet", "Accelerator", "Add-ons → Secrets",
                   "Save & Run All", "resmî belgelerinde yazmıyor"):
        assert phrase in intro, phrase
    text = json.dumps(nb, ensure_ascii=False)
    assert "--refit-trainval" in text and "GEÇİCİ BÖLME" in text and "evaluate_holdout" in text
