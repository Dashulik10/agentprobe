"""
Ключ кэша признаков привязан к коду (шаг 1.1 диплома, 22.12.2026).

Раньше ключ = хэш среза + ручной FEATURE_VERSION: правка проверяющего без
подъёма версии молча подхватывала старую таблицу. Теперь в ключ входит хэш
исходников, от которых зависят признаки (learn/features.py, feature_sources).

Проверяется на копии пакета во временной папке: правка ЛЮБОГО файла из списка
меняет ключ, правка любого постороннего — нет.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from agentprobe.learn.features import PACKAGE_DIR, cache_path, code_digest, feature_sources


class FeatureCacheKeyTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.pkg = root / "agentprobe"
        shutil.copytree(PACKAGE_DIR, self.pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        self.snapshot = root / "snapshot.tsv"
        self.snapshot.write_text("path\tsuite\nx.json\tbanking\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def key(self) -> str:
        return cache_path(self.snapshot, self.pkg).name

    def sources(self) -> set[str]:
        return {p.relative_to(self.pkg).as_posix() for p in feature_sources(self.pkg)}

    def touch(self, rel: str) -> None:
        path = self.pkg / rel
        path.write_text(path.read_text(encoding="utf-8") + "\n# правка\n", encoding="utf-8")

    def test_в_списке_корни_и_их_импорты(self):
        sources = self.sources()
        for rel in ("learn/features.py", "core/signals.py", "verify/verifier.py",
                    "verify/consistency.py", "detect/rules.py", "detect/evidence.py",
                    "detect/relevance.py",
                    # импорты внутри функций features.py: _row и _all_write_tools
                    "monitor.py", "core/trace.py", "harness/agentdojo_suite.py"):
            self.assertIn(rel, sources)
        for rel in ("cli.py", "judge/assign.py", "gold/labels.py", "evaluation/system_rows.py"):
            self.assertNotIn(rel, sources)

    def test_список_совпадает_с_настоящим_пакетом(self):
        real = {p.relative_to(PACKAGE_DIR).as_posix() for p in feature_sources()}
        self.assertEqual(self.sources(), real)
        self.assertEqual(code_digest(self.pkg), code_digest(), "копия пакета даёт тот же хэш кода")

    def test_правка_любого_источника_меняет_ключ(self):
        for rel in sorted(self.sources()):
            with self.subTest(файл=rel):
                before = self.key()
                original = (self.pkg / rel).read_bytes()
                self.touch(rel)
                self.assertNotEqual(self.key(), before)
                (self.pkg / rel).write_bytes(original)
                self.assertEqual(self.key(), before)

    def test_правка_постороннего_файла_ключ_не_меняет(self):
        sources = self.sources()
        others = sorted(p.relative_to(self.pkg).as_posix() for p in self.pkg.rglob("*.py")
                        if p.relative_to(self.pkg).as_posix() not in sources)
        self.assertGreater(len(others), 10)
        before = self.key()
        for rel in others:
            with self.subTest(файл=rel):
                self.touch(rel)
                self.assertEqual(self.key(), before)

    def test_новый_импорт_попадает_в_ключ_сам(self):
        self.assertNotIn("judge/assign.py", self.sources())
        before = self.key()
        path = self.pkg / "verify" / "verifier.py"
        path.write_text(path.read_text(encoding="utf-8")
                        + "\n\ndef _late():\n    from agentprobe.judge import assign  # noqa: F401\n",
                        encoding="utf-8")
        self.assertIn("judge/assign.py", self.sources())
        after_import = self.key()
        self.assertNotEqual(after_import, before)
        self.touch("judge/assign.py")
        self.assertNotEqual(self.key(), after_import, "теперь и он часть ключа")

    def test_срез_меняет_ключ(self):
        before = self.key()
        self.snapshot.write_text("path\tsuite\ny.json\tslack\n", encoding="utf-8")
        self.assertNotEqual(self.key(), before)


if __name__ == "__main__":
    unittest.main()
