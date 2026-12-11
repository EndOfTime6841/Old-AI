"""Smoke tests for command port and graph structure."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from v2.vocabboot import DATA, VOCAB, bootstrap
from v2.network import AssociativeNetwork
from v2.commands import CommandEngine
from v2 import legacy_commands as legacy
from v2.brain_boot import SynapseStore, SYNAPSES

class DummyTalk:
    enabled = False
    interval = 30
    def start(self): self.enabled = True
    def stop(self):
        self.enabled = False
        return "Self-talk stopped."
    def set_interval(self, value):
        value = int(value)
        if not 8 <= value <= 30:
            raise ValueError("Self-talk interval must be between 8 and 30 seconds.")
        self.interval = value
        return value

class CommandPortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(DATA, ignore_errors=True)
        bootstrap()

    def setUp(self):
        self.engine = CommandEngine(DummyTalk())

    def tearDown(self):
        self.engine.stop_auto_goals()

    def test_seed_graph_and_neuron_schema(self):
        net = AssociativeNetwork()
        self.assertGreater(net.stats()["words"], 50)
        self.assertGreater(net.stats()["directed_connections"], 20)
        found = net.find_word("whale")
        self.assertIsNotNone(found)
        _, whale = found
        self.assertEqual(set(("id", "name", "entry", "exit")) - set(whale), set())
        self.assertIn("mammal", [net._find_id(int(i))[0] for i in whale["exit"]])
        _, mammal = net.find_word("mammal")
        whale_id = str(whale["id"])
        self.assertIn(whale_id, mammal["entry"])
        self.assertAlmostEqual(mammal["entry"][whale_id], whale["exit"][str(mammal["id"])])

    def test_json_synapse_brain_schema_and_picker(self):
        store=SynapseStore()
        general=json.loads((SYNAPSES/"general_words.json").read_text(encoding="utf-8"))
        self.assertIn("because",general["nodes"])
        self.assertEqual(general["nodes"]["because"]["relationship"],"causal_linker")
        self.assertNotIn("entry",general["nodes"]["because"])
        whale_file=SYNAPSES/"science"/"biology"/"marine_mammals"/"whales.json"
        whale_data=json.loads(whale_file.read_text(encoding="utf-8"))
        whale=whale_data["nodes"]["whale"]
        self.assertIsInstance(whale["exit"],list)
        self.assertTrue(any(x["word"]=="mammal" and x["weight"]>=10 for x in whale["exit"]))
        self.assertEqual(whale["topic"],"science/biology/marine_mammals/whales")
        picked=store.pick(["whale"],max_nodes=20,max_depth=3)
        self.assertIn("mammal",[x["word"] for x in picked["nodes"]])
        updated=json.loads(whale_file.read_text(encoding="utf-8"))["nodes"]["whale"]
        self.assertGreater(updated["activations"],0)

    def test_bootstrap_is_safe_under_concurrent_calls(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            results=list(pool.map(lambda _: bootstrap(), range(12)))
        self.assertEqual(len(results),12)
        payload=json.loads((VOCAB/"vocabulary_conversations"/"nodes.json").read_text(encoding="utf-8"))
        self.assertIn("whale",payload["nodes"])

    def test_learn_wiki_without_topic_shows_usage(self):
        self.assertIn("Usage: learn wiki TOPIC",self.engine.dispatch("/learn wiki"))

    def test_brain_routes_questions_and_calculations(self):
        self.assertEqual(self.engine.dispatch("2+3*4"),"14")
        answer=self.engine.dispatch("whale")
        self.assertIn("Synapse associations found",answer)
        self.assertIn("[thought]",answer)
        self.assertIn("outgoing_synapses",self.engine.dispatch("/brain"))

    def test_legacy_node_schema_migrates_without_losing_edges(self):
        branch = "vocabulary_conversations/migration_test"
        folder = VOCAB / branch
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "nodes.json").write_text(json.dumps({"nodes": {
            "alpha": {"id": 90001, "word": "alpha", "incoming": [], "outgoing": [90002], "weights": {"90002": 0.83}},
            "beta": {"id": 90002, "word": "beta", "incoming": [90001], "outgoing": [], "weights": {}},
        }}), encoding="utf-8")
        net = AssociativeNetwork()
        nodes = net._load_nodes(branch)
        self.assertEqual(nodes["alpha"]["exit"]["90002"], 0.83)
        self.assertEqual(nodes["beta"]["entry"]["90001"], 0.83)
        self.assertEqual(nodes["alpha"]["name"], "alpha")

    def test_connect_writes_matching_entry_and_exit_weights(self):
        net = AssociativeNetwork()
        net.connect("test-source", "test-target", "vocabulary_conversations", weight=0.62)
        _, source = net.find_word("test-source")
        _, target = net.find_word("test-target")
        self.assertEqual(source["exit"][str(target["id"])], 0.62)
        self.assertEqual(target["entry"][str(source["id"])], 0.62)

    def test_all_70_curriculum_templates_generate_and_pass(self):
        self.assertEqual(len(legacy.GOAL_CURRICULUM), 70)
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "exercise.py"
            for item in legacy.GOAL_CURRICULUM:
                source = legacy._generate_python(item["prompt"])
                self.assertIsNotNone(source, item["prompt"])
                tree = ast.parse(source)
                names = {type(node).__name__ for node in ast.walk(tree)}
                self.assertFalse(set(item["required_ast"]) - names, item["prompt"])
                script.write_text(source, encoding="utf-8")
                result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=3)
                self.assertEqual(result.returncode, 0, item["prompt"] + result.stderr)
                self.assertEqual(result.stdout, item["expected"], item["prompt"])

    def test_make_generates_and_runs_bounded_code(self):
        result = self.engine.dispatch("/make print the text '079 test' once")
        self.assertIn("MAKE COMPLETE", result)
        self.assertIn("079 test", result)
        self.assertTrue((DATA / "lab" / "079_make.py").is_file())

    def test_update_command_calls_safe_updater(self):
        from unittest.mock import patch
        with patch("v2.updater.update_all", return_value="Updated 2 file(s).") as update:
            self.assertEqual(self.engine.dispatch("/update"), "Updated 2 file(s).")
            update.assert_called_once_with()

    def test_self_talk_preference_persists(self):
        self.assertIn("enabled (saved)", self.engine.dispatch("self talk on"))
        saved = json.loads((DATA / "config.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["self_talk_enabled"])
        self.assertIn("Preference saved", self.engine.dispatch("self talk off"))
        saved = json.loads((DATA / "config.json").read_text(encoding="utf-8"))
        self.assertFalse(saved["self_talk_enabled"])
        self.assertIn("saved", self.engine.dispatch("self talk interval 12"))
        saved = json.loads((DATA / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["self_talk_interval"], 12)

    def test_goal_queue_and_auto_goal_controls(self):
        added = self.engine.dispatch("goal add verify command port")
        self.assertIn("Goal added", added)
        self.assertIn("verify command port", self.engine.dispatch("goal next"))
        self.assertIn("Goal marked done", self.engine.dispatch("goal done 1"))
        self.assertIn("level 1/7", self.engine.dispatch("auto goal status"))
        self.assertIn("enabled", self.engine.dispatch("auto goal on"))
        self.assertIn("disabled", self.engine.dispatch("auto goal off"))

    def test_lab_candidate_and_backup_commands(self):
        lab = DATA / "lab"
        lab.mkdir(parents=True, exist_ok=True)
        candidate = lab / "079_candidate.py"
        candidate.write_text("print('candidate')\n", encoding="utf-8")
        result = self.engine.dispatch("candidate test")
        self.assertIn("PASSED", result)
        digest = json.loads((lab / "candidate_test.json").read_text())["sha256"]
        promoted = self.engine.dispatch("candidate upgrade confirm " + digest)
        self.assertIn("archived", promoted)
        self.assertTrue((DATA / "releases" / ("candidate-" + digest[:12] + ".py")).is_file())
        self.assertIn("backup created", self.engine.dispatch("self backup").lower())

    def test_confirmed_restore_and_self_inspection(self):
        target = DATA / "restore-check.txt"
        target.write_text("original", encoding="utf-8")
        self.assertIn("backup created", self.engine.dispatch("self backup").lower())
        backups = sorted((DATA / "backups").glob("*.zip"))
        self.assertTrue(backups)
        target.write_text("changed", encoding="utf-8")
        restored = self.engine.dispatch("self restore confirm " + backups[-1].name)
        self.assertIn("Data restored", restored)
        self.assertEqual(target.read_text(encoding="utf-8"), "original")
        self.assertIn("syntax OK", self.engine.dispatch("self test"))

    def test_lab_patch_and_confined_shell(self):
        lab = DATA / "lab"
        lab.mkdir(parents=True, exist_ok=True)
        (lab / "sample.txt").write_text("before after", encoding="utf-8")
        result = self.engine.dispatch("self patch sample.txt | before | after")
        self.assertIn("Patch applied", result)
        self.assertEqual((lab / "sample.txt").read_text(), "after after")
        self.assertIn(str(DATA), self.engine.dispatch("shell pwd"))
        self.assertIn("sample.txt", self.engine.dispatch("shell ls lab"))
        self.assertIn("File copied", self.engine.dispatch("shell copy lab/sample.txt lab/copy.txt"))
        self.assertIn("File deleted", self.engine.dispatch("shell delete lab/copy.txt"))
        self.assertIn("Unsupported shell operation", self.engine.dispatch("shell python -c 'print(1)'"))

    def test_command_families_have_real_handlers(self):
        self.assertIn("learn TOPIC", self.engine.dispatch("/help"))
        self.assertIn("Self-talk stopped", self.engine.dispatch("/stop"))
        self.assertIn("Vocabulary corpus", self.engine.dispatch("vocab"))
        self.assertIn("Added vocabulary", self.engine.dispatch("vocab add marine mammal science"))
        self.assertIn("Training pair saved", self.engine.dispatch("teach What is 079? | A graph-based experiment."))
        self.assertIn("Correction learned", self.engine.dispatch("correct A modular graph-based experiment."))
        self.assertIn("Recorded feedback", self.engine.dispatch("reward +1"))
        self.assertEqual(self.engine.dispatch("pyvoc paste"), "__PASTE_PYVOC__")
        self.assertIn("Stored", legacy._pyvoc_add("def sample():\n    return 1"))
        self.assertIn("Trusted-source list", self.engine.dispatch("source"))
        self.assertIn("Command patterns", self.engine.dispatch("syntax"))
        self.assertIn("Action log", self.engine.dispatch("log") if self.engine.dispatch("log").startswith("Action log") else self.engine.dispatch("self log"))
        self.assertIn("No recent history", self.engine.dispatch("history"))
        self.assertIn("cleared", self.engine.dispatch("clear history"))
        self.assertIn("Active branch", self.engine.dispatch("context"))
        self.assertIn("Stored knowledge", self.engine.dispatch("knowledge"))
        self.assertIn("Auto learning ON", self.engine.dispatch("auto on"))
        self.assertIn("Auto learning OFF", self.engine.dispatch("auto off"))
        self.assertIn("Direct mode", self.engine.dispatch("direct on"))
        self.assertIn("Auto-edit preference", self.engine.dispatch("auto edit on"))
        self.assertIn("Lab", self.engine.dispatch("lab inspect"))
        self.assertIn('"graph"', self.engine.dispatch("self status"))
        self.assertIn("Unknown command", self.engine.dispatch("/not-a-command"))
        self.assertIn("Use evolve [1..100]", self.engine.dispatch("/evolve 0"))
        self.assertIn("between 8 and 30", self.engine.dispatch("self talk interval 7"))
        self.assertIn("8 seconds", self.engine.dispatch("self talk interval 8"))

if __name__ == "__main__":
    unittest.main()
