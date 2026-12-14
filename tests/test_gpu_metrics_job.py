"""Tests for GPU metrics in the EIDF MoE job (template.py, templates/template.yaml).

Needs PyYAML (run with the project's virtualenv, as for test_generate_pipeline).
The last tests run the generated job's GPU metrics steps for real, against the
mock backend and a local copy of the package in place of GitHub, so they need
no GPU and no network.
"""

import json
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import yaml

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import template  # noqa: E402

ON = {"gpu_metrics": {"enabled": True, "interval_s": 1, "idle_baseline_seconds": 30,
                      "loaded_baseline_seconds": 30, "host": True}}


def generated_scripts(tmp):
    """The embedded job script of every job generated from the MoE smoke tests."""
    subprocess.run([sys.executable, "generate.py",
                    "--csv_file=../experiments/moe-smoke-tests-eidf.csv", f"--target_dir={tmp}"],
                   cwd=PIPELINE_DIR, check=True, capture_output=True, timeout=300)
    out = {}
    for path in sorted(Path(tmp).glob("*.yaml")):
        job = yaml.safe_load(path.read_text())
        out[path.name] = job["spec"]["template"]["spec"]["containers"][0]["args"][0]
    return out


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(repo), "PATH": "/usr/bin:/bin:/usr/local/bin"})


def github_style_tarball(path, top="TEASBench-0123abcd"):
    """A .tar.gz laid out as GitHub's archive of a commit, holding this
    checkout's gpu_metrics package."""
    with tarfile.open(path, "w:gz") as tar:
        for f in sorted((PIPELINE_DIR / "gpu_metrics").rglob("*.py")):
            if "__pycache__" not in f.parts:
                tar.add(str(f), arcname=f"{top}/pipeline/{f.relative_to(PIPELINE_DIR)}")
    return path


def setup_block(script):
    """The GPU metrics setup of a job script: from GM_DIR= to its closing fi."""
    lines = script.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("GM_DIR="))
    end = next(i for i in range(start, len(lines)) if lines[i] == "fi")
    return "\n".join(lines[start:end + 1])


class GpuMetricsSetupTest(unittest.TestCase):

    def tearDown(self):
        template.gpu_metrics_source.cache_clear()

    def test_the_job_fetches_the_generating_commit_from_github(self):
        """Expected: with GPU metrics on, the job fetches gpu_metrics from a
        GitHub archive of the full commit it was generated from, and the
        setup stays readable: no line longer than 160 characters, and no
        embedded blob. GitHub remotes parse in ssh and https forms; others do
        not.

        Check: the setup generated in this checkout, and some remote URLs."""
        script = template.gpu_metrics_setup(ON)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PIPELINE_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
        self.assertRegex(script, rf"GM_SOURCE=https://github\.com/[^/]+/[^/]+/archive/{head}\.tar\.gz")
        self.assertLessEqual(max(len(l) for l in script.splitlines()), 160)
        self.assertEqual(template.github_repo("git@github.com:welucas2/TEASBench.git"),
                         ("welucas2", "TEASBench"))
        self.assertEqual(template.github_repo("https://github.com/TEAS-project/TEASBench"),
                         ("TEAS-project", "TEASBench"))
        self.assertIsNone(template.github_repo("https://gitlab.com/a/b.git"))

    def test_source_warns_about_what_a_job_could_not_fetch(self):
        """Expected: the source is the remote holding HEAD (origin first) at
        HEAD's full commit; HEAD on no remote branch, or uncommitted changes
        to gpu_metrics, give warnings; a repository not on GitHub gives no
        source, and the setup is then no-ops that say why.

        Check: a scratch repository, before and after a remote-tracking
        branch holds HEAD, then with gpu_metrics edited."""
        old_root = template.REPO_ROOT
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pipeline" / "gpu_metrics").mkdir(parents=True)
            (repo / "pipeline" / "gpu_metrics" / "x.py").write_text("x = 1\n")
            git(repo, "init", "-q")
            git(repo, "add", ".")
            git(repo, "commit", "-qm", "one")
            template.REPO_ROOT = repo
            try:
                url, commit, warnings = template.gpu_metrics_source()
                self.assertIsNone(url)
                self.assertTrue(any("no remote branch" in w for w in warnings))
                self.assertIn("gm_finish() { :; }", template.gpu_metrics_setup(ON))
                template.gpu_metrics_source.cache_clear()
                git(repo, "remote", "add", "origin", "git@github.com:someone/TEASBench.git")
                git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
                url, commit, warnings = template.gpu_metrics_source()
                self.assertEqual(url, f"https://github.com/someone/TEASBench/archive/{commit}.tar.gz")
                self.assertEqual(len(commit), 40)
                self.assertEqual(warnings, [])
                template.gpu_metrics_source.cache_clear()
                (repo / "pipeline" / "gpu_metrics" / "x.py").write_text("x = 2\n")
                _, _, warnings = template.gpu_metrics_source()
                self.assertTrue(any("uncommitted changes" in w for w in warnings))
            finally:
                template.REPO_ROOT = old_root

    def test_off_means_the_stage_functions_do_nothing(self):
        """Expected: with GPU metrics off (or no section) for the site, the job
        still defines gm_mark, gm_idle_baseline, gm_loaded_baseline, gm_finish and
        gm_hardware_metrics, as no-ops, and starts
        no sampler.

        Check: the setup for a site without the section."""
        script = template.gpu_metrics_setup({})
        for fn in ("gm_mark() { :; }", "gm_idle_baseline() { :; }", "gm_loaded_baseline() { :; }",
                   "gm_finish() { :; }", "gm_hardware_metrics() { :; }"):
            self.assertIn(fn, script)
        self.assertNotIn("python3 -m gpu_metrics", script)

    def test_settings_choose_interval_idle_and_host(self):
        """Expected: the site's interval is passed to the samplers; with the
        host off there is no host sampler; with no idle time there is no
        idle stage and no idle-stage option (nor a ready one, which needs
        it); with no ready time there is no ready stage or option. The summary
        is told where the code came from and the node.

        Check: the setup with host off and idle_baseline_seconds 0; with
        loaded_baseline_seconds 0; and with everything on."""
        script = template.gpu_metrics_setup(
            {"gpu_metrics": {"enabled": True, "interval_s": 2, "idle_baseline_seconds": 0, "host": False}})
        self.assertIn("--interval 2.0", script)
        self.assertNotIn("--backend host", script)
        self.assertIn("gm_idle_baseline() { :; }", script)
        self.assertNotIn("--idle-baseline-stage", script)
        self.assertNotIn("--loaded-baseline-stage", script)
        full = template.gpu_metrics_setup(ON)
        self.assertIn("--backend host", full)
        self.assertIn("gm_idle_baseline() { gm_mark idle_baseline; sleep 30; }", full)
        self.assertIn("gm_loaded_baseline() { gm_mark loaded_baseline_$1; sleep 30; }", full)
        self.assertIn("--idle-baseline-stage idle_baseline \\", full)
        self.assertIn("--loaded-baseline-stage loaded_baseline_before "
                      "--other-baseline-stage loaded_baseline_after \\", full)
        self.assertNotIn("--active-stage", full)  # no active period since v2
        self.assertIn('--source "$GM_SOURCE" --node "${k8s_node_name:-}"', full)
        self.assertIn('--timeline "$RUN_DIR/gpu_power_timeline.csv" --timeline-step 5', full)
        fast = template.gpu_metrics_setup({"gpu_metrics": {**ON["gpu_metrics"], "timeline_s": 2.5}})
        self.assertIn("--timeline-step 2.5", fast)
        no_ready = template.gpu_metrics_setup(
            {"gpu_metrics": {**ON["gpu_metrics"], "loaded_baseline_seconds": 0}})
        self.assertIn("gm_loaded_baseline() { :; }", no_ready)
        self.assertIn("--idle-baseline-stage idle_baseline", no_ready)
        self.assertNotIn("--loaded-baseline-stage", no_ready)


class GpuMetricsJobTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.scripts = generated_scripts(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_stages_are_marked_in_order_around_the_benchmark(self):
        """Expected: every MoE job starts the samplers right after its log is
        set up, then marks environment_setup, idle_baseline, model_loading,
        loaded_baseline_before, benchmark, loaded_baseline_after (whether or not
        the client succeeded) and server_shutdown, and finishes, stopping the samplers
        and summarising, after the server stops and before the results are
        gathered, whether or not the server came up.

        Check: the order of those steps in every generated script."""
        self.assertTrue(self.scripts)
        for name, script in self.scripts.items():
            order = [script.index(s) for s in (
                "exec &> $RUN_DIR/stdout_stderr.log", "GM_DIR=", "gm_mark environment_setup",
                "gm_idle_baseline\n", "gm_mark model_loading", "Server is ready!",
                "gm_loaded_baseline before\n", "gm_mark benchmark", "Client crashed",
                "gm_loaded_baseline after", "gm_mark server_shutdown",
                "kill $SERVER_PID",
                "\ngm_finish\n", "# Saving results #")]
            self.assertEqual(order, sorted(order), name)
            finish = script.index("\ngm_finish\n")
            self.assertGreater(finish, script.index("Not starting client because server"), name)

    def test_summary_is_published_only_if_it_exists(self):
        """Expected: hardware_metrics.json and gpu_power_timeline.csv join the
        files published to the results repo as patterns, so a run with neither
        still publishes; hardware_metrics_detailed.json is not published (it
        stays on the PVC), and no pattern can match it.

        Check: the publish list of every generated script."""
        for name, script in self.scripts.items():
            publish = script[script.index("publish_files=("):script.index(")", script.index("publish_files=("))]
            self.assertIn("$PVC_RUN_OUTPUT_DIR/hardware_metrics.jso[n]", publish, name)
            self.assertIn("$PVC_RUN_OUTPUT_DIR/gpu_power_timeline.cs[v]", publish, name)
            self.assertNotIn("detailed", publish, name)
            self.assertNotIn("hardware_metrics*", publish, name)
            self.assertLess(script.index("mv metrics*.json metrics.json"),
                            script.index("\ngm_hardware_metrics\n"), name)

    def test_the_metrics_steps_run_and_never_stop_the_job(self):
        """Expected: the generated GPU metrics steps fetch the sampler, sample
        through every stage, and leave a stage marks file and a summary with
        energy for each stage; a host sampler that cannot run (not Linux here)
        is a warning, and the job script carries on to its end.

        Check: run the setup and stage steps of a generated job with a local
        GitHub-style tarball in place of the download, the mock backend in
        place of NVML, and 2 s idle and ready stages."""
        with tempfile.TemporaryDirectory() as tmp:
            tarball = github_style_tarball(Path(tmp) / "src.tar.gz")
            setup = setup_block(next(iter(self.scripts.values())))
            setup = re.sub(r"GM_SOURCE=\S+", f"GM_SOURCE=file://{tarball}", setup)
            setup = setup.replace("-m gpu_metrics --out", "-m gpu_metrics --backend mock --out")
            setup = setup.replace("sleep 30", "sleep 2")
            setup = setup.replace("GM_DIR=/dev/shm/gpu_metrics", "GM_DIR=$RUN_DIR/gm")
            run_dir = Path(tmp) / "run"
            body = (f"set -u\nRUN_DIR={run_dir}\nmkdir -p $RUN_DIR\n{setup}\n"
                    "gm_idle_baseline\ngm_mark model_loading; sleep 1\ngm_loaded_baseline before\n"
                    "gm_mark benchmark; sleep 1.5\ngm_loaded_baseline after\n"
                    "gm_mark server_shutdown; sleep 0.5\n"
                    "gm_finish\ngm_hardware_metrics\necho reached-the-end\n")
            result = subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("reached-the-end", result.stdout)
            summary = json.loads((run_dir / "hardware_metrics_detailed.json").read_text())
            self.assertEqual([s["name"] for s in summary["stages"]],
                             ["environment_setup", "idle_baseline", "model_loading",
                              "loaded_baseline_before", "benchmark", "loaded_baseline_after",
                              "server_shutdown"])
            for stage in summary["stages"]:
                self.assertIn("gpu", stage["totals"], stage["name"])
            self.assertEqual(summary["schema"], "teasbench.hardware_metrics_detailed.v2")
            self.assertEqual(summary["source"]["url"], f"file://{tarball}")
            self.assertEqual(summary["timeline"]["file"], "gpu_power_timeline.csv")
            self.assertGreater(summary["timeline"]["rows"], 0)
            self.assertTrue((run_dir / "gpu_power_timeline.csv").exists())
            em = json.loads((run_dir / "hardware_metrics.json").read_text())
            self.assertIn("no_token_counts", em["warnings"])  # no MoE-CAP run here
            self.assertEqual(list(em["stages"])[-1], "server_shutdown")
            bench = summary["stages"][4]["totals"]["gpu"]
            self.assertEqual(bench["backend"], "mock")
            self.assertAlmostEqual(bench["idle_energy_j"] + bench["loaded_energy_j"]
                                   + bench["active_energy_j"], bench["energy_j"], places=6)
            if sys.platform != "linux":
                self.assertTrue(any("host_samples" in w["text"] for w in summary["warnings"]))

    def test_a_failed_fetch_means_no_metrics_but_the_job_goes_on(self):
        """Expected: if the sampler cannot be fetched, the log says so, the
        stage functions do nothing, no summary is written, and the job script
        carries on to its end without waiting for a sampler.

        Check: run the setup and stage steps of a generated job with a source
        that does not exist."""
        with tempfile.TemporaryDirectory() as tmp:
            setup = setup_block(next(iter(self.scripts.values())))
            setup = re.sub(r"GM_SOURCE=\S+", f"GM_SOURCE=file://{tmp}/missing.tar.gz", setup)
            setup = setup.replace("GM_DIR=/dev/shm/gpu_metrics", "GM_DIR=$RUN_DIR/gm")
            run_dir = Path(tmp) / "run"
            body = (f"set -u\nRUN_DIR={run_dir}\nmkdir -p $RUN_DIR\n{setup}\n"
                    "gm_idle_baseline\ngm_mark model_loading\ngm_loaded_baseline before\ngm_mark benchmark\n"
                    "gm_loaded_baseline after\n"
                    "gm_mark server_shutdown\ngm_hardware_metrics\n"
                    "gm_finish\necho reached-the-end\n")
            result = subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("reached-the-end", result.stdout)
            self.assertIn("could not fetch the sampler", (run_dir / "hardware_monitoring.log").read_text())
            self.assertFalse((run_dir / "hardware_metrics_detailed.json").exists())
            self.assertFalse((run_dir / "job_stages.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
