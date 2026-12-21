"""D60: owner-only held filtering and dataset v0 release."""
import argparse
import errno
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_FILES = ("candidates.jsonl", "canaries.jsonl", "candidates_meta.json", "topup.jsonl")
CONTAMINATION = "scripts/gen_contamination.py"
BUILDER = "scripts/build_dataset_v0.py"
HELD_OFFSET = 1_000_000
MAX_PASSES = 40
HEARTBEAT_SECONDS = 300
RELEASE_FILES = ("programs.jsonl", "canaries.jsonl", "manifest.json")
FAMILIES = ("buildings_structures", "medieval_fantasy", "nature", "scifi_vehicles")
PRIVATE_KEYS = {"excluded_per_kind", "shell_filter", "shell_filter_flagged"}
RELEASE_KEYS = frozenset("""
    dataset built pythonhashseed splits programs programs_sha256 canaries_sha256
    candidates_sha256 topup_sha256 judge_raster judge_hidden native xcheck_counts
    drop_files_sha256 fields_sha256 code_sha256 per_kind nf_repairs_per_kind
    shortfall candidate_shortfall plain_cap excluded_per_family shell_filter_per_family
    seen_contamination_per_kind sealed_manifest_sha256 sealed_files_sha256
    pre_held_state_sha256 driver_sha256 contamination_code_sha256 pinned_commit
    contamination_passes contamination_loop_stop contamination_max_passes seen_drop_total held_drop_total
""".split())
ID_FIELDS = ("kind", "budget", "preset", "seed")


class CheckFailed(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse_args(argv):
    parser = Parser(add_help=False)
    for name in ("pinned", "public", "seen-drops", "state", "sealed-dir", "release"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--folders", type=Path, nargs="+", required=True)
    parser.add_argument("--contam-workers", type=int, default=14)
    parser.add_argument("--topup-workers", type=int, default=8)
    parser.add_argument("--max-passes", type=int, default=MAX_PASSES)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args(argv)
    if args.max_passes < 1:
        parser.error("--max-passes must be positive")
    return args


def emit(message):
    print(message, flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def check(name):
    try:
        yield
    except (Exception, KeyboardInterrupt):
        emit(f"check {name} FAIL")
        raise
    emit(f"check {name} PASS")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def program_id(row):
    return tuple(row[field] for field in ID_FIELDS)


def ids(rows):
    return {program_id(row) for row in rows}


def kind_counts(program_ids):
    return Counter(key[0] for key in program_ids)


def within(path, directory):
    return path == directory or path.is_relative_to(directory)


class Driver:
    def __init__(self):
        self.stage = "S0"
        self.started = time.monotonic()
        self.logs = None
        self.new_sealed = None
        self.git_logs = []
        self.env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
                        CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                        OMP_NUM_THREADS="1")

    @contextmanager
    def running(self, name):
        self.stage = name
        self.started = time.monotonic()
        emit(f"stage {name} start")
        yield
        emit(f"stage {name} done {self.elapsed()}s")

    def elapsed(self):
        return int(time.monotonic() - self.started)

    def git(self, *args):
        result = subprocess.run(["git", "--no-optional-locks", "-C", self.args.pinned, *args],
                                env=self.env, capture_output=True)
        if self.logs is None:
            self.git_logs.append((result.stdout, result.stderr))
        else:
            with (self.logs / "git.log").open("ab") as stream:
                stream.write(result.stdout + result.stderr)
        result.check_returncode()
        return result.stdout.decode().strip()

    def run_script(self, cwd, script, log_name, *args, heartbeat=True):
        with (self.logs / (log_name + ".log")).open("wb") as log:
            with subprocess.Popen([sys.executable, cwd / script, *args], cwd=cwd, env=self.env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as child:
                try:
                    while True:
                        try:
                            code = child.wait(timeout=HEARTBEAT_SECONDS if heartbeat else None)
                            break
                        except subprocess.TimeoutExpired:
                            emit(f"heartbeat {self.stage} {self.elapsed()}s")
                except BaseException:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    raise
                if code:
                    raise subprocess.CalledProcessError(code, child.args)

    def configure(self, args):
        self.args = args
        require(args.contam_workers > 0 and 0 < args.topup_workers <= 8, "invalid worker count")
        for key in ("pinned", "public", "seen_drops", "state"):
            setattr(args, key, getattr(args, key).resolve())
        args.folders = [folder.absolute() for folder in args.folders]
        for key in ("sealed_dir", "release"):
            path = getattr(args, key)
            require(not path.is_symlink(), f"{key} must not be a symlink")
            setattr(args, key, path.resolve())
        outputs = (args.sealed_dir, args.release)
        for output in outputs:
            require(not within(ROOT, output), "output overlaps the driver worktree")
            for protected in (args.pinned, args.seen_drops, args.state, ROOT / CONTAMINATION,
                              Path(__file__).resolve(), *(f.resolve() for f in args.folders)):
                require(not within(output, protected) and not within(protected, output),
                        "output overlaps an input")
            require(not within(args.public, output), "output contains the public input")
        require(not within(args.sealed_dir, args.public), "sealed directory overlaps public input")
        require(not within(args.sealed_dir, args.release) and not within(args.release, args.sealed_dir),
                "sealed directory and release overlap")
        require(args.release.parent != args.public or args.release.name not in DATASET_FILES,
                "release overlaps a public input file")
        if not args.sealed_dir.exists():
            self.new_sealed = args.sealed_dir
        for output in outputs:
            require(not output.exists() or (args.restart and output.is_dir()),
                    f"output already exists or is not a directory: {output}")
        self.work = args.sealed_dir / "work"

    def verify_state(self):
        args, state = self.args, self.state
        require(sha256(args.state) == self.state_sha, "state file changed")
        require(self.git("rev-parse", "HEAD") == state["pinned_commit"], "pinned commit differs")
        require(not self.git("status", "--porcelain", "--untracked-files=all"), "pinned tree is dirty")
        require(state["contamination_code"]["path"] == CONTAMINATION, "unexpected contamination path")
        require(sha256(ROOT / CONTAMINATION) == state["contamination_code"]["sha256"],
                "contamination code sha differs")
        for path, expected in self.input_shas.items():
            require(sha256(path) == expected, f"input sha differs: {path}")
        require(sorted(args.seen_drops.glob("seen_drop*.jsonl")) == self.public_drops,
                "public seen drop file set differs")

    def setup(self, argv):
        self.configure(parse_args(argv))
        state_bytes = self.args.state.read_bytes()
        self.state_sha = hashlib.sha256(state_bytes).hexdigest()
        self.state = json.loads(state_bytes)
        shas = self.state["sha256"]
        expected = {f"out/dataset_v0/{name}" for name in DATASET_FILES}
        drops = sorted(set(shas) - expected)
        require(expected <= shas.keys() and len(drops) == self.state["seen_drop_files"] and
                all(Path(key).parent.as_posix() == "out/contam_v0" and
                    Path(key).match("seen_drop*.jsonl") for key in drops), "invalid state file list")
        self.public_drops = [self.args.seen_drops / Path(key).name for key in drops]
        self.input_shas = {self.args.public / Path(key).name: shas[key] for key in expected}
        self.input_shas.update((path, shas[key]) for path, key in zip(self.public_drops, drops))
        self.verify_state()
        if self.args.restart:
            for path in (self.args.sealed_dir, self.args.release):
                if path.exists():
                    shutil.rmtree(path)
        self.args.sealed_dir.mkdir(parents=True, mode=0o700)
        self.logs = self.args.sealed_dir / "logs"
        self.logs.mkdir()
        with (self.logs / "git.log").open("wb") as stream:
            for stdout, stderr in self.git_logs:
                stream.write(stdout + stderr)
        self.work.mkdir()
        self.drop_files = self.public_drops.copy()

    def record_error(self):
        log_dir = self.logs
        if log_dir is None and self.new_sealed is not None:
            # A refusal must leave an existing sealed run untouched.
            self.new_sealed.mkdir(parents=True, mode=0o700)
            log_dir = self.new_sealed / "logs"
            log_dir.mkdir()
        if log_dir is not None:
            with (log_dir / "driver_error.log").open("ab") as stream:
                for stdout, stderr in self.git_logs if self.logs is None else ():
                    stream.write(stdout + stderr)
                stream.write(traceback.format_exc().encode())

    def copy_public(self):
        for name in DATASET_FILES:
            source = self.args.public / name
            shutil.copyfile(source, self.work / name)
            require(sha256(self.work / name) == self.input_shas[source], f"copy sha differs: {name}")

    def initial_ids(self):
        self.topup = read_jsonl(self.work / "topup.jsonl")
        rows = [row for row in read_jsonl(self.work / "candidates.jsonl") + self.topup if row["ok"]]
        self.seen_verdicts = ids(rows)
        require(len(self.seen_verdicts) == len(rows) == self.state["ok_ids"] and rows,
                "pre-held ok-id count differs")
        self.held_verdicts = set()
        self.seen_public_ids = self.read_drops(self.public_drops)
        require(self.seen_public_ids <= self.seen_verdicts, "public seen drop lacks an ok row")
        self.seen_drops = self.seen_public_ids.copy()
        self.held_drops = set()
        path = self.args.sealed_dir / "ids_1.jsonl"
        write_jsonl(path, ({field: row[field] for field in ID_FIELDS} for row in rows))
        return path

    @staticmethod
    def read_drops(paths):
        return {program_id(row) for path in paths for row in read_jsonl(path)}

    def add_drop_file(self, path):
        require(path.name not in {file.name for file in self.drop_files}, "duplicate drop file name")
        self.drop_files.append(path)

    def held_pass(self, programs, batch, number):
        sealed = self.args.sealed_dir
        drop = sealed / f"sealed_held_drop_{number}.jsonl"
        report = sealed / f"held_sealed_{number}.json"
        self.run_script(ROOT, CONTAMINATION, f"held_{number}", "--refs", "held",
                        "--folders", *self.args.folders, "--programs", programs,
                        "--workers", str(self.args.contam_workers), "--drop", drop, "--sealed", report)
        drop_rows = read_jsonl(drop)
        dropped = ids(drop_rows)
        checked_per_kind, dropped_per_kind = kind_counts(batch), kind_counts(dropped)
        expected = {kind: {"checked": count, "dropped": dropped_per_kind[kind]}
                    for kind, count in checked_per_kind.items()}
        # Successful held runs attest to kept rows using counts, while drops have explicit IDs.
        if (len(dropped) != len(drop_rows) or not dropped <= batch or
                json.loads(report.read_text())["per_kind"] != expected):
            emit("check I1 FAIL")
            raise CheckFailed("held verdict totals do not match the submitted IDs")
        self.held_verdicts.update(batch)
        self.held_drops.update(dropped)
        self.add_drop_file(drop)
        return dropped

    def seen_pass(self, programs, batch, number):
        sealed = self.args.sealed_dir
        report = sealed / f"seen_topup_{number}.json"
        drop = sealed / f"sealed_seen_drop_{number}.jsonl"
        self.run_script(ROOT, CONTAMINATION, f"seen_{number}", "--refs", "seen",
                        "--programs", programs, "--workers", str(self.args.contam_workers), "--out", report)
        rows = json.loads(report.read_text())["rows"]
        checked = ids(rows)
        if checked != batch or len(rows) != len(batch):
            emit("check I1 FAIL")
            raise CheckFailed("seen verdict IDs do not match the submitted IDs")
        dropped = [row for row in rows if row["drop"] is not None]
        write_jsonl(drop, dropped)
        self.seen_verdicts.update(checked)
        self.seen_drops.update(ids(dropped))
        self.add_drop_file(drop)
        return len(dropped)

    def build(self, stage, log, out, drop_files, *args, heartbeat=True):
        flags = [arg for path in drop_files for arg in ("--drop", path)]
        self.run_script(self.args.pinned, BUILDER, log, stage, "--out", out, *args, *flags,
                        heartbeat=heartbeat)

    def topup_loop(self):
        for number in range(1, self.args.max_passes + 1):
            self.build("topup", f"topup_{number}", self.work, self.drop_files, "--judge-raster", "native",
                       "--workers", str(self.args.topup_workers))
            path = self.args.sealed_dir / f"topup_{number}_programs.jsonl"
            shutil.copyfile(self.work / "topup_programs.jsonl", path)
            old, self.topup = self.topup, read_jsonl(self.work / "topup.jsonl")
            new_rows = self.topup[len(old):]
            programs = read_jsonl(path)
            batch = ids(programs)
            if (self.topup[:len(old)] != old or len(programs) != len(batch) or
                    batch != ids(row for row in new_rows if row["ok"])):
                emit("check I1 FAIL")
                raise CheckFailed("top-up program IDs do not match the appended ok rows")
            seen_drops = held_drops = 0
            if batch:
                seen_drops = self.seen_pass(path, batch, number)
                held_drops = len(self.held_pass(path, batch, number + 1))
            emit(f"pass {number} new_rows {len(new_rows)} new_ok {len(batch)} "
                 f"seen_drops {seen_drops} held_drops {held_drops}")
            if seen_drops == held_drops == 0:
                stop = "converged"
                break
        else:
            stop = "max_passes"
        emit(f"loop stop {stop}")
        return number, stop

    def i4_shadow_shortfall(self):
        shadow = self.args.sealed_dir / "i4_shadow"
        shadow.mkdir()
        for name in DATASET_FILES:
            shutil.copyfile(self.work / name, shadow / name)
        # The last checked pass appended its seen and held drop files in that order.
        last = [path.name for path in self.drop_files[-2:]]
        require(last == [f"sealed_seen_drop_{self.passes}.jsonl", f"sealed_held_drop_{self.passes + 1}.jsonl"],
                "last drop files are not the last pass's")
        self.build("final", "i4_shadow", shadow, self.drop_files[:-2], heartbeat=False)
        return json.loads((shadow / "manifest.json").read_text())["shortfall"]

    def verify_final(self):
        rows = read_jsonl(self.work / "candidates.jsonl") + read_jsonl(self.work / "topup.jsonl")
        with check("I1"):
            expected = ids(row for row in rows if row["ok"])
            require(expected == self.seen_verdicts == self.held_verdicts, "incomplete contamination coverage")
        selected = read_jsonl(self.work / "programs.jsonl")
        canaries = read_jsonl(self.work / "canaries.jsonl")
        with check("I2"):
            excluded = self.read_drops(self.drop_files) | ids(canaries)
            hashes = {row[key] for row in canaries for key in ("hash", "raw_hash") if row.get(key)}
            require(not ids(selected) & excluded and not any(row["hash"] in hashes for row in selected),
                    "selected rows include a drop or a canary")
        with check("I3"):
            streams = defaultdict(list)
            roles = defaultdict(set)
            for row in rows:
                key = program_id(row)
                streams[key[:3]].append(key[3])
                roles[key[:3]].add(row["role"])
            for key, seeds in streams.items():
                role = roles[key]
                require(role in ({"train"}, {"held_out"}), "invalid stream role")
                start = HELD_OFFSET if role == {"held_out"} else 0
                require(sorted(seeds) == list(range(start, start + len(seeds))), "noncontiguous stream")
        with check("I4"):
            quotas = json.loads((self.work / "candidates_meta.json").read_text())["quota"]
            taken = Counter(program_id(row)[:3] for row in selected if row["split"] != "held_out")
            shortfall_reasons = {}
            for cell, quota in quotas.items():
                key = tuple(cell.split("/"))
                count = taken[key]
                require(count <= quota, "train cell above quota")
                if count < quota:
                    at_cap = len(streams[key]) >= 5 * quota
                    require(at_cap or self.loop_stop == "max_passes", "train cell below quota before the cap")
                    shortfall_reasons[cell] = "cap" if at_cap else "loop_max"
            if self.loop_stop == "max_passes":
                for cell in self.i4_shadow_shortfall():
                    require(len(streams[tuple(cell.split("/"))]) >= 5 * quotas[cell],
                            "shadow train cell below quota before the cap")
            (self.args.sealed_dir / "loop_stop.json").write_text(json.dumps({
                "stop": self.loop_stop, "passes": self.passes, "max_passes": self.args.max_passes,
                "shortfall_reasons": shortfall_reasons,
            }, indent=1, sort_keys=True) + "\n")
        emit("check I5 PASS")

    def load_families(self):
        import yaml

        families = yaml.safe_load((self.args.pinned / "docs/m2/kinds_v1.yaml").read_text())["families"]
        self.family_of = {kind["name"]: family for family, roles in families.items()
                          for role in ("train", "held_out") for kind in roles[role]}
        require(set(families) == set(FAMILIES), "unexpected dataset family list")

    def report_initial_held(self, checked, dropped):
        checked_counts = Counter(self.family_of[key[0]] for key in checked)
        dropped_counts = Counter(self.family_of[key[0]] for key in dropped)
        for family in FAMILIES:
            emit(f"generator family {family} checked {checked_counts[family]} dropped {dropped_counts[family]}")

    def release_manifest(self):
        full_path = self.work / "manifest.json"
        full = json.loads(full_path.read_text())
        excluded, shell = defaultdict(Counter), defaultdict(Counter)
        for kind, reasons in full["excluded_per_kind"].items():
            excluded[self.family_of[kind]].update(reasons)
        for cell, values in full["shell_filter"].items():
            family = self.family_of[cell.split("/")[0]]
            shell[family].update({key: values[key] for key in ("rejected", "total")})

        manifest = {key: value for key, value in full.items() if key not in PRIVATE_KEYS}
        manifest.update(
            excluded_per_family=excluded,
            shell_filter_per_family={family: dict(counts, rate=counts["rejected"] / counts["total"])
                                     for family, counts in shell.items()},
            seen_contamination_per_kind=kind_counts(self.seen_public_ids),
            sealed_manifest_sha256=sha256(full_path),
            sealed_files_sha256={path.relative_to(self.args.sealed_dir).as_posix(): sha256(path)
                                 for path in sorted(self.args.sealed_dir.rglob("*")) if path.is_file()},
            pre_held_state_sha256=self.state_sha,
            driver_sha256=sha256(Path(__file__)),
            contamination_code_sha256=self.state["contamination_code"]["sha256"],
            pinned_commit=self.state["pinned_commit"],
            contamination_passes=self.passes,
            contamination_loop_stop=self.loop_stop,
            contamination_max_passes=self.args.max_passes,
            seen_drop_total=len(self.seen_drops),
            held_drop_total=len(self.held_drops),
        )
        return manifest

    def stage_release(self, staging):
        from polyzero.model.inputs import check_programs_manifest

        self.verify_final()
        # Finish the git log before taking the sealed-file hashes.
        with check("I7"):
            self.verify_state()
        with check("I6"):
            manifest = self.release_manifest()
            require(manifest.keys() == RELEASE_KEYS, "release manifest keys differ from the allowlist")
            staging.mkdir()
            for name in RELEASE_FILES[:2]:
                shutil.copyfile(self.work / name, staging / name)
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
            check_programs_manifest(staging / "programs.jsonl", staging / "manifest.json")
            require(sha256(staging / "canaries.jsonl") == manifest["canaries_sha256"], "canary sha differs")
        return manifest

    def publish(self, staging, manifest):
        digests = {name: sha256(staging / name) for name in RELEASE_FILES}
        release = self.args.release
        release.parent.mkdir(parents=True, exist_ok=True)
        require(not release.exists(), "release appeared during the run")
        try:
            staging.rename(release)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            # On a separate filesystem publish the verified manifest last.
            release.mkdir()
            try:
                for name in RELEASE_FILES:
                    shutil.copyfile(staging / name, release / name)
            except BaseException:
                shutil.rmtree(release)
                raise
        emit(f"final programs {manifest['programs']} short_cells {len(manifest['shortfall'])}")
        for name, digest in digests.items():
            emit(f"sha256 release/{name} {digest}")
        emit(f"sha256 sealed/work/manifest.json {manifest['sealed_manifest_sha256']}")

    def execute(self, argv):
        with self.running("S0"):
            self.setup(argv)
        with self.running("S1"):
            self.copy_public()
            self.load_families()
        with self.running("S2"):
            initial = self.initial_ids()
        with self.running("S3"):
            dropped = self.held_pass(initial, self.seen_verdicts, 1)
            self.report_initial_held(self.seen_verdicts, dropped)
        with self.running("S4"):
            self.passes, self.loop_stop = self.topup_loop()
            held_counts = kind_counts(self.held_drops)
            checked_counts = kind_counts(self.held_verdicts)
            emit(f"held kinds over 10%: {sum(10 * count > checked_counts[kind] for kind, count in held_counts.items())}")
        with self.running("S5"):
            self.build("final", "final", self.work, self.drop_files)
        with tempfile.TemporaryDirectory(prefix=".release-", dir=self.args.sealed_dir) as temp:
            staging = Path(temp) / "release"
            with self.running("S6"):
                manifest = self.stage_release(staging)
            with self.running("S7"):
                self.publish(staging, manifest)


def main(argv=None):
    driver = Driver()
    try:
        sys.path.insert(0, str(ROOT))
        driver.execute(argv)
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        try:
            driver.record_error()
        except (OSError, ValueError):
            pass  # A safe sealed log destination may be unavailable.
        emit(f"FAILED at {driver.stage}: {type(exc).__name__}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
