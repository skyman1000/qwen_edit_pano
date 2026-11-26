"""Run the v6.17 observed-state pipeline on the matched 923-view benchmark."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from zipfile import ZipFile

from PIL import Image

from ...common import atomic_json, check_ids
from ..common import ROOT, read, rows, sha, write_rows
from . import assembly_multiscene as observer


BENCHMARK = ROOT / "qwen_edit_pano/outputs/native_pano_gt_A10000_val923_v1/plan.json"
PHASES = {
    "observer2d": ("G_2d.json", "grounding.json"),
    "observer3d": ("G_obs.json", "config.json"),
}


def inputs():
    benchmark = read(BENCHMARK)
    manifest = Path(read(Path(benchmark["baseline_run"]) / "plan.json")["manifest"])
    paired = {record["id"]: record for record in rows(manifest)}
    ids = benchmark["ids"]
    if len(ids) != 923:
        raise ValueError("Expected the 923 distinct matched validation IDs")
    records = [paired[sid] for sid in ids]
    check_ids(records)
    return records, manifest


def prepare(root):
    from .functional_pano_io_v11 import source_closure

    records, manifest = inputs()
    binding = dict(
        kind="caupano_v6_17_observed_val923",
        benchmark_sha256=sha(BENCHMARK),
        paired_manifest_sha256=sha(manifest),
        # Bind the inference implementation. Slurm directives only select resources.
        source_sha256=source_closure([Path(__file__)]),
    )
    binding_path = root / "run.json"
    if binding_path.exists():
        if read(binding_path) != binding:
            raise ValueError("Benchmark input or pipeline code differs from this run")
    else:
        atomic_json(binding_path, binding)
    buildings = {record["scene_id"] for record in records}
    if len(buildings) != 11:
        raise ValueError("Expected 11 validation buildings")
    suite_root = root / "suite"
    if suite_root.exists():
        if [item["id"] for item in read(suite_root / "suite.json")["scenes"]] != [row["id"] for row in records]:
            raise ValueError("Existing observation schedule does not match val923")
        return

    image_dir = root / "rgb"
    image_dir.mkdir(exist_ok=True)
    manifest_rows, archives = [], {}
    with ExitStack() as stack:
        for record in records:
            sid = record["id"]
            local = record["local_condition"]
            expected = [record["scene_id"], "matterport_skybox_images", record["source_view_id"] + "_skybox2_sami.jpg"]
            member = [part for part in local["member"].split("/") if part]
            if record["split"] != "val" or local["face_index"] != 2 or member != expected:
                raise ValueError(f"Unexpected local image source for {sid}")
            path = image_dir / f"{sid}.jpg"
            if not path.is_file() or sha(path) != local["sha256"]:
                name = local["archive"]
                if name not in archives:
                    archives[name] = stack.enter_context(ZipFile(name))
                raw = archives[name].read(local["member"])
                if sha256(raw).hexdigest() != local["sha256"]:
                    raise ValueError(f"Source JPEG hash mismatch for {sid}")
                with Image.open(io.BytesIO(raw)) as image:
                    if image.size != (1024, 1024):
                        raise ValueError(f"Unexpected cube-face image size for {sid}")
                pending = path.with_suffix(".tmp")
                pending.write_bytes(raw)
                pending.replace(path)
            manifest_rows.append(dict(id=sid, local_rgb=str(path), local_sha256=local["sha256"],
                                      hfov_degrees=90.0, split="val"))
    manifest_path = root / "inputs.jsonl"
    write_rows(manifest_path, manifest_rows)
    with TemporaryDirectory(dir=root, prefix="prepare_") as temporary:
        staging = Path(temporary) / "suite"
        observer.initialize_suite(staging, manifest_path, mode="single", worlds=1)
        staging.rename(suite_root)


def review_observation(client, output, archive, seed):
    """Reinspect the source RGB after a failed inventory, preserving the failed transport."""
    from .assembly_observer_recovery import unique_inventory
    from .fresh_observer import PROMPT, state_from_answer

    observation = output.parent.parent
    config = read(observation / "experiment.json")
    previous = archive / "output"
    prior_boxes = previous / "accepted_chunks.json"
    if prior_boxes.is_file():
        candidates = read(prior_boxes)["objects"]
    else:
        recovered_candidates = previous / "repair_candidates.json"
        candidates = read(recovered_candidates) if recovered_candidates.is_file() else []
    output.mkdir()
    atomic_json(output / "repair_candidates.json", candidates)
    prompt = PROMPT + (
        "\nReview the original photograph from scratch. Return a complete visible inventory in one JSON "
        "object. Include each visible instance once. Omit the done field and supply one short nonempty "
        "evidence_description, even for an empty inventory. Consider the previous boxed proposals and "
        "correct them only when the original pixels support a correction.\nPENDING_PROPOSALS: "
        + json.dumps(candidates, ensure_ascii=False)
    )
    with Image.open(observation / "input.png") as source:
        image = source.convert("RGB")
    history = dict(backend="qwen", recovery="fresh_rgb_inventory_review", original_attempt=str(archive))
    last_error = ""
    for attempt, budget in enumerate((4096, 8192)):
        path = output / f"whole_image_review_{attempt + 1}.txt"
        request = prompt
        if last_error:
            request += "\nFix the output contract: " + last_error
        try:
            value = client.ask(image, request, path, seed=seed + attempt, max_tokens=budget)
            inventory, duplicates = unique_inventory(value)
            if candidates and not inventory["objects"]:
                raise ValueError("An empty retry cannot discard all previously boxed proposals")
        except ValueError as error:
            last_error = str(error)
            atomic_json(path.with_suffix(".validation.json"), dict(error=last_error))
            continue
        state, labels = state_from_answer(inventory, config, "qwen")
        instances = [dict(id=obj["track_id"], variant=row["name"], on_floor=row["on_floor"])
                     for obj, row in zip(state["objects"], inventory["objects"], strict=True)]
        atomic_json(output / "G_2d.json", state)
        atomic_json(output / "labels.json", labels)
        atomic_json(output / "grounding.json", dict(instances=instances, evidence_description=inventory["evidence_description"]))
        result = dict(history, status="completed", objects=len(instances), exact_duplicate_copies=len(duplicates))
        atomic_json(output / "summary.json", result)
        return result
    raise ValueError(last_error)


def observe(root, phase, repair_inventory=False):
    suite_root = root / "suite"
    suite = observer.verify_suite(suite_root)
    review_client = None
    for item in suite["scenes"]:
        sid = item["id"]
        scene = suite_root / "scenes" / sid
        marker = suite_root / "phase_records" / f"{sid}_{phase}_qwen.json"
        output = scene / "observation" / "qwen" / phase
        summary = output / "summary.json"
        try:
            committed = (read(summary).get("status") == "completed" and
                         all((output / name).is_file() for name in PHASES[phase]))
            if committed and phase == "observer3d":
                config = read(output / "config.json")
                committed = (config["source_sha256"] == sha(output.parent / "observer2d/G_2d.json") and
                             config["image_sha256"] == sha(output.parent.parent / "input.png") and
                             config["hfov"] == item["hfov"])
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            committed = False
        if committed:
            try:
                phase_committed = read(marker).get("status") == "complete"
            except (FileNotFoundError, json.JSONDecodeError):
                phase_committed = False
            if not phase_committed:
                atomic_json(marker, dict(scene=sid, phase=phase, backend="qwen", status="complete", result=read(summary)))
            continue
        if (scene / "completion" / "summary.json").exists():
            raise ValueError(f"Completed world has lost its {phase} input: {sid}")
        review = phase == "observer2d" and summary.is_file()
        if output.exists() or marker.exists():
            attempts = scene / "observation" / "attempts" / phase
            with_index = max((int(path.name.removeprefix("attempt_"))
                              for path in attempts.glob("attempt_*")), default=0) + 1
            archive = attempts / f"attempt_{with_index:04d}"
            archive.mkdir(parents=True)
            if output.exists():
                output.rename(archive / "output")
            if marker.exists():
                marker.rename(archive / "phase_record.json")
        if review:
            seed = observer.stage_seed(suite["seed"], f"rgb_inventory_review:{sid}:{archive.name}")
            try:
                if repair_inventory:
                    from .qwen_upstream import Qwen
                    from .val923_observer_repair import recover

                    if review_client is None:
                        review_client = Qwen(suite["local_model"])
                    result = recover(review_client, output, archive, seed)
                else:
                    if review_client is None:
                        review_client = observer.provider(dict(local_model=suite["local_model"]), "qwen")
                    result = review_observation(review_client, output, archive, seed)
            except Exception as error:
                result = dict(status="failed", error=f"{type(error).__name__}: {error}", original_attempt=str(archive))
                if output.is_dir():
                    atomic_json(output / "summary.json", result)
            status = "complete" if result["status"] == "completed" else "failed"
            atomic_json(marker, dict(scene=sid, phase=phase, backend="qwen", status=status, result=result))
            print(json.dumps(dict(scene=sid, **result), ensure_ascii=False), flush=True)
    # The regular observer handles unstarted or interrupted scenes.
    del review_client
    result = observer.run_phase(suite_root, phase, "qwen")
    print(json.dumps(dict(phase=phase, status=result["status"],
                          scenes=dict(Counter(item["status"] for item in result["scenes"])))), flush=True)


def observation_item(suite_root, item):
    """Bind the observation PNG to the scheduled source JPEG by RGB pixels."""
    folder = suite_root / "scenes" / item["id"] / "observation"
    config = read(folder / "experiment.json")
    source = Path(item["image"]).resolve()
    frozen = folder / "input.png"
    if Path(config["image_source"]).resolve() != source:
        raise ValueError("Observation was initialized from another source image")
    with Image.open(source) as original, Image.open(frozen) as observed:
        if original.size != observed.size or original.convert("RGB").tobytes() != observed.convert("RGB").tobytes():
            raise ValueError("Observation PNG pixels differ from the scheduled image")
    return dict(item, image_sha256=config["image_sha256"])


def completion_report(results):
    return dict(scheduled=len(results), exported=sum(row.get("world_exported", False) for row in results),
                statuses=dict(Counter(row["status"] for row in results)),
                observed=sum(row.get("observed", 0) for row in results),
                inferred=sum(row.get("new", 0) for row in results), records=results)


def write_shard_report(root, scenes, results, shard):
    with (root / ".completion_report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic_json(root / f"results.shard{shard}.json", completion_report(results))
        files = [root / f"results.shard{i}.json" for i in range(2)]
        if not all(path.is_file() for path in files):
            return
        ordered = [item["id"] for item in scenes]
        combined = {}
        for i, path in enumerate(files):
            records = read(path)["records"]
            if [row["scene"] for row in records] != ordered[i::2]:
                raise ValueError("Completion report differs from the shard schedule")
            combined.update((row["scene"], row) for row in records)
        atomic_json(root / "results.json", completion_report([combined[sid] for sid in ordered]))


def complete(root, check_only=False, shard=None):
    from . import functional_pano_world_v6_17 as world
    from .functional_pano_io_v11 import observed_source

    suite_root = root / "suite"
    suite = observer.verify_suite(suite_root)
    backend, results = None, []
    scenes = suite["scenes"]
    assigned = scenes if shard is None else scenes[shard::2]
    print(json.dumps(dict(stage="completion_schedule", shard=shard, scheduled=len(assigned))), flush=True)
    for item in assigned:
        sid = item["id"]
        scene = suite_root / "scenes" / sid
        try:
            observation = scene / "observation"
            for phase in PHASES:
                if read(observation / "qwen" / phase / "summary.json").get("status") != "completed":
                    raise ValueError("Observation stage incomplete: " + phase)
            folder, observed = observed_source(suite_root, observation_item(suite_root, item))
            world.base.validate_observation(observed)
            if observed.get("observer") != "qwen_2d_plus_official_wilddet3d":
                raise ValueError("Missing official WildDet3D observation provenance")
        except (OSError, ValueError, KeyError) as error:
            results.append(dict(scene=sid, status="blocked_observation", error=str(error)))
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        if check_only:
            results.append(dict(scene=sid, status="ready_for_completion"))
            continue
        owner = scene / "completion"
        owner.mkdir(exist_ok=True)
        inputs_path = owner / "inputs.json"
        expected = {name: sha(folder / name) for name in world.base.COPY_FILES}
        if inputs_path.exists() and read(inputs_path) != expected:
            raise ValueError(f"Frozen RGB or observation changed for {sid}")
        world.base.atomic_write(inputs_path, expected)
        receipt = world.saved(scene)
        if receipt is None:
            try:
                if backend is None:
                    backend = world.LocalJSON(suite["local_model"], "json")
                receipt = world.execute(scene, backend, suite["seed"])
            except Exception as error:
                (owner / "error.txt").write_text(traceback.format_exc())
                receipt = dict(status="failed_completion", error=f"{type(error).__name__}: {error}")
                world.base.atomic_write(owner / "last_failure.json", receipt)
        results.append(dict(scene=sid, **receipt))
        print(json.dumps({key: value for key, value in results[-1].items() if key != "output_files"},
                         ensure_ascii=False), flush=True)
    report = completion_report(results)
    if shard is None:
        atomic_json(root / ("completion_preflight.json" if check_only else "results.json"), report)
    else:
        write_shard_report(root, scenes, results, shard)
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, ensure_ascii=False), flush=True)
    return 0 if check_only else int(report["exported"] != len(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", *PHASES, "repair-observer2d", "complete", "check-completion"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.shard is not None and args.action != "complete":
        parser.error("--shard applies only to completion")
    if args.action == "prepare":
        prepare(root)
        print("Prepared 923 matched local RGB inputs", flush=True)
    elif args.action in ("complete", "check-completion"):
        handoff = root / ".defer_completion_job"
        if (args.action == "complete" and args.shard is None and handoff.is_file()
                and handoff.read_text().strip() == os.environ.get("SLURM_JOB_ID")):
            print("Observation stages finished. Completion deferred to the two dependent GPU jobs.", flush=True)
            return 0
        return complete(root, check_only=args.action == "check-completion", shard=args.shard)
    else:
        action = "observer2d" if args.action == "repair-observer2d" else args.action
        observe(root, action, repair_inventory=args.action == "repair-observer2d")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
