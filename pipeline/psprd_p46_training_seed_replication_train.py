"""Run one pre-frozen, independent P40 A64 training seed without source edits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import psprd_p40_a64_haar_diffusion_train as p40


HERE = Path(__file__).resolve().parent
MASTER = HERE / "psprd_p46_training_seed_replication_protocol_20261003.json"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(name: str) -> None:
    master = json.loads(MASTER.read_text(encoding="utf-8"))
    assert master["status"] == "frozen_before_replication_training"
    for path_key, hash_key in (("training_source", "training_source_sha256"),
                               ("source_protocol", "source_protocol_sha256"),
                               ("target_file", "target_sha256"),
                               ("p39_result", "p39_result_sha256"),
                               ("gates_source", "gates_source_sha256")):
        assert sha(HERE / master[path_key]) == master[hash_key], path_key
    matches = [entry for entry in master["chain_combinations"] if entry["name"] == name]
    assert len(matches) == 1 and name != "main", name
    selected = matches[0]
    assert sha(HERE / selected["global_samples"]) == selected["global_samples_sha256"]
    output = HERE / selected["training_output"]
    derived_path = HERE / f"psprd_p46_a64_{name}_protocol_20261003.json"
    assert not output.exists() and not derived_path.exists(), "Never overwrite or retrain a frozen replicate"
    original = json.loads((HERE / master["source_protocol"]).read_text(encoding="utf-8"))
    assert (original["updates"], original["batch"], original["ema"], original["learning_rate"]) == (3000, 8, 0.999, 0.0002)
    derived = dict(original)
    derived["seed"] = selected["detail_training_seed"]
    derived["sample_seed"] = original["sample_seed"]
    derived["replication_of_protocol_sha256"] = master["source_protocol_sha256"]
    derived["replication_master_sha256"] = sha(MASTER)
    derived["replication_role"] = name
    derived["claim_boundary"] = master["claim_boundary"]
    derived_path.write_text(json.dumps(derived, indent=2), encoding="utf-8")
    p40.P = derived_path
    p40.OUT = output
    p40.main()
    result = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    assert result["status"] == "complete" and result["visits_sum"] > 0
    assert result["protocol_sha256"] == sha(derived_path)
    print(json.dumps({"name": name, "step": derived["updates"],
                      "checkpoint_sha256": result["checkpoint_sha256"],
                      "standalone_screen": result["decision"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=("replica_10111", "replica_10112"), required=True)
    main(parser.parse_args().name)
