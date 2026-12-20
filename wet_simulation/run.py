"""Run an explicit number of unrestrained wet MD steps from a verified bundle.

This bounded NPT segment is not the historical staged equilibration protocol.
Native checkpoint continuation and portable-state branching are intentionally
not exposed until their complete restart contracts have been tested.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform as host_platform
import time

import numpy as np
import openmm as mm
from openmm import app, unit

from workflow_config import sample_identity, write_json
from .prepare import digest, load_prepared, write_bundle


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _state(context):
    state = context.getState(getPositions=True, getVelocities=True, getEnergy=True)
    xyz = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    velocities = np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
    box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not (np.isfinite(xyz).all() and np.isfinite(velocities).all() and np.isfinite(box).all()
            and math.isfinite(energy) and math.isfinite(kinetic) and np.linalg.det(box) > 0):
        raise ValueError("nonfinite wet state or invalid periodic volume")
    return state, xyz, velocities, box, energy


def _snapshot(output, sample, identity, step, state, xyz, box):
    folder = output / "snapshots" / f"step-{step:012d}"
    folder.mkdir(parents=True)
    time_ps = state.getTime().value_in_unit(unit.picosecond)
    np.savez_compressed(folder / "coordinates.npz", positions_nm=xyz, box_vectors_nm=box,
                        time_ps=time_ps, source_atom_indices=np.arange(len(xyz)))
    write_json(folder / "metadata.json", {"sample_id": sample["sample_id"],
               "lineage_id": sample["lineage_id"], "time_ps": time_ps, "step": step,
               "sample_identity": identity["sample_identity"],
               "input_manifest_sha256": identity["input_manifest_sha256"],
               "run_identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
               "hashes": {"coordinates.npz": digest(folder / "coordinates.npz")}})


def run(prepared_dir, output_dir, *, steps, platform="CPU", report_interval=1000,
        threads=1, minimize_iterations=0, max_wall_seconds=300.):
    """Create a new bounded segment; never overwrite, resume, or infer a duration."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    _integer(steps, "steps")
    _integer(report_interval, "report_interval")
    _integer(threads, "threads")
    _integer(minimize_iterations, "minimize_iterations", 0)
    if isinstance(max_wall_seconds, bool) or not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0:
        raise ValueError("max_wall_seconds must be positive and finite")
    try:
        engine_platform = mm.Platform.getPlatformByName(platform)
    except Exception as exc:
        raise ValueError(f"unavailable OpenMM platform: {platform}") from exc
    sample, system, topology, positions, manifest = load_prepared(prepared_dir)
    if manifest["stage"] != "wet_prepared":
        raise ValueError("runner accepts only wet_prepared; endpoint continuation is not implemented")
    wet = sample["wet"]
    integrator = mm.LangevinMiddleIntegrator(wet["temperature_K"] * unit.kelvin,
                                            wet["friction_per_ps"] / unit.picosecond,
                                            wet["dt_ps"] * unit.picosecond)
    integrator.setConstraintTolerance(wet["constraint_tolerance"])
    integrator.setRandomNumberSeed(sample["seeds"]["thermostat"])
    # The endpoint bundle retains molecular forces; this thermostat/barostat belongs to this run.
    runtime_system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    barostat = mm.MonteCarloBarostat(wet["pressure_bar"] * unit.bar, wet["temperature_K"] * unit.kelvin,
                                    wet["barostat_frequency"])
    barostat.setRandomNumberSeed(sample["seeds"]["barostat"])
    runtime_system.addForce(barostat)
    properties = {"Threads": str(threads)} if platform == "CPU" else {}
    simulation = app.Simulation(topology, runtime_system, integrator, engine_platform, properties)
    simulation.context.setPositions(positions * unit.nanometer)
    simulation.context.applyConstraints(wet["constraint_tolerance"])
    identity = {"sample_identity": sample_identity(sample), "input_manifest_sha256": digest(Path(prepared_dir) / "manifest.json"),
                "engine_version": mm.__version__, "platform": platform,
                "protocol": {"kind": "single_unrestrained_npt_segment", "steps": steps,
                             "report_interval_steps": report_interval,
                             "minimize_iterations": minimize_iterations},
                "platform_properties": {name: engine_platform.getPropertyValue(simulation.context, name)
                                        for name in engine_platform.getPropertyNames()},
                "host": {"system": host_platform.system(), "machine": host_platform.machine(), "node": host_platform.node()}}
    output.mkdir(parents=True, exist_ok=False)
    (output / "runtime-system.xml").write_text(mm.XmlSerializer.serialize(runtime_system))
    (output / "integrator.xml").write_text(mm.XmlSerializer.serialize(integrator))
    record = {"status": "running", "sample_id": sample["sample_id"], "lineage_id": sample["lineage_id"],
              "identity": identity, "steps_requested": steps, "steps_completed": 0,
              "duration_requested_ps": steps * wet["dt_ps"], "report_interval_steps": report_interval,
              "minimize_iterations": minimize_iterations, "max_wall_seconds": max_wall_seconds,
              "protocol": "single_unrestrained_npt_segment", "checkpoint_continuation": "not_implemented"}
    write_json(output / "run.json", record)
    started = time.monotonic()
    try:
        if minimize_iterations:
            simulation.minimizeEnergy(maxIterations=minimize_iterations)
        simulation.context.setVelocitiesToTemperature(wet["temperature_K"] * unit.kelvin, sample["seeds"]["velocities"])
        simulation.context.applyVelocityConstraints(wet["constraint_tolerance"])
        state, xyz, velocities, box, energy = _state(simulation.context)
        _snapshot(output, sample, identity, 0, state, xyz, box)
        with (output / "state.csv").open("w", newline="") as table, (output / "trajectory.dcd").open("wb") as trajectory:
            writer = csv.writer(table)
            writer.writerow(["step", "time_ps", "potential_kj_mol", "volume_nm3"])
            dcd = app.DCDFile(trajectory, topology, wet["dt_ps"] * unit.picosecond,
                              firstStep=report_interval, interval=report_interval)
            while simulation.currentStep < steps:
                if time.monotonic() - started > max_wall_seconds:
                    raise TimeoutError("wet run reached the wall-time bound between integration chunks")
                # Subchunks bound the time between checks even when coordinate output is infrequent.
                until_report = report_interval - simulation.currentStep % report_interval
                simulation.step(min(1000, until_report, steps - simulation.currentStep))
                state, xyz, velocities, box, energy = _state(simulation.context)
                writer.writerow([simulation.currentStep, state.getTime().value_in_unit(unit.picosecond), energy, np.linalg.det(box)])
                if simulation.currentStep % report_interval == 0:
                    dcd.writeModel(state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors())
                    _snapshot(output, sample, identity, simulation.currentStep, state, xyz, box)
            # A final partial interval stays in positions.npy; DCD frames remain uniformly spaced.
        state, xyz, velocities, box, energy = _state(simulation.context)
        if simulation.currentStep % report_interval:
            _snapshot(output, sample, identity, simulation.currentStep, state, xyz, box)
        simulation.saveState(str(output / "state.xml"))
        simulation.saveCheckpoint(str(output / "checkpoint.chk"))
        np.save(output / "velocities.npy", velocities, allow_pickle=False)
        system.setDefaultPeriodicBoxVectors(*(box * unit.nanometer))
        topology.setPeriodicBoxVectors(box * unit.nanometer)
        endpoint_sample = dict(sample, box_nm=np.diag(box).tolist())
        record.update(status="completed", steps_completed=simulation.currentStep,
                      time_ps=state.getTime().value_in_unit(unit.picosecond), elapsed_seconds=time.monotonic() - started,
                      potential_kj_mol=energy)
        write_json(output / "run.json", record)
        write_bundle(output, endpoint_sample, system, topology, xyz, manifest["molecules"],
                     {"stage": "wet_endpoint", "input_sample_identity": identity["sample_identity"],
                      "input_manifest_sha256": identity["input_manifest_sha256"], "run_identity": identity})
        return record
    except Exception as exc:
        record.update(status="failed", steps_completed=simulation.currentStep,
                      elapsed_seconds=time.monotonic() - started, error=f"{type(exc).__name__}: {exc}")
        write_json(output / "run.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--platform", default="CPU")
    parser.add_argument("--report-interval", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--minimize-iterations", type=int, default=0)
    parser.add_argument("--max-wall-seconds", type=float, default=300.)
    args = parser.parse_args()
    print(json.dumps(run(args.prepared, args.output, steps=args.steps, platform=args.platform,
                         report_interval=args.report_interval, threads=args.threads,
                         minimize_iterations=args.minimize_iterations, max_wall_seconds=args.max_wall_seconds)))


if __name__ == "__main__":
    main()
