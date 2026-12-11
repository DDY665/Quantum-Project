"""
Unified CLI Experiment Runner (replaces the 15 legacy exp_01..exp_15 wrappers).

Examples:
  python -m experiments.run_experiment --stage vqc_enhanced --dataset dataset_A
  python -m experiments.run_experiment --stage hybrid_e2e --dataset dataset_B
  python -m experiments.run_experiment --stage 3class
  python -m experiments.run_experiment --stage quantum_ablation
  python -m experiments.run_experiment --stage nisq_zne --dataset dataset_A
  python -m experiments.run_experiment --stage finite_shots
  python -m experiments.run_experiment --stage stats
"""
import argparse
import sys
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


def _load_yaml(name: str) -> dict:
    with open(PROJECT_ROOT / "configs" / name, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Unified Hybrid Quantum-Classical Experiment Runner")
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "densenet",
            "densenet_vit",
            "compression",
            "vqc_baseline",
            "vqc_enhanced",
            "param_matched",
            "hybrid_e2e",
            "3class",
            "quantum_ablation",
            "nisq_zne",
            "finite_shots",
            "stats",
            "compile_tables",
        ],
        help="Training or evaluation stage to execute",
    )
    parser.add_argument(
        "--dataset",
        default="dataset_A",
        choices=["dataset_A", "dataset_B"],
        help="Target dataset cohort (ignored for cohort-independent stages)",
    )
    args = parser.parse_args()

    s, ds = args.stage, args.dataset
    if s == "densenet":
        from training.train_densenet import run_training
        run_training(ds, _load_yaml("densenet121.yaml"))
    elif s == "densenet_vit":
        from training.train_densenet_vit import run_training
        run_training(ds, _load_yaml("densenet_vit.yaml"))
    elif s == "compression":
        from training.train_compression import run_training
        run_training(ds, _load_yaml("compression.yaml"))
    elif s == "vqc_baseline":
        from training.train_vqc import train_and_eval_vqc
        train_and_eval_vqc(ds)
    elif s == "vqc_enhanced":
        from training.train_enhanced_vqc import train_and_eval_enhanced_vqc, load_config
        train_and_eval_enhanced_vqc(ds, load_config())
    elif s == "param_matched":
        from training.train_param_matched_classical import train_and_eval_param_matched, load_config
        train_and_eval_param_matched(ds, load_config())
    elif s == "hybrid_e2e":
        from training.train_hybrid_e2e import train_and_eval_hybrid_e2e, load_config
        train_and_eval_hybrid_e2e(ds, load_config())
    elif s == "3class":
        from training.train_3class_pipeline import run_3class_pipeline
        run_3class_pipeline()
    elif s == "quantum_ablation":
        from evaluation.quantum_ablation_study import run_quantum_ablation_study
        run_quantum_ablation_study()
    elif s == "nisq_zne":
        from evaluation.nisq_noise_zne import run_nisq_noise_benchmark
        run_nisq_noise_benchmark(ds)
    elif s == "finite_shots":
        from evaluation.finite_shot_benchmark import run_finite_shot_benchmark
        run_finite_shot_benchmark()
    elif s == "stats":
        from evaluation.statistical_analysis import run_statistical_suite
        run_statistical_suite()
    elif s == "compile_tables":
        from evaluation.compile_phase2_master_results import compile_phase2_tables
        compile_phase2_tables()


if __name__ == "__main__":
    main()
