"""Main Entry Point for Traffic Intersection Prediction System (v1.2.0).

Supports:
- Default execution: python main.py (runs synthetic experiment v1.2.0 into results/synthetic/)
- External CSV: python main.py --dataset path/to/data.csv
- External Excel: python main.py --dataset path/to/data.xlsx --sheet Sheet1
- Explicit source: python main.py --dataset path/to/data.csv --source external
- Compatibility check only: python main.py --dataset path/to/data.csv --check-only
"""

import argparse
import logging
from pathlib import Path
import sys
import time

# Configure experiment logging
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "experiment.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("TrafficMain")

from dataset.dataset_importer import load_dataset
from dataset.generate_dataset import generate_synthetic_traffic_data
from dataset.schema_mapper import generate_compatibility_report, get_mapping_report
from experiments.experiment_runner import ExperimentRunner
from optimization.hyperparameter_optimizer import HyperparameterOptimizer
from optimization.signal_optimizer import TrafficSignalOptimizer
from prediction.prediction_engine import TrafficPredictionEngine


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Traffic Intersection Prediction: Modeling, Prediction Engine & Optimization (v1.4.0)"
    )
    # Experiment & Data Ingestion Arguments (v1.2.0)
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/dummy_traffic.csv",
        help="Path to CSV or Excel XLSX dataset file (default: dataset/dummy_traffic.csv)",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default="0",
        help="Excel sheet name or 0-indexed integer position (default: 0)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        choices=["synthetic", "external", "empirical"],
        help="Source tag for experiment isolation: 'synthetic', 'external', or 'empirical' (default: auto-detected)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only run dataset inspection and schema compatibility audit without model training",
    )
    parser.add_argument(
        "--mapping",
        type=str,
        default=None,
        help="Custom manual mapping formatted as 'StandardCol=RawCol,StandardCol2=RawCol2'",
    )

    # Prediction Engine Arguments (v1.3.0)
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Run inference prediction mode using saved trained models",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="random_forest",
        help="Model algorithm to use: 'random_forest', 'xgboost', 'random_forest_optimized', 'xgboost_optimized', or 'all' (default: random_forest)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV file for batch predictions or signal optimization",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="Single intersection input in format 'Key1=Val1,Key2=Val2' or JSON string",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="all",
        choices=["all", "delay", "queue_length"],
        help="Target to predict or optimize: 'all', 'delay', or 'queue_length' (default: all)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all saved models and their metadata/evaluation metrics",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom export CSV filename/path for predictions",
    )

    # Optimization Arguments (v1.4.0)
    parser.add_argument(
        "--optimize-model",
        action="store_true",
        help="Run systematic hyperparameter optimization for Random Forest and/or XGBoost",
    )
    parser.add_argument(
        "--search-method",
        type=str,
        default="randomized",
        choices=["randomized", "grid"],
        help="Hyperparameter search method: 'randomized' or 'grid' (default: randomized)",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=30,
        help="Number of parameter iterations for RandomizedSearchCV (default: 30)",
    )
    parser.add_argument(
        "--optimize-signal",
        action="store_true",
        help="Run traffic signal green time allocation optimization on multi-approach intersection",
    )
    parser.add_argument(
        "--objective",
        type=str,
        default="multi_objective",
        choices=["multi_objective", "delay", "queue_length"],
        help="Optimization objective for signal timing: 'multi_objective', 'delay', or 'queue_length' (default: multi_objective)",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=2.0,
        help="Green time discrete search step in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--lost-time",
        type=float,
        default=None,
        help="Total lost time per cycle in seconds (default: auto-computed from baseline cycle balance)",
    )
    parser.add_argument(
        "--delay-weight",
        type=float,
        default=0.5,
        help="Weight for Delay in multi-objective signal optimization (default: 0.5)",
    )
    parser.add_argument(
        "--queue-weight",
        type=float,
        default=0.5,
        help="Weight for Queue Length in multi-objective signal optimization (default: 0.5)",
    )

    return parser.parse_args()


def parse_sample_string(sample_str: str) -> dict:
    """Parse single intersection data string formatted as key=val or JSON."""
    s = sample_str.strip()
    if s.startswith("{") and s.endswith("}"):
        import json
        return json.loads(s)

    result = {}
    pairs = s.split(",")
    for p in pairs:
        if "=" in p:
            k, v = p.split("=", 1)
            k = k.strip()
            v = v.strip()
            try:
                if "." in v:
                    result[k] = float(v)
                else:
                    result[k] = int(v)
            except ValueError:
                result[k] = v
    return result


def parse_manual_mapping(mapping_str: str) -> dict:
    """Parse manual mapping string into dictionary."""
    mapping = {}
    pairs = mapping_str.split(",")
    for p in pairs:
        if "=" in p:
            k, v = p.split("=", 1)
            mapping[k.strip()] = v.strip()
    return mapping


def main() -> int:
    """Run entry point for Traffic Intersection Prediction v1.4.0."""
    args = parse_args()

    print("=" * 80)
    print("TRAFFIC INTERSECTION PREDICTION SYSTEM v1.4.0")
    print("Comparative Modeling, Prediction Engine & Optimization (Hyperparameter & Signal)")
    print("=" * 80)

    engine = TrafficPredictionEngine()

    # Mode 0: List available saved models and exit
    if args.list_models:
        print("\n[INVENTORY] Scanning saved models in 'saved_models/'...")
        avail = engine.list_available_models()
        if not avail:
            print("No saved models found in 'saved_models/'. Run 'python main.py' to train baseline models first.")
            return 0

        print(f"Found {len(avail)} saved model artifacts:\n")
        print(f"{'Model Algorithm':<26} | {'Target':<14} | {'Source':<10} | {'Test RMSE':<10} | {'Test R2':<8} | {'File Name'}")
        print("-" * 100)
        for m in avail:
            meta = m["metadata"]
            eval_m = meta.get("evaluation_metrics", {})
            rmse_str = f"{eval_m.get('RMSE'):.4f}" if eval_m.get("RMSE") is not None else "-"
            r2_str = f"{eval_m.get('R2'):.4f}" if eval_m.get("R2") is not None else "-"
            print(f"{m['model_display']:<26} | {m['target_name']:<14} | {m['source_type']:<10} | {rmse_str:<10} | {r2_str:<8} | {m['file_name']}")
        return 0

    # Mode 1: Hyperparameter Optimization Mode (v1.4.0)
    if args.optimize_model:
        print(f"\n[HYPERPARAMETER OPTIMIZATION] Model: {args.model.upper()} | Target: {args.target.upper()} | Method: {args.search_method.upper()}")
        dataset_path = Path(args.dataset)
        if str(dataset_path) == "dataset/dummy_traffic.csv" and not dataset_path.exists():
            print("\nDefault synthetic dataset not found. Generating with seed 42 (1,500 rows)...")
            generate_synthetic_traffic_data(num_samples=1500, random_seed=42, output_path=str(dataset_path))

        inferred_source = args.source or ("synthetic" if "dummy" in dataset_path.name.lower() or "synthetic" in dataset_path.name.lower() else "external")
        optimizer = HyperparameterOptimizer()

        try:
            res = optimizer.run_full_tuning_suite(
                dataset_path=dataset_path,
                source_type=inferred_source,
                model_choice=args.model,
                target_choice=args.target,
                search_method=args.search_method,
                n_iter=args.n_iter,
            )
            print("\n" + "=" * 80)
            print("HYPERPARAMETER OPTIMIZATION COMPLETED:")
            print("=" * 80)
            comp_df = res["comparison_df"]
            disp_cols = ["Model", "Target", "Baseline_RMSE", "Optimized_RMSE", "RMSE_Improvement_Pct", "Baseline_R2", "Optimized_R2"]
            print(comp_df[disp_cols].to_string(index=False))
            print("\nArtifacts and comparison plots saved to:", res["output_dir"])
            return 0
        except Exception as exc:
            logger.exception(f"Hyperparameter optimization failed: {exc}")
            print(f"\n[OPTIMIZATION ERROR]: {exc}")
            return 1

    # Mode 2: Traffic Signal Optimization Mode (v1.4.0)
    if args.optimize_signal:
        print(f"\n[TRAFFIC SIGNAL OPTIMIZATION] Objective: {args.objective.upper()} | Model: {args.model.upper()}")
        if not args.input:
            print("\n[SIGNAL OPTIMIZATION ERROR]: Traffic signal optimization requires an input intersection CSV.")
            print("Please provide --input <path_to_intersection.csv>")
            return 1

        sig_opt = TrafficSignalOptimizer(prediction_engine=engine)
        try:
            approaches, constraints = sig_opt.load_intersection_from_csv(
                csv_path=args.input,
                lost_time_total=args.lost_time,
            )
            print(f"Loaded intersection with {len(approaches)} approaches across {constraints.num_phases} phases.")
            print(f"Cycle Time: {constraints.cycle_time}s | Lost Time: {constraints.lost_time_total}s | Step: {args.step}s")

            sig_res = sig_opt.optimize_signal(
                approaches=approaches,
                constraints=constraints,
                model_name=args.model,
                objective=args.objective,
                delay_weight=args.delay_weight,
                queue_weight=args.queue_weight,
                step=args.step,
            )

            print("\n" + "=" * 80)
            print("SIGNAL TIMING OPTIMIZATION SUMMARY:")
            print("=" * 80)
            print(sig_res["summary_df"].to_string(index=False))
            print(f"\nArtifacts and trade-off plots saved in: {sig_res['output_dir']}")
            return 0
        except Exception as exc:
            logger.exception(f"Traffic signal optimization failed: {exc}")
            print(f"\n[SIGNAL OPTIMIZATION ERROR]: {exc}")
            return 1

    # Mode 3: Inference Prediction Mode (v1.3.0)
    if args.predict:
        print(f"\n[PREDICTION MODE] Selected Model: {args.model.upper()} | Target Filter: {args.target.upper()}")
        target_list = (
            ["Delay"] if args.target == "delay"
            else (["Queue_Length"] if args.target == "queue_length" else ["Delay", "Queue_Length"])
        )

        try:
            # Case A: Single intersection sample prediction
            if args.sample:
                sample_data = parse_sample_string(args.sample)
                print(f"Input Parameters ({len(sample_data)} features):")
                for k, v in sample_data.items():
                    print(f"  - {k}: {v}")

                res = engine.predict_single(
                    input_data=sample_data,
                    model_name=args.model,
                    targets=target_list,
                    source_type=args.source,
                )

                print("\n" + "=" * 50)
                print("PREDICTION INFERENCE RESULTS:")
                print("=" * 50)
                for tgt, pinfo in res["predictions"].items():
                    print(f"[*] {tgt:<14}: {pinfo['value']} {pinfo['unit']}")

                print("\nModel Details:")
                for tgt, minfo in res["model_info"].items():
                    print(f"  [{tgt}] Dataset: {minfo['training_dataset']} | Test RMSE: {minfo['test_rmse']} | Test R2: {minfo['test_r2']}")
                print("=" * 50)
                return 0

            # Case B: Batch CSV predictions
            elif args.input:
                input_file = Path(args.input)
                print(f"Processing batch input from: {input_file.resolve()}...")
                result_df = engine.predict_batch(
                    input_data=input_file,
                    model_name=args.model,
                    targets=target_list,
                    source_type=args.source,
                    export_csv=True,
                    output_filename=args.output,
                )
                print(f"\nSuccessfully generated predictions for {len(result_df)} records.")
                pred_cols = [c for c in result_df.columns if c.startswith("Predicted_")]
                print("\nSample Preview (First 5 records):")
                display_cols = list(result_df.columns[:3]) + pred_cols + ["Model_Used"]
                print(result_df[display_cols].head().to_string(index=False))
                print(f"\nResults exported to: {engine.output_dir.resolve()}")
                return 0

            else:
                print("\n[PREDICTION ERROR]: Prediction mode (--predict) requires either:")
                print("  1) Batch file  : --input <path_to_csv>")
                print("  2) Single input: --sample 'Traffic_Volume=1200,Capacity=1500,...'")
                return 1

        except Exception as exc:
            logger.exception(f"Prediction failed: {exc}")
            print(f"\n[PREDICTION ERROR]: {exc}")
            return 1

    dataset_path = Path(args.dataset)

    # Convert sheet to int if numeric
    sheet_val = int(args.sheet) if args.sheet.isdigit() else args.sheet

    # Parse manual mapping if provided
    manual_mapping = parse_manual_mapping(args.mapping) if args.mapping else None

    # Auto-generate synthetic dummy dataset if user asks for default and file is missing
    if str(dataset_path) == "dataset/dummy_traffic.csv" and not dataset_path.exists():
        print("\nDefault synthetic dataset not found. Generating with seed 42 (1,500 rows)...")
        generate_synthetic_traffic_data(num_samples=1500, random_seed=42, output_path=str(dataset_path))

    inferred_source = args.source or ("synthetic" if "dummy" in dataset_path.name.lower() or "synthetic" in dataset_path.name.lower() else "external")

    # Mode 2: Check-only compatibility audit (v1.2.0)
    if args.check_only:
        print(f"\n[AUDIT MODE] Inspecting dataset compatibility for: {dataset_path}...")
        try:
            df = load_dataset(dataset_path, sheet_name=sheet_val)
            report = generate_compatibility_report(
                df=df,
                dataset_name=dataset_path.name,
                source_type=inferred_source,
                manual_mapping=manual_mapping,
            )
            print("\n" + get_mapping_report(report))
            return 0 if report["status"] != "NOT COMPATIBLE" else 1
        except Exception as exc:
            logger.error(f"Audit failed: {exc}")
            print(f"\n[AUDIT ERROR]: {exc}")
            return 1

    # Mode 3: Full experiment pipeline execution (v1.2.0)
    try:
        runner = ExperimentRunner(
            dataset_path=dataset_path,
            sheet_name=sheet_val,
            source_type=inferred_source,
            manual_mapping=manual_mapping,
            random_state=42,
        )

        results = runner.run_pipeline()

        df_comparison = results["df_comparison"]
        df_cv = results["df_cv"]
        best_models = results["best_models"]
        elapsed = results["elapsed_seconds"]
        output_dir = results["output_dir"]

        print("\n" + "=" * 80)
        print(f"EXPERIMENT SUMMARY [{results['experiment_id']}] (Source: {results['source_type'].upper()})")
        print("=" * 80)

        print("\n[A] Independent Test-Set Evaluation:")
        display_cols = ["Model", "Target", "MAE", "MSE", "RMSE", "R2", "Training_Time_s"]
        print(df_comparison[display_cols].to_string(index=False))

        print("\n[B] 5-Fold Cross-Validation on Training Set:")
        print(df_cv.to_string(index=False))

        print("\n[C] Best Model Selection:")
        for target, binfo in best_models.items():
            print(f"[*] Target: {target}")
            print(f"    Best Model  : {binfo['best_model']}")
            print(f"    Test Metrics: RMSE={binfo['best_rmse']:.4f}, MAE={binfo['best_mae']:.4f}, R2={binfo['best_r2']:.4f}")
            print(f"    Explanation : {binfo['explanation']}\n")

        print("=" * 80)
        print(f"EXPERIMENT SUCCESSFUL IN {elapsed:.2f} SECONDS!")
        print(f"Isolated artifacts saved in: {output_dir}")
        print("=" * 80)
        return 0

    except Exception as exc:
        logger.exception(f"Pipeline error: {exc}")
        print(f"\n[PIPELINE ERROR]: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
