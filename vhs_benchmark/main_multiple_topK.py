import os
import sys

# Make the repo root importable (model/, solvers/) no matter where this is run
# from: Python only puts vhs_benchmark/ on sys.path, and Hydra changes the
# working directory before the solver is instantiated.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
import hydra
from omegaconf import DictConfig, OmegaConf
from eval_loops import run_eval, run_detailed_eval, summarize_multi_topk


# Set up logging + Disable annoying HTTPX logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logging.getLogger("httpx").setLevel(logging.CRITICAL)


# Example:
#   python vhs_benchmark/main_multiple_topK.py solver=qwenvl_3_retoken
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:

    # Resolve all interpolations
    logging.info("Starting the evaluation process...")
    OmegaConf.resolve(cfg)
    # Convert the fully resolved configuration to YAML
    yaml_cfg = OmegaConf.to_yaml(cfg)
    logging.info(f"Using configuration:\n{yaml_cfg}")

    if "output_dir" in cfg.solver:
        cfg.basic.output_dir = cfg.solver.output_dir
    # An existing output dir is reused, not cleared -- that is what makes a run
    # resumable: finished samples are skipped.
    os.makedirs(cfg.basic.output_dir, exist_ok=True)

    # Normalize topk to a list for multi-topk support
    raw_topk = cfg.solver.topk
    from omegaconf import ListConfig
    is_list_topk = isinstance(raw_topk, (list, ListConfig))
    if isinstance(raw_topk, (int, float)):
        topk_values = [raw_topk]
    else:
        topk_values = list(raw_topk)

    solver = hydra.utils.instantiate(cfg.solver)
    logging.info("Solver instantiated successfully.")

    # Collect output dirs across image counts for multi-topk summary
    all_topk_output_dirs = {}  # img_count -> {topk -> result_dir}

    for img in cfg.basic.image_counts:
        if "test_file_base" in cfg.solver:
            cfg.basic.test_file_base = cfg.solver.test_file_base

        test_file = os.path.join(
            cfg.basic.test_file_base, f"visual_haystack_{img}.json"
        )

        if is_list_topk and solver.supports_multi_topk():
            # Multi-topk mode: encode vision tokens once, run retrieval+decode per topk
            topk_output_dirs = {}
            for tk in topk_values:
                tk_label = tk if isinstance(tk, int) else f"{tk}"
                tk_dir = os.path.join(cfg.basic.output_dir.replace(
                    f"topk_{raw_topk}", f"topk_{tk_label}"), f"{img}_images")
                os.makedirs(tk_dir, exist_ok=True)
                topk_output_dirs[tk] = tk_dir

            solver.image_counts = img
            logging.info(
                f"Processing case with {img} images, multi-topk={topk_values}"
            )

            solver.run_fast_multi_topk(
                test_file, topk_values, topk_output_dirs,
            )

            for tk in topk_values:
                tk_label = tk if isinstance(tk, int) else f"{tk}"
                flag = cfg.solver.flag_save_name
                logging.info(f"Running evaluation for topk={tk_label}, {img} images")
                if cfg.basic.mode == "multi_needle":
                    run_eval(topk_output_dirs[tk], cfg.basic.mode, flag)
                elif cfg.basic.position_exp:
                    run_detailed_eval(topk_output_dirs[tk], cfg.basic.mode)
                else:
                    run_eval(topk_output_dirs[tk], cfg.basic.mode, flag)

            all_topk_output_dirs[img] = topk_output_dirs
            print(f"Done. multi-topk={topk_values}, image_counts: {img}\n")

        else:
            # Single-topk mode (original behavior)
            sub_dir_name = os.path.join(cfg.basic.output_dir, f"{img}_images")
            os.makedirs(sub_dir_name, exist_ok=True)
            solver.image_counts = img
            logging.info(
                f"Processing case with {img} images: data written to {sub_dir_name}"
            )

            if cfg.basic.mode == "multi_needle":
                assert cfg.basic.position_exp is False
                solver.run_fast(test_file, sub_dir_name)
                logging.info(f"Running evaluation for ({cfg.solver.name},{cfg.basic.mode}, {img} images)")
                run_eval(sub_dir_name, cfg.basic.mode, cfg.solver.flag_save_name)
            else:
                if cfg.basic.position_exp:
                    solver.run_detailed(test_file, sub_dir_name)
                    logging.info(
                        f"Running evaluation for ({cfg.solver.name},{cfg.basic.mode}, {img} images)"
                    )
                    run_detailed_eval(sub_dir_name, cfg.basic.mode)
                else:
                    solver.run_fast(test_file, sub_dir_name)
                    logging.info(
                        f"Running evaluation for ({cfg.solver.name},{cfg.basic.mode}, {img} images)"
                    )
                    run_eval(sub_dir_name, cfg.basic.mode, cfg.solver.flag_save_name)

            print(f"Done. flag_save_name: {cfg.solver.flag_save_name}, image_counts: {img}\n")

    # After all image counts: generate multi-topk summary if applicable
    if is_list_topk and len(topk_values) > 1 and all_topk_output_dirs:
        summary_dir = cfg.basic.output_dir.replace(f"topk_{raw_topk}", "topk_summary")
        summarize_multi_topk(
            topk_values=topk_values,
            image_counts_list=list(cfg.basic.image_counts),
            topk_output_dirs_per_img=all_topk_output_dirs,
            save_dir=summary_dir,
        )


if __name__ == "__main__":
    main()
