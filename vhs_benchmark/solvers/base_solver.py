from tqdm import tqdm
import copy
import random
import json
import os
import numpy as np
import torch


class Solver:
    """Base class for a Visual Haystacks solver.

    A solver answers a yes/no question about one **needle** image hidden among
    distractors, and reports which image it retrieved. Adding a backbone means
    subclassing this and implementing the generation methods below; the
    evaluation loops, seeding, shuffling and result format are handled here so
    every backbone is measured identically.

    Implement:
      generate(prompt, image_paths)              -> (response, log)
          Required. One answer for one sample at the solver's current topk.
      generate_multi_topk(prompt, image_paths, topk_values)
                                                 -> {topk: (response, log)}
          Optional. Encode the images once and produce an answer per topk.
          Defining it opts the solver into the multi-topk fast path, which
          main_multiple_topK.py selects when `solver.topk` is a list.

    `log` is a dict; recall is computed from its retrieval entries, so a solver
    that retrieves must record which image indices it picked.

    Available to subclasses, set per sample before generate() is called:
      self.gt_pos_idx   index of the needle in the shuffled image list
      self.gt           the ground-truth answer string
      self.needle       the needle description used by use_needle_query
    """

    def __init__(self, image_root, debug_mode):
        self.solver_name = "Base Solver"
        self.image_root = image_root
        self.debug_mode = debug_mode

    def preprocessing(self):
        """Hook run once before a test file (e.g. load the model). Called by
        run_fast and run_fast_multi_topk."""
        pass

    def generate(self, prompt, image_paths, **kwargs):
        """Answer one sample. Returns (response, log). Must be implemented."""
        raise NotImplementedError

    def generate_multi_topk(self, prompt, image_paths, topk_values):
        """Answer one sample at several topk values, encoding the images once.

        Returns {topk: (response, log)}. Optional: solvers that do not override
        it fall back to the single-topk path.
        """
        raise NotImplementedError

    @classmethod
    def supports_multi_topk(cls):
        """True when this solver overrides generate_multi_topk. Checked by
        main_multiple_topK.py to pick the fast path -- do not test with
        hasattr(), which is true for every subclass via this base class."""
        return cls.generate_multi_topk is not Solver.generate_multi_topk

    def run_detailed(self, test_file, output_dir):
        # Only support single mode, ablating needle position
        self.preprocessing()
        test_data = json.load(open(test_file, "r"))
        if self.debug_mode:
            test_data = test_data[::10]

        for idx, entry in tqdm(enumerate(test_data), total=len(test_data)):
            output_fname = os.path.join(output_dir, f"{idx:03d}.json")
            # Single Needle: For the image with [xxx], is there a [yyy]?
            prompt = (
                "You are given a set of images. Please answer the following question in Yes or No: "
                + entry["conversations"][0]["value"]
            )
            # shuffle input iamge orderings
            num_images = len(entry["pos_image"]) + len(entry["neg_image"])
            interval = max(int(num_images // 10), 1)
            for needle_pos in range(0, num_images, interval):
                image_lists = (
                    entry["neg_image"][:needle_pos]
                    + entry["pos_image"]
                    + entry["neg_image"][needle_pos:]
                )
                # use the right image root directory
                image_paths = [
                    os.path.join(self.image_root, img) for img in image_lists
                ]
                response, log_msg = self.generate(
                    prompt, image_paths
                )  # Adjusted to use self.generate
                # Store the result in the entry
                if "response" not in entry:
                    entry["response"] = []
                entry["response"].append(response)

            with open(output_fname, "w") as f:
                json.dump(entry, f, indent=2)

    def set_all_seeds(self, seed: int):
        os.environ["PYTHONHASHSEED"] = str(seed)

        random.seed(seed)
        np.random.seed(seed)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def run_fast(self, test_file, output_dir):
        BASE_SEED = 2026
        self.set_all_seeds(BASE_SEED)

        self.preprocessing()
        test_data = json.load(open(test_file, "r"))
        if self.debug_mode:
            test_data = test_data[::10]

        for idx, entry in tqdm(enumerate(test_data), total=len(test_data)):

            output_fname = os.path.join(output_dir, f"{idx:03d}.json")
            if os.path.exists(output_fname):
                continue

            prompt = (
                "You are given a set of images. Please answer the following question in Yes or No: "
                + entry["conversations"][0]["value"]
            )
            # shuffle input iamge orderings
            image_lists = entry["pos_image"] + entry["neg_image"]
            rng = np.random.default_rng(BASE_SEED + idx)
            image_lists = list(rng.permutation(image_lists))

            gt_pos_idx = image_lists.index(entry["pos_image"][0])
            self.gt = entry["conversations"][1]["value"]
            # use the right image root directory
            image_paths = [os.path.join(self.image_root, img) for img in image_lists]
            # set the ground truth position and needle for retrieval
            self.gt_pos_idx = gt_pos_idx
            self.needle = entry["needle"]
            response, log_msg = self.generate(
                prompt, image_paths
            )  # Adjusted to use self.generate
            # Store the result in the entry
            entry["result"] = {
                "image_paths": image_lists,
                "gt_pos_idx": gt_pos_idx,
                "response": response,
                "log": log_msg,
            }
            with open(output_fname, "w") as f:
                json.dump(entry, f, indent=2)

    def run_fast_multi_topk(self, test_file, topk_values, topk_output_dirs):
        """Evaluate every sample at several topk values, encoding each sample's
        images once. Mirrors run_fast's seeding, shuffling and result format so
        the two paths are comparable; the only difference is that retrieval and
        decoding are repeated per topk.

        Resumable: a sample is skipped only when every requested topk already has
        its file, and only the missing topk values are recomputed.
        """
        BASE_SEED = 2026
        self.set_all_seeds(BASE_SEED)
        self.preprocessing()
        test_data = json.load(open(test_file, "r"))
        if self.debug_mode:
            test_data = test_data[::10]

        for idx, entry in tqdm(enumerate(test_data), total=len(test_data)):
            output_fnames = {
                tk: os.path.join(topk_output_dirs[tk], f"{idx:03d}.json")
                for tk in topk_values
            }
            if all(os.path.exists(f) for f in output_fnames.values()):
                continue

            prompt = (
                "You are given a set of images. Please answer the following question in Yes or No: "
                + entry["conversations"][0]["value"]
            )
            image_lists = entry["pos_image"] + entry["neg_image"]
            rng = np.random.default_rng(BASE_SEED + idx)
            image_lists = list(rng.permutation(image_lists))

            self.gt_pos_idx = image_lists.index(entry["pos_image"][0])
            self.gt = entry["conversations"][1]["value"]
            self.needle = entry.get("needle", None)
            image_paths = [os.path.join(self.image_root, img) for img in image_lists]

            pending = [tk for tk in topk_values if not os.path.exists(output_fnames[tk])]
            results = self.generate_multi_topk(prompt, image_paths, pending)

            for tk, (response, log_msg) in results.items():
                out_entry = copy.deepcopy(entry)
                out_entry["result"] = {
                    "image_paths": image_lists,
                    "gt_pos_idx": self.gt_pos_idx,
                    "response": response,
                    "log": log_msg,
                }
                with open(output_fnames[tk], "w") as f:
                    json.dump(out_entry, f, indent=2)
