import os
import math
import argparse

import pandas as pd
import torch
from tqdm import tqdm
from decord import VideoReader, cpu
from logzero import logger

import numpy as np


class BaseVQA:
    def __init__(self, anno, save_dir, sample_fps,
                 qa_model, qa_processor=None,
                 num_chunks=None, chunk_idx=None,
                 retrieve_size=64, chunk_size=1, 
                 use_gt_frames=False, evenly_sample=False, dataset=None) -> None:

        self.sample_fps = sample_fps

        self.qa_model = qa_model
        self.qa_processor = qa_processor

        # Retrieval Hyperparams
        assert chunk_size <= retrieve_size, f'chunk_size: {chunk_size}, retrieve_size: {retrieve_size}'
        self.retrieve_size = retrieve_size
        self.chunk_size = chunk_size

        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx
        if num_chunks is not None:
            anno = self.get_chunk(anno, num_chunks, chunk_idx)
        self.anno = anno

        self.save_dir = save_dir
        self.choice_letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        self.record = {(self.retrieve_size, self.chunk_size): []}

        self.dataset = dataset
        self.use_gt_frames = use_gt_frames
        self.evenly_sample = evenly_sample

    def split_list(self, lst, n):
        """Split a list into n (roughly) equal-sized chunks"""
        chunk_size = math.ceil(len(lst) / n)  # integer division
        return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]

    def get_chunk(self, lst, n, k):
        chunks = self.split_list(lst, n)
        return chunks[k]

    def load_video(self, video_path, window=None):
        # Resize during decoding if target resolution is set — much faster than
        # loading full-res (e.g. 1920×1440) and resizing later in the processor.
        # num_threads=0 lets decord size its decode pool to the machine; decoding
        # is the dominant cost of a run and a hard cap wastes cores (measured
        # 1.6x slower at num_threads=4 on a 128-core host).
        vr_kwargs = dict(ctx=cpu(0), num_threads=0)
        if hasattr(self, 'target_pixels') and self.target_pixels:
            import math
            side = int(math.sqrt(self.target_pixels))
            vr_kwargs['width'] = side
            vr_kwargs['height'] = side
        vr = VideoReader(video_path, **vr_kwargs)
        fps = round(vr.get_avg_fps())

        if window is not None:
            start_frame, end_frame = int(window[0] * fps), int(window[1] * fps)
            frame_idx = list(range(start_frame, min(end_frame + 1, len(vr))))
        elif self.evenly_sample:
            frame_idx = list(sorted(set(np.linspace(0, len(vr) - 1, self.retrieve_size, dtype=int).tolist())))
            sampled_idx = [int(i / fps * self.sample_fps) for i in frame_idx]
        else:
            frame_idx = [i for i in range(0, len(vr), int(fps / self.sample_fps))]

        if self.sample_fps > 1:
            chunk_size = int(self.sample_fps)
            chunks = np.array_split(frame_idx, max(1, int(np.ceil(len(frame_idx) / chunk_size))))
            batches = []
            for ch in chunks:
                if len(ch) == 0:
                    continue
                batches.append(vr.get_batch(ch.tolist()).asnumpy())
            video = np.concatenate(batches, axis=0) if len(batches) > 1 else batches[0]
        else:
            video = vr.get_batch(frame_idx).asnumpy()

        logger.debug(f'video shape: {video.shape}')
        if self.evenly_sample:
            return video, sampled_idx
        return video

    def extract_characters_regex(self, s):
        s = s.strip()
        if ")" in s:
            index = s.index(")")
            pred = s[index - 1 : index]
            return pred
        else:
            return s[0]

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        pass

    def analyze(self, debug=False):
        save_dir = f'{self.save_dir}/results.csv'
        # Load previously saved results if they exist
        if os.path.exists(save_dir):
            stored_df = pd.read_csv(save_dir)
            existing_pairs = set(zip(stored_df['video_id'], stored_df['question']))
        else:
            stored_df = pd.DataFrame()
            existing_pairs = set()

        video_annos = self.anno.copy()
        new_annos = []

        for video_sample in video_annos:
            video_id = video_sample['video_id']
            convs = video_sample['conversations']

            # Filter out already processed conversations
            remaining_convs = [
                conv for conv in convs
                if (video_id, conv['question']) not in existing_pairs
            ]

            # Only keep if something new remains
            if remaining_convs:
                new_sample = video_sample.copy()
                new_sample['conversations'] = remaining_convs
                new_annos.append(new_sample)

        print(f"Load stored results: {len(existing_pairs)} existing_pairs, remaining {len(new_annos)} videos")
        new_annos = new_annos[:1] if debug else new_annos
        save_every = max(1, len(new_annos) // 10)  # save ~10 times during the run
        for vid_idx, video_sample in enumerate(tqdm(new_annos)):
            logger.debug(f'video_id: {video_sample["video_id"]}')
            self.analyze_a_video(video_sample)

            # Save periodically for resume, and always at the end
            if (vid_idx + 1) % save_every == 0 or vid_idx == len(new_annos) - 1:
                dfs = []
                for (retrieve_size, chunk_size), dict_list in self.record.items():
                    df = pd.DataFrame(dict_list)
                    df['retrieve_size'] = retrieve_size
                    df['chunk_size'] = chunk_size
                    dfs.append(df)
                final_df = pd.concat(dfs, ignore_index=True)
                final_df.to_csv(f'{self.save_dir}/{self.num_chunks}_{self.chunk_idx}.csv', index=False)


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes'):
        return True
    elif value.lower() in ('false', '0', 'no'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
