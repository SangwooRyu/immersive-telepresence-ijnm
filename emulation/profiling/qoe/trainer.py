"""Offline runtime-QoE training for one personalized head avatar."""

from __future__ import annotations

import random
import time
from typing import Any, Mapping

import torch
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)

from emulation.core.utils.loss_utils import huber_loss


class QoETrainer:
    """Train and evaluate a single avatar using the runtime QoE protocol."""

    def __init__(
        self,
        avatar: Any,
        peer_id: str,
        frame_manager: Any,
        motion_manager: Any,
        training_config: Mapping[str, int],
    ) -> None:
        self.avatar = avatar
        self.peer_id = peer_id
        self.frame_manager = frame_manager
        self.motion_manager = motion_manager
        self.device = avatar.device
        self.training_config = training_config

    def train_online(self, setup_training: bool = True, verbose: bool = True) -> dict[str, Any]:
        """Train with a sliding window and evaluate only the runtime window."""
        max_iterations = self.training_config["max_iterations"]
        iterations_per_update = self.training_config["iterations_per_update"]
        sliding_window_size = self.training_config["sliding_window_size"]
        evaluation_window_size = self.training_config["evaluation_window_size"]
        eval_interval = self.training_config["eval_interval"]
        start_iteration = self.training_config["start_iteration"]

        if verbose:
            print("Run online training..")

        if setup_training:
            self.avatar.training_setup(self.peer_id)

        num_frames = len(self.frame_manager)
        train_indices = list(range(num_frames))
        valid_motion_indices = set(self.motion_manager.get_valid_frame_indices(num_frames))
        train_indices = [idx for idx in train_indices if idx in valid_motion_indices]
        if not train_indices:
            raise ValueError("No trainable frames have motion parameters.")

        eval_history = []
        iteration = start_iteration
        target_iteration = start_iteration + max_iterations

        self._synchronize()
        start = time.time()

        while iteration < target_iteration:
            for pos, cur_idx in enumerate(train_indices):
                window_start = max(0, pos - sliding_window_size + 1)
                window_indices = train_indices[window_start : pos + 1]

                for _ in range(iterations_per_update):
                    loss_all = 0.0
                    valid_window_count = 0
                    for idx in window_indices:
                        motion = self.motion_manager.get_motion(idx)
                        if motion is None:
                            continue

                        gt_img = self.frame_manager.get_frame(idx).to(self.device)
                        motion = self.motion_manager.to_device(motion, self.device)
                        out = self.avatar.render(self.peer_id, motion)
                        loss_all += huber_loss(out["rgb"], gt_img, 0.1)
                        valid_window_count += 1

                    if valid_window_count == 0:
                        continue

                    (loss_all / valid_window_count).backward()
                    with torch.no_grad():
                        self.avatar.optimizer.step()
                        self.avatar.deform_optimizer.step()
                        self.avatar.optimizer.zero_grad(set_to_none=True)
                        self.avatar.deform_optimizer.zero_grad(set_to_none=True)

                    if iteration % eval_interval == 0:
                        eval_start = cur_idx + 1
                        eval_end = eval_start + evaluation_window_size
                        if eval_end <= num_frames:
                            avg_psnr, avg_ssim = self.eval_frames(range(eval_start, eval_end))
                            if avg_psnr is not None and avg_ssim is not None:
                                result = {
                                    "iter": iteration,
                                    "frame_idx": cur_idx + 1,
                                    "psnr": avg_psnr,
                                    "ssim": avg_ssim,
                                }
                                eval_history.append(result)
                                if verbose:
                                    print(
                                        f"[Iter {iteration:5d}] Frame {cur_idx + 1:4d} | "
                                        f"PSNR: {avg_psnr:.3f} dB | SSIM: {avg_ssim:.4f}"
                                    )

                    iteration += 1
                    if iteration >= target_iteration:
                        break

                if iteration >= target_iteration:
                    break

        self._synchronize()
        if verbose:
            print(f"Finish online training ({time.time() - start:.2f} s)")

        return {
            "seq_name": self.peer_id,
            "window_size": sliding_window_size,
            "evaluation_window_size": evaluation_window_size,
            "eval_mode": "runtime",
            "start_iteration": start_iteration,
            "end_iteration": iteration,
            "num_iterations": iteration - start_iteration,
            "num_frames": num_frames,
            "num_motion_frames": len(valid_motion_indices),
            "num_skipped_motion_frames": num_frames - len(valid_motion_indices),
            "eval_interval": eval_interval,
            "history": eval_history,
        }


    def train(
        self,
        max_iterations: int = 5000,
        test_num_frames: int = 400,
        report_interval: int = 100,
    ) -> list[Any]:
        """Run the legacy offline training loop retained for reference.

        QoE profiling uses :meth:`train_online`; this method intentionally is
        not invoked by the QoE runner.
        """
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if report_interval < 1:
            raise ValueError("report_interval must be positive")

        print("Run training (FlashAvatar)")
        self.avatar.training_setup(self.peer_id)

        num_frames = len(self.frame_manager)
        train_end = num_frames - test_num_frames
        if train_end <= 0:
            raise ValueError("test_num_frames must be smaller than the number of frames")

        valid_motion_indices = set(self.motion_manager.get_valid_frame_indices(train_end))
        train_indices = [idx for idx in range(train_end) if idx in valid_motion_indices]
        if not train_indices:
            raise ValueError("No trainable frames have motion parameters.")

        test_motion = self.motion_manager.get_motion(train_indices[0])
        test_motion = self.motion_manager.to_device(test_motion, self.device)
        results = []

        self._synchronize()
        start = time.time()
        indices = []
        for iteration in range(1, max_iterations + 1):
            if not indices:
                indices = list(train_indices)
                random.shuffle(indices)
            target_idx = indices.pop(random.randint(0, len(indices) - 1))

            ground_truth = self.frame_manager.get_frame(target_idx).to(self.device)
            motion = self.motion_manager.get_motion(target_idx)
            motion = self.motion_manager.to_device(motion, self.device)
            prediction = self.avatar.render(self.peer_id, motion)["rgb"]
            loss = huber_loss(prediction, ground_truth, 0.1)
            loss.backward()

            with torch.no_grad():
                if iteration < max_iterations:
                    self.avatar.optimizer.step()
                    self.avatar.deform_optimizer.step()
                    self.avatar.optimizer.zero_grad(set_to_none=True)
                    self.avatar.deform_optimizer.zero_grad(set_to_none=True)

                if iteration % report_interval == 0:
                    print(f"step: {iteration} ({time.time() - start:.0f} s after training start)")
                    print(f"[Loss] loss_huber: {loss.item():.5f}")
                    results.append(self.avatar.render(self.peer_id, test_motion)["rgb"])

        self._synchronize()
        print(f"Finish training ({time.time() - start:.2f} s)")
        return results

    def eval_frames(self, frame_indices: Any) -> tuple[float | None, float | None]:
        """Return mean PSNR and SSIM for a runtime evaluation frame range."""
        deform_net = self.avatar.peer_states[self.peer_id].deform_net
        was_training = deform_net.training
        deform_net.eval()

        psnr_sum = 0.0
        ssim_sum = 0.0
        valid_count = 0
        try:
            with torch.no_grad():
                for idx in frame_indices:
                    motion = self.motion_manager.get_motion(idx)
                    if motion is None:
                        continue

                    gt_img = self.frame_manager.get_frame(idx).to(self.device)
                    motion = self.motion_manager.to_device(motion, self.device)
                    prediction = self.avatar.render(self.peer_id, motion)["rgb"].unsqueeze(0)
                    ground_truth = gt_img.unsqueeze(0)
                    psnr_sum += peak_signal_noise_ratio(
                        prediction, ground_truth, data_range=1.0
                    ).item()
                    ssim_sum += structural_similarity_index_measure(
                        prediction, ground_truth, data_range=1.0
                    ).item()
                    valid_count += 1
        finally:
            deform_net.train(was_training)

        if valid_count == 0:
            return None, None
        return psnr_sum / valid_count, ssim_sum / valid_count

    def _synchronize(self) -> None:
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)


    @staticmethod
    def _validate_training_config(training_config: Mapping[str, int]) -> dict[str, int]:
        required_keys = (
            "max_iterations",
            "iterations_per_update",
            "sliding_window_size",
            "evaluation_window_size",
            "eval_interval",
            "start_iteration",
        )
        config = {}
        for key in required_keys:
            value = training_config.get(key)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"training_config[{key!r}] must be an integer")
            if key != "start_iteration" and value < 1:
                raise ValueError(f"training_config[{key!r}] must be positive")
            if key == "start_iteration" and value < 0:
                raise ValueError("training_config['start_iteration'] must be non-negative")
            config[key] = value
        return config
