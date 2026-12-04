# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from fairseq2.models.wav2vec2 import Wav2Vec2EncoderConfig

from omnilingual_asr.models.inference.pipeline import (
    split_streaming_segments,
    trim_short_final_segment,
)
from omnilingual_asr.models.wav2vec2_llama.config import Wav2Vec2LlamaStreamingConfig

_CONFIG = Wav2Vec2LlamaStreamingConfig()
SEGMENT = int(_CONFIG.segment_secs * _CONFIG.sample_rate)  # 15 s
MIN_SEGMENT = _CONFIG.sample_rate * _CONFIG.min_audio_ms // 1000  # 25 ms


def _num_encoder_frames(num_samples: int) -> int:
    """Frames produced by the wav2vec2 feature extractor for `num_samples` samples."""
    for _, kernel, stride in Wav2Vec2EncoderConfig().feature_extractor_layer_descs:
        num_samples = (num_samples - kernel) // stride + 1
    return num_samples


def _trim(seq_lens: list[int]) -> list[int]:
    return trim_short_final_segment(
        torch.tensor(seq_lens), SEGMENT, MIN_SEGMENT
    ).tolist()


def _split(seq_lens: list[int]):
    seqs = torch.zeros(len(seq_lens), max(seq_lens))
    return split_streaming_segments(seqs, torch.tensor(seq_lens), SEGMENT, MIN_SEGMENT)


def test_threshold_covers_the_feature_extractor_receptive_field():
    assert _num_encoder_frames(MIN_SEGMENT - 1) < 1
    assert _num_encoder_frames(MIN_SEGMENT) >= 1


def test_short_final_segment_is_trimmed():
    assert _trim([SEGMENT + 1]) == [SEGMENT]
    assert _trim([SEGMENT + MIN_SEGMENT]) == [SEGMENT]
    assert _trim([3 * SEGMENT + 17]) == [3 * SEGMENT]


def test_encodable_final_segment_is_kept():
    assert _trim([SEGMENT + MIN_SEGMENT + 1]) == [SEGMENT + MIN_SEGMENT + 1]
    assert _trim([2 * SEGMENT]) == [2 * SEGMENT]
    assert _trim([SEGMENT - 1]) == [SEGMENT - 1]


def test_audio_without_a_full_segment_is_never_trimmed():
    # Trimming these would leave nothing to transcribe.
    assert _trim([MIN_SEGMENT]) == [MIN_SEGMENT]
    assert _trim([1]) == [1]


def test_split_single_input_with_short_tail():
    segments, segment_lens, n_segments = _split([SEGMENT + 200])

    assert [s.shape for s in segments] == [torch.Size([1, SEGMENT])]
    assert segment_lens == [[SEGMENT]]
    assert n_segments.tolist() == [1]


def test_split_batch_with_short_tail_and_longer_input():
    # The tail of the first input fits in the padded tensor, but would give 0 frames.
    segments, segment_lens, n_segments = _split([SEGMENT + 200, SEGMENT + 48_000])

    assert [s.size(1) for s in segments] == [SEGMENT, 48_000]
    assert segment_lens == [[SEGMENT, SEGMENT], [0, 48_000]]
    assert n_segments.tolist() == [1, 2]


def test_split_invariants_on_random_batches():
    generator = torch.Generator().manual_seed(0)
    for _ in range(200):
        batch_size = int(torch.randint(1, 5, (1,), generator=generator))
        # Lengths from 1 segment to 4 segments, with tails around the threshold.
        full = torch.randint(1, 4, (batch_size,), generator=generator) * SEGMENT
        tail = torch.randint(0, 2 * MIN_SEGMENT, (batch_size,), generator=generator)
        seq_lens = (full + tail).tolist()

        segments, segment_lens, n_segments = _split(seq_lens)
        trimmed = _trim(seq_lens)

        assert len(segments) == len(segment_lens) == int(n_segments.max())
        for b in range(batch_size):
            lens = [seg[b] for seg in segment_lens]
            nonzero = [n for n in lens if n > 0]
            assert sum(lens) == trimmed[b]
            assert len(nonzero) == n_segments[b]
            assert all(_num_encoder_frames(n) >= 1 for n in nonzero)
        for segment, lens in zip(segments, segment_lens):
            assert segment.size(1) == max(lens)
