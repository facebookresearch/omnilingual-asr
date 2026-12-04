# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Final, List, Tuple

import numpy as np
import torch
import torchaudio.functional as F
from fairseq2.data._memory import MemoryBlock
from fairseq2.data.audio import AudioDecoder
from fairseq2.data.data_pipeline import (
    CollateOptionsOverride,
    Collater,
    DataPipeline,
    DataPipelineBuilder,
    FileMapper,
    read_sequence,
)
from fairseq2.data.tokenizers import Tokenizer
from fairseq2.data.tokenizers.hub import load_tokenizer
from fairseq2.datasets.batch import Seq2SeqBatch
from fairseq2.logging import get_log_writer
from fairseq2.models.hub import load_model
from fairseq2.models.wav2vec2.asr import Wav2Vec2AsrModel
from fairseq2.nn.batch_layout import BatchLayout
from numpy.typing import NDArray

from omnilingual_asr.datasets.utils.audio import add_waveform_processing
from omnilingual_asr.models.wav2vec2_llama.beamsearch import (
    Wav2Vec2LlamaBeamSearchSeq2SeqGenerator,
)
from omnilingual_asr.models.wav2vec2_llama.config import (
    ModelType,
    Wav2Vec2LlamaStreamingConfig,
)
from omnilingual_asr.models.wav2vec2_llama.model import (
    Wav2Vec2LlamaBeamSearchConfig,
    Wav2Vec2LlamaModel,
)
from omnilingual_asr.models.wav2vec2_llama.syntax import Modality, ModalityInput

log = get_log_writer(__name__)

AudioInput = (
    List[Path]
    | List[str]
    | List[str | Path]
    | List[bytes]
    | List[NDArray[np.int8]]
    | List[bytes | NDArray[np.int8]]
    | List[Dict[str, Any]]
)

MAX_ALLOWED_AUDIO_SEC: Final = 40


@dataclass
class ContextExample:
    """
    Represents a single context example with audio and text.

    Args:
        audio: Audio input (same formats as AudioInput)
        text: Corresponding text transcription
    """

    audio: str | Path | bytes | NDArray[np.int8] | Dict[str, Any]
    text: str


def resample_to_16khz(
    audio_data: Dict[str, Any], target_sample_rate: int = 16000
) -> Dict[str, Any]:
    """
    Resample audio waveform to target sample rate (16kHz by default).

    Args:
        audio_data: Dictionary containing 'waveform' and 'sample_rate' keys
        target_sample_rate: Target sample rate (default: 16000)

    Returns:
        Dictionary with resampled waveform and updated sample rate
    """
    waveform = audio_data["waveform"]
    current_sample_rate = audio_data["sample_rate"]

    if current_sample_rate != target_sample_rate:
        # Resample the waveform using torchaudio functional
        log.debug(f"Resampling from {current_sample_rate}Hz to {target_sample_rate}Hz")

        # Different audio reading mechanisms can cause the shape to be either (channels, time)
        # or (time, channels). We go heuristically by the longer axis to enforce (channels, time)
        # is going to F.resample, and (time, channels) is returned
        assert len(waveform.shape) <= 2
        need_transpose = (
            len(waveform.shape) > 1 and waveform.shape[0] > waveform.shape[1]
        )
        if need_transpose:
            waveform = waveform.transpose(1, 0)
        waveform = F.resample(
            waveform,
            orig_freq=current_sample_rate,
            new_freq=target_sample_rate,
        )
        if need_transpose:
            waveform = waveform.transpose(1, 0)
        audio_data["sample_rate"] = target_sample_rate
        audio_data["waveform"] = waveform

    return audio_data


def repeat_to_max_len(
    lists: List[List[ContextExample]], max_len: int
) -> List[List[ContextExample]]:
    """Repeats each inner list of `lists` until it reaches the `max_len`.
    This is used to replicate context examples to fit the zero-shot model training setup, which always
    saw exactly `max_len` context examples for low-resource languages.

    If more than `max_len` examples are provided we trim them down to `max_len`.
    """

    def extend_list(lst):
        repetitions = (max_len // len(lst)) + 1
        return (lst * repetitions)[:max_len]

    return [extend_list(lst) for lst in lists]


def trim_short_final_segment(
    seq_lens: torch.Tensor, segment_samples: int, min_segment_samples: int
) -> torch.Tensor:
    """Drops a final streaming segment that is too short to encode.

    Streaming models transcribe audio in segments of `segment_samples`. When an input is
    a few samples longer than a multiple of the segment size, its last segment is shorter
    than the receptive field of the wav2vec2 feature extractor and the encoder fails.
    Training drops these residues (see `Wav2Vec2LlamaModel.prepare_streaming_batch`), so
    inference does the same: a residue of at most `min_segment_samples` is trimmed, as
    long as at least one full segment remains.

    With the default `min_audio_ms` of 25 ms (400 samples at 16 kHz), the threshold
    matches the receptive field of the feature extractor, so every remaining segment
    yields at least one encoder frame.

    Returns the new sequence lengths.
    """
    residues = seq_lens % segment_samples
    trim_mask = (
        (residues > 0)
        & (residues <= min_segment_samples)
        & (seq_lens > segment_samples)
    )
    return torch.where(trim_mask, seq_lens - residues, seq_lens)


def split_streaming_segments(
    seqs: torch.Tensor,
    seq_lens: torch.Tensor,
    segment_samples: int,
    min_segment_samples: int,
) -> Tuple[List[torch.Tensor], List[List[int]], torch.Tensor]:
    """Splits a padded audio batch into the segments decoded by streaming models.

    A final residue of at most `min_segment_samples` is dropped first, see
    `trim_short_final_segment`.

    Returns the segments (each `[batch, <= segment_samples]`), the length of every sample
    in every segment (0 once the sample has ended), and the number of segments per sample.
    """
    seq_lens = trim_short_final_segment(seq_lens, segment_samples, min_segment_samples)
    seqs = seqs[:, : int(seq_lens.max())]
    n_segments = torch.ceil(seq_lens / segment_samples).int()

    segments = list(torch.split(seqs, segment_samples, 1))
    segment_lens = [
        torch.clamp(seq_lens - i * segment_samples, min=0, max=segment_samples).tolist()
        for i in range(len(segments))
    ]
    return segments, segment_lens, n_segments


def assert_max_length(
    audio_data: Dict[str, Any], target_sample_rate: int = 16000
) -> Dict[str, Any]:
    waveform = audio_data["waveform"]
    current_sample_rate = audio_data["sample_rate"]
    waveform_len_s = len(waveform) / current_sample_rate
    if waveform_len_s > MAX_ALLOWED_AUDIO_SEC:
        raise ValueError(f"Max audio length is capped at {MAX_ALLOWED_AUDIO_SEC}s")
    return audio_data


class ASRInferencePipeline:

    def __init__(
        self,
        model_card: str | None,
        *,
        model: Wav2Vec2LlamaModel | Wav2Vec2AsrModel | None = None,
        tokenizer: Tokenizer | None = None,
        device: str | None | torch.device = None,
        dtype: torch.dtype = torch.bfloat16,
        beam_search_config: Wav2Vec2LlamaBeamSearchConfig | None = None,
    ) -> None:
        """
        Initialize the inference pipeline.

        Args:
            model_card: Model card name to load from the hub (mutually exclusive with model/tokenizer)
                Recommended to use model_card for inference !

            model: Pre-loaded Wav2Vec2LlamaModel instance (mutually exclusive with model_card)
            tokenizer: Pre-loaded Tokenizer instance (mutually exclusive with model_card)
            device: Device to run inference on
            dtype: Data type for model inference
            beam_search_config: Optional beam search configuration

        Raises:
            ValueError: If both model_card and (model/tokenizer) are provided, or if model/tokenizer are provided without each other
        """
        # Validate mutually exclusive arguments
        if model_card is not None and (model is not None or tokenizer is not None):
            raise ValueError(
                "model_card is mutually exclusive with model/tokenizer. "
                "Provide either model_card OR both model and tokenizer."
            )

        if (model is None) != (tokenizer is None):
            raise ValueError(
                "Both model and tokenizer must be provided together when not using model_card"
            )

        if model_card is None and (model is None or tokenizer is None):
            raise ValueError(
                "Must provide either model_card OR both model and tokenizer"
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device) if isinstance(device, str) else device
        self.dtype = dtype

        # Load or use provided model and tokenizer
        if model_card is not None:
            # Load from model card (original behavior)
            log.info(f"Loading model from model card: {model_card}")
            self.model = load_model(model_card, device=self.device, dtype=self.dtype)

            # Load tokenizer from model card
            log.info(f"Loading tokenizer from model card: {model_card}")
            self.tokenizer = load_tokenizer(model_card)
        else:
            # Use provided model and tokenizer
            assert isinstance(tokenizer, Tokenizer)
            assert isinstance(model, (Wav2Vec2LlamaModel, Wav2Vec2AsrModel))
            log.info("Using provided model and tokenizer")
            self.model = model
            self.model = self.model.to(
                device=self.device
            )  # TODO avoid moving buffers to dtype
            self.tokenizer = tokenizer

        # Set model to evaluation mode

        self.model.eval()

        # Set up beam search
        if beam_search_config is None:
            beam_search_config = Wav2Vec2LlamaBeamSearchConfig(
                nbest=1,
                length_norm=False,
            )
        else:
            assert isinstance(beam_search_config, Wav2Vec2LlamaBeamSearchConfig)

        # cursed logic
        self.streaming_config: Wav2Vec2LlamaStreamingConfig = (
            Wav2Vec2LlamaStreamingConfig()
        )
        if isinstance(self.model, Wav2Vec2LlamaModel) and hasattr(
            self.model, "streaming_config"
        ):
            self.streaming_config = self.model.streaming_config

        self.beam_search_generator = None
        if isinstance(self.model, Wav2Vec2LlamaModel):
            self.beam_search_generator = Wav2Vec2LlamaBeamSearchSeq2SeqGenerator(
                model=self.model,
                config=beam_search_config,
                streaming_config=self.streaming_config,
            )

        # Set up tokenizer decoder
        assert self.tokenizer is not None  # Should always be non-None at this point
        self.token_decoder = self.tokenizer.create_decoder(skip_special_tokens=True)
        self.token_encoder = self.tokenizer.create_encoder()

        # Set up audio processor
        self.audio_decoder = AudioDecoder(dtype=torch.float32)
        self.file_mapper = FileMapper(cached_fd_count=200)
        pad_idx = getattr(self.tokenizer.vocab_info, "pad_idx", 0)
        text_collate_opts = CollateOptionsOverride("text", pad_value=pad_idx)

        self.full_collater = Collater(
            pad_value=0, overrides=[text_collate_opts]  # Default pad value for audio
        )
        self.collater_audio = Collater(pad_value=0)
        self.collater_text = Collater(pad_value=pad_idx)

        model_source = (
            f"model_card={model_card}" if model_card else "provided model/tokenizer"
        )
        log.info(
            f"Pipeline initialized on {self.device} with dtype {self.dtype} using {model_source}"
        )

    def _create_batch_simple(
        self, wavs_langs: List[Tuple[torch.Tensor, str | None]]
    ) -> Seq2SeqBatch:
        """Create a Seq2SeqBatch from audio tensors using fairseq2 utilities."""
        # Create audio data structure similar to ASR task
        audio_examples = []
        for item in wavs_langs:
            audio_examples.append(
                {
                    "audio_feature": item[0],
                    "text": torch.tensor(
                        [0], dtype=torch.int64
                    ),  # Dummy text for inference
                }
            )

        # Use Collater with proper pad_value for audio (0) and text (pad_idx)
        # Following ASR task's approach with CollateOptionsOverride for text

        # Collate the examples
        collated_data = self.full_collater(audio_examples)

        # Extract audio and text data
        audio_data = collated_data["audio_feature"]
        text_data = collated_data["text"]

        example = {"lang": [item[1] for item in wavs_langs]}
        if all(x is None for x in example["lang"]):
            example = {}

        # Following ASR task's to_seq2seq_batch method
        return Seq2SeqBatch(
            source_seqs=audio_data["seqs"].to(self.device, self.dtype),
            source_seq_lens=audio_data["seq_lens"],
            target_seqs=text_data["seqs"].to(self.device),
            target_seq_lens=text_data["seq_lens"],
            example=example,
        )

    def _apply_model_wav2vec2asr(self, batch: Seq2SeqBatch) -> List[str]:
        batch_layout = BatchLayout(
            batch.source_seqs.shape,
            seq_lens=batch.source_seq_lens,
            device=batch.source_seqs.device,
        )

        logits, bl_out = self.model(batch.source_seqs, batch_layout)
        pred_ids = torch.argmax(logits, dim=-1)
        transcriptions = []

        for i in range(pred_ids.shape[0]):
            # Create a mask for where consecutive elements differ (CTC decoding)
            # First element is always True, then compare with previous elements
            seq = pred_ids[i][: bl_out.seq_lens[i]]
            mask = torch.ones(seq.shape[0], dtype=torch.bool, device=seq.device)
            mask[1:] = seq[1:] != seq[:-1]

            # Use the mask to select non-duplicate tokens
            decoded_ids = seq[mask]
            transcriptions.append(self.token_decoder(decoded_ids))
        return transcriptions

    def _apply_model_wav2vec2llama(self, batch: Seq2SeqBatch) -> List[str]:
        assert self.beam_search_generator is not None
        assert isinstance(self.model, Wav2Vec2LlamaModel)

        if self.streaming_config is not None and self.streaming_config.is_streaming:
            segment_samples = int(
                self.streaming_config.segment_secs * self.streaming_config.sample_rate
            )
            min_segment_samples = (
                self.streaming_config.sample_rate
                * self.streaming_config.min_audio_ms
                // 1000
            )
            audio_segments, segment_lens, n_segments = split_streaming_segments(
                batch.source_seqs,
                torch.tensor(batch.source_seq_lens, device=self.device),
                segment_samples,
                min_segment_samples,
            )

            assert isinstance(batch.example, dict)
            batch.example["n_segments"] = n_segments

            audio_embeddings: List[ModalityInput] = []
            for segment, seg_lens in zip(audio_segments, segment_lens):
                modality_input = ModalityInput(
                    modality=Modality.AUDIO,
                    seqs=segment.to(self.device),
                    seq_lens=seg_lens,
                    loss=False,
                    embedded=False,
                )
                embedded = self.model.embed_inputs(
                    [modality_input], dtype=segment.dtype
                )[0]
                audio_embeddings.append(embedded)

            # Generate hypotheses using beam search
            hypothesis_tokens, hypothesis_lens = (
                self.beam_search_generator.generate_hypotheses(
                    decoder_context_inputs=None,
                    decoder_context_seq_lens=None,
                    audio_embeddings=audio_embeddings,
                    batch=batch,
                )
            )
        else:
            (decoder_context, decoder_context_seq_lens, audio_embeddings) = self.model(  # type: ignore
                batch, return_decoder_inputs=True
            )

            # Generate hypotheses using beam search
            hypothesis_tokens, hypothesis_lens = (
                self.beam_search_generator.generate_hypotheses(
                    decoder_context_inputs=decoder_context,
                    decoder_context_seq_lens=decoder_context_seq_lens,
                    audio_embeddings=None,
                    batch=None,
                )
            )

        # Decode tokens to text
        transcriptions = []
        for i in range(hypothesis_tokens.shape[0]):
            seq_len = hypothesis_lens[i] if hypothesis_lens is not None else 0
            tokens = hypothesis_tokens[i, :seq_len]
            text = self.token_decoder(tokens)
            transcriptions.append(text)

        return transcriptions

    def _apply_model(self, batch: Seq2SeqBatch) -> List[str]:
        """Apply model forward pass to the batch."""
        if isinstance(self.model, Wav2Vec2LlamaModel):
            transcriptions = self._apply_model_wav2vec2llama(batch)
        elif isinstance(self.model, Wav2Vec2AsrModel):
            transcriptions = self._apply_model_wav2vec2asr(batch)
        else:
            raise ValueError(f"Unsupported model type: {type(self.model)}")

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return transcriptions

    def _build_audio_wavform_pipeline(
        self,
        inp_list: AudioInput,
    ) -> DataPipelineBuilder:
        """Process audio inputs using fairseq2.data pipeline similar to ASR task."""
        # Build pipeline based on input type
        builder = read_sequence(inp_list)

        need_to_decode = True
        first_element = inp_list[0]
        if isinstance(first_element, (Path, str)):
            builder = builder.map(str)
            builder = builder.map(self.file_mapper)
        elif isinstance(
            first_element, (bytes, np.ndarray)
        ):  # list of audio bytes in memory
            if isinstance(first_element, np.ndarray):
                assert first_element.dtype in [
                    np.uint8,
                    np.int8,
                ], "Only uint8 numpy arrays are supported"
            builder = builder.map(lambda x: {"data": MemoryBlock(x)})
        elif isinstance(first_element, dict):  # list[dict([waveform, sample_rate])]
            need_to_decode = False
            log.info("Processing pre-decoded audio dictionaries")
            builder = builder.map(
                lambda x: {
                    "data": {
                        "waveform": torch.tensor(x["waveform"]),
                        "sample_rate": int(x["sample_rate"]),
                    }
                }
            )
        else:
            raise ValueError(f"Unsupported input type: {type(first_element)}")

        if need_to_decode:
            builder = builder.map(self.audio_decoder, selector="data")

        # Resample
        builder = builder.map(resample_to_16khz, selector="data")

        # Check max allowed length if non-streaming
        non_streaming = not self.streaming_config.is_streaming
        if non_streaming:
            builder = builder.map(assert_max_length, selector="data")

        # Add waveform processing
        builder = add_waveform_processing(
            builder,
            normalize_audio=True,
            dtype=self.dtype,
            selector="data.waveform",  # Process the waveform from decoded audio
            spec_aug_p=None,  # No SpecAugment for inference
            spec_aug_freq_mask_param=0,
            spec_aug_time_mask_param=0,
        )
        builder = builder.map(lambda x: x["data"]["waveform"])
        return builder

    def _process_context_audio(
        self, context_examples: List[ContextExample]
    ) -> Dict[str, Any] | None:
        """
        Process context audio examples into tensors.

        Args:
            context_examples: List of context examples with audio and text

        Returns:
            Dictionary of collater audio tensors
            keys = (seqs, seq_lens, is_ragged)
        """
        if not context_examples:
            return None

        # Use the same audio processing pipeline as main inference
        builder = self._build_audio_wavform_pipeline([example.audio for example in context_examples])  # type: ignore[arg-type]
        context_audio_tensors = list(builder.and_return())

        collated_audio = self.collater_audio(context_audio_tensors)
        collated_audio["seqs"] = collated_audio["seqs"].to(self.device, self.dtype)
        collated_audio["seq_lens"] = torch.tensor(
            collated_audio["seq_lens"], device=self.device
        )
        return collated_audio

    def _process_context_text(
        self, context_examples: List[ContextExample]
    ) -> List[torch.Tensor]:
        """
        Process context text examples into tokenized tensors.

        Args:
            context_examples: List of context examples with audio and text

        Returns:
            Dictionary of collater tokenized text
            keys = (seqs, seq_lens, is_ragged)
        """
        if not context_examples:
            return []

        context_text_tensors = []
        for example in context_examples:
            # Tokenize the text using the tokenizer's encoder

            text_tensor = self.token_encoder(example.text)
            context_text_tensors.append(text_tensor)
        collated_text = self.collater_text(context_text_tensors)
        collated_text["seqs"] = collated_text["seqs"].to(self.device)
        collated_text["seq_lens"] = torch.tensor(
            collated_text["seq_lens"], device=self.device
        )
        return collated_text

    def _create_batch_with_context(
        self, combined_batch: List[Tuple[torch.Tensor, List[ContextExample]]]
    ) -> Seq2SeqBatch:
        """
        Create a Seq2SeqBatch with zero-shot context support.

        Args:
            wavs: List of audio tensors for transcription
            per_audio_context_examples: List of context examples for each audio input

        Returns:
            Seq2SeqBatch with context information
        """
        # Start with the basic batch creation (with empty lang)
        batch = self._create_batch_simple([(item[0], None) for item in combined_batch])  # type: ignore[index]

        # Process context examples for each input audio
        context_audio = []
        context_text = []
        for combined_item in combined_batch:
            context_examples = combined_item[1]  # type: ignore[index]
            context_audio_tensors = self._process_context_audio(context_examples)
            context_text_tensors = self._process_context_text(context_examples)
            context_audio.append(context_audio_tensors)
            context_text.append(context_text_tensors)

        batch.example["context_audio"] = context_audio  # type: ignore[index]
        batch.example["context_text"] = context_text  # type: ignore[index]
        return batch

    @torch.inference_mode()
    def transcribe(
        self,
        inp: AudioInput,
        *,
        lang: List[str | None] | List[str] | List[None] | None = None,
        batch_size: int = 2,
    ) -> List[str]:
        """
        Transcribes `AudioInput` into text by preprocessing (decoding, resample to 16kHz, converting to mono, normalizing)
        each input sample and performing inference with `self.model`.

        Works for both CTC and LLM model variants by optionally allowing a language conditioning token to help with LLM generation.
        It is ignored when performing inference with CTC. See `omnilingual_asr/models/wav2vec2_llama/lang_ids.py` for supported languages.

        Args:
            `inp`: Audio input in different forms.
                - `List[ Path | str ]`: Audio file paths
                - `List[ bytes ]`: Raw audio data
                - `List[ np.ndarray ]`: Audio data as uint8 numpy array
                - `List[ dict[str, Any] ]`: Pre-decoded audio with 'waveform' and 'sample_rate' keys
            `lang`: Language code for the input audios (e.g., 'eng_Latn', ...) (default: None)
                - List [ str | None ]`: Any combination of missing and available language ids.
            `batch_size`: Number of audio samples to process in each batch.

        Returns:
            `List[str]`: Transcribed texts.
        """
        if len(inp) == 0:
            return []

        # fmt: off
        is_ctc_model = isinstance(self.model, Wav2Vec2AsrModel)
        is_llm_model = isinstance(self.model, Wav2Vec2LlamaModel)
        is_llm_zs_model = is_llm_model and self.model.model_type == ModelType.ZERO_SHOT

        if is_ctc_model and lang:
            log.info(f"Found {lang=} with a CTC model. Ignoring.")
        if is_llm_model and not lang:
            log.info("Using an LLM model without a `lang` code can lead to degraded trascription quality.")
        if is_llm_zs_model:
            raise NotImplementedError("Model does not support inference without context conditioning."
                                      "Please use `.transcribe_with_context()` instead of `.transcribe()`.")

        # invariant: lang must be the same length as the input
        if not lang:
            lang = [None] * len(inp)

        assert len(lang) == len(inp), f"`lang` must be a list of the same length as `inp` ({len(inp)}), but is {len(lang)}."
        # fmt: on

        # Process audio files using fairseq2.data pipeline
        builder = DataPipeline.zip(
            [
                self._build_audio_wavform_pipeline(inp).and_return(),
                read_sequence(lang).and_return(),
            ]
        )

        builder = builder.bucket(batch_size)
        builder = builder.map(self._create_batch_simple)
        builder = builder.prefetch(1)
        builder = builder.map(self._apply_model)
        builder = builder.yield_from(
            lambda seq: read_sequence(seq).and_return()
        )  # flatten the sequence of sequences

        transcriptions = list(builder.and_return())
        return transcriptions

    @torch.inference_mode()
    def transcribe_with_context(
        self,
        inp: AudioInput,
        context_examples: List[List[ContextExample]],
        *,
        batch_size: int = 1,
    ) -> List[str]:
        """
        Transcribes `AudioInput` into text by preprocessing (decoding, resample to 16kHz, converting to mono, normalizing)
        each input sample and its `context_examples` and performing inference with `self.model` by leveraging the context examples
        as a "reference" on how to transcribe.

        The zero-shot model was trained on up to 30s samples per context example, with **10** examples per training sample.
        Please provide at least a single context example per input sample which is replicated until we reach 10 in total.
        If >10 samples are provided we crop to the first ten.

        Warning: Only works for the `omniASR_LLM_7B_ZS` model.

        Args:
            `inp`: Audio input in different forms.
                - `List[ Path | str ]`: Audio file paths
                - `List[ bytes ]`: Raw audio data
                - `List[ np.ndarray ]`: Audio data as uint8 numpy array
                - `List[ dict[str, Any] ]`: Pre-decoded audio with 'waveform' and 'sample_rate' keys
            `context_examples`: A list of context examples for each input audio.
                - `List[ List[ContextExample] ]`: Each inner list contains context examples (audio-text pairs) for that specific audio.
            `batch_size`: Number of audio samples to process in each batch.

        Returns:
            `List[str]`: Transcribed texts.
        """
        if len(inp) == 0:
            return []

        # fmt: off
        is_ctc_model = isinstance(self.model, Wav2Vec2AsrModel)
        is_llm_model = isinstance(self.model, Wav2Vec2LlamaModel)

        if is_ctc_model:
            raise NotImplementedError("CTC models do not support context conditioning. Please use `.transcribe()` instead of `.transcribe_with_context()`.")
        if is_llm_model and self.model.model_type != ModelType.ZERO_SHOT:
            raise NotImplementedError("LLM models do not support context conditioning. Please use `.transcribe()` instead of `.transcribe_with_context()`.")

        assert len(inp) == len(context_examples), f"Number of audio inputs ({len(inp)}) must match number of context examples {len(context_examples)}."

        for i, examples in enumerate(context_examples):
            assert len(examples) > 0, f"Input index {i} has no context examples, but needs at least one."
            if len(examples) > 10:
                log.info(f"Found {len(examples)} context examples for input index {i}, but can only process 10. Ignoring extra.")
        # fmt: on

        max_context_example_per_sample = 10
        context_examples = repeat_to_max_len(
            context_examples, max_len=max_context_example_per_sample
        )

        combined_builder = DataPipeline.zip(
            [
                self._build_audio_wavform_pipeline(inp).and_return(),
                read_sequence(context_examples).and_return(),
            ]
        )
        combined_builder = combined_builder.bucket(batch_size)
        combined_builder = combined_builder.map(self._create_batch_with_context)
        combined_builder = combined_builder.prefetch(1)
        combined_builder = combined_builder.map(self._apply_model)
        combined_builder = combined_builder.yield_from(
            lambda seq: read_sequence(seq).and_return()
        )

        transcriptions = list(combined_builder.and_return())
        return transcriptions
