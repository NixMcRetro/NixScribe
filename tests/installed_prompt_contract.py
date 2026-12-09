"""Inspect installed pinned wheel; no model, audio, GPU operation or network."""
import importlib.metadata
import inspect
import unittest
from types import SimpleNamespace
from pathlib import Path
import tempfile
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from mlx_whisper import transcribe
from mlx_whisper.decoding import DecodingTask
from mlx_whisper.tokenizer import get_tokenizer
from faster_whisper.transcribe import WhisperModel
from whisperx.asr import FasterWhisperPipeline, WhisperModel as WhisperXModel
from prompt_handling import prepare_prompt


class InstalledPromptContract(unittest.TestCase):
    def test_exact_mlx_version_and_reset(self):
        self.assertEqual(importlib.metadata.version("mlx-whisper"), "0.4.3")
        source = inspect.getsource(transcribe)
        self.assertIn('tokenizer.encode(" " + initial_prompt.strip())', source)
        self.assertIn("all_tokens[prompt_reset_since:]", source)
        self.assertIn("if not condition_on_previous_text or result.temperature > 0.5:", source)
        self.assertIn("prompt_reset_since = len(all_tokens)", source)

    def test_actual_mlx_decoder_keeps_last_223(self):
        tokenizer = get_tokenizer(True, num_languages=100, language="en", task="transcribe")
        prompt = list(range(250))
        fake = SimpleNamespace(options=SimpleNamespace(prefix=None, prompt=prompt),
                               tokenizer=tokenizer, n_ctx=448, sample_len=224,
                               sot_sequence=tokenizer.sot_sequence)
        actual = DecodingTask._get_initial_tokens(fake)
        self.assertEqual(actual, (tokenizer.sot_prev, *prompt[-223:], *tokenizer.sot_sequence))
        plan = prepare_prompt("mlx-large-v3", "A technical interview.", "Soldering, oscilloscope")
        self.assertEqual(plan["effective_tokens"],
                         len(tokenizer.encode(" " + plan["initial_prompt"])))

    def test_cpu_tokenizer_from_local_file(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = Tokenizer(WordLevel({"[UNK]":0, "context":1, "name":2}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            tokenizer.save(str(Path(directory) / "tokenizer.json"))
            plan = prepare_prompt("large-v3", "context", "name name", snapshot=Path(directory))
            self.assertEqual(plan["effective_tokens"], 3)
            self.assertEqual(plan["vocabulary_tokens"], 2)

    def test_exact_cpu_source_contract(self):
        self.assertEqual(importlib.metadata.version("faster-whisper"), "1.2.1")
        self.assertEqual(importlib.metadata.version("whisperx"), "3.8.7rc1")
        source = inspect.getsource(WhisperModel.get_prompt)
        self.assertIn('tokenizer.encode(" " + hotwords.strip())', source)
        self.assertIn("hotwords_tokens[: self.max_length // 2 - 1]", source)
        self.assertIn("previous_tokens[-(self.max_length // 2 - 1) :]", source)

    def test_cpu_batches_keep_fixed_prompt_without_rolling_context(self):
        self.assertIs(inspect.signature(FasterWhisperPipeline.transcribe)
                      .parameters["interleaved_context"].default, False)
        encoded = []
        prepared = []
        generated = []

        def encode_prompt(text):
            encoded.append(text)
            return [11, 12]

        def get_prompt(tokenizer, tokens, **kwargs):
            prepared.append((list(tokens), kwargs))
            return list(tokens)

        def generate(encoder_output, prompts, **kwargs):
            generated.append([list(prompt) for prompt in prompts])
            return [SimpleNamespace(sequences_ids=[[77]], scores=[-1.0])
                    for _ in prompts]

        tokenizer = SimpleNamespace(
            encode=encode_prompt, eot=100,
            tokenizer=SimpleNamespace(decode_batch=lambda tokens: ["speech"] * len(tokens)),
        )
        options = SimpleNamespace(
            initial_prompt="Context", hotwords="vocabulary",
            without_timestamps=True, prefix=None, beam_size=5, patience=1,
            length_penalty=1, suppress_blank=True, suppress_tokens=[-1],
            no_repeat_ngram_size=0, repetition_penalty=1,
            condition_on_previous_text=False,
        )
        decoder = SimpleNamespace(get_prompt=get_prompt, encode=lambda features: features,
                                  model=SimpleNamespace(generate=generate), max_length=448)
        model = SimpleNamespace(generate_segment_batched=lambda *args, **kwargs:
                                WhisperXModel.generate_segment_batched(decoder, *args, **kwargs))
        pipeline = SimpleNamespace(model=model, tokenizer=tokenizer, options=options,
                                   previous_batch_context_tokens=[[], []], batch_counter=0,
                                   _use_interleaved_context=False)
        for size in (2, 2, 1):
            result = FasterWhisperPipeline._forward(pipeline, {"inputs": SimpleNamespace(shape=(size,))})
            self.assertEqual(result["tokens"], [[77]] * size)
            self.assertEqual(pipeline.previous_batch_context_tokens, [[], []])

        self.assertEqual(encoded, [" Context"] * 3)
        self.assertEqual(generated, [[[11, 12], [11, 12]], [[11, 12], [11, 12]], [[11, 12]]])
        self.assertEqual(prepared, [([11, 12], {"without_timestamps": True, "prefix": None,
                                               "hotwords": "vocabulary"})] * 5)


if __name__ == "__main__":
    unittest.main()
