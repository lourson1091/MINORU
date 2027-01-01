"""The extraction steps in the order they run: (module, environment). Environments are the keys of paths.json -> venvs."""

STEPS: list[tuple[str, str]] = [
    ("separation.vocals", "main"),
    ("speech.transcribe_whisper", "main"),
    ("speech.score_lyrics_whisper", "main"),
    ("speech.align_words", "main"),
    ("speech.transcribe_qwen", "qwen3"),
    ("speech.score_lyrics_qwen", "qwen3"),
    ("speech.transcribe_parakeet", "nemo"),
    ("speech.transcribe_mimo", "moss"),
    ("speech.transcribe_moss_audio", "moss"),
    ("word_embeddings.whisper_large", "main"),
    ("word_embeddings.qwen_asr_encoder", "qwen3"),
    ("word_embeddings.moss_music_encoder", "moss"),
    ("word_embeddings.muq_encoder", "ssl"),
    ("word_embeddings.mert_encoder", "moss"),
    ("word_embeddings.mimo_encoder", "moss"),
    ("word_embeddings.moss_audio_encoder", "moss"),
    ("word_embeddings.heartcodec_latents", "heart"),
    ("word_features.clip1_word_probs", "main"),
    ("word_features.clip1_quality", "main"),
    ("word_features.build", "main"),
    ("clip_features.asr_record_scalars", "main"),
    ("clip_features.asr_text_agreement", "main"),
    ("clip_features.asr_model_sizes", "main"),
    ("clip_features.asr_uncertainty", "main"),
    ("clip_features.asr_acoustic", "main"),
    ("clip_features.asr_encoder_ssl", "ssl"),
    ("clip_features.asr_encoder_qwen", "qwen3"),
    ("clip_features.asr_encoder_parakeet", "nemo"),
    ("clip_features.asr_embeddings", "main"),
    ("clip_features.heart_transcriptor", "heart"),
    ("clip_features.heart_features", "main"),
    ("clip_features.audio_hidden_qwen", "qwen3"),
    ("clip_features.audio_hidden_parakeet", "nemo"),
    ("clip_features.audio_asr_mixture", "main"),
    ("clip_features.audio_asr_separated", "main"),
    ("clip_features.audio_pair_distances", "main"),
    ("clip_features.audio_vocal_level", "main"),
    ("clip_features.audio_lyrics_masking", "main"),
    ("clip_features.audio_degradation", "main"),
    ("clip_features.audio_intrusive_quality", "main"),
    ("clip_features.audio_predicted_quality", "main"),
    ("bundle", "main"),
]

# Optional (extract.py --gemini on): runs right after the separation, whose vocals it needs, so that a problem with the API shows up early.
GEMINI_STEP = ("gemini_embeddings", "main")


def steps(gemini: bool) -> list[tuple[str, str]]:
    return [STEPS[0], GEMINI_STEP, *STEPS[1:]] if gemini else STEPS
