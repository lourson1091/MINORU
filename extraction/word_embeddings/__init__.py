"""Frozen audio encoders -> per-word embeddings and HeartCodec clip statistics (outputs: WORK/word_embeddings/).

Needs the vocal stems (separation) and the word intervals (speech). The modules are independent of each other:
whisper_large (main), qwen_asr_encoder (qwen3), moss_music_encoder / mert_encoder / mimo_encoder / moss_audio_encoder
(moss), muq_encoder (ssl), heartcodec_latents (heart).
"""
