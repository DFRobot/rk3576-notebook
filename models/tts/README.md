# TTS (demo)

| File | Notes |
|---|---|
| `mms_tts_eng_encoder_200.rknn` | Text encoder, input length 200 |
| `mms_tts_eng_decoder_200.rknn` | Vocoder/decoder; needs extra randn `[1,192,400]` (seed=42) |
