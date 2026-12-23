# VelvetVoice add-on for Subtitld

Offline **English text-to-speech with voice cloning** for
[Subtitld](https://github.com/Subtitld/subtitld), with
[VelvetVoice](https://github.com/ysharma3501/VelvetVoice) by Yatharth Sharma,
a small speech model built on Kyutai's
[Pocket TTS](https://github.com/kyutai-labs/pocket-tts).

- Serves the `tts.synthesize` task over Subtitld's add-on protocol.
- **The speaker's own voice**, cloned from a few seconds of the video. No
  transcript of the clip is needed.
- **52 ready-made voices**: 23 built-in ones and 29 from VelvetVoice's
  library of described voices.
- **CPU only, and fast**: several times faster than real time. No GPU, no
  torch, and no Python packages beyond the standard library.
- **Offline after the first line.** The model downloads then, 278 MB, and
  nothing leaves the machine after that: no telemetry, no account.
- Linux, macOS (Apple silicon), Windows and Haiku.

VelvetVoice speaks **English only**. A project in any other language is
refused with a message that says so.

## Voices

**Speaker's own voice** clones the clip Subtitld takes from the video, or the
fallback clip in Configure. Use 3 to 12 seconds of one person, without music.
Each clip is encoded once and kept, so later lines start sooner.

Only clone a voice with the speaker's explicit, lawful consent. Kyutai's terms
for Pocket TTS ask the same, and forbid deceptive or harmful use.

The **built-in** voices are Pocket TTS's own. Four of its 27 are left out:
cosette and jean come from recordings licensed for non-commercial use only,
and juergen and rafael name no source or licence.

The **library** voices come from the 6,063 described voices VelvetVoice picks
from when you ask it for "a scary zombie". That step needs PyTorch, which does
not run everywhere Subtitld does, so this add-on ships a spread of them ready
to use instead.

## Options

Set these in **Settings ▸ Add-ons ▸ VelvetVoice ▸ Configure**.

| Option | Default | Env var | Notes |
|--------|---------|---------|-------|
| Model | Small | `VELVETVOICE_MODEL` | `small` (18M parameters, 278 MB) or `mini` (7M, 151 MB). |
| Use less memory | off | `VELVETVOICE_QUANTIZE` | 8-bit weights, with a small loss of quality. |
| Fallback reference clip | none | `VELVETVOICE_VOICE_REF_AUDIO` | Cloned when Subtitld sends no clip of the speaker. |

## What differs from VelvetVoice in Python

The same weights speak, on Kyutai's standalone `pocket-tts` program instead of
PyTorch. The add-on converts VelvetVoice's file on your machine, with its
default flow gain (1.1), and then deletes the original. It does not include:

- the 48 kHz enhancer (LavaSR): speech is 24 kHz, the model's own rate;
- voices from a free text description, with their emotion, pitch and speed;
- the neural text normalizer: write out formulas and unusual symbols in words.

## Requirements

An x86-64 processor with AVX2 and FMA (Intel since 2013, AMD since 2015, but
not every Celeron, Pentium or Atom), or Apple silicon. About 550 MB of disk
while the model is being prepared, about 250 MB after.

On Haiku the add-on runs on HaikuPorts' `python3.14`, which Subtitld offers to
install, and on a `pocket-tts` built on Haiku from Kyutai's v4.0.0 release.

## Development

    python tools/fetch_binary.py      # Kyutai's binary, checked by sha256
    pip install -e '.[build,dev]'
    pytest                            # downloads both models, 430 MB
    pyinstaller pyinstaller.spec --noconfirm

`tools/render_library.py` made the library clips, `tools/write_manifest.py`
writes manifest.json, and `tools/build_haiku.py` makes the Haiku archive.
A pushed `v*` tag builds, tests and publishes all four platforms.

## Licences

The add-on is Apache-2.0, like VelvetVoice's code. The weights and the library
voices are CC BY 4.0; `pocket-tts` is MIT. `THIRD_PARTY_LICENSES/` has the
notices and the credits for every voice.
