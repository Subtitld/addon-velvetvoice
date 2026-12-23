"""The models and voices the add-on offers.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Models
------
VelvetVoice ships two English models, each one PyTorch file on Hugging Face
(YatharthS/VelvetVoice, CC BY 4.0): small (Pocket TTS's 18M-parameter
english_18m_2026-10, 278 MB) and mini (the 6.9M-parameter english_7m_2026-10,
151 MB), both with the voice-cloning encoder that Kyutai's public repository
leaves out. "Model" in Configure picks one; convert.py turns it into the files
Kyutai's binary loads.

Voices
------
Three kinds:

- built-in: the Pocket TTS voices inside the VelvetVoice bundle. Of its 27,
  four are left out, as in the Pocket TTS add-on: cosette (Expresso) and jean
  (EARS) are CC BY-NC, which a paid dub cannot use, and juergen and rafael
  name no source or licence.
- library: voices from VelvetVoice's described-voice library (LAION and
  TTS-AGI, CC BY 4.0), rendered once to a clip by tools/render_library.py and
  shipped in library/. VelvetVoice picks one from a text description on the
  fly; MioCodec, which renders it, runs on PyTorch only, so the add-on ships a
  spread of them ready-made instead.
- clone: the speaker's own voice, from the clip Subtitld sends.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

LANGUAGES = {'en': 'english'}

SIZES = ('small', 'mini')
DEFAULT_SIZE = 'small'

CLONE = 'velvet-clone'
LIBRARY_DIR = Path(__file__).resolve().parent / 'library'


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    woman: bool | None
    detail: str          # accent, register or age, for the display name
    kind: str            # 'builtin', 'library' or 'clone'
    source: str = ''
    licence: str = ''


BUILTIN = (
    Voice('alba', 'Alba', True, 'casual', 'builtin', 'Alba MacKenna (alba-mackenna/casual.wav)', 'CC-BY-4.0'),
    Voice('anna', 'Anna', True, 'British', 'builtin', 'VCTK p228', 'CC-BY-4.0'),
    Voice('azelma', 'Azelma', True, 'Canadian', 'builtin', 'VCTK p303', 'CC-BY-4.0'),
    Voice('caro_davy', 'Caro', True, 'audiobook reader', 'builtin', 'Voice-Zero (LibriVox)', 'CC0-1.0'),
    Voice('eponine', 'Eponine', True, 'Scottish', 'builtin', 'VCTK p262', 'CC-BY-4.0'),
    Voice('estelle', 'Estelle', True, 'French', 'builtin', 'Kyutai (unmute-prod-website/developpeuse-3.wav)', 'CC0-1.0'),
    Voice('eve', 'Eve', True, 'American', 'builtin', 'VCTK p361', 'CC-BY-4.0'),
    Voice('fantine', 'Fantine', True, 'British', 'builtin', 'VCTK p244', 'CC-BY-4.0'),
    Voice('jane', 'Jane', True, 'American', 'builtin', 'VCTK p339', 'CC-BY-4.0'),
    Voice('lola', 'Lola', True, 'Spanish', 'builtin', 'Common Voice (es)', 'CC0-1.0'),
    Voice('mary', 'Mary', True, 'American', 'builtin', 'VCTK p333', 'CC-BY-4.0'),
    Voice('vera', 'Vera', True, 'British', 'builtin', 'VCTK p229', 'CC-BY-4.0'),
    Voice('bill_boerst', 'Bill', False, 'audiobook reader', 'builtin', 'Voice-Zero (LibriVox)', 'CC0-1.0'),
    Voice('charles', 'Charles', False, 'British', 'builtin', 'VCTK p254', 'CC-BY-4.0'),
    Voice('daan', 'Daan', False, 'Dutch', 'builtin', 'CML-TTS (nl)', 'CC-BY-4.0'),
    Voice('george', 'George', False, 'American', 'builtin', 'VCTK p315', 'CC-BY-4.0'),
    Voice('giovanni', 'Giovanni', False, 'Italian', 'builtin', 'Common Voice (it)', 'CC0-1.0'),
    Voice('javert', 'Javert', False, 'deep', 'builtin', 'Unmute voice donation (Butter.wav)', 'CC0-1.0'),
    Voice('marius', 'Marius', False, 'soft', 'builtin', 'Unmute voice donation (Selfie.wav)', 'CC0-1.0'),
    Voice('michael', 'Michael', False, 'American', 'builtin', 'VCTK p360', 'CC-BY-4.0'),
    Voice('paul', 'Paul', False, 'British', 'builtin', 'VCTK p259', 'CC-BY-4.0'),
    Voice('peter_yearsley', 'Peter', False, 'audiobook reader', 'builtin', 'Voice-Zero (LibriVox)', 'CC0-1.0'),
    Voice('stuart_bell', 'Stuart', False, 'audiobook reader', 'builtin', 'Voice-Zero (LibriVox)', 'CC0-1.0'),
)

CLONE_VOICE = Voice(CLONE, "Speaker's own voice", None, 'cloned from the video', 'clone')

DEFAULT_VOICE = 'alba'


@lru_cache(maxsize=1)
def library() -> tuple[Voice, ...]:
    """The rendered library voices, from library/library.json."""
    try:
        entries = json.loads((LIBRARY_DIR / 'library.json').read_text(encoding='utf-8'))
    except OSError:
        return ()
    return tuple(Voice(e['id'], e['name'], e['woman'], e['age'].lower(), 'library',
                       f'VelvetVoice voice library ({e["source_id"]})', 'CC-BY-4.0')
                 for e in entries)


def all_voices() -> tuple[Voice, ...]:
    return BUILTIN + library() + (CLONE_VOICE,)


def by_id(voice_id: str) -> Voice | None:
    return next((v for v in all_voices() if v.id == voice_id), None)


def clip_path(voice: Voice) -> Path:
    """A library voice's clip."""
    return LIBRARY_DIR / f'{voice.id}.wav'


def display_name(voice: Voice) -> str:
    if voice.kind == 'clone':
        return f"{voice.name} ({voice.detail})"
    who = 'woman' if voice.woman else 'man'
    return f'{voice.name} ({who}, {voice.detail})'


def manifest_voices() -> list[dict]:
    """The voices as manifest.json and the hello frame list them."""
    out = []
    for voice in all_voices():
        entry = {'id': voice.id, 'language': 'en', 'display_name': display_name(voice),
                 'sample_rate': 24000}
        if voice.kind == 'clone':
            entry['requires'] = ['voice_ref_audio']
        out.append(entry)
    return out
