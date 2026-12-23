"""manifest.json, pins.json and the code agree with each other.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from velvetvoice_addon import ADDON_ID, __version__, voices  # noqa: E402
from velvetvoice_addon.engine import pins  # noqa: E402

MANIFEST = json.loads((REPO_ROOT / 'manifest.json').read_text(encoding='utf-8'))
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_REVISION = re.compile(r'^[0-9a-f]{40}$')


def test_versions_agree():
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert MANIFEST['version'] == __version__ == pyproject['project']['version']
    assert re.fullmatch(r'\d\d\.\d\d\.\d+', __version__), 'versions are YY.MM.N'
    assert MANIFEST['id'] == ADDON_ID


def test_manifest_lists_what_the_code_offers():
    assert MANIFEST['languages'] == list(voices.LANGUAGES)
    assert MANIFEST['voices'] == voices.manifest_voices()
    assert [m['id'] for m in MANIFEST['models']] == list(voices.SIZES)
    assert MANIFEST['tasks'] == ['tts.synthesize']
    assert MANIFEST['voice_clone'] is True
    assert MANIFEST['compute'] == 'cpu'
    assert 'accelerators' not in MANIFEST


def test_model_choices_are_the_sizes():
    fields = {f['key']: f for f in MANIFEST['config_schema']['fields']}
    assert sorted(o['value'] for o in fields['model']['options']) == sorted(voices.SIZES)
    assert fields['model']['default'] == voices.DEFAULT_SIZE
    assert fields['quantize']['type'] == 'bool'


def test_the_clone_voice_asks_for_a_clip():
    [clone] = [v for v in MANIFEST['voices'] if v['id'] == voices.CLONE]
    assert clone['requires'] == ['voice_ref_audio']
    assert not any('requires' in v for v in MANIFEST['voices'] if v['id'] != voices.CLONE)


def test_voices_are_unique_and_licensed():
    everything = voices.all_voices()
    assert len({v.id for v in everything}) == len(everything)
    assert len({voices.display_name(v) for v in everything}) == len(everything)
    # cosette and jean are CC-BY-NC; juergen and rafael name no licence.
    assert not {'cosette', 'jean', 'juergen', 'rafael'} & {v.id for v in everything}
    assert all(v.licence in ('CC0-1.0', 'CC-BY-4.0') for v in everything if v.kind != 'clone')
    assert voices.by_id(voices.DEFAULT_VOICE)


def test_every_library_voice_has_its_clip():
    library = voices.library()
    assert library
    assert {p.stem for p in voices.LIBRARY_DIR.glob('*.wav')} == {v.id for v in library}
    for voice in library:
        with wave.open(str(voices.clip_path(voice)), 'rb') as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
            assert 3 <= wav.getnframes() / 24000 <= 12


def test_pins_and_config_templates():
    data = pins()
    assert data['repo'] == 'YatharthS/VelvetVoice'
    assert list(data['models']) == list(voices.SIZES)
    for size, entry in data['models'].items():
        pin = entry['bundle']
        assert _SHA256.match(pin['sha256']) and _REVISION.match(pin['revision']) and pin['size'] > 0
        assert pin['path'] == f'tts_backbone/velvet_{size}.pt'
        config = entry['config']
        assert config.count('{weights}') == config.count('{tokenizer}') == 1, size
        assert 'hf://' not in config, size
