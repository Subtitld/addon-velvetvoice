#!/usr/bin/env python3
"""Write manifest.json from the code: version, voices and models have one source.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

    python tools/write_manifest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from velvetvoice_addon import ADDON_ID, PROTOCOL_VERSION, __version__, engine, voices  # noqa: E402

ready_made = len(voices.all_voices()) - 1
NAMES = {'small': 'VelvetVoice small (18M parameters)', 'mini': 'VelvetVoice mini (7M parameters)'}

manifest = {
    'manifest_version': 1,
    'id': ADDON_ID,
    'version': __version__,
    'display_name': 'VelvetVoice (offline, voice clone, English)',
    'summary': (f"VelvetVoice speaks English at 24 kHz in the speaker's own voice, cloned from a few seconds "
                f'of the video, or in one of {ready_made} ready-made voices. Small and fast: runs on the CPU, '
                f'several times faster than real time; the 278 MB model downloads on the first line.'),
    'author': 'Subtitld',
    'homepage': 'https://github.com/Subtitld/addon-velvetvoice',
    'license': 'Apache-2.0 (add-on, VelvetVoice code); MIT (pocket-tts); CC-BY-4.0 (weights, library voices)',
    'executable': 'bin/velvetvoice-addon',
    'protocol': PROTOCOL_VERSION,
    'startup_timeout_sec': 30,
    'platforms': ['linux', 'macos', 'windows', 'haiku'],
    'haiku_packages': ['python3.14'],
    'tasks': ['tts.synthesize'],
    'compute': 'cpu',
    'voice_clone': True,
    'languages': list(voices.LANGUAGES),
    'voices': voices.manifest_voices(),
    'models': [{
        'id': size, 'display_name': NAMES[size], 'language': 'en', 'repo': engine.pins()['repo'],
        'license': 'CC-BY-4.0', 'bundled': False, 'default': size == voices.DEFAULT_SIZE,
    } for size in voices.SIZES],
    'disk_required_mb': 550,
    'ram_required_mb': 1024,
    'config_schema': {'fields': [
        {'key': 'model', 'type': 'select', 'label': 'Model', 'default': voices.DEFAULT_SIZE,
         'options': [
             {'value': 'small', 'label': "Small: VelvetVoice's default, 278 MB download"},
             {'value': 'mini', 'label': 'Mini: a smaller model, 151 MB download'},
         ]},
        {'key': 'quantize', 'type': 'bool', 'default': False, 'label': 'Use less memory',
         'help': 'Runs the model with 8-bit weights: less memory, with a small loss of quality.'},
        {'key': 'voice_ref_audio', 'type': 'file', 'label': 'Fallback reference clip',
         'help': "Cloned by the speaker's own voice when Subtitld has no clip of the speaker to send: "
                 '3 to 12 seconds of one person speaking, WAV.'},
    ]},
}

(ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(f'{ready_made} ready-made voices')
