#!/usr/bin/env python3
"""Render the add-on's library voices from VelvetVoice's voice library.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

A build-time tool, run once by a maintainer, never by the add-on. It needs
torch and MioCodec (pip install torch "miocodec @ git+https://github.com/Aratako/MioCodec.git").

VelvetVoice's text-prompted voices come from voice_generator/references.pt:
6,063 described voices (LAION and TTS-AGI, CC BY 4.0), each a 128-number
MioCodec "global" embedding. VelvetVoice decodes the chosen one over a fixed
4.8-second sentence and clones the result. MioCodec runs on PyTorch only, so
the add-on cannot do that on Haiku, or without torch anywhere. Instead this
tool picks a spread of the library (k-means on the embeddings, separately
for women and men, the voice nearest each centre) and decodes each once into
a 24 kHz WAV clip that the add-on ships and clones like any other clip.

    python tools/render_library.py --references references.pt --count 16 \
        --out velvetvoice_addon/library
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import soundfile
import torch

CODEC = 'Aratako/MioCodec-25Hz-24kHz'
# Picked by the k-means but left out, by pitch and description: a voice described
# as an old man that speaks at 240 Hz, and two described as children.
SKIP = {'lib_grizzled_frontier_narrator', 'lib_bright_scholarly_pixie', 'lib_luminous_anime_ingenue'}

_NAME = re.compile(r'^\*\*(?P<name>[^*]+)\*\*\s*\((?P<gender>[^,]+),\s*(?P<age>.+?)\):')


def kmeans(points: torch.Tensor, k: int, seed: int = 7, rounds: int = 60) -> list[int]:
    """Indices of the points nearest each of k centres."""
    generator = torch.Generator().manual_seed(seed)
    centres = points[torch.randperm(len(points), generator=generator)[:k]].clone()
    for _ in range(rounds):
        labels = torch.cdist(points, centres).argmin(1)
        for index in range(k):
            members = points[labels == index]
            if len(members):
                centres[index] = members.mean(0)
    picks = []
    for index in range(k):
        order = torch.cdist(centres[index:index + 1], points)[0].argsort()
        picks.append(next(int(i) for i in order if int(i) not in picks))
    return picks


def slug(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--count', type=int, default=16, help='voices per gender')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    from miocodec import MioCodecModel

    data = torch.load(args.references, map_location='cpu', weights_only=True)
    if data.get('codec') != CODEC:
        raise SystemExit(f'unexpected codec {data.get("codec")!r}')
    entries, embeddings = data['entries'], data['globals'].float()
    model = MioCodecModel.from_pretrained(CODEC).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    catalogue = []
    used = set()
    for gender in ('female', 'male'):
        rows = [i for i, e in enumerate(entries) if e.get('source_gender') == gender]
        points = embeddings[rows]
        points = (points - points.mean(0)) / points.std(0).clamp_min(1e-6)
        for pick in kmeans(points, args.count):
            index = rows[pick]
            entry = entries[index]
            match = _NAME.match(entry['description'])
            if not match:
                continue
            name = match['name'].strip()
            voice_id = 'lib_' + slug(name)
            if voice_id in SKIP:
                continue
            if voice_id in used:
                voice_id += '_' + slug(entry['voice_id'])
            used.add(voice_id)
            with torch.inference_mode():
                audio = model.decode(content_token_indices=data['content'],
                                     global_embedding=embeddings[index]).float().cpu().reshape(-1)
            peak = float(audio.abs().max())
            if peak > 0.99:
                audio = audio * (0.99 / peak)
            soundfile.write(args.out / f'{voice_id}.wav', audio.numpy(), model.config.sample_rate,
                            subtype='PCM_16')
            catalogue.append({
                'id': voice_id,
                'name': name,
                'woman': gender == 'female',
                'age': match['age'].strip(),
                'source_id': entry['voice_id'],
                'description': entry['description'],
            })
            print(f'{voice_id}: {name} ({gender}, {match["age"]})', flush=True)
    (args.out / 'library.json').write_text(json.dumps(catalogue, indent=1, ensure_ascii=False) + '\n',
                                           encoding='utf-8')


if __name__ == '__main__':
    main()
