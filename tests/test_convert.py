"""convert.py on small archives laid out as torch.save writes them.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

No torch here: the archives are pickled with stand-ins that carry torch's
names. tests/test_installed.py converts the real bundles.
"""

from __future__ import annotations

import collections
import json
import pickle
import struct
import sys
import types
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from velvetvoice_addon import convert  # noqa: E402


@pytest.fixture()
def torch_names(monkeypatch):
    """Modules named like torch's, so that pickle writes torch's globals."""
    torch = types.ModuleType('torch')
    utils = types.ModuleType('torch._utils')
    torch.FloatStorage = type('FloatStorage', (), {'__module__': 'torch'})

    def _rebuild_tensor_v2(*args):
        raise AssertionError('never called when pickling')
    _rebuild_tensor_v2.__module__ = 'torch._utils'
    _rebuild_tensor_v2.__qualname__ = '_rebuild_tensor_v2'
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    torch._utils = utils
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'torch._utils', utils)
    return torch


class _Fake:
    """A float32 tensor: a window on storage `key`."""

    def __init__(self, torch, key, numel, offset, shape, stride):
        self.args = (torch, key, numel, offset, shape, stride)

    def __reduce__(self):
        torch, key, numel, offset, shape, stride = self.args
        storage = _Storage(('storage', torch.FloatStorage, key, 'cpu', numel))
        return torch._utils._rebuild_tensor_v2, (storage, offset, shape, stride, False,
                                                 collections.OrderedDict())


class _Storage:
    def __init__(self, pid):
        self.pid = pid


class _Pickler(pickle.Pickler):
    def persistent_id(self, obj):
        return obj.pid if isinstance(obj, _Storage) else None


def _write(path: Path, data, storages: dict[str, list[float]]) -> Path:
    with zipfile.ZipFile(path, 'w') as archive:
        with archive.open('bundle/data.pkl', 'w') as handle:
            _Pickler(handle, protocol=2).dump(data)
        for key, values in storages.items():
            archive.writestr(f'bundle/data/{key}', struct.pack(f'<{len(values)}f', *values))
    return path


def _read(path: Path) -> dict:
    blob = path.read_bytes()
    size = struct.unpack('<Q', blob[:8])[0]
    header, body = json.loads(blob[8:8 + size]), blob[8 + size:]
    out = {}
    for name, entry in header.items():
        begin, end = entry['data_offsets']
        out[name] = (entry['dtype'], entry['shape'], list(struct.unpack(f'<{(end - begin) // 4}f', body[begin:end])))
    return out


def _bundle(torch, **changes) -> dict:
    data = {
        'format': 'pocket-hybrid', 'format_version': 1, 'model': '18m',
        'tokenizer_kind': 'sentencepiece', 'tokenizer': b'\x00tok\xff',
        'weights': collections.OrderedDict([
            (convert.FLOW_GAIN_KEY, _Fake(torch, '0', 4, 0, (2, 2), (2, 1))),
            ('window', _Fake(torch, '1', 4, 1, (3,), (1,))),
        ]),
        'voices': {'alba': {'layer.0': {'cache': _Fake(torch, '1', 4, 0, (4,), (1,))}}},
    }
    data.update(changes)
    return data


STORAGES = {'0': [1.0, -2.0, 0.5, 3.0], '1': [10.0, 11.0, 12.0, 13.0]}


def test_weights_tokenizer_and_voices_come_out(torch_names, tmp_path):
    source = _write(tmp_path / 'b.pt', _bundle(torch_names), STORAGES)
    voice = tmp_path / 'out' / 'voices' / 'alba.safetensors'
    convert.convert(source, tmp_path / 'out', flow_gain=1.1, voices={'alba': voice})
    tensors = _read(tmp_path / 'out' / 'model.safetensors')
    # Only the flow gain's weights are scaled; the other is a window on its storage.
    assert tensors[convert.FLOW_GAIN_KEY][:2] == ('F32', [2, 2])
    assert tensors[convert.FLOW_GAIN_KEY][2] == pytest.approx([1.1, -2.2, 0.55, 3.3])
    assert tensors['window'] == ('F32', [3], [11.0, 12.0, 13.0])
    assert (tmp_path / 'out' / 'tokenizer.model').read_bytes() == b'\x00tok\xff'
    assert _read(voice) == {'layer.0/cache': ('F32', [4], [10.0, 11.0, 12.0, 13.0])}


def test_a_pickle_that_calls_anything_else_is_refused(tmp_path):
    class Evil:
        def __reduce__(self):
            return print, ('run',)
    source = _write(tmp_path / 'evil.pt', {'format': Evil()}, {})
    with pytest.raises(convert.BundleError, match='does not allow'):
        convert.Bundle(source)


@pytest.mark.parametrize('changes, message', [
    ({'format_version': 2}, 'not a VelvetVoice bundle'),
    ({'tokenizer_kind': 'tokenizers'}, 'tokenizer kind'),
    ({'weights': {}}, 'missing from the bundle'),
])
def test_an_unexpected_bundle_is_refused(torch_names, tmp_path, changes, message):
    source = _write(tmp_path / 'b.pt', _bundle(torch_names, **changes), STORAGES)
    with pytest.raises(convert.BundleError, match=message):
        convert.convert(source, tmp_path / 'out', flow_gain=1.1)


def test_not_an_archive(tmp_path):
    (tmp_path / 'x.pt').write_bytes(b'nope')
    with pytest.raises(convert.BundleError, match='not a PyTorch archive'):
        convert.Bundle(tmp_path / 'x.pt')
