"""Turn VelvetVoice's PyTorch bundle into the files Kyutai's binary loads.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

VelvetVoice ships each model as one `torch.save` file (tts_backbone/
velvet_small.pt, velvet_mini.pt): a dict with the Pocket TTS weights, the
SentencePiece tokenizer, the built-in voices and the LavaSR enhancer. The
binary wants a .safetensors file and a tokenizer.model beside a config.

This module reads the bundle with the standard library only, so the frozen
add-on needs no torch, on Haiku too. A `torch.save` file is a zip archive:
`<name>/data.pkl` is a pickle whose tensors point, through persistent ids,
at raw little-endian storages in `<name>/data/<key>`. The unpickler below
knows only the handful of globals such a file uses and refuses any other,
so the file cannot run code.

VelvetVoice multiplies the flow network's conditioning weights by its
`flow_gain` (1.1 by default in its pipeline) before it speaks; the
conversion bakes the same gain into the written weights.
"""

from __future__ import annotations

import array
import collections
import json
import os
import pickle
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

# torch storage class name -> (safetensors dtype, item size, array typecode or None)
_STORAGES = {
    'FloatStorage': ('F32', 4, 'f'),
    'DoubleStorage': ('F64', 8, 'd'),
    'HalfStorage': ('F16', 2, None),
    'BFloat16Storage': ('BF16', 2, None),
    'LongStorage': ('I64', 8, 'q'),
    'IntStorage': ('I32', 4, 'i'),
    'ShortStorage': ('I16', 2, 'h'),
    'CharStorage': ('I8', 1, 'b'),
    'ByteStorage': ('U8', 1, 'B'),
    'BoolStorage': ('BOOL', 1, None),
}

FLOW_GAIN_KEY = 'flow_lm.flow_net.cond_embed.weight'


class BundleError(Exception):
    """The file is not a VelvetVoice bundle this add-on can read."""


@dataclass
class _Storage:
    kind: str
    key: str
    numel: int


@dataclass
class Tensor:
    storage: _Storage
    offset: int
    shape: tuple
    stride: tuple

    @property
    def dtype(self) -> str:
        return _STORAGES[self.storage.kind][0]

    @property
    def itemsize(self) -> int:
        return _STORAGES[self.storage.kind][1]

    def numel(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    def contiguous(self) -> bool:
        expected = 1
        for dim, step in zip(reversed(self.shape), reversed(self.stride)):
            if dim != 1 and step != expected:
                return False
            expected *= dim
        return True


def _rebuild_tensor(storage, offset, shape, stride, *_rest):
    return Tensor(storage, int(offset), tuple(shape), tuple(stride))


def _rebuild_parameter(tensor, *_rest):
    return tensor


def _latin1_bytes(text, encoding='latin1'):
    # Protocol-2 pickles store bytes as _codecs.encode(str, 'latin1').
    if encoding not in ('latin1', 'latin-1'):
        raise BundleError(f'unexpected byte encoding {encoding!r}')
    return text.encode('latin1')


class _StorageType:
    def __init__(self, name: str):
        self.name = name


class _Unpickler(pickle.Unpickler):
    _ALLOWED = {
        ('collections', 'OrderedDict'): collections.OrderedDict,
        ('torch._utils', '_rebuild_tensor_v2'): _rebuild_tensor,
        ('torch._utils', '_rebuild_parameter'): _rebuild_parameter,
        ('_codecs', 'encode'): _latin1_bytes,
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return self._ALLOWED[(module, name)]
        if module == 'torch' and name in _STORAGES:
            return _StorageType(name)
        raise BundleError(f'the bundle uses {module}.{name}, which this reader does not allow')

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or not pid or pid[0] != 'storage':
            raise BundleError(f'unexpected persistent id {pid!r}')
        _tag, kind, key, _location, numel = pid[:5]
        if not isinstance(kind, _StorageType):
            raise BundleError(f'unexpected storage type {kind!r}')
        return _Storage(kind.name, str(key), int(numel))


class Bundle:
    """An opened VelvetVoice bundle: `data` is the pickled dict, tensors unread."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            self._zip = zipfile.ZipFile(self.path)
        except (OSError, zipfile.BadZipFile) as exc:
            raise BundleError(f'{self.path.name} is not a PyTorch archive: {exc}') from exc
        pickles = [n for n in self._zip.namelist() if n.endswith('/data.pkl')]
        if len(pickles) != 1:
            raise BundleError(f'{self.path.name}: expected one data.pkl, found {len(pickles)}')
        self._prefix = pickles[0][:-len('data.pkl')]
        with self._zip.open(pickles[0]) as handle:
            self.data = _Unpickler(handle).load()
        if not isinstance(self.data, dict) or self.data.get('format') != 'pocket-hybrid' \
                or self.data.get('format_version') != 1:
            raise BundleError(f'{self.path.name} is not a VelvetVoice bundle (pocket-hybrid v1)')

    def close(self) -> None:
        self._zip.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def raw(self, tensor: Tensor) -> bytes:
        """The tensor's bytes, contiguous, little-endian."""
        if not tensor.contiguous():
            raise BundleError('a non-contiguous tensor is not supported')
        size = tensor.itemsize
        with self._zip.open(f'{self._prefix}data/{tensor.storage.key}') as handle:
            if tensor.offset:
                handle.seek(tensor.offset * size)
            data = handle.read(tensor.numel() * size)
        if len(data) != tensor.numel() * size:
            raise BundleError('a tensor runs past the end of its storage')
        return data


def _scaled_f32(data: bytes, gain: float) -> bytes:
    # Round the gain to float32 first: the exact product of two float32s fits
    # a double, so one rounding back to float32 matches torch's float32 mul_.
    gain = struct.unpack('<f', struct.pack('<f', gain))[0]
    values = array.array('f')
    values.frombytes(data)
    if sys.byteorder == 'big':
        values.byteswap()
    for index in range(len(values)):
        values[index] *= gain
    if sys.byteorder == 'big':
        values.byteswap()
    return values.tobytes()


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple, bytes]]) -> None:
    """Write `name -> (dtype, shape, bytes)` as a .safetensors file, atomically."""
    header = {}
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [offset, offset + len(data)]}
        offset += len(data)
    blob = json.dumps(header, separators=(',', ':')).encode('utf-8')
    blob += b' ' * (-len(blob) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + '.tmp')
    with scratch.open('wb') as out:
        out.write(struct.pack('<Q', len(blob)))
        out.write(blob)
        for _dtype, _shape, data in tensors.values():
            out.write(data)
    os.replace(scratch, path)


def convert(bundle_path: Path, out_dir: Path, *, flow_gain: float,
            voices: dict[str, Path] | None = None) -> None:
    """Write model.safetensors and tokenizer.model into `out_dir`.

    `voices` maps the bundle's voices to keep to the .safetensors files to
    write their states to, in the layout of the binary's own voice files.
    """
    with Bundle(bundle_path) as bundle:
        data = bundle.data
        if data.get('tokenizer_kind') != 'sentencepiece':
            raise BundleError(f'unexpected tokenizer kind {data.get("tokenizer_kind")!r}')
        weights = data['weights']
        if FLOW_GAIN_KEY not in weights:
            raise BundleError(f'{FLOW_GAIN_KEY} is missing from the bundle')
        tensors = {}
        for name, tensor in weights.items():
            raw = bundle.raw(tensor)
            if name == FLOW_GAIN_KEY and flow_gain != 1.0:
                if tensor.dtype != 'F32':
                    raise BundleError(f'{FLOW_GAIN_KEY} is {tensor.dtype}, expected F32')
                raw = _scaled_f32(raw, flow_gain)
            tensors[name] = (tensor.dtype, tensor.shape, raw)
        write_safetensors(out_dir / 'model.safetensors', tensors)
        del tensors
        scratch = out_dir / 'tokenizer.model.tmp'
        scratch.write_bytes(data['tokenizer'])
        os.replace(scratch, out_dir / 'tokenizer.model')
        for voice, path in (voices or {}).items():
            states = data['voices'].get(voice)
            if not states:
                raise BundleError(f'the bundle has no voice {voice!r}')
            write_safetensors(path, {f'{module}/{key}': (tensor.dtype, tensor.shape, bundle.raw(tensor))
                                     for module, values in states.items() for key, tensor in values.items()})
