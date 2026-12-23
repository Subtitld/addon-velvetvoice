"""Run VelvetVoice on Kyutai's pocket-tts binary, on local files only.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The binary
----------
VelvetVoice's speech model is Pocket TTS (english_18m_2026-10 or
english_7m_2026-10, with the voice-cloning encoder), so Kyutai's standalone
`pocket-tts` (MIT, a Rust port) speaks it: the same binary as the Pocket TTS
add-on, verified against its release's SHA256SUMS by tools/fetch_binary.py,
and built from that release on Haiku. One `pocket-tts generate` runs per line;
a cancel kills it.

Files
-----
The VelvetVoice bundle (a PyTorch file) is downloaded once and converted by
convert.py into model.safetensors and tokenizer.model, with VelvetVoice's
flow gain baked in. The add-on writes its own config naming them. Every voice
becomes a voice-state .safetensors in the cache, made once:

- the built-in voices are copied out of the bundle when it is converted,
  after which the bundle, needed no more, is deleted;
- a library voice or a clone is encoded from its clip by `pocket-tts
  export-voice`; a clone's state is keyed by the clip's sha256, so the same
  speaker is encoded once, not on every line.

The binary is never handed a URL, and $HF_TOKEN is kept from it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from velvetvoice_addon import convert, download, voices

log = logging.getLogger('velvetvoice_addon.engine')

_PINS_FILE = Path(__file__).resolve().parent / 'pins.json'
_pins: dict | None = None

# Bumped when convert.py's output changes, so old conversions are redone.
CONVERTER_VERSION = 1

# How the process ends when the CPU lacks an instruction the binary uses.
# The x86-64 builds need AVX2 and FMA (x86-64-v3): Intel since 2013 (Haswell),
# AMD since 2015 (Excavator), but not every Celeron, Pentium or Atom.
_SIGILL = -4                      # POSIX: killed by SIGILL
_STATUS_ILLEGAL_INSTRUCTION = 0xC000001D  # Windows

_convert_lock = threading.Lock()


class EngineError(Exception):
    """The binary failed; the message says why."""


class UnsupportedCPU(EngineError):
    """The binary needs instructions this CPU lacks."""


def pins() -> dict:
    global _pins
    if _pins is None:
        _pins = json.loads(_PINS_FILE.read_text(encoding='utf-8'))
    return _pins


def bundle_pin(size: str) -> dict:
    return pins()['models'][size]['bundle']


# ---------------------------------------------------------------------------
# The binary
# ---------------------------------------------------------------------------
def binary_name() -> str:
    return 'pocket-tts.exe' if sys.platform == 'win32' else 'pocket-tts'


def binary_path() -> Path:
    """$VELVETVOICE_BINARY, else the archive's assets/, else build/assets/ in a source tree."""
    override = (os.environ.get('VELVETVOICE_BINARY') or '').strip()
    if override:
        return Path(os.path.expanduser(override))
    bundled = getattr(sys, '_MEIPASS', None)  # PyInstaller onedir: the `_internal` folder
    if bundled:
        return Path(bundled) / 'assets' / binary_name()
    return Path(__file__).resolve().parent.parent / 'build' / 'assets' / binary_name()


def ensure_executable(binary: Path) -> None:
    """Make the binary runnable.

    Subtitld installs an add-on with ZipFile.extractall, which drops permission
    bits, and then marks only the manifest's `executable` as runnable. The
    add-on's install folder is the user's own, so the bit can be set here.
    """
    if sys.platform == 'win32' or os.access(binary, os.X_OK):
        return
    try:
        binary.chmod(binary.stat().st_mode | 0o111)
    except OSError as exc:
        raise EngineError(f'Cannot make {binary} executable: {exc}. Reinstall the add-on.') from exc


def _no_window_startupinfo():
    """Keep a console window from flashing on Windows GUI hosts."""
    if sys.platform != 'win32':
        return None
    si = subprocess.STARTUPINFO()  # type: ignore[attr-defined]
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # type: ignore[attr-defined]
    si.wShowWindow = subprocess.SW_HIDE  # type: ignore[attr-defined]
    return si


def _child_env(seed: int) -> dict:
    env = dict(os.environ)
    # The frozen Linux bootloader prepends the bundle's `_internal/` to
    # LD_LIBRARY_PATH; the binary must load the system's libstdc++, not
    # whatever the bundle carries. PyInstaller keeps the host's value in
    # LD_LIBRARY_PATH_ORIG.
    if getattr(sys, 'frozen', False) and sys.platform.startswith('linux'):
        original = env.pop('LD_LIBRARY_PATH_ORIG', None)
        if original is not None:
            env['LD_LIBRARY_PATH'] = original
        else:
            env.pop('LD_LIBRARY_PATH', None)
    for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_TOKEN_PATH'):
        env.pop(name, None)
    env['HF_HUB_OFFLINE'] = '1'
    env['POCKET_TTS_SEED'] = str(seed)
    # Without it the binary takes four threads, which upstream measured fastest
    # for a model this small.
    env.pop('RAYON_NUM_THREADS', None)
    if sys.platform.startswith('haiku'):
        # Waking threads costs more there than they save: encoding a clip took
        # 4.8 s on one thread, 16 s on two and over 25 s on four.
        env['RAYON_NUM_THREADS'] = '1'
    return env


def _illegal_instruction(returncode: int) -> bool:
    return returncode == _SIGILL or (sys.platform == 'win32'
                                     and returncode & 0xFFFFFFFF == _STATUS_ILLEGAL_INSTRUCTION)


def _run(cmd: list[str], seed: int, cancel: threading.Event) -> None:
    """Run the binary to the end, or kill it on cancel."""
    binary = Path(cmd[0])
    if not binary.is_file():
        raise EngineError(f'The pocket-tts program is missing from the add-on ({binary}). '
                          f'Reinstall the add-on.')
    ensure_executable(binary)
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=errors, stderr=errors,
                                env=_child_env(seed), startupinfo=_no_window_startupinfo())
        while True:
            try:
                returncode = proc.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    proc.kill()
                    proc.wait()
                    raise download.Cancelled()
        if returncode != 0:
            if _illegal_instruction(returncode):
                raise UnsupportedCPU(
                    'This processor lacks the AVX2 and FMA instructions VelvetVoice needs '
                    '(Intel processors since 2013, AMD since 2015, but not every Celeron, '
                    'Pentium or Atom). Pick another voice engine.')
            errors.seek(0)
            tail = errors.read().decode('utf-8', 'replace').strip().splitlines()[-6:]
            raise EngineError(f'pocket-tts failed (exit {returncode}): '
                              f'{" / ".join(tail) or "no output"}')


# ---------------------------------------------------------------------------
# The converted model and its config
# ---------------------------------------------------------------------------
def model_dir(size: str) -> Path:
    pin = bundle_pin(size)
    return download.cache_root() / 'converted' / f'{size}-{pin["sha256"][:16]}'


def _conversion_stamp(size: str) -> str:
    return json.dumps({'sha256': bundle_pin(size)['sha256'], 'flow_gain': pins()['flow_gain'],
                       'converter': CONVERTER_VERSION}, sort_keys=True)


def is_converted(size: str) -> bool:
    folder = model_dir(size)
    try:
        return ((folder / 'model.safetensors').is_file() and (folder / 'tokenizer.model').is_file()
                and (folder / 'converted.ok').read_text(encoding='utf-8') == _conversion_stamp(size))
    except OSError:
        return False


def ensure_converted(size: str) -> Path:
    """Convert the downloaded bundle into the binary's files, once."""
    with _convert_lock:
        folder = model_dir(size)
        if is_converted(size):
            return folder
        started = time.monotonic()
        source = download.local_path(bundle_pin(size))
        try:
            convert.convert(source, folder, flow_gain=float(pins()['flow_gain']),
                            voices={v.id: _states_dir(size) / f'{v.id}.safetensors' for v in voices.BUILTIN})
        except convert.BundleError as exc:
            raise EngineError(f'Cannot read the VelvetVoice model: {exc}') from exc
        (folder / 'converted.ok').write_text(_conversion_stamp(size), encoding='utf-8')
        log.info('converted the %s model in %.1fs', size, time.monotonic() - started)
        download.discard(bundle_pin(size))
        return folder


def _yaml_string(path: Path) -> str:
    # A JSON string is a YAML double-quoted scalar: safe for any path,
    # Windows backslashes and spaces included.
    return json.dumps(str(path))


def config_path(size: str) -> Path:
    """Write the model's config, naming the converted files, and return its path."""
    folder = model_dir(size)
    text = pins()['models'][size]['config'].format(
        weights=_yaml_string(folder / 'model.safetensors'),
        tokenizer=_yaml_string(folder / 'tokenizer.model'),
    )
    path = download.cache_root() / 'configs' / f'{size}.yaml'
    try:
        if path.read_text(encoding='utf-8') == text:
            return path
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + '.tmp')
    scratch.write_text(text, encoding='utf-8')
    os.replace(scratch, path)
    return path


# ---------------------------------------------------------------------------
# Voices
# ---------------------------------------------------------------------------
def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _states_dir(size: str) -> Path:
    return model_dir(size) / 'voices'


def voice_state(size: str, voice: voices.Voice, reference: Path | None = None, *,
                cancel: threading.Event | None = None) -> Path:
    """The voice's state .safetensors for this model, made on first use."""
    cancel = cancel or threading.Event()
    folder = _states_dir(size)
    if voice.kind == 'builtin':
        return folder / f'{voice.id}.safetensors'
    if voice.kind == 'library':
        clip = voices.clip_path(voice)
        path = folder / 'library' / f'{voice.id}-{_file_sha256(clip)[:16]}.safetensors'
    else:
        if reference is None:
            raise EngineError("The speaker's own voice needs a clip of it.")
        clip = reference
        path = folder / 'clones' / f'{_file_sha256(clip)}.safetensors'
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, scratch_name = tempfile.mkstemp(prefix='.voice-', suffix='.safetensors', dir=path.parent)
    os.close(fd)
    scratch = Path(scratch_name)
    try:
        started = time.monotonic()
        _run([str(binary_path()), 'export-voice', '--quiet', '--config', str(config_path(size)),
              str(clip), str(scratch)], 42, cancel)
        if scratch.stat().st_size == 0:
            raise EngineError('pocket-tts wrote an empty voice')
        os.replace(scratch, path)
        log.info('encoded voice %s for %s in %.1fs', voice.id, size, time.monotonic() - started)
    finally:
        scratch.unlink(missing_ok=True)
    return path


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------
@dataclass
class Speech:
    path: Path
    duration_sec: float
    sample_rate: int
    seconds: float  # wall time


def synthesize(text: str, size: str, voice_file: Path, output: Path, *, seed: int = 42,
               quantize: bool = False,
               cancel: threading.Event | None = None) -> Speech:
    """Speak `text` into `output` (16-bit mono WAV, 24 kHz). The model must be converted."""
    cancel = cancel or threading.Event()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the output and renamed, so the host never sees half a file.
    fd, scratch_name = tempfile.mkstemp(prefix='.velvetvoice-', suffix='.wav', dir=output.parent)
    os.close(fd)
    scratch = Path(scratch_name)
    cmd = [str(binary_path()), 'generate', '--quiet',
           '--config', str(config_path(size)),
           '--voice', str(voice_file),
           '--text', text,
           '--output-path', str(scratch)]
    if quantize:
        cmd.append('--quantize')
    started = time.monotonic()
    try:
        _run(cmd, seed, cancel)
        with wave.open(str(scratch), 'rb') as wav:
            frames, rate = wav.getnframes(), wav.getframerate()
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise EngineError(f'pocket-tts wrote {wav.getnchannels()} channels of '
                                  f'{8 * wav.getsampwidth()}-bit audio, expected 16-bit mono')
        if frames == 0:
            raise EngineError('pocket-tts wrote no audio')
        os.replace(scratch, output)
    finally:
        scratch.unlink(missing_ok=True)
    return Speech(output, frames / float(rate), rate, time.monotonic() - started)
