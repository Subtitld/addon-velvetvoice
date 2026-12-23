# VelvetVoice models and voices

## The models

Downloaded on first use, not in the archive:
[YatharthS/VelvetVoice](https://huggingface.co/YatharthS/VelvetVoice) by
Yatharth Sharma, licensed under [CC-BY-4.0](CC-BY-4.0.txt), at the revision
`velvetvoice_addon/pins.json` names, each file checked by its sha256.

They hold the weights of Pocket TTS (english_18m_2026-10 and
english_7m_2026-10) by [Kyutai](https://kyutai.org), also CC-BY-4.0. Changes
made by this add-on, on the user's machine: the weights are rewritten as
.safetensors, with the flow network's conditioning weights multiplied by 1.1,
VelvetVoice's default flow gain.

Kyutai forbids using Pocket TTS to imitate a person's voice without their
explicit, lawful consent, and for deceptive or harmful purposes.

## The library voices

`velvetvoice_addon/library/*.wav`, in the archive. Rendered by
`tools/render_library.py` with
[MioCodec](https://github.com/Aratako/MioCodec) (MIT) from the voice library in
the same repository, whose credit reads "LAION and TTS-AGI, CC BY 4.0".
`library.json` gives each voice's id and description there.

## The built-in voices

Each is a voice state Kyutai computed from the recording named below, and
comes inside the VelvetVoice download. The recordings' licences, from
[kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices):

| Voices | Recording | Licence |
|---|---|---|
| anna, azelma, charles, eponine, eve, fantine, george, jane, mary, michael, paul, vera | [CSTR VCTK Corpus](https://datashare.ed.ac.uk/handle/10283/3443), University of Edinburgh, speakers p228, p303, p254, p262, p361, p244, p315, p339, p333, p360, p259 and p229 | CC-BY-4.0 |
| alba | Alba MacKenna, "casual" | CC-BY-4.0 |
| daan | [CML-TTS](https://openslr.org/146/), Dutch | CC-BY-4.0 |
| bill_boerst, caro_davy, peter_yearsley, stuart_bell | [Voice-Zero](https://github.com/OwenTyme/voice-zero), from LibriVox | CC0-1.0 |
| javert, marius | Unmute Voice Donation Project (Butter, Selfie) | CC0-1.0 |
| estelle | Kyutai's own recording (unmute-prod-website/developpeuse-3.wav) | CC0-1.0 |
| giovanni, lola | Mozilla Common Voice, Italian and Spanish | CC0-1.0 |

Left out on purpose: cosette (Expresso) and jean (EARS), which are CC-BY-NC,
and juergen and rafael, whose recordings name no licence.
