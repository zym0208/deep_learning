def clip_start_seconds(annotation_json) -> float:
    """Start of a clip inside its video, seconds: start_frame / fps from the PianoMotion10M
    annotation json (our copy has one MIDI per video, midi/<up>/<video>.mid)."""
    ann = json.loads(Path(annotation_json).read_text())
    if "start_frame" not in ann:
        raise KeyError(f"{annotation_json} has no start_frame; pass --start in seconds instead")
    return float(ann["start_frame"]) / float(ann.get("fps", 30))


def clip_midi(data_root, up, vid, clip):
    """(midi path, start seconds) for a clip: per-clip MIDI if present, else the video's MIDI
    cut at the clip's start_frame."""
    root = Path(data_root)
    per_clip = root / "midi" / up / vid / f"{clip}.mid"
    if per_clip.exists():
        return per_clip, 0.0
    per_video = root / "midi" / up / f"{vid}.mid"
    ann = root / "annotation" / up / vid / f"{clip}.json"
    return per_video, clip_start_seconds(ann)

