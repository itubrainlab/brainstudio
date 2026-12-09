"""The application state (the *model* of the GUI), without Qt.

A :class:`Session` holds the loaded recording, the gaze events and event table, and
the results of the EEG stages (preprocessing → epoching → analysis) with the settings
each was computed from, so an exported script repeats it. Every change goes through a
method that tells the subscribers what changed (``session.subscribe(fn)``; ``fn`` gets
one of ``recording``, ``gaze``, ``events``, ``preprocessing``, ``epoching``,
``analysis`` or ``state``). The computations themselves are the functions of
:mod:`brainstudio.core`; the GUI controllers run them and store the results here.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pandas as pd

from . import core as C

STAGES = ("preprocessing", "epoching", "analysis")


# =========================================================================== loading
def find_bids_runs(root, keys: list[tuple]) -> list:
    """The BIDS runs of ``root`` with these entity keys, in this order."""
    runs = {r.key: r for r in C.scan_bids(root)}
    missing = [k for k in map(tuple, keys) if k not in runs]
    if missing:
        raise ValueError(f"Runs not found in {root}: {missing}")
    return [runs[tuple(k)] for k in keys]


def load_step(step: dict, progress=None):
    """The Recording a loading step describes: ``load`` (one file), ``load_many``
    (files joined) or ``load_bids`` (BIDS runs joined). ``progress(done, total, text)``
    hears which file / run is read."""
    from . import io as bio
    kind = step["kind"]
    if kind == "load":
        return bio.load(step["path"], step["screen_size"], roles=step.get("roles"),
                        options=step.get("options"))
    if kind == "load_many":
        return bio.load_many(step["paths"], step["screen_size"], step.get("roles_by_name"),
                             step.get("options_by_name"), progress)
    if kind == "load_bids":
        return bio.load_bids_runs(step["root"], find_bids_runs(step["root"], step["runs"]),
                                  step.get("screen_size"), progress)
    raise ValueError(f"Unknown loading step {kind!r}")


def recording_info(rec, step: dict) -> dict:
    """What an exported script needs to know about a recording as it was loaded:
    channel names and types, the XDF stream table, the entities of each file, and the
    files and gaze columns of BIDS runs."""
    out = {"channels_in": list(rec.raw.ch_names) if rec.raw is not None else [],
           "types_in": list(rec.raw.get_channel_types()) if rec.raw is not None else [],
           "streams": [dict(s) for s in (rec.streams or [])]}
    if rec.gaze is not None:
        out["screen"] = list(rec.gaze.screen_size)
        out["gaze_rate"] = float(rec.gaze.sfreq) if rec.gaze.sfreq else None  # stated
        out["tracker_fixations"] = all(c[3:] in rec.gaze.extra
                                       for c in C.TRACKER_FIXATION_COLUMNS)
    out["gaze_upsampled"] = "gaze upsampled to" in (rec.description or "")
    out["eeg_rates_differ"] = bool(re.search(r"rates aligned to|resampled [\d.]+ → ",
                                             rec.description or ""))
    if step["kind"] == "load_many":
        out["entities"] = {p: {k: v for k, v in C.entities_from_path(p).items() if v}
                           for p in step["paths"]}
    if step["kind"] == "load_bids":
        root = Path(step["root"])
        runs = []
        for r in find_bids_runs(root, step["runs"]):
            item = {k: v for k, v in (("subject", r.entities.get("subject")),
                                      ("session", r.entities.get("session")),
                                      ("run", r.entities.get("run"))) if v}
            item["eeg"] = str(Path(r.eeg).relative_to(root))
            ev = C.bids_file(r.eeg, "events.tsv")
            if ev is not None:
                item["events"] = str(ev.relative_to(root))
            if r.gaze:
                eye = Path(C.preferred_gaze_file(r.gaze))  # the file the app uses
                meta = json.loads(eye.with_name(eye.name.replace(".tsv.gz", ".json")
                                                .replace(".tsv", ".json"))
                                  .read_text(encoding="utf-8"))
                cols = meta.get("Columns", [])
                m = C.gaze_columns([c.lower() for c in cols], len(cols))
                item["eye"] = str(eye.relative_to(root))
                if C.has_header_row(eye, cols):  # a header line although Columns lists them
                    item["header"] = True
                for role in ("x", "y", "valid"):
                    if m.get(role):
                        item[role] = cols[m[role][0]]
                if m.get("pupil"):  # both eyes' pupils are averaged; the first filled ones
                    head = pd.read_csv(eye, sep="\t", header=None, names=cols,
                                       skiprows=1 if C.has_header_row(eye, cols) else 0,
                                       nrows=20000, na_values=["n/a"])
                    m["pupil"] = C.choose_pupil(m, head.apply(pd.to_numeric,
                                                              errors="coerce").to_numpy(float))
                    item["pupil"] = [cols[i] for i in m["pupil"]]
                item["time"] = C.time_column(cols)  # as the app: its units → seconds
                if item["time"]:
                    head = pd.read_csv(eye, sep="\t", header=None, names=cols, nrows=2000,
                                       skiprows=1 if item.get("header") else 0,
                                       na_values=["n/a"], usecols=[item["time"]])
                    rate = meta.get("SamplingFrequency")
                    item["time_scale"] = C.time_scale(
                        meta, item["time"], pd.to_numeric(head[item["time"]], errors="coerce")
                        .dropna().to_numpy(float), float(rate) if rate not in (None, "n/a")
                        else None)
                own = {"ch_" + c.lower(): c for c in cols}
                if all(c in own for c in C.TRACKER_FIXATION_COLUMNS):
                    item["tracker"] = [own[c] for c in C.TRACKER_FIXATION_COLUMNS]
                item["screen"] = list(rec.gaze.screen_size) if rec.gaze is not None \
                    else [1920, 1080]
            runs.append(item)
        out["runs"] = runs
    return out


def detection_params(gaze, preset: str | None, custom: C.DetectionParams | None = None):
    """Gaze detection settings: the preset's (``auto``: chosen from the data) or
    ``custom``."""
    if preset == "auto":
        return C.PRESETS[suggest_preset(gaze)][1]
    if preset in C.PRESETS:
        return C.PRESETS[preset][1]
    return custom or C.DetectionParams()


# ------------------------------------------------------------------ GazeData → core
# The views keep gaze as GazeData (arrays for plotting); core works on gaze tables.
def suggest_preset(gaze) -> str:
    from .io import gaze_table
    return C.suggest_preset(gaze_table(gaze))


def detect_gaze_events(gaze, params: C.DetectionParams = C.DetectionParams(),
                       segments=None, progress=None):
    """Each segment (joined participant / run) on its own; ``progress(done, total,
    text)`` hears which one is detected."""
    from .io import gaze_table, part_label
    starts = [seg["start"] for seg in segments] if segments and len(segments) > 1 else None
    tell = None
    if progress is not None and starts:
        def tell(k, n):
            progress(k, n, f"Detecting gaze events: {part_label(segments[k])} "
                           f"({k + 1} of {n})…")
    return C.detect_gaze_events(gaze_table(gaze), params, starts, tell)


def clean_pupil(gaze, blinks, pad: float = 0.05):
    from .io import gaze_table
    return C.clean_pupil(gaze_table(gaze), blinks, pad)


def event_table(rec, gaze_events=None, aois=None):
    """The event table of a Recording (markers, annotations and gaze events)."""
    return C.event_table(rec.all_events() if rec is not None else None, gaze_events, aois,
                         getattr(rec, "segments", None) if rec is not None else None)


def trigger_events(raw, channel: str, mask: int | None, mode: str,
                   names: dict[int, str]) -> pd.DataFrame:
    """The codes of a trigger channel as events named ``names[code]`` (other codes are
    ignored)."""
    found = C.trigger_codes(raw, channel, mask, mode)
    sel = found[found["code"].isin(names)]
    return pd.DataFrame({"onset": sel["onset"].to_numpy(float), "duration": 0.0,
                         "description": [f"{names[c]}|trigger_code={c}|"
                                         f"trigger_channel={channel}" for c in sel["code"]]})


def with_trigger_events(events: pd.DataFrame, ev: pd.DataFrame | None) -> pd.DataFrame:
    """``events`` with earlier trigger events replaced by ``ev`` (None: removed)."""
    keep = ~events["description"].astype(str).str.contains("|trigger_code=", regex=False)
    parts = [events[keep]] + ([ev] if ev is not None and len(ev) else [])
    return pd.concat(parts, ignore_index=True).sort_values("onset", ignore_index=True)


def dataset_root(paths) -> Path | None:
    """The BIDS dataset folder (with ``dataset_description.json``) the files are in."""
    for p in paths:
        if p is not None:
            for d in Path(p).resolve().parents:
                if (d / "dataset_description.json").is_file():
                    return d
    return None


# =========================================================================== per subject
class SubjectPre:
    """Preprocessing of one subject (or of the whole recording without subjects): its
    bad channels, their peak-to-peak statistics, its ICA and the components removed."""

    def __init__(self, part: dict):
        self.part = dict(part)  # key, label, start / stop sample, dataset bad channels
        self.bads: list[str] = list(part.get("bads", []))
        self.bad_stats: pd.DataFrame | None = None
        self.exclude: list[int] = []
        self.clear_ica()

    def clear_ica(self):
        self.ica = self.fit_raw = self.scores = self.spec = self.sources = None

    @property
    def key(self) -> str:
        return self.part["key"]

    @property
    def label(self) -> str:
        return self.part["label"]


# =========================================================================== the session
class Session:
    def __init__(self):
        self._subscribers = []
        self.rec = None
        self.aois: dict = {}  # areas of interest on the screen (kept across recordings)
        # analysis results on screen: ERP, band power, its time course, indices
        self.erp = self.bp = self.tc = self.idx = None
        self.clear_recording()

    # ------------------------------------------------------------------ observers
    def subscribe(self, fn):
        """Call ``fn(what)`` after every change."""
        self._subscribers.append(fn)

    def notify(self, what: str):
        for fn in list(self._subscribers):
            fn(what)

    # ------------------------------------------------------------------ recording
    def clear_recording(self):
        #: how the recording was loaded and edited, in order (for exported scripts)
        self.load_steps: list[dict] = []
        self.raw_gaze = None        # the gaze as loaded (before the offset)
        self.gaze_offset = 0.0      # manual sync correction (s), applied to the gaze
        self.gaze_params = None     # detection settings of the current gaze events
        self.gaze_events = None
        #: the markers' filter (``C.event_filter``) and the event table before and after it
        self.event_filter = None
        self.event_table_all = self.event_table = C.event_table(None)
        #: stimuli: the folder with the files, the event column naming them, the mapping
        #: of its values to files, and the resulting timeline of images / videos shown
        self.stimulus_folder, self.stimulus_column, self.stimulus_map = None, None, {}
        self.stimulus_files: list[str] = []
        self._files_of = None
        self.stimuli = C.stimulus_timeline(None, None)
        self.reset_stages()

    def set_recording(self, rec, step: dict | None = None):
        """A newly loaded recording; ``step`` is how it was loaded. Gaze events detected
        while loading (``rec.gaze_events`` / ``rec.detected_with``) are kept."""
        self.rec = rec
        self.clear_recording()
        self.raw_gaze = rec.gaze
        if rec.raw is not None:  # one preprocessing per subject; bad channels from BIDS
            self.subjects = [SubjectPre(p) for p in C.subject_parts(rec.raw, rec.segments)]
        if step is not None:
            try:  # what an exported script needs to know about the files
                step["recording"] = recording_info(rec, step)
            except Exception:  # noqa: BLE001  (export will say it cannot)
                step["recording"] = {}
            self.load_steps = [step]
        if getattr(rec, "detected_with", None) is not None:
            self.gaze_events, self.gaze_params = rec.gaze_events, rec.detected_with
        self._set_table(C.event_table(rec.all_events(), self.gaze_events,
                                      C.make_aois(self.aois), rec.segments))
        root = dataset_root(rec.sources or [rec.source])
        folder = next((root / d for d in ("stimuli", "stim") if root is not None
                       and (root / d).is_dir()), None)
        self._files_of, self.stimulus_files = folder, C.stimulus_files(folder)
        column = C.guess_stimulus_column(self.event_table, self.stimulus_files)
        self.set_stimuli(folder, column, None, notify=False)
        self.notify("recording")
        self.notify("state")

    def set_stimuli(self, folder, column, mapping=None, notify=True):
        """Which stimulus files the markers' ``column`` values show (``column``: one
        column, or several whose values are joined; ``mapping``: value → file in
        ``folder``; None: matched by name)."""
        cols = C.stimulus_columns(column)
        column = cols[0] if len(cols) == 1 else (cols or None)
        self.stimulus_folder, self.stimulus_column = folder, column
        if folder != getattr(self, "_files_of", None):
            self.stimulus_files, self._files_of = C.stimulus_files(folder), folder
        values = C._marker_values(self.event_table, column).unique() if column else []
        self.stimulus_map = dict(mapping) if mapping is not None else \
            C.match_stimuli(values, self.stimulus_files)
        rec = self.rec
        self.stimuli = C.stimulus_timeline(self.event_table, folder, column, self.stimulus_map,
                                           rec.duration if rec else None,
                                           rec.segments if rec else None) \
            if column else C.stimulus_timeline(None, None)
        if notify:
            self.notify("stimuli")

    def load_recipe(self) -> dict:
        return {"steps": list(self.load_steps),
                "gaze": {"params": self.gaze_params, "aois": dict(self.aois)},
                "event_filter": copy.deepcopy(self.event_filter)}

    def set_gaze(self, gaze, step: dict | None = None):
        """Gaze attached from another file."""
        self.rec.gaze = self.raw_gaze = gaze
        self.gaze_offset = 0.0
        if step is not None:
            self.load_steps.append(step)
        self.notify("gaze")

    def set_gaze_offset(self, seconds: float) -> bool:
        """Shift the gaze (as loaded) by ``seconds``; one offset step replaces an
        earlier one. False when nothing changed."""
        if self.rec is None or self.raw_gaze is None or seconds == self.gaze_offset:
            return False
        self.gaze_offset = seconds
        self.rec.gaze = self.raw_gaze.shifted(seconds)
        self.load_steps = [s for s in self.load_steps if s["kind"] != "gaze_offset"]
        if seconds:
            self.load_steps.append({"kind": "gaze_offset", "seconds": seconds})
        self.notify("gaze")
        return True

    def set_gaze_events(self, ev, params, rebuild: bool = True):
        self.gaze_events, self.gaze_params = ev, params
        self.rec.gaze_events, self.rec.detected_with = ev, None
        self.notify("gaze_events")
        if rebuild:
            self.rebuild_event_table()

    def set_aois(self, specs: dict):
        self.aois = dict(specs)
        if self.rec is not None:
            self.rebuild_event_table()

    def rebuild_event_table(self):
        rec = self.rec
        self._set_table(C.event_table(rec.all_events() if rec is not None else None,
                                      self.gaze_events, C.make_aois(self.aois),
                                      rec.segments if rec is not None else None))
        self.notify("events")
        self.mark_stale("epoching")

    def _set_table(self, table):
        self.event_table_all = table
        self.event_table = C.apply_event_filter(table, self.event_filter)

    def set_event_filter(self, conditions, match: str = "all") -> bool:
        """Keep only the markers meeting ``conditions`` (see ``C.filter_rows``) in the
        event table everything uses: views, stimuli, epoching. False when unchanged."""
        flt = C.event_filter(conditions, match, self.event_table_all)
        if flt == self.event_filter:
            return False
        self.event_filter = flt
        self._set_table(self.event_table_all)
        if self.stimulus_column:
            self.set_stimuli(self.stimulus_folder, self.stimulus_column, self.stimulus_map)
        self.notify("events")
        self.mark_stale("epoching")
        return True

    def shown_events(self) -> pd.DataFrame:
        """The recording's markers (onset, duration, description) the filter keeps."""
        ev = self.rec.all_events()
        if not self.event_filter or not len(ev):
            return ev
        kept = self.event_table[self.event_table["kind"] == "marker"]
        keys = set(zip(kept["onset"].round(9), kept["description"].astype(str)))
        return ev[[k in keys for k in zip(ev["onset"].astype(float).round(9),
                                          ev["description"].astype(str))]]

    def set_trigger_events(self, channel: str, mask, mode: str, names: dict[int, str],
                           as_stim: bool = True) -> bool:
        """Events from a trigger channel (replacing earlier ones). True when the channel
        became a stim channel, so the EEG channels changed."""
        raw = self.rec.raw
        self.rec.events = with_trigger_events(self.rec.events,
                                              trigger_events(raw, channel, mask, mode, names))
        self.load_steps.append({"kind": "trigger_events", "channel": channel, "mask": mask,
                                "mode": mode, "names": {int(k): v for k, v in names.items()},
                                "as_stim": as_stim})
        retyped = as_stim and raw.get_channel_types([channel])[0] != "stim"
        if retyped:
            raw.set_channel_types({channel: "stim"}, verbose="error")
            for sub in self.subjects:
                sub.bads = [b for b in sub.bads if b != channel]
                sub.bad_stats = None
            self.invalidate_ica()
        self.rebuild_event_table()
        if retyped:
            self.notify("channels")
            self.mark_stale("preprocessing")
        return retyped

    def remove_trigger_events(self):
        self.rec.events = with_trigger_events(self.rec.events, None)
        self.load_steps.append({"kind": "remove_trigger_events"})
        self.rebuild_event_table()

    def set_montage(self, source: str | None, names: list[str] | None = None,
                    bads=None) -> dict:
        """Rename the channels (in recording order), set their types and apply a montage:
        a built-in layout (``gtec_64``), an MNE montage name or a file. The bad channels
        (``bads``, default the current ones) keep their new names; ICA must be refitted."""
        old = list(self.rec.raw.ch_names)
        montage = C.montage_from_source(source) if source else None
        report = C.apply_montage(self.rec.raw, montage, names)
        self.load_steps.append({"kind": "montage", "source": source,
                                "names": list(names) if names else None})
        rename = dict(zip(old, self.rec.raw.ch_names))
        for sub in self.subjects:  # ``bads``: the shown subject's, as edited
            sub.bads = [rename.get(b, b) for b in (bads if bads is not None and sub is
                                                   self.subject else sub.bads)]
            sub.part["bads"] = [rename.get(b, b) for b in sub.part["bads"]]
            sub.bad_stats = None
        self.invalidate_ica()
        self.notify("channels")
        self.mark_stale("preprocessing")
        return report

    # ------------------------------------------------------------------ EEG stages
    @property
    def raw(self):
        return self.rec.raw if self.rec is not None else None

    def reset_stages(self):
        self.params = C.PreprocParams(reference=None)
        self.clean = None
        #: preprocessing of each subject, and the one the views show
        self.subjects: list[SubjectPre] = []
        self.current = 0
        self.ica_errors: list[str] = []  # subjects the last ICA fit could not do
        self.blink_check = (None, None)  # blink-locked average before / after
        self.psd_before = self.psd_after = None
        self.epoch_settings = C.EpochSettings()
        self.epochs: dict = {}
        self.epoch_summary: pd.DataFrame | None = None
        self.group_desc: dict[str, str] = {}
        self.state = {s: "pending" for s in STAGES}
        # what each output was computed from, so an exported script reproduces it
        self.pre_recipe: dict | None = None    # loading + ICA + parameters of ``clean``
        self.epoch_recipe: dict | None = None  # loading + preprocessing + groups of epochs

    def eeg_input(self):
        """Data for epoching: the preprocessed recording (raw if not run yet)."""
        return self.clean if self.clean is not None else self.raw

    def set_clean(self, clean, params, psd_before=None, psd_after=None, recipe=None):
        self.clean, self.params, self.pre_recipe = clean, params, recipe
        self.psd_before, self.psd_after = psd_before, psd_after
        self.state["preprocessing"] = "ok"
        self.mark_stale("epoching")
        self.notify("preprocessing")

    def set_epochs(self, epochs, summary, settings, group_desc, recipe=None):
        self.epochs, self.epoch_summary, self.epoch_recipe = epochs, summary, recipe
        self.epoch_settings, self.group_desc = settings, group_desc
        self.state["epoching"] = "ok"
        self.mark_stale("analysis")
        self.notify("epoching")

    def set_analysis_done(self):
        self.state["analysis"] = "ok"
        self.notify("state")

    # ------------------------------------------------------------------ subjects
    @property
    def subject(self) -> SubjectPre | None:
        """The subject the preprocessing views show."""
        return self.subjects[self.current] if self.subjects else None

    def select_subject(self, k: int):
        if self.subjects and 0 <= k < len(self.subjects) and k != self.current:
            self.current = k
            self.notify("subject")

    def subject_blinks(self, sub: SubjectPre | None = None):
        """The eye tracker's blinks on a subject's time base."""
        sub = sub or self.subject
        ev = self.gaze_events
        if ev is None or sub is None or self.raw is None:
            return None
        return C.part_events(ev.blinks, sub.part, self.raw.info["sfreq"])

    def subject_first_event(self, sub: SubjectPre) -> float | None:
        """The first marker inside a subject's data, on its time base."""
        sf = self.raw.info["sfreq"]
        return C.first_event_time(C.part_events(self.event_table, sub.part, sf))

    # the shown subject's state, under the names the views use
    def _sub_attr(name):  # noqa: N805
        def get(self):
            sub = self.subject
            return getattr(sub, name) if sub is not None else None

        def put(self, value):
            if self.subject is not None:
                setattr(self.subject, name, value)
        return property(get, put)

    ica = _sub_attr("ica")
    ica_fit_raw = _sub_attr("fit_raw")
    ica_scores = _sub_attr("scores")
    bad_stats = _sub_attr("bad_stats")
    bads = _sub_attr("bads")
    ica_exclude = _sub_attr("exclude")
    del _sub_attr

    @property
    def ica_sources(self):
        """The shown subject's ICA sources on its fit data (computed when first shown)."""
        sub = self.subject
        if sub is None or sub.ica is None:
            return None
        if sub.sources is None:
            sub.sources = sub.ica.get_sources(sub.fit_raw).get_data()
        return sub.sources

    def set_icas(self, fits: dict):
        """ICA of each subject: key → (ica, fit_raw, scores, spec); the suggested blink
        components are ticked."""
        for sub in self.subjects:
            if sub.key in fits:
                sub.ica, sub.fit_raw, sub.scores, sub.spec = fits[sub.key]
                sub.sources = None
                sub.exclude = ([int(c) for c in sub.scores.loc[sub.scores["suggested"],
                                                                "component"]]
                               if sub.scores is not None else [])
        self.mark_stale("preprocessing")

    def invalidate_ica(self):
        for sub in self.subjects:
            sub.clear_ica()
            sub.exclude = []

    def subject_settings(self, use_ica: bool = True) -> dict:
        """For ``C.preprocess_subjects``: each subject's bad channels, ICA and removed
        components."""
        return {sub.key: {"bads": list(sub.bads), "ica": sub.ica if use_ica else None,
                          "exclude": list(sub.exclude) if use_ica and sub.ica is not None
                          else []} for sub in self.subjects}

    def mark_stale(self, stage: str):
        """Settings of ``stage`` changed: it and every later stage are out of date."""
        for s in STAGES[STAGES.index(stage):]:
            if self.state[s] == "ok":
                self.state[s] = "stale"
        self.notify("state")

    # ------------------------------------------------------------------ recipes
    def snapshot_pre_recipe(self, params, settings: dict) -> dict:
        """Loading, filters and each subject's bad channels, ICA fit and removed
        components (``settings`` as from ``subject_settings``)."""
        subs = []
        for sub in self.subjects:
            s = settings.get(sub.key, {})
            subs.append({"key": sub.key, "label": sub.label, "start": sub.part["start"],
                         "stop": sub.part["stop"], "bads": list(s.get("bads", [])),
                         "exclude": list(s.get("exclude", [])),
                         "ica": copy.deepcopy(sub.spec) if s.get("exclude") else None})
        return {"load": copy.deepcopy(self.load_recipe()), "params": copy.deepcopy(params),
                "subjects": subs}

    def snapshot_epoch_recipe(self, raw, specs, settings) -> dict:
        """Everything the epochs are built from. ``data`` / ``table`` keep the objects
        themselves, to tell later whether an analysis still used the same ones."""
        from_clean = self.clean is not None and raw is self.clean
        return {"load": copy.deepcopy(self.load_recipe()),
                "pre": copy.deepcopy(self.pre_recipe) if from_clean else None,
                "groups": copy.deepcopy(specs), "settings": copy.deepcopy(settings),
                "data": raw, "table": self.event_table, "gaze_events": self.gaze_events}
