"""From recorded events to the event tokens of the scoring inputs.

    EventTokeniser         concept code and numeric value -> token of the pretrained tokeniser
    visible_event_ranges   visibility times -> range of visible events at every scoring hour

Every record enters at its visibility time, the later of its measurement time
and its entry time (laboratory tests: the result time). An event is visible at a
scoring hour when its visibility time is strictly earlier.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class EventTokeniser:
    """Vectorised lookup from (concept code, numeric value) to a token of the
    pretrained CLMBR tokeniser.

    Each numeric event is mapped to the value bin of its code; a value outside
    every bin falls back to the code's plain token. ``tokenizer_config`` is the
    ``tokenizer_config.json`` of the weight directory.
    """

    def __init__(self, tokenizer_config: str | Path):
        from hf_ehr.data.tokenization import CLMBRTokenizer

        tokenizer = CLMBRTokenizer(path_to_tokenizer_config=str(tokenizer_config))
        vocab = tokenizer.get_vocab()
        self.meta = {
            "cls_id": int(vocab[tokenizer.cls_token]), "bos_id": int(vocab[tokenizer.bos_token]),
            "eos_id": int(vocab[tokenizer.eos_token]), "pad_id": int(vocab[tokenizer.pad_token]),
        }
        self.plain: dict[str, int] = {}
        self.numeric: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for code, types in tokenizer.code_2_token.items():
            if "code" in types:
                token = types["code"][0]["token"]
                if token in vocab:
                    self.plain[code] = int(vocab[token])
            if "numerical_range" in types:
                starts, ends, ids = [], [], []
                for item in types["numerical_range"]:
                    if item["token"] in vocab:
                        starts.append(float(item["tokenization"]["range_start"]))
                        ends.append(float(item["tokenization"]["range_end"]))
                        ids.append(int(vocab[item["token"]]))
                if starts:
                    starts_array = np.asarray(starts, dtype=np.float64)
                    order = np.argsort(starts_array, kind="mergesort")
                    self.numeric[code] = (starts_array[order], np.asarray(ends, dtype=np.float64)[order],
                                          np.asarray(ids, dtype=np.int32)[order])

    def encode(self, codes: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Token id of every event (int32); -1 where an event has no token, which
        must not occur for the 31 SepsisFlow concepts.

        ``codes`` holds vocabulary codes such as "LOINC/8867-4" (see
        ``sepsisflow.constants.EVENT_CONCEPTS``); ``values`` the numeric values in
        the unit expected by the tokeniser.
        """
        codes = np.asarray(codes, dtype=object)
        values = np.asarray(values, dtype=np.float64)
        result = np.full(len(codes), -1, dtype=np.int32)
        for code in np.unique(codes):
            positions = np.flatnonzero(codes == code)
            encoded = np.full(len(positions), self.plain.get(str(code), -1), dtype=np.int32)
            bins = self.numeric.get(str(code))
            if bins is not None:
                starts, ends, ids = bins
                v = values[positions]
                insertion = np.searchsorted(starts, v, side="left")
                lower = insertion - 1
                valid_lower = lower >= 0
                safe_lower = np.clip(lower, 0, len(ids) - 1)
                valid_lower &= starts[safe_lower] <= v
                valid_lower &= v <= ends[safe_lower]
                encoded[valid_lower] = ids[safe_lower[valid_lower]]
                upper = np.clip(insertion, 0, len(ids) - 1)
                valid_upper = ~valid_lower
                valid_upper &= insertion < len(ids)
                valid_upper &= starts[upper] <= v
                valid_upper &= v <= ends[upper]
                encoded[valid_upper] = ids[upper[valid_upper]]
            result[positions] = encoded
        return result


def visible_event_ranges(event_stay_id: np.ndarray, event_visible_time: np.ndarray,
                         score_stay_id: np.ndarray, score_time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``event_start`` / ``event_stop`` of every scoring hour.

    Events must be sorted by stay and, within a stay, by visibility time (the
    later of measurement time and entry time, as integer nanoseconds). An event
    is visible at a scoring hour when its visibility time is strictly earlier
    than the scoring time.
    """
    event_stay_id = np.asarray(event_stay_id)
    event_visible_time = np.asarray(event_visible_time, dtype=np.int64)
    stays, first = np.unique(event_stay_id, return_index=True)
    last = np.r_[first[1:], len(event_stay_id)]
    lookup = {int(s): (int(a), int(b)) for s, a, b in zip(stays, first, last)}
    start = np.zeros(len(score_stay_id), dtype=np.int64)
    stop = np.zeros(len(score_stay_id), dtype=np.int64)
    for i, (stay, t) in enumerate(zip(np.asarray(score_stay_id), np.asarray(score_time, dtype=np.int64))):
        a, b = lookup.get(int(stay), (0, 0))
        start[i] = a
        stop[i] = a + int(np.searchsorted(event_visible_time[a:b], t, side="left"))
    return start, stop
