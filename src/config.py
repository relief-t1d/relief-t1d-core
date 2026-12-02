# -*- coding: utf-8 -*-
"""
Configuration Helpers

Reading and validation of configuration values shared by the pipeline scripts
(generate_prediction_windows.py and train_prediction_models.py), so that both
scripts interpret the same YAML keys in the same way.
"""

# Sampling interval of the source CGM data, in minutes. Only used to describe history lengths and prediction
# horizons in minutes in the logs: windows are always built in steps of the source grid.
SAMPLING_INTERVAL_MINUTES = 15

# Sections and keys of the former (H, PH) configuration, replaced by 'windows.history_horizon_pairs'
_REMOVED_PAIR_SECTIONS = ("hyperparameters", "experiment")
_REMOVED_PAIR_KEYS = ("history_lengths", "horizons", "history_multipliers")


def _is_valid_step_count(value) -> bool:
    """Returns True if the value is an integer >= 1 (bool is a subclass of int in Python and is rejected)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def parse_history_horizon_pairs(config: dict) -> list[tuple[int, int]]:
    """
    Reads and validates the (H, PH) pairs of the 'windows' section of a configuration file.

    The pairs are written as a list of two-element lists, e.g. `history_horizon_pairs: [[8, 4], [16, 4]]`,
    where H (history length) and PH (prediction horizon) are integers >= 1, in steps of the sampling grid.
    The pairs are returned in the order of the configuration file, which is the execution order: they are
    never reordered.

    Args:
        config (dict): Configuration loaded from the YAML file.

    Returns:
        list[tuple[int, int]]: (history_length, prediction_horizon) pairs, in configuration order.

    Raises:
        ValueError: If a key of the former (H, PH) configuration is still present, the value is not a
            non-empty list, an entry is not a list of two integers >= 1, or a pair appears more than once.
        KeyError: If 'windows.history_horizon_pairs' is missing.
    """
    # Former keys are rejected instead of ignored, so that an old configuration never runs other pairs than
    # the ones its author expects
    removed_keys = [f"{section}.{key}" for section in _REMOVED_PAIR_SECTIONS
                    if isinstance(config.get(section), dict)
                    for key in _REMOVED_PAIR_KEYS if key in config[section]]
    if removed_keys:
        raise ValueError(
            f"Configuration keys no longer supported: {removed_keys}. List the (H, PH) combinations explicitly "
            "in 'windows.history_horizon_pairs', e.g. [[8, 4], [16, 4]].")

    windows_section = config.get("windows")
    if not isinstance(windows_section, dict) or "history_horizon_pairs" not in windows_section:
        raise KeyError("Missing configuration key 'windows.history_horizon_pairs' "
                       "(e.g. 'history_horizon_pairs: [[8, 4], [16, 4]]' inside a 'windows' section).")

    raw_pairs = windows_section["history_horizon_pairs"]
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ValueError(
            "'windows.history_horizon_pairs' must be a non-empty list of [H, PH] pairs written with square "
            f"brackets, e.g. [[8, 4], [16, 4]] (got {raw_pairs!r}).")

    # A single pair written without the outer brackets ([8, 4] instead of [[8, 4]]) is a list of numbers
    if not any(isinstance(entry, list) for entry in raw_pairs):
        raise ValueError(
            f"'windows.history_horizon_pairs' must be a list of [H, PH] pairs (got {raw_pairs!r}). "
            f"A single pair also needs the outer brackets, e.g. [{raw_pairs!r}].")

    invalid = [entry for entry in raw_pairs
               if not isinstance(entry, list) or len(entry) != 2
               or not all(_is_valid_step_count(value) for value in entry)]
    if invalid:
        raise ValueError(
            f"Invalid entries in 'windows.history_horizon_pairs': {invalid}. Each entry must be [H, PH] with "
            "two integers >= 1, e.g. [8, 4].")

    pairs = [(entry[0], entry[1]) for entry in raw_pairs]
    duplicated = sorted({pair for pair in pairs if pairs.count(pair) > 1})
    if duplicated:
        raise ValueError(
            f"Duplicated entries in 'windows.history_horizon_pairs': {[list(pair) for pair in duplicated]}. "
            "Each (H, PH) combination must appear only once.")

    return pairs


def format_history_horizon_pair(history_length: int, prediction_horizon: int) -> str:
    """
    Describes an (H, PH) pair in steps and in minutes, for logs.

    Args:
        history_length (int): History length (H), in steps of the sampling grid.
        prediction_horizon (int): Prediction horizon (PH), in steps of the sampling grid.

    Returns:
        str: Description of the pair (e.g. 'H=8 (120 min) | PH=4 (60 min)').
    """
    return (f"H={history_length} ({history_length * SAMPLING_INTERVAL_MINUTES} min) | "
            f"PH={prediction_horizon} ({prediction_horizon * SAMPLING_INTERVAL_MINUTES} min)")


def describe_history_horizon_pairs(pairs: list[tuple[int, int]]) -> str:
    """
    Describes the (H, PH) pairs of a run, one per line and in execution order, for the start of the logs.

    Printing them in minutes makes an inverted pair ([PH, H] instead of [H, PH]) easy to spot.

    Args:
        pairs (list[tuple[int, int]]): Pairs returned by `parse_history_horizon_pairs`.

    Returns:
        str: Multi-line description of the pairs.
    """
    lines = [f"(H, PH) pairs to process ({len(pairs)}), in execution order:"]
    lines.extend(f"  - {format_history_horizon_pair(history_length, prediction_horizon)}"
                 for history_length, prediction_horizon in pairs)
    return "\n".join(lines)
