"""Authoritative identifiers and defaults for the active experiment regime."""

HARD_MOVE_CAP_DEFAULT = 1_200
CHECKPOINT_SCHEMA_VERSION = 2
TRAINING_REGIME_VERSION = "trustworthy-boundary-cap1200-v2"
GAME_TERMINATION_SEMANTICS = "hard-ply-safety-cap-v2"
EVALUATION_SEMANTICS_VERSION = "paired-2p-hard-cap1200-v2"
LEGACY_CAP300_TRAINING_REGIME = "legacy-cap300"
LEGACY_CAP300_TERMINATION_SEMANTICS = "hard-ply-safety-cap-v1"


def validate_official_caps(selfplay_max_moves: int, evaluation_max_moves: int,
                           allow_mismatch: bool = False) -> None:
    if selfplay_max_moves < 1 or evaluation_max_moves < 1:
        raise ValueError("move caps must be positive")
    if selfplay_max_moves != evaluation_max_moves and not allow_mismatch:
        raise ValueError(
            "official self-play and evaluation caps differ; pass --allow-cap-mismatch only for "
            "an explicitly recorded research run"
        )


def validate_resume_cap_request(*, explicit: bool, requested: int, saved: int, name: str) -> None:
    if explicit and requested != saved:
        raise RuntimeError(
            f"resume {name}={requested} conflicts with checkpoint value {saved}; "
            "use --resume-from to create an explicit regime branch"
        )
