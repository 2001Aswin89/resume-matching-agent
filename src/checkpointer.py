from pathlib import Path
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver


CHECKPOINT_PATH = Path("data/checkpoints.sqlite")


def get_checkpointer() -> SqliteSaver:
    """
    Create and return a SQLite checkpointer.

    The SQLite connection is kept open for the lifetime of the
    returned checkpointer.
    """
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        str(CHECKPOINT_PATH),
        check_same_thread=False,
    )

    return SqliteSaver(connection)