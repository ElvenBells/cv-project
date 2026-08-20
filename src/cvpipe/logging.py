import logging
import sys


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Setup basic project logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
        force=True,
    )
    return logging.getLogger("cvpipe")

