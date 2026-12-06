"""
doctune.worker.cli
------------------
CLI launcher for the DocTune Studio Celery worker.
"""

import sys


def main() -> None:
    from doctune.worker.celery_app import app

    if app is None:
        raise RuntimeError("Celery is not installed. Install with: pip install -e '.[worker]'")
    argv = ["worker", "--loglevel=INFO", "-c", "1", "-Q", "training_queue,data_prep_queue", *sys.argv[1:]]
    app.worker_main(argv=argv)


if __name__ == "__main__":
    main()
