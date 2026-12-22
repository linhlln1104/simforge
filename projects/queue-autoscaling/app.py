"""Standalone and tabbed views of the queue-autoscaling simulation."""

from functools import partial

from core import demo
from core.app import app_parser
from simforge.queue_autoscaling.run import DEMO

TITLE = DEMO.title
panel = partial(demo.panel, DEMO)
build_app = partial(demo.build_app, DEMO)
main = partial(demo.app_main, DEMO)


if __name__ == "__main__":
    main(port=app_parser(TITLE).parse_args().port)
