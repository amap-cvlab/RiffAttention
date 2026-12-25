"""Build the LongLive tile-aligned calibration assets."""
from calibration.config import parse_config


def main(argv=None):
    cfg = parse_config(argv)
    from calibration.build import run
    run(cfg)


if __name__ == "__main__":
    main()
