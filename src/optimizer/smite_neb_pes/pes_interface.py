"""Smite peslib entry point for the in-process reaction-explorer callback."""
class PESCalculator:
    def __new__(cls, *, pes_dir, config):
        return config["reaction_neb_callback"]
