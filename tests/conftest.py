def pytest_addoption(parser):
    parser.addoption(
        "--hdf5-parser", default=None, choices=["shadowzarr", "virtualizarr"],
        help="What generate_rfs reads HDF5 files with, in tests that don't say",
    )


def pytest_configure(config):
    choice = config.getoption("--hdf5-parser")
    if choice:
        from shadowzarr import hdf5

        hdf5.DEFAULT_PARSER = choice
