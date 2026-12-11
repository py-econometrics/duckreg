def pytest_addoption(parser):
    parser.addoption(
        "--force-regen",
        action="store_true",
        help="Accepted for compatibility. Tests now always create fresh temporary data.",
    )
