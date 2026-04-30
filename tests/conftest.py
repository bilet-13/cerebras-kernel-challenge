def pytest_addoption(parser):
    parser.addoption("--submission", required=True, help="path to submission dir")
