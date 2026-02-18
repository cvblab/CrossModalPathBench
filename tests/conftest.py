def pytest_addoption(parser):
    parser.addoption(
        "--path_to_data", action="store", required=True, help="Path to data directory"
    )


def pytest_generate_tests(metafunc):
    # This is called for every test. Only get/set command line arguments
    # if the argument is specified in the list of test "fixturenames".
    option_value = metafunc.config.option.path_to_data
    if "path_to_data" in metafunc.fixturenames:
        metafunc.parametrize("path_to_data", [option_value])
