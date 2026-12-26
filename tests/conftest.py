import pytest

from leak_locator.locate import SignatureModel
from leak_locator.network import demo_network

# The layout that `leak-locator place` picks for the demo district.
SENSORS = ["J35", "J31", "J6", "J2", "J25", "J3"]


@pytest.fixture(scope="session")
def network():
    return demo_network()


@pytest.fixture(scope="session")
def model(network):
    return SignatureModel(network)
