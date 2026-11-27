import pytest

from orah.netguard import LOOPBACK_HOSTS, host_name, is_loopback


@pytest.mark.parametrize("host,ok", [("localhost", True), ("127.0.0.1", True),
                                     ("127.0.0.53", True), ("::1", True), ("[::1]", True),
                                     ("0.0.0.0", False), ("100.72.1.2", False),
                                     ("example.com", False)])
def test_is_loopback(host, ok):
    assert is_loopback(host) is ok


@pytest.mark.parametrize("header,name", [("127.0.0.1:8765", "127.0.0.1"),
                                         ("localhost", "localhost"), ("[::1]:8766", "[::1]"),
                                         ("evil.example:80", "evil.example")])
def test_host_name(header, name):
    assert host_name(header) == name


def test_daemon_and_dashboard_share_the_rule():
    import orah.daemon.app as daemon
    import orah.dashboard.app as dash

    assert daemon.host_name is dash.host_name is host_name
    assert daemon.LOOPBACK_HOSTS is dash.LOOPBACK_HOSTS is LOOPBACK_HOSTS
