from env.network import Network,firewall


def test_bridge_name_fits_linux_interface_limit():
    network=Network()
    assert 0<len(network.bridge.encode())<=15
    rules=firewall(network.name,network.bridge,'172.30.1.0/24','172.30.1.1',12345,12346)
    assert 'table inet '+network.name in rules
    assert 'iifname "'+network.bridge+'"' in rules
    assert 'iifname "'+network.name+'"' not in rules
