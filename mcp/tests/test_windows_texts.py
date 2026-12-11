import sys

import pytest

from dexter_mcp import config


def test_every_windows_change_still_matches_the_mac_instructions_once():
    windows = config.for_windows(config.MAC_INSTRUCTIONS, config.WINDOWS_INSTRUCTION_CHANGES)
    for mac_only in ("macOS", "this Mac", "menu bar", '["cmd", "a"]', "Screen Recording"):
        assert mac_only not in windows


def test_a_windows_change_that_no_longer_matches_fails_loud():
    with pytest.raises(ValueError, match="matches 0 times"):
        config.for_windows("some other text", (("menu bar", "title bar"),))


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows texts replace the Mac ones on Windows only")
def test_windows_shows_the_windows_texts():
    assert config.INSTRUCTIONS != config.MAC_INSTRUCTIONS
    assert config.THIS_MAC_CHOICE == "This PC"
    assert "Credential Manager" in config.HOSTED_KEY_TEXT
    assert '["ctrl", "a"]' in config.KEYS_DESCRIPTION
