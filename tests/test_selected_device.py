"""The settings page shows the input the recorder will open (audio_capture.selected_device)."""
from stt.audio_capture import selected_device

GPU = {"name": "plughw:0,0", "card_id": "NVidia", "display_name": "Intel - HDA NVidia"}
MIXER = {"name": "plughw:1,0", "card_id": "UR22mkII", "display_name": "Audio - Steinberg UR22mkII"}


def test_the_name_wins_over_a_card_number_that_moved():
    assert selected_device("plughw:0,0", "UR22mkII", [GPU, MIXER]) == ("plughw:1,0", None)


def test_an_unplugged_input_is_reported_and_not_replaced():
    assert selected_device("plughw:0,0", "UR22mkII", [GPU]) == (None, "UR22mkII")
    assert selected_device("plughw:0,0", "UR22mkII", []) == (None, "UR22mkII")


def test_without_a_saved_name_the_saved_id_is_used_when_it_is_listed():
    assert selected_device("plughw:1,0", "", [GPU, MIXER]) == ("plughw:1,0", None)
    assert selected_device("plughw:7,0", "", [GPU, MIXER]) == (None, None)
    assert selected_device("", "", [GPU]) == (None, None)


def test_a_chosen_audio_file_wins(tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"")
    assert selected_device(str(clip), "UR22mkII", [MIXER]) == (str(clip), None)
