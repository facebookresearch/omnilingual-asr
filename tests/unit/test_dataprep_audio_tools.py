from importlib import import_module

import pyarrow as pa


def test_binary_to_list_int8_preserves_shared_offsets_and_nulls() -> None:
    values = [b"prefix", None, b"\x01\xff", b"", b"suffix"]
    source = pa.array(values, type=pa.binary())
    view = source.slice(1, 3)

    audio_tools = import_module("workflows.dataprep.audio_tools")
    assert audio_tools.binary_to_list_int8(view).to_pylist() == [None, [1, -1], []]
    assert source.to_pylist() == values
    assert view.to_pylist() == values[1:4]
